#!/usr/bin/env python
"""Cache base directions and post-training hidden states at identical spoken positions."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duopra import config as settings, device, stage3, checkpoint
from duopra.data import sessions, capture
from duopra.runtime.engine import Engine
from duopra.stage2 import lora


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--out")
    p.add_argument("--captures", help="use captures from this path instead of data.captures")
    p.add_argument(
        "--student-checkpoint", required=True, help="full Stage-1 thinker checkpoint"
    )
    p.add_argument(
        "--rl-adapter", required=True, help="Stage-2b adapter trained on the specified SFT"
    )
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    try:
        overrides = settings.parse_overrides(args.set)
    except ValueError as exc:
        p.error(str(exc))
    cfg = settings.load(args.config, overrides=overrides or None)
    rt = cfg["runtime"]
    s3 = cfg["stage3"]
    dims = tuple(int(x) for x in s3.get("projector_dims", (4096, 768, 768)))
    long_min_pos = int(s3.get("long_form_min_positions", 128))
    device.set_visible_devices(rt)
    dev = device.device_string(rt)
    root = Path(args.out or s3["features"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "index.json").exists():
        p.error(
            "choose a new output directory; refusing to overwrite an existing cache"
        )
    sft_id = sessions.sha256_file(args.student_checkpoint)
    adapter = torch.load(
        args.rl_adapter, map_location="cpu", weights_only=True, mmap=True
    )
    if adapter.get("phase") != "2b" or adapter.get("sft_sha256") != sft_id:
        raise ValueError("adapter is not a Stage-2b checkpoint for this SFT")
    rows = sessions.read_sessions(cfg["data"]["sessions"])
    cap = Path(args.captures or cfg["data"]["captures"])
    index = sessions.read_capture_index(cap)
    engine = Engine(
        cfg["model"]["path"],
        device=dev,
        thinker_dtype=cfg["model"].get("thinker_dtype", "float32"),
        frontend_dtype=cfg["model"].get("frontend_dtype", "bfloat16"),
        attn_implementation=cfg["model"]["attn_implementation"],
        reference_audio=cfg["model"].get("reference_audio", "assets/HT_ref_audio.wav"),
        protocol=cfg.get("protocol", {}),
    )
    model = engine.model
    device.install_attention_profile(model, rt["attention_profile"])
    engine.release_frontend()
    projector = stage3.build_projector(
        cfg["model"]["path"], device=dev, dims=dims
    ).eval()

    def features(row):
        packed = sessions.load_capture(cap, index[row["id"]])
        x = packed["embeds"].to(dev).unsqueeze(0)
        pos = [
            int(i) + 1
            for i, k in zip(packed["positions"], packed["kinds"])
            if k == "public_text"
        ]
        return (
            capture.causal_forward(model, x).last_hidden_state[0, pos].float()
            if pos
            else None
        )

    # Two passes: cache only the projected directions, not a second thinker.
    directions = {}
    for row in rows:
        h = features(row)
        if h is not None:
            directions[row["id"]] = normalize(projector(h), dim=-1).cpu()
    lora.load_sft_file(model, args.student_checkpoint)
    # Older adapters have no targets field; use the configured projection suffixes.
    lora_targets = tuple(
        adapter.get("targets") or cfg["stage2"].get("lora_targets", lora.TARGET_SUFFIXES)
    )
    lora.inject(
        model, rank=adapter["rank"], alpha=adapter["alpha"], targets=lora_targets
    )
    lora.load_adapter_state(model, adapter["adapter"])
    del adapter
    entries = []
    for row in rows:
        rid = row["id"]
        if rid not in directions:
            continue
        h = features(row)
        path = root / f"{rid}.pt"
        checkpoint.save(
            dict(hidden=h.cpu(), target=directions.pop(rid), id=rid, split=row["split"]),
            path,
        )
        entries.append(
            dict(
                id=rid,
                file=path.name,
                split=row["split"],
                source_group=row.get("group") or rid,
                language=row["language"],
                positions=len(h),
                long_form=len(h) >= long_min_pos
                or row.get("scenario")
                in ("backchannel_continue", "long_reading", "long_reply"),
                sha256=sessions.sha256_file(path),
            )
        )
    manifest = dict(
        schema=stage3.FEATURE_SCHEMA,
        source="2b",
        sft_sha256=sft_id,
        adapter_sha256=sessions.sha256_file(args.rl_adapter),
        sessions=entries,
        total_positions=sum(e["positions"] for e in entries),
    )
    sessions.write_json_atomic(root / "index.json", manifest)
    print(
        json.dumps(
            dict(
                sessions=len(entries),
                positions=manifest["total_positions"],
                source=manifest["source"],
            )
        )
    )


if __name__ == "__main__":
    main()
