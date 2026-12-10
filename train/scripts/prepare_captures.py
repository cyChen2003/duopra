#!/usr/bin/env python
"""Build frozen front-end captures for the packed sessions.

Each session is replayed once through the frozen audio front-end; the resulting
causal embedding sequence and its supervised positions are written to
`<captures>/<id>.pt` with a checksummed `index.json`.

Example:
    python scripts/prepare_captures.py --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duopra import config as config_mod  # noqa: E402
from duopra import device as device_seam  # noqa: E402
from duopra.data import capture as capture_mod  # noqa: E402
from duopra.data import sessions as session_io  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="only capture N sessions")
    parser.add_argument("--out", default=None, help="override data.captures")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    try:
        overrides = config_mod.parse_overrides(args.set)
    except ValueError as exc:
        parser.error(str(exc))
    config = config_mod.load(args.config, overrides=overrides or None)
    runtime = config.get("runtime", {})
    device_seam.set_visible_devices(runtime)
    protocol = config["protocol"]
    root = Path(args.out or config["data"]["captures"])
    root.mkdir(parents=True, exist_ok=True)

    rows = session_io.read_sessions(config["data"]["sessions"])
    if args.limit:
        rows = rows[:args.limit]
    index = {}
    index_path = root / "index.json"
    if index_path.is_file() and not args.overwrite:
        index = json.loads(index_path.read_text())

    from duopra.runtime.engine import Engine

    engine = Engine(
        config["model"]["path"],
        device=device_seam.device_string(runtime),
        thinker_dtype=config["model"].get("thinker_dtype", "float32"),
        frontend_dtype=config["model"].get("frontend_dtype", "bfloat16"),
        attn_implementation=config["model"].get("attn_implementation", "sdpa"),
        reference_audio=config["model"].get("reference_audio", "assets/HT_ref_audio.wav"),
        protocol=protocol,
    )
    device_seam.install_attention_profile(
        engine.model, runtime.get("attention_profile", device_seam.DEFAULT)
    )

    for row in rows:
        target = root / f"{row['id']}.pt"
        if row["id"] in index and target.is_file() and not args.overwrite:
            print(f"[capture] skip {row['id']} (cached)", flush=True)
            continue
        started = time.monotonic()
        record = session_io.record_of(row)
        events = capture_mod.capture(engine, record, row["assets"], protocol=protocol, fast=True)
        packed = capture_mod.compact(events, metadata={
            "id": row["id"], "record_sha256": row["record_sha256"],
            "language": row["language"], "split": row["split"],
        })
        torch.save(packed, target)
        index[row["id"]] = {
            "file": target.name,
            "sha256": session_io.sha256_file(target),
            "tokens": int(packed["embeds"].shape[0]),
            "loss_labels": int(len(packed["targets"])),
            "kinds": {kind: packed["kinds"].count(kind) for kind in sorted(set(packed["kinds"]))},
            "seconds": round(time.monotonic() - started, 3),
        }
        print(json.dumps({"id": row["id"], **index[row["id"]]}), flush=True)
        session_io.write_capture_index(root, index)
    session_io.write_capture_index(root, index)
    print(json.dumps({"captures": len(index), "root": str(root)}), flush=True)


if __name__ == "__main__":
    main()
