#!/usr/bin/env python
"""Train a thinker adapter on complete groups of native full-duplex rollouts."""

import argparse
import json
import random
import sys
import urllib.error
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duopra import checkpoint, config as settings, device
from duopra.data.sessions import sha256_file
from duopra.runtime.engine import Engine
from duopra.stage2 import data, evidence, judge, learner, lora, objective, reward, tools
from duopra.stage2.rollout import rollout


def collect_groups(required, budget, draw):
    if not 1 <= required <= budget:
        raise ValueError("attempt budget must cover at least one full batch")
    groups = []
    for attempt in range(budget):
        group = draw(attempt)
        if group is not None:
            groups.append(group)
            if len(groups) == required:
                return groups, attempt + 1
    raise RuntimeError(
        f"only {len(groups)}/{required} usable groups after {budget} attempts; no optimizer update"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "config",
        "init-from",
        "phase-init",
        "task-id",
        "judge-endpoint",
        "judge-model",
        "backend-endpoint",
        "backend-model",
    ):
        parser.add_argument("--" + arg)
    parser.add_argument("--max-updates", "--max-steps", dest="max_updates", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    if not args.init_from:
        parser.error("training requires --init-from <Stage-1 thinker checkpoint>")
    try:
        overrides = settings.parse_overrides(args.set)
    except ValueError as exc:
        parser.error(str(exc))
    cfg = settings.load(args.config, overrides=overrides or None)
    stage, rt = cfg["stage2"], cfg["runtime"]
    stage["lm_head_chunk_size"] = int(rt.get("lm_head_chunk_size", 64))
    stage["audio_cache_size"] = int(cfg["data"].get("audio_cache_size", 16))
    phase = stage["phase"]
    if phase not in ("2a", "2b") or (phase == "2a" and args.phase_init):
        parser.error("phase-init is a Stage-2a adapter for a Stage-2b run only")
    seed, size, count = (
        int(stage["seed"]),
        int(stage["group_size"]),
        int(stage["groups_per_step"]),
    )
    total = int(stage["total_updates"])
    limit = args.max_updates if args.max_updates is not None else total
    if (
        size < 2
        or count < 1
        or not 1 <= limit <= total
        or float(stage["temperature"]) != 1
    ):
        parser.error("invalid group size/count, update budget or temperature")
    output = Path(stage["output"]) / phase
    dest = output / "lora.pt"
    if (
        phase == "2b"
        and not args.phase_init
        and (args.no_resume or not dest.exists())
    ):
        parser.error("start phase 2b with --phase-init <Stage-2a lora.pt>")
    device.set_visible_devices(rt)
    random.seed(seed)
    torch.manual_seed(seed)
    tasks = data.read_tasks(cfg["data"]["tasks"])
    task_by_id = {t["task_id"]: t for t in tasks}
    if args.task_id:
        if args.task_id not in task_by_id:
            parser.error(f"unknown task-id: {args.task_id}")
        tasks = [task_by_id[args.task_id]]
    catalog = tools.load_catalog(cfg["data"]["tools"])
    envs = {}
    if cfg["data"].get("environments"):
        env = json.loads(Path(cfg["data"]["environments"]).read_text())
        envs = {
            i: dict(
                catalog=env["catalogs"][w["catalog_id"]],
                schemas=env["schemas"],
                records=w["records"],
            )
            for i, w in env["worlds"].items()
        }
    judge_cfg = stage.get("judge") or {}
    judge_endpoint = args.judge_endpoint or judge_cfg.get("endpoint")
    judge_model = args.judge_model or judge_cfg.get("model", "judge")
    backend_endpoint = args.backend_endpoint or judge_cfg.get("backend_endpoint")
    backend_model = args.backend_model or judge_cfg.get("backend_model", "backend")
    api_key_env = str(judge_cfg.get("api_key_env", "DEEPSEEK_API_KEY"))
    client_timeout = int(judge_cfg.get("timeout_seconds", 120))
    client_temp = float(judge_cfg.get("temperature", 0.0))
    client_max_tokens = int(judge_cfg.get("max_tokens", 512))

    adjudicator = (
        judge.HTTPJudge(
            judge.ChatClient(
                judge_endpoint,
                judge_model,
                api_key_env=api_key_env,
                timeout=client_timeout,
                temperature=client_temp,
                max_tokens=client_max_tokens,
            )
        )
        if judge_endpoint
        else None
    )
    backend = (
        judge.BackendClient(
            judge.ChatClient(
                backend_endpoint,
                backend_model,
                api_key_env=api_key_env,
                timeout=client_timeout,
                temperature=client_temp,
                max_tokens=client_max_tokens,
            )
        )
        if backend_endpoint
        else None
    )
    engine = Engine(
        cfg["model"]["path"],
        device=device.device_string(rt),
        thinker_dtype=cfg["model"].get("thinker_dtype", "float32"),
        frontend_dtype=cfg["model"].get("frontend_dtype", "bfloat16"),
        attn_implementation=cfg["model"]["attn_implementation"],
        reference_audio=cfg["model"].get("reference_audio", "assets/HT_ref_audio.wav"),
        protocol=cfg.get("protocol", {}),
    )
    model = engine.model
    device.install_attention_profile(model, rt["attention_profile"])
    sft_digest = sha256_file(args.init_from)
    lora.load_sft_file(model, args.init_from)
    lora.freeze_all(model)
    lora_targets = tuple(stage.get("lora_targets", lora.TARGET_SUFFIXES))
    lora.inject(
        model,
        rank=int(stage["lora_rank"]),
        alpha=int(stage["lora_alpha"]),
        targets=lora_targets,
    )
    reference = lora.adapter_state(model)
    if args.phase_init:
        parent = torch.load(args.phase_init, map_location="cpu", weights_only=True)
        if (
            parent.get("phase") != "2a"
            or parent.get("sft_sha256") != sft_digest
            or parent.get("alpha") != stage["lora_alpha"]
            or parent.get("rank") != stage["lora_rank"]
        ):
            raise ValueError(
                "phase-init must use the same SFT reference, LoRA rank and alpha"
            )
        parent_targets = parent.get("targets")
        if parent_targets is not None and tuple(parent_targets) != lora_targets:
            raise ValueError("phase-init LoRA targets differ from stage2.lora_targets")
        lora.load_adapter_state(model, parent["adapter"])
        del parent
    opt_cfg = stage.get("optimizer") or {}
    opt = torch.optim.Adam(
        [p for _, p in lora.trainable(model)],
        lr=float(stage["peak_lr"]),
        betas=tuple(opt_cfg.get("betas", (0.9, 0.95))),
        eps=float(opt_cfg.get("eps", 1e-8)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
    )
    key = checkpoint.identity(
        [
            sft_digest,
            {k: v for k, v in stage.items() if k != "output"},
            [
                sha256_file(cfg["data"][k])
                for k in ("tasks", "tools", "environments")
                if cfg["data"].get(k)
            ],
        ]
    )
    step = 0
    if not args.no_resume and dest.exists():
        restored = torch.load(dest, map_location="cpu", weights_only=True)
        if key != restored.get("identity"):
            raise ValueError(
                "incompatible Stage-2 checkpoint; choose a new output directory"
            )
        lora.load_adapter_state(model, restored["adapter"])
        opt.load_state_dict(restored["optimizer"])
        step = int(restored["step"])
    output.mkdir(parents=True, exist_ok=True)
    min_scored = stage.get("min_scored_candidates")
    while step < limit:

        def draw(attempt):
            draw_seed = (seed * 1_000_003 + step) * int(
                stage["max_group_attempts"]
            ) + attempt
            task = data.sample_groups(
                tasks, groups=1, step=draw_seed, seed=seed, config=stage
            )[0][0]
            packets, scores = [], []
            for i in range(size):
                try:
                    result = rollout(
                        engine,
                        task,
                        catalog=catalog,
                        protocol=cfg["protocol"],
                        config=stage,
                        seed=draw_seed * size + i,
                        backend=backend,
                        environments=envs,
                    )
                    proof = evidence.build_evidence(
                        result, task, judge=adjudicator, config=stage
                    )
                    scored = reward.score(
                        proof, super_scene=task["super_scene"], config=stage
                    )
                    packet = result.trajectory
                except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                    packet, scored = None, {
                        "reward": None,
                        "reason": type(exc).__name__,
                    }
                packets.append(packet)
                scores.append(scored["reward"])
                record = dict(
                    step=step + 1,
                    attempt=attempt,
                    candidate=i,
                    task=task["task_id"],
                    reward=scores[-1],
                    reason=scored.get("reason"),
                )
                if packet is not None:
                    record.update(
                        tokens=len(packet.targets),
                        termination=result.termination,
                        calls=len(result.tool_calls),
                        components=scored.get("components", {}),
                    )
                with (output / "rollouts.jsonl").open("a") as log:
                    print(json.dumps(record), file=log)
            selection = reward.group_advantages(scores, min_scored=min_scored)
            if selection["usable"]:
                return dict(
                    trajectories=packets,
                    advantages=selection["advantages"],
                    trained=[i for i, s in enumerate(scores) if s is not None],
                )

        groups, attempts = collect_groups(count, int(stage["max_group_attempts"]), draw)
        lr = objective.learning_rate(
            step,
            total=total,
            warmup=stage["warmup_steps"],
            peak=stage["peak_lr"],
            floor=stage["min_lr"],
        )
        model.llm.train()
        checkpointing = bool(rt.get("gradient_checkpointing", True))
        previous_use_cache = model.llm.config.use_cache
        if checkpointing:
            device.enable_gradient_checkpointing(model)
        try:
            with device.replay_attention(model, int(stage.get("replay_query_block", 0) or 0)):
                metrics = learner.grpo_step(
                    model, opt, groups, reference, dict(stage, peak_lr=lr)
                )
            metrics["replay_query_block"] = int(stage.get("replay_query_block", 0) or 0)
        finally:
            if checkpointing:
                model.llm.gradient_checkpointing_disable()
            model.llm.config.use_cache = previous_use_cache
            model.llm.eval()
            if rt.get("empty_cache_between_steps") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        step += 1
        checkpoint.save(
            dict(
                phase=phase,
                step=step,
                identity=key,
                sft_sha256=sft_digest,
                rank=stage["lora_rank"],
                alpha=stage["lora_alpha"],
                targets=list(lora_targets),
                adapter={k: v.cpu() for k, v in lora.adapter_state(model).items()},
                optimizer=opt.state_dict(),
            ),
            dest,
        )
        row = dict(step=step, attempts=attempts, **metrics)
        with (output / "metrics.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
