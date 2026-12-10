"""Stage 1: protocol supervised fine-tuning of the thinker.

Trains `llm.model.layers` and `llm.model.norm` on captured 1-second-unit
sessions. Everything else (input embedding, LM head, audio encoder, talker and
vocoder) stays frozen, matching the paper. The loss covers public text, private
actions and duplex control tokens with equal weight, averaged inside a session
first and then across the sessions of a global batch.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import device as device_seam
from .data import capture as capture_mod
from .data import sessions as session_io

VALIDATION_KINDS = ("public_text", "private_action", "native_control")


# ---------------------------------------------------------------- scheduling
def learning_rate(
    update: int, total: int, peak: float, minimum: float, warmup_fraction: float
) -> float:
    if not 1 <= update <= total:
        raise ValueError((update, total))
    warmup = min(total, max(1, math.ceil(total * warmup_fraction)))
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (total - warmup)
    return minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def proportional_order(entries: list[dict], *, seed: int, epoch: int) -> list[dict]:
    """Deterministic shuffle that preserves the measured cell ratios.

    Cells are `(source_role, language, difficulty, decision-or-scenario)`. Each
    cell is shuffled, then cells are interleaved so that no cell is oversampled
    and no source is repeated. With `seed=641` and the paper's pool this makes
    the first 400 global batches consume exactly 12,800 sessions.
    """
    ordered = sorted(entries, key=lambda row: row["id"])
    rng = random.Random(seed + epoch * 1000003)
    groups: dict[tuple, list[dict]] = {}
    for row in ordered:
        key = (
            row.get("source_role", "existing"),
            row["language"],
            row.get("difficulty", "legacy"),
            row.get("decision") or row.get("scenario"),
        )
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    lengths = {key: len(groups[key]) for key in keys}
    consumed = {key: 0 for key in keys}
    priority = {key: index for index, key in enumerate(keys)}
    out: list[dict] = []
    while len(out) < len(ordered):
        available = [key for key in keys if consumed[key] < lengths[key]]
        key = min(
            available, key=lambda item: (consumed[item] / lengths[item], priority[item])
        )
        out.append(groups[key][consumed[key]])
        consumed[key] += 1
    return out


def global_batches(entries: list[dict], *, seed: int, epoch: int, batch_sessions: int):
    ordered = proportional_order(entries, seed=seed, epoch=epoch)
    for start in range(0, len(ordered), batch_sessions):
        batch = ordered[start : start + batch_sessions]
        if len({row["id"] for row in batch}) != len(batch):
            raise ValueError("duplicate session inside a global batch")
        yield batch


# ---------------------------------------------------------------- optimiser
class AdamWOffload:
    """FP32 AdamW whose moments live in host memory.

    The trainable thinker is ~6.95B parameters, so two FP32 moment buffers plus
    the parameters do not fit next to the gradients on a single 98 GB card.
    Keeping the moments on the host preserves the exact AdamW update while
    leaving the accelerator to the forward/backward pass.
    """

    def __init__(self, named_parameters, *, betas, eps, weight_decay):
        self.named = [(name, param) for name, param in named_parameters]
        self.betas = tuple(betas)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.exp_avg = [
            torch.zeros_like(param, device="cpu", dtype=torch.float32)
            for _, param in self.named
        ]
        self.exp_avg_sq = [
            torch.zeros_like(param, device="cpu", dtype=torch.float32)
            for _, param in self.named
        ]
        self.master = [
            p.detach().to(device="cpu", dtype=torch.float32, copy=True)
            for _, p in self.named
        ]
        self.step_count = 0

    def zero_grad(self) -> None:
        for _, param in self.named:
            param.grad = None

    def step(self, learning_rate: float) -> None:
        self.step_count += 1
        beta1, beta2 = self.betas
        bias1 = 1 - beta1**self.step_count
        bias2 = 1 - beta2**self.step_count
        for index, (_, param) in enumerate(self.named):
            if param.grad is None:
                continue
            grad = param.grad.detach().to("cpu", dtype=torch.float32)
            exp_avg, exp_avg_sq = self.exp_avg[index], self.exp_avg_sq[index]
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            update = (exp_avg / bias1) / ((exp_avg_sq / bias2).sqrt().add_(self.eps))
            host_param = self.master[index]
            host_param.mul_(1 - learning_rate * self.weight_decay).add_(
                update, alpha=-learning_rate
            )
            param.detach().copy_(host_param)
            param.grad = None

    def state_dict(self) -> dict:
        return {
            "step": self.step_count,
            "exp_avg": self.exp_avg,
            "exp_avg_sq": self.exp_avg_sq,
        }

    def load_state_dict(self, state: dict) -> None:
        for i, (_, param) in enumerate(self.named):
            self.master[i].copy_(param.detach())
        self.step_count = int(state["step"])
        for index, tensor in enumerate(state["exp_avg"]):
            self.exp_avg[index].copy_(tensor)
        for index, tensor in enumerate(state["exp_avg_sq"]):
            self.exp_avg_sq[index].copy_(tensor)


def build_optimizer(named_parameters, config: dict):
    settings = config["optimizer"]
    if settings.get("device", "cpu") == "cpu":
        return AdamWOffload(
            named_parameters,
            betas=settings["betas"],
            eps=settings["eps"],
            weight_decay=settings["weight_decay"],
        )
    optimizer = torch.optim.AdamW(
        [param for _, param in named_parameters],
        lr=config["peak_lr"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
    )
    return optimizer


def optimizer_step(optimizer, learning_rate: float) -> None:
    if isinstance(optimizer, AdamWOffload):
        optimizer.step(learning_rate)
    else:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.step()


# ---------------------------------------------------------------- scope
def build_trainable(model):
    model.requires_grad_(False)
    for layer in model.llm.model.layers:
        layer.requires_grad_(True)
    model.llm.model.norm.requires_grad_(True)
    named = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    if not named:
        raise ValueError("no trainable parameter")
    for name, param in named:
        if not name.startswith(("llm.model.layers.", "llm.model.norm.")):
            raise ValueError(f"unexpected trainable module: {name}")
        if param.dtype != torch.float32:
            raise ValueError("trainable thinker parameters must be FP32")
    return named


# ---------------------------------------------------------------- training
def _append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _atomic_json(path: Path, value: dict) -> None:
    session_io.write_json_atomic(path, value)


@torch.no_grad()
def evaluate(
    model,
    validation: list[dict],
    captures_root: Path,
    index: dict,
    weights: dict,
    *,
    chunk_size: int = 64,
) -> dict:
    model.llm.eval()
    totals = {kind: [0.0, 0] for kind in ("total", *VALIDATION_KINDS)}
    languages: dict[str, list] = {}
    for row in validation:
        record = session_io.load_capture(captures_root, index[row["id"]])
        parts = capture_mod.split_loss(model, record, weights, chunk_size=chunk_size)
        for kind, value in parts.items():
            totals[kind][0] += float(value)
            totals[kind][1] += 1
        bucket = languages.setdefault(row["language"], [0.0, 0])
        bucket[0] += float(parts["total"])
        bucket[1] += 1
    model.llm.train()
    return {
        "sessions": len(validation),
        "reference_prefix_ce": totals["total"][0] / max(1, totals["total"][1]),
        "mean_session_ce_by_kind": {
            kind: totals[kind][0] / max(1, totals[kind][1]) for kind in VALIDATION_KINDS
        },
        "session_count_by_kind": {kind: totals[kind][1] for kind in VALIDATION_KINDS},
        "mean_session_ce_by_language": {
            language: value[0] / max(1, value[1])
            for language, value in languages.items()
        },
        "metric_scope": "mean reference-prefix CE per session; not CER/WER or task success",
    }


def train(config: dict, *, max_updates: int | None = None, resume: bool = True) -> dict:
    from .runtime.engine import Engine

    stage = config["stage1"]
    runtime = config.get("runtime", {})
    protocol = config.get("protocol", {})
    chunk_size = int(runtime.get("lm_head_chunk_size", 64))
    device_seam.set_visible_devices(runtime)
    seed = int(stage["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rows = session_io.read_sessions(config["data"]["sessions"])
    train_rows = [row for row in rows if row["split"] == "train"]
    valid_rows = [row for row in rows if row["split"] == "valid"]
    if not train_rows or not valid_rows:
        raise ValueError("need both train and valid sessions")
    captures_root = Path(config["data"]["captures"])
    index = session_io.read_capture_index(captures_root)

    from . import checkpoint

    ids = [r["id"] for r in train_rows + valid_rows]
    total = int(stage["total_updates"])
    batch_sessions = int(stage["batch_sessions"])
    limit = total if max_updates is None else int(max_updates)
    if (
        not 1 <= limit <= total
        or batch_sessions < 1
        or batch_sessions * limit > len(train_rows)
    ):
        raise ValueError(
            "insufficient unique training sessions for the requested batch × updates"
        )
    if len(set(ids)) != len(ids) or set(ids) - index.keys():
        raise ValueError("duplicate session IDs or missing captures")
    key = checkpoint.identity(
        [
            config["model"],
            {k: v for k, v in stage.items() if k != "output"},
            [
                (r["id"], r["record_sha256"], index[r["id"]]["sha256"])
                for r in train_rows + valid_rows
            ],
        ]
    )
    engine = Engine(
        config["model"]["path"],
        device=device_seam.device_string(runtime),
        thinker_dtype=config["model"].get("thinker_dtype", "float32"),
        frontend_dtype=config["model"].get("frontend_dtype", "bfloat16"),
        attn_implementation=config["model"].get("attn_implementation", "sdpa"),
        reference_audio=config["model"].get("reference_audio", "assets/HT_ref_audio.wav"),
        protocol=protocol,
    )
    model = engine.model
    attention = device_seam.install_attention_profile(
        model, runtime.get("attention_profile", device_seam.DEFAULT)
    )
    named = build_trainable(model)
    engine.release_frontend()
    if runtime.get("gradient_checkpointing", True):
        device_seam.enable_gradient_checkpointing(model)

    weights = stage["loss_weights"]
    output = Path(stage["output"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    optimizer = build_optimizer(named, stage)

    step = 0
    if resume and checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("identity") != key:
            raise ValueError(
                "resume checkpoint/config/data mismatch; choose a fresh output"
            )
        missing = [name for name, _ in named if name not in state["model"]]
        if missing:
            raise ValueError(
                f"checkpoint does not cover trainable parameters: {missing[:4]}"
            )
        with torch.no_grad():
            for name, param in named:
                param.copy_(state["model"][name].to(param.device))
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        torch.set_rng_state(state["torch_rng"])
        print(f"[stage1] resumed from step {step}", flush=True)

    _atomic_json(
        output / "SCOPE.json",
        {
            "trainable": [name for name, _ in named],
            "trainable_parameters": sum(param.numel() for _, param in named),
            "frozen": "embedding+lm_head+audio_encoder+talker+vocoder",
            "attention": attention,
            "batch_sessions": batch_sessions,
            "total_updates": total,
            "sessions_available": len(train_rows),
            "paper_pool_sessions": batch_sessions * total,
            "loss_weights": weights,
            "seed": seed,
        },
    )

    model.llm.train()
    metrics_path = output / "metrics.jsonl"
    epoch = 0
    global_batch_idx = 0
    while step < limit:
        for batch in global_batches(
            train_rows, seed=seed, epoch=epoch, batch_sessions=batch_sessions
        ):
            current_idx = global_batch_idx
            global_batch_idx += 1
            if current_idx < step:
                continue
            if step >= limit:
                break
            started = time.monotonic()
            optimizer.zero_grad()
            batch_loss = torch.zeros(
                (), device=next(model.llm.parameters()).device, dtype=torch.float32
            )
            for row in batch:
                record = session_io.load_capture(captures_root, index[row["id"]])
                value = capture_mod.loss(model, record, weights, chunk_size=chunk_size)
                if not bool(torch.isfinite(value)):
                    raise FloatingPointError("non-finite training CE")
                (value / len(batch)).backward()
                batch_loss += value.detach() / len(batch)
            norm = torch.nn.utils.clip_grad_norm_(
                [param for _, param in named], float(stage["grad_clip_norm"])
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            step += 1
            lr = learning_rate(
                step,
                total,
                float(stage["peak_lr"]),
                float(stage["min_lr"]),
                float(stage["warmup_fraction"]),
            )
            optimizer_step(optimizer, lr)
            if runtime.get("empty_cache_between_steps") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            row = {
                "step": step,
                "total_steps": total,
                "loss": float(batch_loss),
                "lr": lr,
                "grad_norm": float(norm),
                "batch_sessions": len(batch),
                "seconds": time.monotonic() - started,
            }
            _append_jsonl(metrics_path, row)
            print(json.dumps(row), flush=True)
            if step % int(stage["save_every"]) == 0 or step == limit:
                checkpoint.save(
                    {
                        "step": step,
                        "identity": key,
                        "model": {name: param.detach().cpu() for name, param in named},
                        "optimizer": optimizer.state_dict(),
                        "torch_rng": torch.get_rng_state(),
                    },
                    checkpoint_path,
                )
            if step % int(stage["eval_every"]) == 0 or step == limit:
                report = evaluate(
                    model, valid_rows, captures_root, index, weights, chunk_size=chunk_size
                )
                report["step"] = step
                _append_jsonl(output / "validation.jsonl", report)
                print(json.dumps(report), flush=True)
        epoch += 1
    return {"step": step, "output": str(output)}
