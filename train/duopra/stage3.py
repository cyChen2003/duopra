"""Stage 3: projector-only talker repair.

Post-training shifts the thinker's hidden states, which are what conditions the
talker. Stage 3 freezes the thinker and retrains only the semantic projector so
that the conditioning directions produced from the post-trained thinker match
the ones the original RV-Audio thinker produced:

    L = E_j[ 1 - cos(u_j^phi, u_j^0) ] + lambda * || phi - phi_0 ||_2^2

with u_j^0 = L2norm(P_phi0(h_j^orig)) and u_j^phi = L2norm(P_phi(h_j^RL)).
`h^orig` / `h^RL` are cached hidden states at spoken-token positions for the
same stream prefix, produced by scripts/prepare_stage3_features.py.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from . import device as device_seam

PROJECTOR_PREFIX = "tts.projector_semantic."
FEATURE_SCHEMA = "duopra-stage3-features-v2"


class SemanticProjector(torch.nn.Module):
    """MLP 4096 -> 768 -> 768 with a ReLU in between (3,737,088 parameters)."""

    def __init__(
        self, input_size: int = 4096, hidden_size: int = 768, output_size: int = 768
    ):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_size, hidden_size, bias=True)
        self.relu = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(hidden_size, output_size, bias=True)

    def forward(self, value):
        return self.linear2(self.relu(self.linear1(value)))


def base_projector_state(model_path: str) -> dict:
    """Read the base projector weights straight from the RV-Audio checkpoint."""
    from safetensors import safe_open

    root = Path(model_path)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    state = {}
    for key in ("linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"):
        full = PROJECTOR_PREFIX + key
        if full not in index:
            raise ValueError(f"missing projector tensor {full!r} in {root}")
        with safe_open(root / index[full], framework="pt", device="cpu") as tensors:
            state[key] = tensors.get_tensor(full).float()
    return state


def build_projector(
    model_path: str,
    device: str = "cuda",
    dims: tuple[int, int, int] = (4096, 768, 768),
) -> SemanticProjector:
    model = SemanticProjector(*dims)
    model.load_state_dict(base_projector_state(model_path), strict=True)
    expected = dims[0] * dims[1] + dims[1] + dims[1] * dims[2] + dims[2]
    parameters = sum(param.numel() for param in model.parameters())
    if parameters != expected:
        raise ValueError(f"unexpected projector size: {parameters} != {expected}")
    return model.to(device=device, dtype=torch.float32)


def direction_loss(model, hidden, target, anchor: dict, regularization: float):
    raw = model(hidden).float()
    prediction = F.normalize(raw, dim=-1)
    reference = F.normalize(target.float(), dim=-1)
    cosine = (prediction * reference).sum(-1)
    fit = (1 - cosine).mean()
    # L2-SP is an explicit sum over parameters, matching Eq. (5).
    penalty = sum(
        (parameter - anchor[name]).square().sum()
        for name, parameter in model.named_parameters()
    )
    return fit + regularization * penalty, {
        "cosine": cosine.detach(),
        "fit": fit.detach(),
        "l2_sp_sum": penalty.detach(),
        "projected_norm_mean": raw.norm(dim=-1).mean().detach(),
    }


def learning_rate(
    step: int, total: int, peak: float, minimum: float, warmup_fraction: float
) -> float:
    warmup = max(1, math.ceil(total * warmup_fraction))
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def read_feature_index(root: str | Path) -> dict:
    path = Path(root) / "index.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no Stage-3 feature index at {path}; "
            "run scripts/prepare_stage3_features.py"
        )
    index = json.loads(path.read_text())
    if index.get("schema") != FEATURE_SCHEMA:
        raise ValueError(
            f"unsupported Stage-3 feature schema {index.get('schema')!r}; "
            f"regenerate the cache with {FEATURE_SCHEMA!r}"
        )
    return index


def load_features(
    root: str | Path,
    entries: list[dict],
    device: str,
    *,
    dims: tuple[int, int, int] = (4096, 768, 768),
):
    hidden, target = [], []
    for entry in entries:
        from .data.sessions import sha256_file

        path = Path(root) / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"feature checksum mismatch: {path}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (
            value["id"] != entry["id"]
            or value["split"] != entry["split"]
            or value["hidden"].shape != (entry["positions"], dims[0])
            or value["target"].shape != (entry["positions"], dims[2])
        ):
            raise ValueError(f"feature identity/shape mismatch: {path}")
        hidden.append(value["hidden"])
        target.append(value["target"])
    return (
        torch.cat(hidden).to(device=device, dtype=torch.float32),
        torch.cat(target).to(device=device, dtype=torch.float32),
    )


@torch.no_grad()
def validate(
    model, hidden, target, batch_tokens: int, *, quantile: float = 0.05
) -> dict:
    values = []
    for start in range(0, len(hidden), batch_tokens):
        prediction = F.normalize(
            model(hidden[start : start + batch_tokens]).float(), dim=-1
        )
        values.append(
            F.cosine_similarity(
                prediction, target[start : start + batch_tokens].float(), dim=-1
            ).cpu()
        )
    values = torch.cat(values)
    return {
        "mean": float(values.mean()),
        "p05": float(torch.quantile(values, float(quantile))),
    }


def token_weights(entries, stage):
    flags = [
        (e["language"] == "zh", e["long_form"])
        for e in entries
        for _ in range(e["positions"])
    ]
    zh, long = torch.tensor(flags, dtype=torch.bool).T
    weights = torch.ones(len(flags), dtype=torch.float64)
    shares = [(long, stage["long_token_share"]), (zh, stage["chinese_token_share"])]
    for mask, share in shares:
        if not 0 < share < 1 or not mask.any() or mask.all():
            raise ValueError(
                "balanced Stage-3 sampling requires both languages and length strata"
            )
    iterations = int(stage.get("ipf_max_iterations", 100))
    tolerance = float(stage.get("ipf_tolerance", 1e-6))
    for _ in range(iterations):
        for mask, share in shares:
            weights[mask] *= share / weights[mask].sum()
            weights[~mask] *= (1 - share) / weights[~mask].sum()
    weights /= weights.sum()
    if any(
        abs(float(weights[mask].sum()) - share) > tolerance for mask, share in shares
    ):
        raise ValueError("infeasible Stage-3 sampling marginals")
    return weights


def train(config: dict, *, max_steps: int | None = None, resume: bool = True) -> dict:
    from .data import sessions as session_io

    stage = config["stage3"]
    runtime = config.get("runtime", {})
    device_seam.set_visible_devices(runtime)
    seed = int(stage["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    device = device_seam.device_string(runtime)
    dims = tuple(int(x) for x in stage.get("projector_dims", (4096, 768, 768)))
    quantile = float(stage.get("validation_quantile", 0.05))
    peak_lr = float(stage["peak_lr"])
    total = int(stage["total_updates"])

    root = Path(stage["features"])
    index = read_feature_index(root)
    train_entries = [entry for entry in index["sessions"] if entry["split"] == "train"]
    valid_entries = [entry for entry in index["sessions"] if entry["split"] == "valid"]
    if not train_entries or not valid_entries:
        raise ValueError("Stage 3 needs separate train and valid feature sessions")
    train_groups = {entry.get("source_group") for entry in train_entries}
    valid_groups = {entry.get("source_group") for entry in valid_entries}
    if train_groups & valid_groups:
        raise ValueError("Stage-3 source groups leak across splits")

    model = build_projector(config["model"]["path"], device=device, dims=dims).train()
    anchor = {name: param.detach().clone() for name, param in model.named_parameters()}
    hidden, target = load_features(root, train_entries, device, dims=dims)
    valid_hidden, valid_target = load_features(root, valid_entries, device, dims=dims)

    batch_tokens = int(stage["batch_tokens"])
    from . import checkpoint

    limit = total if max_steps is None else int(max_steps)
    if not 1 <= limit <= total or batch_tokens < 1:
        raise ValueError("invalid Stage-3 step/token budget")
    if index.get("source") != "2b":
        raise ValueError("Stage 3 requires a feature cache built from Stage-2b")
    key = checkpoint.identity(
        [
            index,
            {k: v for k, v in stage.items() if k not in ("features", "output")},
            config["model"],
        ]
    )
    opt_cfg = stage.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
        betas=tuple(opt_cfg.get("betas", (0.9, 0.999))),
        eps=float(opt_cfg.get("eps", 1e-8)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        foreach=bool(opt_cfg.get("foreach", False)),
    )
    output = Path(stage["output"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    step, best = 0, -float("inf")
    if resume and checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if key != state.get("identity"):
            raise ValueError("resume cache/config mismatch; choose a fresh output")
        model.load_state_dict(state["projector"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = int(state["step"]), float(state["best_valid_cosine"])
        print(f"[stage3] resumed from step {step}", flush=True)

    session_io.write_json_atomic(
        output / "SCOPE.json",
        {
            "trainable": f"{PROJECTOR_PREFIX.rstrip('.')} only",
            "parameters": sum(p.numel() for p in model.parameters()),
            "frozen": "thinker, talker body, emb_text, vocoder",
            "loss": "mean(1 - cos(u_phi, u_0)) + lambda * sum((theta - theta_0)^2)",
            "l2_sp_lambda": float(stage["l2_sp_lambda"]),
            "batch_tokens": batch_tokens,
            "total_updates": total,
            "train_sessions": len(train_entries),
            "train_positions": int(len(hidden)),
            "valid_sessions": len(valid_entries),
            "valid_positions": int(len(valid_hidden)),
            "seed": seed,
        },
    )

    generator = torch.Generator().manual_seed(seed)
    sampling_weights = token_weights(train_entries, stage)
    for epoch_step in range(limit):
        chosen = torch.multinomial(
            sampling_weights, batch_tokens, replacement=True, generator=generator
        )
        if epoch_step < step:
            continue
        chosen = chosen.to(device)
        step = epoch_step + 1
        lr = learning_rate(
            step,
            total,
            peak_lr,
            float(stage["min_lr"]),
            float(stage["warmup_fraction"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        value, parts = direction_loss(
            model, hidden[chosen], target[chosen], anchor, float(stage["l2_sp_lambda"])
        )
        if not torch.isfinite(value):
            raise FloatingPointError("non-finite projector loss")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(stage["grad_clip_norm"]), error_if_nonfinite=True
        )
        optimizer.step()
        metric = validate(
            model, valid_hidden, valid_target, batch_tokens, quantile=quantile
        )
        improved = metric["mean"] > best
        best = max(best, metric["mean"])
        row = dict(
            step=step,
            total_steps=total,
            loss=float(value.detach()),
            direction_loss=float(parts["fit"]),
            l2_sp_sum=float(parts["l2_sp_sum"]),
            grad_norm=float(norm),
            lr=lr,
            tokens=len(chosen),
            valid=metric,
        )
        with (output / "metrics.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        print(json.dumps(row), flush=True)
        projector_state = {name: t.cpu() for name, t in model.state_dict().items()}
        checkpoint.save(
            dict(
                identity=key,
                step=step,
                projector=projector_state,
                optimizer=optimizer.state_dict(),
                best_valid_cosine=best,
            ),
            checkpoint_path,
        )
        if improved:
            checkpoint.save(
                dict(projector=projector_state, step=step, valid=metric),
                output / "best_projector.pt",
            )
    return {"step": step, "best_valid_cosine": best, "output": str(output)}
