"""Unified configuration loading, CLI override parsing and validation."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from pathlib import Path

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency is declared
    raise SystemExit("PyYAML is required: pip install pyyaml") from exc

ROOT = Path(__file__).resolve().parent.parent
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

def _reject_unknown_keys(config: dict, schema: dict, prefix: str = "") -> None:
    """Reject removed or misspelled keys instead of silently ignoring them."""
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in schema:
            raise ValueError(f"unknown configuration key: {path}")
        if isinstance(value, dict) and isinstance(schema[key], dict):
            _reject_unknown_keys(value, schema[key], path)


def _expand(value):
    """Expand `${VAR}` and `${VAR:-default}` inside string values."""
    if isinstance(value, str):

        def replace(match):
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"environment variable {name} is not set")

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_overrides(items: list[str] | None) -> dict:
    """Parse `key.path=json_or_str` CLI overrides into a nested dictionary."""
    overrides: dict = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"invalid --set override (expected key=value): {item!r}")
        key, value = item.split("=", 1)
        parts = [part.strip() for part in key.split(".") if part.strip()]
        if not parts:
            raise ValueError(f"empty key in --set override: {item!r}")
        node = overrides
        for part in parts[:-1]:
            if not isinstance(node.get(part, {}), dict):
                raise ValueError(f"conflicting override path: {key!r}")
            node = node.setdefault(part, {})
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        node[parts[-1]] = parsed
    return overrides


def _validate_optimizer(opt: dict, stage_name: str) -> None:
    if not (
        isinstance(opt, dict)
        and isinstance(opt.get("betas"), (list, tuple))
        and len(opt["betas"]) == 2
        and all(isinstance(b, (int, float)) and not isinstance(b, bool) and 0 <= b < 1 for b in opt["betas"])
        and isinstance(opt.get("eps"), (int, float))
        and not isinstance(opt.get("eps"), bool)
        and math.isfinite(opt["eps"])
        and opt["eps"] > 0
        and isinstance(opt.get("weight_decay", 0.0), (int, float))
        and not isinstance(opt.get("weight_decay", 0.0), bool)
        and math.isfinite(opt.get("weight_decay", 0.0))
        and opt.get("weight_decay", 0.0) >= 0
    ):
        raise ValueError(f"invalid {stage_name} optimizer hyperparameters")


def load(
    path: str | Path | None = None,
    *,
    overrides: dict | None = None,
) -> dict:
    """Load the canonical config, apply overrides, and validate every section."""
    default_path = ROOT / "config.yaml"
    path = Path(path) if path else default_path
    schema = yaml.safe_load(default_path.read_text())
    config = copy.deepcopy(schema)
    if path.resolve() != default_path.resolve():
        custom = yaml.safe_load(path.read_text()) or {}
        if not isinstance(custom, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        config = _deep_merge(config, custom)
    if overrides:
        config = _deep_merge(config, overrides)
    _reject_unknown_keys(config, schema)
    config = _expand(config)

    for stage in ("stage1", "stage2", "stage3"):
        s = config[stage]
        for key in (
            "peak_lr",
            "min_lr",
            "grad_clip_norm",
            "save_every",
            "eval_every",
            "batch_sessions",
            "batch_tokens",
            "normalizer",
            "total_updates",
        ):
            if key in s and not (
                isinstance(s[key], (int, float))
                and not isinstance(s[key], bool)
                and math.isfinite(s[key])
                and s[key] > 0
            ):
                raise ValueError(f"{stage}.{key} must be positive and finite")
        if "warmup_fraction" in s and not (
            isinstance(s["warmup_fraction"], (int, float))
            and not isinstance(s["warmup_fraction"], bool)
            and 0 <= s["warmup_fraction"] < 1
        ):
            raise ValueError(f"{stage}.warmup_fraction must be in [0, 1)")
        if "optimizer" in s:
            _validate_optimizer(s["optimizer"], stage)
        for key in ("output", "features"):
            if key in s:
                s[key] = str(resolve(config, s[key]))

    from .data.capture import ALLOWED_PUBLIC_TEXT_MODES
    from .stage2.lora import TARGET_SUFFIXES
    from .stage2.tools import PROTOCOL_VERSION

    protocol = config["protocol"]
    if protocol["tool_protocol_version"] != PROTOCOL_VERSION:
        raise ValueError(
            "protocol.tool_protocol_version is a model-input contract and must remain "
            f"{PROTOCOL_VERSION!r}"
        )
    modes = set(protocol["public_text_modes"])
    if not modes or not modes <= ALLOWED_PUBLIC_TEXT_MODES:
        raise ValueError("protocol.public_text_modes contains an unsupported capture mode")

    s2 = config["stage2"]
    targets = s2.get("lora_targets")
    if (
        not isinstance(targets, (list, tuple))
        or not targets
        or len(set(targets)) != len(targets)
        or any(target not in TARGET_SUFFIXES for target in targets)
    ):
        raise ValueError(
            "stage2.lora_targets must be a non-empty subset of "
            f"{list(TARGET_SUFFIXES)}"
        )
    if not (0 < float(s2["clip_epsilon"]) < 1 and float(s2["beta"]) >= 0):
        raise ValueError("stage2.clip_epsilon must be in (0, 1) and beta >= 0")
    if int(s2.get("replay_query_block", 0) or 0) < 0:
        raise ValueError("stage2.replay_query_block must be >= 0")

    s3 = config["stage3"]
    if not (
        0 < float(s3["chinese_token_share"]) < 1
        and 0 < float(s3["long_token_share"]) < 1
        and float(s3["l2_sp_lambda"]) >= 0
    ):
        raise ValueError("invalid Stage-3 token shares or l2_sp_lambda")

    for key, value in list(config["data"].items()):
        if isinstance(value, str):
            config["data"][key] = str(resolve(config, value))
    config["model"]["path"] = str(resolve(config, config["model"]["path"]))
    config["_config_path"] = str(path)
    return config


def resolve(config: dict, value: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    value = Path(value)
    return value if value.is_absolute() else (ROOT / value).resolve()


def dump(config: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str) + "\n"
    )
