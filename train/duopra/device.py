"""Runtime device helpers, SDPA backend selection and tiled causal replay."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
from pathlib import Path

import torch

MATH = "llm_math_canonical"
DEFAULT = "optimized_default"
PROFILE_ALIASES = {
    "math": MATH,
    "llm_math_canonical": MATH,
    "default": DEFAULT,
    "optimized_default": DEFAULT,
}


def set_visible_devices(runtime: dict) -> None:
    """Export the visible-device variables before torch initializes a device."""
    value = str(runtime.get("visible_devices", "0"))
    for name in runtime.get("visible_devices_env", []):
        os.environ.setdefault(name, value)


def device_string(runtime: dict) -> str:
    return runtime.get("device_string", "cuda")


def tiled_replay_sdpa(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout=0.0,
    scaling=None,
    *,
    query_block=256,
    **kwargs,
):
    """Exact causal SDPA in bounded query blocks for trajectory replay."""
    from torch.utils.checkpoint import checkpoint
    from transformers.integrations.sdpa_attention import repeat_kv

    length = query.size(-2)
    if (
        query_block < 1
        or dropout
        or key.size(-2) != length
        or attention_mask is None
        or attention_mask.shape[-2:] != (length, length)
        or kwargs.get("sliding_window")
    ):
        raise ValueError(
            "tiled replay requires full causal input, explicit full mask, no dropout or sliding window"
        )
    groups = getattr(module, "num_key_value_groups", 1)
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)

    def attend(q, k, v, mask):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, scale=scaling
            )

    pieces = []
    for start in range(0, length, query_block):
        end = min(length, start + query_block)
        args = (
            query[:, :, start:end],
            key[:, :, :end],
            value[:, :, :end],
            attention_mask[:, :, start:end, :end],
        )
        if torch.is_grad_enabled() and any(t.requires_grad for t in args):
            pieces.append(
                checkpoint(attend, *args, use_reentrant=False, preserve_rng_state=False)
            )
        else:
            pieces.append(attend(*args))
    return torch.cat(pieces, dim=2).transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def replay_attention(model, query_block):
    if not query_block:
        yield
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    config = model.llm.config
    old = config._attn_implementation
    if old != "sdpa" or type(query_block) is not int or query_block < 1:
        raise ValueError("query blocking is supported only on SDPA replay")
    name = f"duopra_tiled_replay_{query_block}"
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[name] = functools.partial(
            tiled_replay_sdpa, query_block=query_block
        )
    try:
        config._attn_implementation = name
        yield
    finally:
        config._attn_implementation = old


def install_attention_profile(model, profile: str) -> dict:
    """Configure the SDPA backend on the thinker layers.

    Wrapping each attention module rather than its caller keeps gradient-checkpoint
    recomputation on the selected backend.
    """
    profile = PROFILE_ALIASES.get(profile, profile)
    if profile not in (MATH, DEFAULT):
        raise ValueError(f"unknown attention profile: {profile}")
    layers = list(model.llm.model.layers)
    if not layers:
        raise ValueError("thinker layers are missing")
    installed = 0
    for layer in layers:
        attention = layer.self_attn
        previous = getattr(attention, "_duopra_original_forward", None)
        if profile == DEFAULT:
            if previous is not None:
                attention.forward = previous
                del attention._duopra_original_forward
            continue
        if previous is None:
            original = attention.forward

            def make_forward(function):
                @functools.wraps(function)
                def forward(*args, **kwargs):
                    with torch.nn.attention.sdpa_kernel(
                        torch.nn.attention.SDPBackend.MATH
                    ):
                        return function(*args, **kwargs)

                return forward

            attention._duopra_original_forward = original
            attention.forward = make_forward(original)
        installed += 1
    model._duopra_attention_profile = profile
    return {
        "profile": profile,
        "attention_layers": len(layers),
        "math_wrapped_layers": installed,
    }


def enable_gradient_checkpointing(model) -> None:
    model.llm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.llm.config.use_cache = False


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def autocast_disabled():
    with torch.autocast(device_type="cuda", enabled=False):
        yield
