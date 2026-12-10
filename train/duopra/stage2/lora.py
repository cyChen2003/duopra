"""LoRA on the thinker's attention and MLP projections (r=32, alpha=32).

A minimal wrapper is used instead of a PEFT dependency so that the trainable
scope is explicit: only the injected A/B matrices require gradients, every base
weight stays frozen and is checked for changes.
"""

from __future__ import annotations

import math

import torch
from torch import nn

TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: int = 32):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features, device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, value):
        result = self.base(value)
        update = torch.nn.functional.linear(
            torch.nn.functional.linear(value.to(self.lora_A.dtype), self.lora_A),
            self.lora_B,
        )
        return result + update.to(result.dtype) * self.scaling


def inject(
    model,
    *,
    rank: int = 32,
    alpha: int = 32,
    targets: tuple[str, ...] = TARGET_SUFFIXES,
):
    """Replace the target projections inside `model.llm.model.layers`."""
    injected = []
    for layer_index, layer in enumerate(model.llm.model.layers):
        for parent_name, parent in layer.named_modules():
            for child_name, child in list(parent.named_children()):
                if not isinstance(child, nn.Linear) or child_name not in targets:
                    continue
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                injected.append(
                    f"llm.model.layers.{layer_index}.{parent_name}.{child_name}"
                )
        names = [
            name.rsplit(".", 1)[1]
            for name in injected
            if name.startswith(f"llm.model.layers.{layer_index}.")
        ]
        if sorted(names) != sorted(targets):
            raise ValueError(
                f"incomplete LoRA projection set in thinker layer {layer_index}: {names}"
            )
    if not injected:
        raise ValueError("no LoRA target found")
    return injected


def trainable(model):
    named = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    for name, _ in named:
        if not (name.endswith("lora_A") or name.endswith("lora_B")):
            raise ValueError(f"non-LoRA parameter is trainable: {name}")
    return named


@torch.no_grad()
def load_thinker(model, state):
    own = {
        k: p
        for k, p in model.named_parameters()
        if k.startswith(("llm.model.layers.", "llm.model.norm."))
    }
    if (
        not own
        or state.keys() != own.keys()
        or any(state[k].shape != p.shape for k, p in own.items())
    ):
        raise ValueError("a full Stage-1 thinker (layers and final norm) is required")
    for k, p in own.items():
        p.copy_(state[k])


def load_sft_file(model, path):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        load_thinker(model, load_file(path, device="cpu"))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        load_thinker(model, state["model"])


def freeze_all(model) -> None:
    model.requires_grad_(False)


def adapter_state(model) -> dict:
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.endswith(("lora_A", "lora_B"))
    }


def load_adapter_state(model, state: dict) -> None:
    own = {
        n: p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))
    }
    if (
        not own
        or own.keys() != state.keys()
        or any(own[n].shape != t.shape for n, t in state.items())
    ):
        raise ValueError(
            "adapter keys or shapes do not match the injected thinker LoRA"
        )
    for name, tensor in state.items():
        if name not in own:
            raise KeyError(f"unknown adapter parameter: {name}")
        own[name].data.copy_(tensor.to(own[name].device, own[name].dtype))


def scope_digest(model) -> str:
    import hashlib

    names = sorted(
        name for name, param in model.named_parameters() if param.requires_grad
    )
    return hashlib.sha256("\n".join(names).encode()).hexdigest()
