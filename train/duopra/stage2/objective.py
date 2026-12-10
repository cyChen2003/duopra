"""Dr. GRPO objective.

The advantage of a rollout is its reward centred over the *scored* rollouts of
its group. The surrogate and the KL term share one fixed length normalizer, so a
long trajectory does not dominate a short one and the effective step size does
not drift with sequence length.
"""

from __future__ import annotations

import math

import torch


def learning_rate(
    step: int, *, total: int, warmup: int, peak: float, floor: float
) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup - 1))
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    reference_logp: torch.Tensor,
    advantage: float,
    *,
    normalizer: int = 2048,
    epsilon: float = 0.2,
    beta: float = 0.01,
):
    """Clipped group-relative surrogate plus a k3 KL term against the reference.

    `advantage` is a scalar per trajectory. Returns the loss and a diagnostics
    dict; callers divide by the number of trained candidates in the step.
    """
    if new_logp.shape != old_logp.shape or new_logp.shape != reference_logp.shape:
        raise ValueError("log-probability shape mismatch")
    if not new_logp.numel():
        raise ValueError("empty trajectory")
    logratio = new_logp - old_logp
    if not torch.isfinite(logratio).all():
        raise ValueError("non-finite policy ratio")
    ratio = logratio.exp()
    if (
        not torch.isfinite(ratio).all()
        or normalizer <= 0
        or not math.isfinite(advantage)
    ):
        raise ValueError("invalid policy ratio, advantage or normalizer")
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    policy = -torch.minimum(ratio * advantage, clipped * advantage).sum() / normalizer
    delta = reference_logp - new_logp
    k3 = torch.expm1(delta) - delta
    if not torch.isfinite(k3).all():
        raise ValueError("non-finite reference KL; reject the update")
    kl = k3.sum() / normalizer
    return policy + beta * kl, {
        "policy_loss": float(policy.detach()),
        "reference_k3_per_token": float(k3.detach().mean()),
        "reference_k3_fixed_normalized": float(kl.detach()),
        "clip_fraction": float((ratio != clipped).float().mean()),
        "tokens": int(new_logp.numel()),
        "length_normalizer": normalizer,
        "advantage": float(advantage),
    }
