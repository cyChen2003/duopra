"""Single-process Dr. GRPO learner.

A trajectory packet holds the causal input embeddings of one rollout, the
supervised positions (public text, private actions and control tokens that the
policy produced) and the log-probabilities of the behaviour policy. The learner
re-scores the trajectory with the current policy, computes the reference
log-probabilities with the Stage-1 adapter, and accumulates the group-relative
surrogate.

The step denominator is `groups * trained candidates`: every group carries the
same mass regardless of how many of its rollouts could be scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..data import capture as capture_mod
from . import lora as lora_mod
from . import objective as objective_mod


@dataclass
class Trajectory:
    """One rollout in the packed form produced by the sandbox."""

    embeds: torch.Tensor  # [T, H] causal input embeddings
    positions: torch.Tensor  # [N] positions whose output predicts a policy token
    targets: torch.Tensor  # [N] policy token ids
    old_logp: torch.Tensor  # [N] behaviour-policy log-probabilities
    policy_states: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def sequence_logprobs(model, trajectory: Trajectory, *, target_batch: int = 64):
    """Log-probabilities and entropy of the policy tokens under the current model.

    While a turn is still active, choosing the TTS-BOS token and choosing the
    listen token are one decision: their probabilities are merged with
    `logaddexp` and scored as a single category. The behaviour policy must be
    plain full-vocabulary sampling (temperature 1, no top-k / top-p), otherwise
    the recorded log-probabilities would not describe the policy being trained.
    """
    device = next(model.llm.parameters()).device
    inputs = trajectory.embeds.to(device).unsqueeze(0)
    out = capture_mod.causal_forward(model, inputs)
    positions = trajectory.positions.to(device)
    targets = trajectory.targets.to(device)
    states = trajectory.policy_states or []
    if states and len(states) != len(targets):
        raise ValueError("policy_states must align with the policy tokens")
    logp, entropy = [], []
    for start in range(0, len(targets), target_batch):
        logits = model.llm.lm_head(
            out.last_hidden_state[:, positions[start : start + target_batch], :]
        )[0].float()
        distribution = torch.log_softmax(logits, dim=-1)
        chunk_targets = targets[start : start + target_batch]
        selected = distribution.gather(-1, chunk_targets[:, None]).squeeze(-1)
        if not states:
            logp.append(selected)
            entropy.append(-(distribution.exp() * distribution).sum(-1))
            continue
        chunk_states = states[start : start + target_batch]
        if any(
            state["temperature"] != 1.0 or state["top_k"] != 0 or state["top_p"] != 1.0
            for state in chunk_states
        ):
            raise ValueError("scoring a behaviour policy that is not plain sampling")
        active = torch.tensor(
            [not state["current_turn_ended"] for state in chunk_states], device=device
        )
        listen = int(chunk_states[0]["listen_token_id"])
        tts = int(chunk_states[0]["tts_bos_token_id"])
        if torch.any(active & (chunk_targets == listen)):
            raise ValueError(
                "active turn contains a latent listen, not an executed action"
            )
        merged = torch.logaddexp(distribution[:, tts], distribution[:, listen])
        logp.append(torch.where(active & (chunk_targets == tts), merged, selected))
        with torch.no_grad():
            probabilities = distribution.detach().exp().clone()
            logs = distribution.detach().clone()
            probabilities[active, tts] += probabilities[active, listen]
            probabilities[active, listen] = 0
            logs[active, tts] = merged.detach()[active]
            entropy.append(-(probabilities * logs).sum(-1))
    return torch.cat(logp), torch.cat(entropy)


def reference_logprobs(
    model,
    trajectories: list[Trajectory],
    reference_state: dict,
    *,
    target_batch: int = 64,
) -> list[torch.Tensor]:
    current = lora_mod.adapter_state(model)
    lora_mod.load_adapter_state(model, reference_state)
    try:
        with torch.no_grad():
            return [
                sequence_logprobs(model, trajectory, target_batch=target_batch)[
                    0
                ].detach()
                for trajectory in trajectories
            ]
    finally:
        lora_mod.load_adapter_state(model, current)


def grpo_step(
    model, optimizer, groups: list[dict], reference_state: dict, config: dict
) -> dict:
    """One optimiser step over `groups`.

    Each group is `{"trajectories": [...], "advantages": [...], "trained": [idx]}`.
    """
    trained_total = sum(len(group["trained"]) for group in groups)
    if not trained_total:
        raise ValueError("no trainable trajectory in this step")
    # Mean over groups, then over the scored candidates inside each group: a
    # group carries the same mass regardless of how many rollouts were scored.
    configured_groups = int(config.get("groups_per_step", len(groups)))
    if configured_groups != len(groups) or any(
        not group["trained"] for group in groups
    ):
        raise ValueError("refusing to update with an incomplete batch of usable groups")
    target_batch = int(config.get("lm_head_chunk_size", 64))
    max_ratio_drift = float(config.get("max_replay_token_ratio_drift", 0.02))
    max_logp_drift = float(config.get("max_replay_sequence_logp_drift", 0.10))
    clip_norm = float(config["grad_clip_norm"])

    reference = {}
    for group in groups:
        indices = group["trained"]
        selected = [group["trajectories"][index] for index in indices]
        for index, value in zip(
            indices,
            reference_logprobs(
                model, selected, reference_state, target_batch=target_batch
            ),
        ):
            reference[(id(group), index)] = value

    optimizer.zero_grad(set_to_none=True)
    diagnostics, entropies = [], []
    try:
        for group in groups:
            for index in group["trained"]:
                trajectory = group["trajectories"][index]
                new_logp, entropy = sequence_logprobs(
                    model, trajectory, target_batch=target_batch
                )
                old_logp = trajectory.old_logp.to(new_logp.device, dtype=torch.float32)
                if trajectory.policy_states:
                    delta = (new_logp.detach() - old_logp).double()
                    if (
                        not torch.isfinite(delta).all()
                        or delta.expm1().abs().max() > max_ratio_drift
                        or delta.sum().abs() > max_logp_drift
                    ):
                        raise ValueError(
                            "on-policy actor/replay mismatch; optimizer was not stepped"
                        )
                reference_logp = reference[(id(group), index)].to(new_logp.device)
                value, diagnostic = objective_mod.loss(
                    new_logp,
                    old_logp,
                    reference_logp,
                    group["advantages"][index],
                    normalizer=int(config["normalizer"]),
                    epsilon=float(config["clip_epsilon"]),
                    beta=float(config["beta"]),
                )
                (value / (configured_groups * len(group["trained"]))).backward()
                diagnostics.append(diagnostic)
                entropies.append(float(entropy.mean().detach()))

        named = lora_mod.trainable(model)
        norm = torch.nn.utils.clip_grad_norm_(
            [param for _, param in named], clip_norm
        )
        if not torch.isfinite(norm):
            raise FloatingPointError("non-finite LoRA gradient norm")
        for group in optimizer.param_groups:
            group["lr"] = float(config["peak_lr"])
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return {
        "groups": len(groups),
        "trained_candidates": trained_total,
        "grad_norm": float(norm),
        "entropy": sum(entropies) / max(1, len(entropies)),
        "policy_loss": sum(item["policy_loss"] for item in diagnostics)
        / max(1, len(diagnostics)),
        "reference_k3_per_token": (
            sum(item["reference_k3_per_token"] for item in diagnostics)
            / max(1, len(diagnostics))
        ),
        "clip_fraction": sum(item["clip_fraction"] for item in diagnostics)
        / max(1, len(diagnostics)),
    }
