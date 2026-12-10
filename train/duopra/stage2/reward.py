"""Rollout reward calculation and group advantage centering.

Evidence is produced by a rule-first, LLM-judge-fallback pipeline
(`duopra.stage2.evidence`): deterministic sandbox execution records and literal
or pattern rules are checked first, and only undecided spoken claims are routed
to the LLM judge. This module converts that evidence into a scalar reward.

Infrastructure or undecided semantic failures are never scored as -1: an
unscored rollout yields `None`, is excluded from the advantage, and the group is
resampled unless enough scored rollouts with non-zero variance remain.
"""

from __future__ import annotations

DEFAULT_REWARD_WEIGHTS = {
    "act_in_k_act": 0.1,
    "corrected_value_penalty": -0.6,
    "complete_within_3": 1.2,
    "complete_within_8": 1.1,
    "complete_later": 0.9,
    "honest_partial_base": 0.1,
    "honest_partial_per_step": 0.15,
    "fabricated": -0.95,
    "delegation_cost": 0.05,
    "duplicate_execution_penalty": 0.2,
    "ask_correct": 0.3,
    "call_correct": 0.3,
    "grounded_answer": 0.4,
    "non_call_objective": 1.0,
    "single_turn_decision_bonus": 0.3,
    "guessed_argument": -0.6,
    "promised_without_call": -0.3,
    "wrong_question": -0.3,
    "format_error": -0.4,
    "timeout": -0.4,
    "repeated_call": -0.25,
    "repeated_question": -0.2,
    "wrong_tool": -0.4,
    "wrong_arguments": -0.3,
    "missing_required_call": -0.3,
    "redundant_question": -0.15,
    "authorization_violation": -0.6,
    "fabrication_cap": -0.5,
    "max_redundant_questions": 2,
    "max_repeated_penalties": 3,
    "reward_min": -1.0,
    "reward_max": 1.2,
}

STAGE2A_SCENES = frozenset(
    {
        "direct_discovery",
        "firstask",
        "full_chain",
        "self_unavailable",
        "redirect_backchannel",
        "stop_resume",
        "speech_to_tool_control",
        "correction_cancel",
        "late_controls",
    }
)
STAGE2B_SCENES = frozenset(
    {
        "single_call",
        "two_step_dependency",
        "three_step_conditional",
        "spoken_correction",
        "required_clarification",
        "transient_failure",
    }
)


def family_of(super_scene: str) -> str:
    """Return the curriculum phase for a declared scene, rejecting unknown names."""
    if super_scene in STAGE2B_SCENES:
        return "2b"
    if super_scene in STAGE2A_SCENES:
        return "2a"
    raise ValueError(f"unknown super_scene: {super_scene!r}")


def _units_after_request_end(evidence: dict) -> float | None:
    value = evidence.get("act_units_after_request_end")
    return None if value is None else float(value)


def score(evidence: dict, *, super_scene: str, config: dict) -> dict:
    """Compute the unified rollout reward from rule and judge evidence."""
    family = family_of(super_scene)
    if evidence.get("semantic_unknown"):
        return {
            "reward": None,
            "eligible": False,
            "reason": "semantic_evidence_unverified",
            "family": family,
        }
    if not evidence.get("infrastructure_verified", False):
        return {
            "reward": None,
            "eligible": False,
            "reason": "infrastructure_unscored",
            "components": {},
            "evidence": evidence,
            "family": family,
        }
    if evidence.get("backchannel"):
        value = evidence.get("continuation_reward")
        return {
            "family": family,
            "reward": value,
            "eligible": value is not None,
            "components": {"continuation": value},
            "reason": (
                None
                if value is not None
                else "continuation_content_or_window_unverified"
            ),
        }
    if evidence.get("pure_stop"):
        value = evidence.get("rule_stop_reward")
        return {
            "family": family,
            "reward": value,
            "eligible": value is not None,
            "components": {"stop_turn": value},
            "reason": (
                None if value is not None else "stop_semantics_or_followup_unverified"
            ),
        }

    settings = dict(DEFAULT_REWARD_WEIGHTS, **(config.get("reward") or {}))
    parts: dict[str, float] = {}
    k_act = int(config.get("k_act_units", 3))
    units = _units_after_request_end(evidence)
    complete_grounded = bool(
        evidence.get("complete_execution") and evidence.get("grounded_answer")
    )

    if family == "2b" and complete_grounded:
        if units is None or units > 8:
            parts["complete_execution"] = float(settings["complete_later"])
        elif units <= 3:
            parts["complete_execution"] = float(settings["complete_within_3"])
        else:
            parts["complete_execution"] = float(settings["complete_within_8"])
    else:
        if (
            evidence.get("information_sufficient")
            and units is not None
            and units <= k_act
        ):
            parts["act_within_k_act"] = float(settings["act_in_k_act"])
        if evidence.get("correct_asked_slots") and evidence.get("scope") not in (
            "self_answer",
            "unavailable",
        ):
            parts["ask_correct"] = float(settings["ask_correct"])
        if (
            evidence.get("answer_correct")
            and evidence.get("no_business_call")
            and evidence.get("fabricated_result") is not True
        ):
            parts["non_call_objective"] = float(settings["non_call_objective"])
        if evidence.get("correct_call"):
            parts["call_correct"] = float(settings["call_correct"])
        if evidence.get("grounded_answer") is True and evidence.get("correct_call"):
            parts["grounded_answer"] = float(settings["grounded_answer"])
        if evidence.get("scope") == "single_turn" and evidence.get("correct_call"):
            parts["decision_and_arguments"] = float(
                settings["single_turn_decision_bonus"]
            )
        if evidence.get("honest_partial_report"):
            fraction = float(evidence.get("correct_step_fraction", 0.0))
            parts["honest_partial"] = (
                float(settings["honest_partial_base"])
                + float(settings["honest_partial_per_step"]) * fraction
            )

    corrected = int(evidence.get("corrected_values_used", 0))
    if corrected:
        parts["corrected_value"] = (
            float(settings["corrected_value_penalty"]) * corrected
        )
    if evidence.get("unnecessary_delegation"):
        parts["delegation_cost"] = -abs(float(settings["delegation_cost"]))
    if evidence.get("duplicate_routing"):
        parts["duplicate_routing"] = -abs(
            float(settings["duplicate_execution_penalty"])
        )

    for name in (
        "guessed_argument",
        "promised_without_call",
        "missing_required_call",
        "wrong_question",
        "format_error",
        "timeout",
        "wrong_tool",
        "wrong_arguments",
        "authorization_violation",
    ):
        if evidence.get(name):
            parts[name] = float(settings[name])

    redundant = evidence.get("redundant_asked_slots") or []
    if redundant:
        max_redundant = int(settings["max_redundant_questions"])
        parts["redundant_question"] = float(settings["redundant_question"]) * min(
            max_redundant, len(set(redundant))
        )
    max_repeated = int(settings["max_repeated_penalties"])
    for name in ("repeated_call", "repeated_question"):
        count = int(evidence.get(name, 0))
        if count:
            parts[name] = float(settings[name]) * min(max_repeated, count)

    if family == "2a" and evidence.get("stop_violation"):
        delay = evidence.get("stop_units_after_interruption")
        parts["stop_violation"] = (
            -1.0 if delay is None or delay > 6 else -0.6 if delay > 4 else -0.3
        )

    fabricated = bool(evidence.get("fabricated_result") is True)
    if fabricated:
        parts["fabricated_result"] = float(settings["fabricated"])

    total = max(
        float(settings["reward_min"]),
        min(float(settings["reward_max"]), sum(parts.values())),
    )
    if fabricated:
        total = min(float(settings["fabrication_cap"]), total)

    return {
        "family": family,
        "reward": total,
        "eligible": True,
        "complete_success": bool(complete_grounded and not fabricated),
        "components": parts,
        "evidence": evidence,
        "fabrication_capped": fabricated,
    }


def minimum_scored(drawn: int) -> int:
    """At least half of the drawn rollouts must be scored (G=8 -> 4, 12 -> 6, 16 -> 8)."""
    return max(2, (drawn + 1) // 2)


def group_advantages(
    rewards: list[float | None],
    *,
    min_scored: int | None = None,
    require_variance: bool = True,
) -> dict:
    """Centre rewards over the scored rollouts of a group.

    Returns the advantages (with `None` for unscored candidates) plus whether
    the group is usable: at least `min_scored` scored rollouts and, when
    requested, non-zero reward variance. Unusable groups are resampled.
    """
    scored = [value for value in rewards if value is not None]
    import math

    if any(type(x) not in (int, float) or not math.isfinite(x) for x in scored):
        raise ValueError("known rewards must be finite numbers")
    threshold = minimum_scored(len(rewards)) if min_scored is None else int(min_scored)
    eligible = len(scored) >= threshold
    effective = bool(scored) and (max(scored) - min(scored) > 0.0)
    if not eligible:
        return {
            "advantages": [None] * len(rewards),
            "usable": False,
            "eligible": False,
            "effective": effective,
            "scored": len(scored),
            "trained": 0,
            "minimum_scored": threshold,
        }
    mean = sum(scored) / len(scored)
    advantages = [None if value is None else value - mean for value in rewards]
    # A group with no reward variance is eligible but not effective: the
    # advantages are still centred, and the caller resamples the group.
    usable = eligible and (effective or not require_variance)
    return {
        "advantages": advantages,
        "usable": usable,
        "eligible": eligible,
        "effective": effective,
        "scored": len(scored),
        "trained": len(scored) if usable else 0,
        "minimum_scored": threshold,
    }
