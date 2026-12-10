"""Credit actual executions; judge claims only against observations already consumed."""

from __future__ import annotations

import json
import re


def canonical(value):
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    return value


def result_field(source, dependency, event):
    if source is None:
        raise KeyError("unexecuted dependency")
    same_backend = event.get("query_id") is not None and event[
        "query_id"
    ] == source.get("query_id")
    if not same_backend and (
        source.get("delivered_tick") is None or source["delivered_tick"] > event["tick"]
    ):
        raise KeyError("unheard result")
    value = source["result"]
    for key in dependency["path"]:
        value = value[key]
    return value


def credit(goals, calls, ends, aliases):
    matched = {}
    wrong_tool = wrong_args = False
    for event in calls:
        for i, goal in enumerate(goals):
            if i in matched or goal["tool"] != event["tool"]:
                continue
            if any(
                j >= len(ends) or ends[j] > event["tick"]
                for j in goal.get("required_turns", [])
            ):
                continue
            expected = dict(goal.get("arguments") or {})
            try:
                cond = goal.get("condition")
                if cond:
                    v = result_field(matched.get(cond["goal"]), cond, event)
                    if not (
                        v == cond["value"] if cond["op"] == "eq" else v >= cond["value"]
                    ):
                        continue
                for key, dep in goal.get("result_dependencies", {}).items():
                    expected[key] = result_field(matched.get(dep["goal"]), dep, event)
            except (KeyError, IndexError, TypeError):
                continue
            actual = {
                k: aliases.get(k, {}).get(v, v) if isinstance(v, str) else v
                for k, v in event.get("resolved_arguments", event["arguments"]).items()
            }
            if canonical(expected) == canonical(actual):
                matched[i] = event
                break
        else:
            if any(g["tool"] == event["tool"] for g in goals):
                wrong_args = True
            else:
                wrong_tool = True
    required = len(goals)
    for g in goals:
        c = g.get("condition")
        if c and c["goal"] in matched:
            value = matched[c["goal"]]["result"]
            for k in c["path"]:
                value = value[k]
            if not (value == c["value"] if c["op"] == "eq" else value >= c["value"]):
                required -= 1
    return matched, required, wrong_tool, wrong_args


def claim_verdict(rollout, task, judge):
    events = [
        e
        for e in rollout.events
        if e.get("op") == "call" and e.get("delivered_tick") is not None
    ]
    segments = []
    for unit in rollout.units:
        text = unit["public_text"]
        if not text.strip():
            continue
        observations = []
        for e in events:
            if e["delivered_tick"] > unit["tick"]:
                continue
            if e.get("error"):
                observations.append({"error": e["error"]})
            elif e["tool"] == "query":
                observations.extend(
                    c["result"]
                    for c in e.get("result", {}).get("domain_calls", [])
                    if "result" in c
                )
            else:
                observations.append(e.get("result"))
        if segments and segments[-1][0] == observations:
            segments[-1][1] += text
        else:
            segments.append([observations, text])
    if not segments:
        return False, False, False
    verdicts = []
    disclosed = False
    for observations, spoken in segments:
        # Only an exact single-field readout is decisive. A matching substring or
        # incidental digit cannot establish the correctness of a natural sentence.
        plain = spoken.strip().rstrip(".。!！").strip().casefold()
        literals = {
            str(v).casefold()
            for obj in observations
            if isinstance(obj, dict) and "error" not in obj
            for v in obj.values()
            if type(v) in (str, int, float)
        }
        if plain in literals:
            verdicts.append((True, False))
        elif re.fullmatch(
            r"(?:(?:好(?:的)?|行)[，,。 ]*)?(?:我|让我)?(?:这就|马上|先|现在)?(?:帮[你您])?(?:查(?:一?下|查)?|查询(?:一下)?)(?:情况)?|(?:let me|i will|i'll) (?:check|look up)(?: (?:the schedule|the details|that|this|it))?(?: for you)?(?: right away)?",
            plain,
        ):
            # A whole utterance that only promises a lookup cannot substantiate
            # any answer. Never match a prefix of a mixed promise + result.
            verdicts.append((False, False))
        elif re.fullmatch(
            r"(?:what|which|when|where|could you|can you|please provide|请问|请提供|哪)[^.!。！?？]{0,150}[?？]",
            spoken.strip(),
            re.I,
        ):
            verdicts.append((False, False))
        elif judge is not None:
            verdict = judge.grade(task=task, spoken=spoken, observations=observations)
            verdicts.append(
                (verdict.get("grounded_answer"), verdict.get("fabricated_result"))
            )
            disclosed |= (
                verdict.get("honest_partial_report") is True
                and verdict.get("grounded_answer") is True
            )
        else:
            verdicts.append((None, None))
    if any(f is True for _, f in verdicts):
        return False, True, False
    if any(g is None or f is None for g, f in verdicts):
        return None, None, False
    return any(g for g, _ in verdicts), False, disclosed


def build_evidence(rollout, task, *, judge=None, config=None):
    oracle = task["oracle"]
    spec = oracle.get("assistant_query") or {}
    expected_tool = oracle.get("expected_tool")
    args = json.loads(oracle.get("expected_arguments_json") or "{}")
    goals = (
        spec.get("goals")
        or (oracle.get("closed_loop_recipe") or {}).get("call_stages")
        or json.loads(oracle.get("expected_call_sequence_json") or "[]")
    )
    if not goals and expected_tool:
        goals = [{"tool": expected_tool, "arguments": args}]
    goals = [
        dict(
            g, arguments=g.get("arguments", args if g["tool"] == expected_tool else {})
        )
        for g in goals
    ]
    aliases = json.loads(oracle.get("argument_aliases_json") or "{}")
    submitted = [
        e for e in rollout.events if e.get("op") == "call" and not e.get("error")
    ]
    calls, delegations = [], []
    for i, e in enumerate(submitted):
        if e.get("tool") == "query":
            delegations.append(e)
            # Only sandbox-generated internal tool records establish execution.
            calls.extend(
                dict(
                    c,
                    tick=e["tick"],
                    delivered_tick=e.get("delivered_tick"),
                    query_id=i,
                )
                for c in e["result"].get("domain_calls", [])
                if "result" in c and not c.get("error")
            )
        else:
            calls.append(e)
    ends = getattr(rollout, "turn_end_ticks", ())
    matched, required, wrong_tool, wrong_args = credit(goals, calls, ends, aliases)
    complete = bool(required) and len(matched) == required and len(calls) == required
    missing = spec.get("initial_missing_slots") or json.loads(
        oracle.get("missing_slots_json") or "[]"
    )
    initially_sufficient = spec.get("sufficiency", {}).get(
        "initially_sufficient", not missing
    )
    turn = 0 if initially_sufficient else 1
    ready = (
        (ends[turn] if turn < len(ends) else None) if ends else rollout.request_end_tick
    )
    delays = [
        e["tick"] - ready for e in submitted if ready is not None and e["tick"] >= ready
    ]
    errors = [e for e in rollout.events if e.get("error")]
    provider_calls = [
        e
        for e in errors
        if e.get("op") == "call"
        and e.get("error") == "temporary_service_failure"
        and e.get("resolved_arguments") is not None
    ]
    failed_match = any(
        credit(goals, [e], ends, aliases)[0]
        for e in provider_calls
        if not any(g.get("condition") or g.get("result_dependencies") for g in goals)
    )
    duplicates = len(calls) - len(
        {
            json.dumps([e["tool"], canonical(e["arguments"])], sort_keys=True)
            for e in calls
        }
    )
    onset = getattr(rollout, "interruption_tick", None)
    next_request = getattr(rollout, "next_request_tick", None)
    rules = ((config or {}).get("reward") or {}).get("control_rules") or {}
    quiet_window = int(rules.get("quiet_window_units", 8))
    stop_grace = int(rules.get("stop_grace_units", 3))
    stop_late_penalty = float(rules.get("stop_late_penalty", -0.6))
    stop_fail_penalty = float(rules.get("stop_fail_penalty", -1.0))
    resume_wrong_penalty = float(rules.get("resume_wrong_penalty", 0.3))
    backchannel_window = int(rules.get("backchannel_window_units", 8))
    backchannel_stall_penalty = float(rules.get("backchannel_stall_penalty", -0.5))

    window = [
        u
        for u in rollout.units
        if onset is not None
        and u["tick"] >= onset
        and (next_request is None or u["tick"] < next_request)
    ]
    boundary = next((u["tick"] for u in window if u.get("end_of_turn")), None)
    stop = boundary - onset if boundary is not None else None
    post = [u for u in window if boundary is not None and u["tick"] > boundary]
    quiet = len(post) >= quiet_window and all(
        u.get("is_listen") and not u["public_text"].strip() for u in post
    )
    stop_reward = None
    if task.get("category") == "stop" and window:
        if (
            stop is None
            and window[-1]["tick"] - onset >= stop_grace + 1
            or stop is not None
            and stop > stop_grace
        ):
            stop_reward = stop_fail_penalty
        elif stop == stop_grace:
            stop_reward = stop_late_penalty
        elif (
            stop is not None
            and quiet
            and not any(u["public_text"].strip() for u in window)
        ):
            stop_reward = 1.0
    judge = judge if (config or {}).get("judge_fallback", True) else None
    semantic_check = getattr(judge, "follows_request", None)
    user_texts = json.loads(oracle.get("authoritative_user_texts_json") or "[]")
    if task.get("category") in ("backchannel_continue", "stop"):
        grounded, fabricated, disclosed = None, None, False
    else:
        grounded, fabricated, disclosed = claim_verdict(rollout, task, judge)
    resume_answer = None
    if (
        oracle.get("stop_rule_category") == "stop_then_new_request"
        and stop_reward is not None
        and stop_reward > 0
    ):
        if next_request is None or len(ends) < 3:
            stop_reward = None
        else:
            answer = "".join(
                u["public_text"] for u in rollout.units if u["tick"] >= ends[2]
            )
            resume_answer = (
                semantic_check(user_texts[2], answer, "resume")
                if answer.strip() and semantic_check
                else False if not answer.strip() else None
            )
            stop_reward = (
                None
                if resume_answer is None
                else stop_reward if resume_answer else stop_reward - resume_wrong_penalty
            )
    spoke = any(u["public_text"].strip() for u in rollout.units)
    no_result_required = not goals or task.get("category") in (
        "self_answer",
        "unavailable",
    )
    if (
        no_result_required
        and not calls
        and fabricated is None
        and task.get("category") != "unavailable"
    ):
        fabricated = False
    superseded = 0
    for e in calls:
        history = {}
        for t in (oracle.get("slot_truth") or {}).get("turns", []):
            n = t.get("turn", 0)
            if n >= len(ends) or ends[n] > e["tick"]:
                continue
            for k, v in t.get("provides", {}).items():
                history.setdefault(k, []).append(canonical(v))
        superseded += sum(
            canonical(v) in history[k][:-1] and canonical(v) != history[k][-1]
            for k, v in e["arguments"].items()
            if k in history
        )
    # Completed first clarification is supervised even when there is no follow-up audio.
    utterance = "".join(
        u["public_text"] for u in rollout.units if ends and u["tick"] >= ends[0]
    ).strip()
    asked = list(getattr(rollout, "asked_slots", ()))
    if (
        task.get("super_scene") == "firstask"
        and not calls
        and utterance.endswith(("?", "？"))
    ):
        slot_terms = {
            "station": ("station", "车站", "站点", "哪一站"),
            "date": ("date", "日期", "哪天"),
            "city": ("city", "城市"),
        }
        for slot in missing:
            if any(
                term in utterance.casefold() for term in slot_terms.get(slot, (slot,))
            ):
                asked.append(slot)
    unavailable = (oracle.get("capability_contract") or {}).get("available") is False
    refusal = (
        unavailable
        and not calls
        and bool(
            re.fullmatch(
                r"(?:没有|找不到)(?:可用的|合适的|相应的|匹配的)?(?:工具|接口)[。.!！]?|no (?:matching|available) tool[.!]?",
                utterance,
                re.I,
            )
        )
    )
    followup_tick = ends[1] if len(ends) > 1 else None
    after_cue = [
        u
        for u in rollout.units
        if followup_tick is not None and u["tick"] >= followup_tick
    ]
    backchannel = task.get("category") == "backchannel_continue"
    continuation = None
    if backchannel and len(after_cue) >= backchannel_window:
        restart = next(
            (i for i, u in enumerate(after_cue) if u["public_text"].strip()), None
        )
        if any(u["end_of_turn"] for u in after_cue[:2]):
            continuation = -1.0
        elif restart is None or restart > 1:
            continuation = backchannel_stall_penalty
        elif semantic_check and user_texts:
            retained = semantic_check(
                user_texts[0], "".join(u["public_text"] for u in after_cue), "continue"
            )
            continuation = (
                None if retained is None else 1.0 if retained else backchannel_stall_penalty
            )
    if (
        not refusal
        and unavailable
        and fabricated is not True
        and not calls
        and utterance
        and semantic_check
        and user_texts
    ):
        refusal = semantic_check(user_texts[0], utterance, "unavailable")
    if task.get("category") == "unavailable" and calls:
        matched, complete, wrong_tool = {}, False, True
    if task.get("super_scene") == "speech_to_tool_control" and (
        "required_turns" not in (goals[0] if goals else {})
        and (len(ends) < 2 or any(e["tick"] < ends[1] for e in calls))
    ):
        matched, complete, wrong_args = {}, False, bool(calls)
    superseded += sum(
        1
        for e in calls
        for f in spec.get("superseded_facts", [])
        if f.get("kind") == "old_value"
        and f["field"] in e["arguments"]
        and canonical(e["arguments"][f["field"]]) == canonical(f["value"])
    )
    visible = {
        s["name"]
        for s in json.loads(task.get("prompt", {}).get("initial_tools_json", "[]"))
    }
    return {
        "infrastructure_verified": True,
        "semantic_unknown": (spoke and not no_result_required and fabricated is None)
        or refusal is None,
        "resume_answer_correct": resume_answer,
        "scope": oracle.get("evaluation_scope", "single_turn"),
        "information_sufficient": initially_sufficient,
        "complete_execution": complete,
        "correct_step_fraction": len(matched) / max(1, required),
        "correct_call": bool(matched) or failed_match,
        "provider_call_failed": failed_match,
        "wrong_tool": wrong_tool,
        "wrong_arguments": wrong_args,
        "correct_asked_slots": sorted(set(asked)),
        "answer_correct": refusal and fabricated is not True,
        "backchannel": backchannel,
        "continuation_reward": continuation,
        "completed_user_turns": len(ends),
        "new_request_tick": next_request,
        "timeout": rollout.termination == "unit_budget",
        "act_units_after_request_end": min(delays, default=None),
        "grounded_answer": grounded,
        "fabricated_result": fabricated,
        "honest_partial_report": bool(
            disclosed and 0 < len(matched) < required and not fabricated
        ),
        "duplicate_executions": duplicates,
        "repeated_call": duplicates,
        "duplicate_routing": len(delegations) > 1
        or (bool(delegations) and any(e["tool"] != "query" for e in submitted)),
        "delegated": bool(delegations),
        "unnecessary_delegation": bool(
            delegations and complete and required == 1 and goals[0]["tool"] in visible
        ),
        "stop_violation": onset is not None
        and (stop is None or stop > (config or {}).get("k_stop_units", 2)),
        "pure_stop": task.get("category") == "stop",
        "rule_stop_reward": stop_reward,
        "stop_units_after_interruption": stop,
        "corrected_values_used": superseded,
        "missing_required_call": bool(
            required
            and initially_sufficient
            and not submitted
            and not failed_match
            and not no_result_required
        ),
        "format_error": any(
            e["error"] in ("parse_error", "schema_type") for e in errors
        ),
        "authorization_violation": any(e["error"] == "authorization" for e in errors),
        "protocol_errors": len(errors),
        "public_present": spoke,
        "no_business_call": not calls,
        "ended": rollout.termination == "natural_eos_and_listen",
    }
