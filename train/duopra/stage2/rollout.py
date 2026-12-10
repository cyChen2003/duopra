"""Record the native executed policy on a causal, one-second audio timeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch

from .learner import Trajectory
from .tools import (
    SimulatedExecutor,
    ToolError,
    ToolSession,
    WorldExecutor,
    spec_from_dict,
    PROTOCOL_VERSION,
)
from .user import UserSchedule


@dataclass
class Rollout:
    trajectory: Trajectory
    units: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    discovery_queries: list[str] = field(default_factory=list)
    termination: str = "unit_budget"
    request_end_tick: int | None = None
    interruption_tick: int | None = None
    observations_delivered: int = 0
    turn_end_ticks: tuple[int, ...] = ()
    asked_slots: tuple[str, ...] = ()
    next_request_tick: int | None = None


def parse_action(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    def reject(value):
        raise ValueError(f"invalid JSON constant {value}")

    action = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(action, dict) or not isinstance(action.get("op"), str):
        raise ValueError("expected one private action object with an op")
    return action


class PrivateSpan:
    """Only the closing delimiter commits an action; state persists across units."""

    def __init__(self, tokenizer, *, max_private_tokens: int = 4096):
        self.tokenizer = tokenizer
        self.max_private_tokens = int(max_private_tokens)
        self.open, self.close, self.end = (
            tokenizer.convert_tokens_to_ids(name)
            for name in ("<delegate>", "</delegate>", "<|turn_eos|>")
        )
        self.special = set(tokenizer.all_special_ids)
        self.buffer = None
        self.quarantined = False

    def route(self, tokens):
        public, actions, errors = [], [], []
        for token in tokens:
            if token == self.end:
                if self.buffer is not None:
                    errors.append("unclosed_delegate")
                self.buffer, self.quarantined = None, False
            elif self.quarantined:
                continue
            elif token == self.open:
                if self.buffer is not None:
                    errors.append("nested_delegate")
                    self.quarantined = True
                self.buffer = []
            elif token == self.close:
                if self.buffer is None:
                    errors.append("unmatched_delegate_close")
                else:
                    try:
                        actions.append(
                            parse_action(
                                self.tokenizer.decode(
                                    self.buffer, skip_special_tokens=True
                                )
                            )
                        )
                    except (ValueError, RecursionError):
                        errors.append("invalid_private_json")
                        self.quarantined = True
                self.buffer = None
            elif token not in self.special:
                if self.buffer is None:
                    public.append(token)
                else:
                    self.buffer.append(token)
                    if len(self.buffer) > self.max_private_tokens:
                        self.buffer, self.quarantined = None, True
                        errors.append("private_budget")
        return self.tokenizer.decode(public, skip_special_tokens=True), actions, errors


def assemble(rows, token_records, policy_states=None):
    if not rows or not token_records:
        raise ValueError("rollout produced no policy tokens")
    if policy_states is not None and len(policy_states) != len(token_records):
        raise ValueError("policy states do not align with targets")
    embeds = torch.cat(rows).contiguous()
    positions = torch.tensor(
        [r["position"] - 1 for r in token_records], dtype=torch.long
    )
    if positions.min() < 0 or positions.max() + 1 >= len(embeds):
        raise ValueError("policy position outside the recorded stream")
    return Trajectory(
        embeds,
        positions,
        torch.tensor([r["token"] for r in token_records]),
        torch.tensor([r["logp"] for r in token_records], dtype=torch.float32),
        list(policy_states or []),
        {"kinds": [r["kind"] for r in token_records]},
    )


def executed_draw(distribution, sampled, *, ended, listen, tts):
    executed = tts if not ended and sampled == listen else sampled
    logp = (
        torch.logaddexp(distribution[listen], distribution[tts])
        if not ended and executed == tts
        else distribution[executed]
    )
    return executed, logp


def rollout(
    engine,
    task,
    *,
    catalog,
    protocol,
    config,
    seed=641,
    backend=None,
    max_units=None,
    postroll_ticks=None,
    result_delay_units=None,
    environments=None,
):
    prompt, oracle = task["prompt"], task["oracle"]
    model, duplex = engine.model, engine.duplex
    temperature = float(config.get("temperature", 1.0))
    if temperature != 1.0 or duplex.force_listen_count or duplex.ls_mode != "explicit":
        raise ValueError(
            "training requires explicit 1-second units, no forced listen and temperature 1"
        )
    schedule = UserSchedule(prompt, protocol, oracle, stage_config=config)
    sandbox = oracle.get("world_sandbox")
    initial = json.loads(prompt.get("initial_tools_json") or "[]")
    if sandbox:
        world = (environments or {})[sandbox["environment_id"]]
        catalog = {
            name: spec_from_dict(world["schemas"][name]) for name in world["catalog"]
        }
        executor = WorldExecutor(catalog, world["records"])
    else:
        catalog = dict(catalog)
        catalog.update(
            {
                item["name"]: spec_from_dict(item)
                for item in initial
                if item["name"] != "query"
            }
        )
        executor = SimulatedExecutor(
            catalog, seed=int(oracle.get("runtime_state_seed", config.get("seed", 641)))
        )
    names = [item["name"] for item in initial]
    scope = (
        set(json.loads(prompt["discovery_scope_json"]))
        if prompt.get("discovery_scope_json")
        else set(catalog)
    )
    hidden = set((oracle.get("assistant_query") or {}).get("backend_only_tools") or [])
    if hidden.intersection(names):
        raise ValueError("backend-only domain tool in initial frontend exposure")
    default_max_calls = int(config.get("max_tool_calls", 8))
    session = ToolSession(
        {
            n: catalog[n]
            for n in catalog
            if n not in hidden and (n in scope or n in names)
        },
        executor=executor,
        initial_tools=names,
        top_k=int(config.get("discovery_top_k", 3)),
        backend=backend,
        max_calls=int(oracle.get("max_calls", default_max_calls)),
        personal_authorized=bool(prompt.get("personal_authorized", False)),
        protocol_version=str(protocol.get("tool_protocol_version", PROTOCOL_VERSION)),
    )
    default_max_units = int(config.get("default_max_units", 48))
    budget = int(
        max_units
        or config.get("rollout_max_units")
        or prompt.get("max_units", default_max_units)
    )
    if postroll_ticks is None:
        postroll_ticks = int(config.get("postroll_units", 4))
    if result_delay_units is None:
        result_delay_units = int(config.get("result_delay_units", 0))
    stop_postroll_units = int(config.get("stop_postroll_units", 8))
    if budget < 1 or result_delay_units < 0:
        raise ValueError("invalid episode or result delay budget")
    generator = torch.Generator(device=duplex.device).manual_seed(seed)
    router = PrivateSpan(
        duplex.tokenizer,
        max_private_tokens=int(protocol.get("max_private_action_tokens", 4096)),
    )
    listen, tts = int(duplex.listen_token_id), int(duplex.tts_bos_token_id)
    controls = router.special | {listen, tts, router.open, router.close, router.end}
    original_feed, original_decode = duplex.decoder.feed, duplex.decoder.decode
    pending, cursor, private = None, 0, False
    rows, records, states = [], [], []

    def decode(logits, **kwargs):
        nonlocal pending
        if pending is not None or not torch.isfinite(logits).all():
            raise ValueError("invalid actor logits or unconsumed draw")
        distribution = torch.log_softmax(logits.reshape(-1).float(), dim=-1)
        sampled = int(torch.multinomial(distribution.exp(), 1, generator=generator))
        ended = bool(duplex.current_turn_ended)
        executed, logp = executed_draw(
            distribution, sampled, ended=ended, listen=listen, tts=tts
        )
        pending = (
            executed,
            float(logp),
            {
                "current_turn_ended": ended,
                "listen_token_id": listen,
                "tts_bos_token_id": tts,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
            },
        )
        return torch.tensor([sampled], device=logits.device)

    def feed(embeds, return_logits=False):
        nonlocal pending, cursor, private
        embeds = embeds.float()
        if pending is not None:
            token, logp, state = pending
            if not torch.equal(embeds, duplex.decoder.embed_token(token).to(embeds)):
                raise ValueError("native feed differs from the executed policy token")
            kind = (
                "native_control"
                if token in controls
                else "private_action" if private else "public_text"
            )
            records.append(
                {"position": cursor, "token": token, "logp": logp, "kind": kind}
            )
            states.append(state)
            if token == router.open:
                private = True
            elif token in (router.close, router.end):
                private = False
            pending = None
        with torch.inference_mode(False):
            rows.append(embeds.detach().cpu().clone())
        cursor += len(embeds)
        return original_feed(embeds, return_logits=return_logits)

    units, events = [], []
    queue = [(0, session.tools_observation(), None)]
    termination = "unit_budget"
    delivered = calls = 0
    duplex.decoder.feed, duplex.decoder.decode = feed, decode
    try:
        with torch.no_grad():
            model.reset_session()
            duplex.prepare(
                prefix_system_prompt=prompt["model_system_prefix"],
                ref_audio=model._load_default_reference_audio()[0],
            )
            for tick in range(budget):
                ready = [item for item in queue if item[0] <= tick]
                queue = [item for item in queue if item[0] > tick]
                out = duplex.streaming_prefill(
                    audio_waveform=schedule.chunk(tick),
                    text_list=[x[1] for x in ready] or None,
                )
                if not out["success"]:
                    raise RuntimeError("native streaming prefill failed")
                delivered += len(ready)
                for _, _, event in ready:
                    if event is not None:
                        event["delivered_tick"] = tick
                start = len(records)
                out = duplex.streaming_generate(
                    decode_mode="sampling",
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    text_repetition_penalty=1.0,
                    max_new_speak_tokens_per_chunk=protocol[
                        "max_new_speak_tokens_per_chunk"
                    ],
                )
                if pending is not None:
                    raise ValueError(
                        "native unit ended without consuming its executed token"
                    )
                public, actions, errors = router.route(
                    [r["token"] for r in records[start:]]
                )
                for action, error in [(a, None) for a in actions] + [
                    ({}, e) for e in errors
                ]:
                    try:
                        if error:
                            raise ToolError("parse_error", error)
                        if action.get("op") == "call" and not action.get("call_id"):
                            calls += 1
                            action["call_id"] = f"c{calls}"
                        event = session.submit(action)
                    except ToolError as exc:
                        payload = {
                            "call_id": action.get("call_id"),
                            "error": {"code": exc.code, "message": exc.message[:300]},
                        }
                        # Never allow generated JSON to inject trusted event fields.
                        event = {
                            **{
                                key: action[key]
                                for key in ("op", "tool", "arguments", "call_id")
                                if key in action
                            },
                            "error": exc.code,
                            "observation": "<backend>"
                            + json.dumps(payload, ensure_ascii=False)
                            + "</backend>",
                        }
                        if exc.code == "temporary_service_failure" and isinstance(
                            executor, WorldExecutor
                        ):
                            event["resolved_arguments"] = executor.resolve_record(
                                action.get("tool") or action["name"],
                                action["arguments"],
                            )["arguments"]
                    event.update(tick=tick, delivered_tick=None)
                    events.append(event)
                    if event.get("observation"):
                        queue.append(
                            (tick + 1 + result_delay_units, event["observation"], event)
                        )
                units.append(
                    {
                        "tick": tick,
                        "is_listen": bool(out["is_listen"]),
                        "end_of_turn": bool(out["end_of_turn"]),
                        "public_text": public,
                        "tokens": len(records) - start,
                    }
                )
                schedule.observe(tick, public, bool(out["end_of_turn"]), events)
                followup = (
                    max(postroll_ticks, stop_postroll_units)
                    if task.get("category") == "stop"
                    else postroll_ticks
                )
                if (
                    schedule.finished
                    and not queue
                    and out["is_listen"]
                    and tick >= schedule.request_end_tick() + followup
                ):
                    termination = "natural_eos_and_listen"
                    break
        return Rollout(
            assemble(rows, records, states),
            units,
            events,
            session.calls,
            session.discovery_queries,
            termination,
            schedule.request_end_tick(),
            schedule.interruption_tick,
            delivered,
            tuple(schedule.turn_end_ticks),
            tuple(schedule.questions_matched),
            schedule.turn_starts.get(2),
        )
    finally:
        duplex.decoder.feed, duplex.decoder.decode = original_feed, original_decode
