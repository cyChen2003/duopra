"""Frozen front-end capture and the Stage-1 causal cross-entropy objective.

A capture replays a gold session trace through the *frozen* audio front-end and
records the exact input-embedding sequence the thinker consumes, plus the target
token, loss mask and supervision kind at every position. Training then runs only
the thinker on those embeddings: the objective is identical to running the whole
model, but audio is not re-encoded on every step.

Supervision follows the paper: public text, private actions and duplex control
tokens are weighted equally; the loss is averaged over a session's target tokens
first, then across the sessions of a batch.
"""

from __future__ import annotations

import hashlib
import io

import soundfile as sf
import torch

ALLOWED_PUBLIC_TEXT_MODES = {
    "mimo_clone_forcedalign_plan",
    "voice_clone_forcedalign_plan",
    "native_online_rollout",
    "native_free_gold_with_schema_counterfactual_capture",
}
SUPERVISION_KINDS = ("public_text", "private_action", "native_control")


def validate_trace(record: dict, protocol: dict) -> dict:
    """Check that a stored trace is a legal native session before replaying it."""
    trace = record["trace"]
    allowed = set(protocol.get("public_text_modes") or ALLOWED_PUBLIC_TEXT_MODES)
    if trace["public_text_mode"] not in allowed:
        raise ValueError(f"unsupported public_text_mode: {trace['public_text_mode']}")
    if trace["system_prompt"] != protocol["system_prompt"]:
        raise ValueError("unexpected system prompt")
    if trace["teacher_directive_in_student_inputs"] is not False:
        raise ValueError("teacher directive leaked into student inputs")
    ids = trace["control_token_ids"]
    cap = trace["max_new_speak_tokens_per_chunk"]
    end = trace["unit_end_id"]
    if cap != protocol["max_new_speak_tokens_per_chunk"]:
        raise ValueError("public generation budget changed")
    first = protocol["first_input_samples"]
    unit = protocol["unit_input_samples"]
    for index, item in enumerate(trace["units"]):
        target, mask = item["target_ids"], item["loss_mask"]
        if item["unit_index"] != index:
            raise ValueError("unit index out of order")
        if target[-1] != end or len(target) != len(mask) or len(target) > cap + 1:
            raise ValueError("malformed unit target")
        expected = [True] * len(target)
        expected[-1] = False
        if len(target) == cap + 1:
            if target[-2] != ids["chunk_eos"]:
                raise ValueError("chunk EOS missing")
            expected[-2] = False
        if mask != expected:
            raise ValueError("stored loss mask changed")
        if item["phase"] in ("action", "cancel") and item["public_token_ids"]:
            raise ValueError("private unit carries public tokens")
        if item["end_of_turn"] and not (
            ids["turn_eos"] in target and mask[target.index(ids["turn_eos"])]
        ):
            raise ValueError("turn EOS is not supervised")
        low = 0 if index == 0 else first + (index - 1) * unit
        high = first + index * unit
        if (item["input_start_sample"], item["input_end_sample"]) != (low, high):
            raise ValueError("unit audio window changed")
    return trace


def supervised_events(trace: dict):
    controls = set(trace["control_token_ids"].values())
    for item in trace["units"]:
        for token, enabled in zip(item["target_ids"], item["loss_mask"]):
            if not enabled:
                continue
            if token in controls:
                kind = "native_control"
            elif item["phase"] == "action":
                kind = "private_action"
            else:
                kind = "public_text"
            yield token, kind


def capture(
    engine, record: dict, assets: list[dict], *, protocol: dict, fast: bool = True
):
    """Replay one gold session through the frozen front-end and record its inputs.

    `fast=True` bypasses only the thinker forward; every native input
    construction step, host delimiter and target-token embedding stays in causal
    order. `fast=False` additionally runs the thinker and is used by the
    equivalence check.
    """
    trace = validate_trace(record, protocol)
    model, duplex = engine.model, engine.duplex
    if engine.audio:
        raise ValueError("capture must not synthesise speech")
    if next(model.llm.parameters()).dtype != torch.float32:
        raise ValueError("FP32 thinker required for capture")
    source = next(asset for asset in assets if asset["id"] == "user_stream")
    if hashlib.sha256(source["flac"]).hexdigest() != source["sha256"]:
        raise ValueError("user-stream checksum mismatch")
    wave, rate = sf.read(io.BytesIO(source["flac"]), dtype="float32")
    if rate != protocol["sample_rate"] or wave.ndim != 1:
        raise ValueError("unexpected user audio rate/channels")
    if len(wave) != trace["input_samples"]:
        raise ValueError("user audio length does not match the trace")

    rows: list[dict] = []
    cursor = 0
    unit = None
    raw_cursor = 0
    generation = False
    original_feed = duplex.decoder.feed
    original_length = duplex.decoder.get_cache_length
    original_decode = duplex.decoder.decode
    controls = set(trace["control_token_ids"].values())

    @torch.no_grad()
    def feed(embeds, return_logits=False):
        nonlocal cursor, raw_cursor
        embeds = embeds.to(dtype=torch.float32)
        token, mask, kind = None, False, "input"
        if generation:
            if len(embeds) != 1:
                raise ValueError("unexpected multi-token feed during generation")
            if raw_cursor >= len(unit["target_ids"]):
                raise ValueError("more native feed events than stored targets")
            token = unit["target_ids"][raw_cursor]
            mask = bool(unit["loss_mask"][raw_cursor])
            raw_cursor += 1
            native_embedding = duplex.decoder.embed_token(token).to(dtype=torch.float32)
            if embeds.shape != native_embedding.shape or not torch.equal(
                embeds, native_embedding
            ):
                raise ValueError("native feed token differs from the gold trace")
            if token in controls:
                kind = "native_control"
            elif unit["phase"] == "action":
                kind = "private_action"
            else:
                kind = "public_text"
        with torch.inference_mode(False):
            rows.append(
                {
                    "embeds": embeds.detach().cpu().clone(),
                    "target_token": token,
                    "target_mask": mask,
                    "kind": kind,
                    "unit_index": None if unit is None else unit["unit_index"],
                }
            )
        cursor += len(embeds)
        if fast:
            if return_logits:
                zeros = torch.zeros(
                    1,
                    model.llm.config.vocab_size,
                    device=duplex.device,
                    dtype=torch.float32,
                )
                hidden = torch.zeros(
                    1,
                    len(embeds),
                    embeds.shape[-1],
                    device=duplex.device,
                    dtype=torch.float32,
                )
                return zeros, hidden
            return None
        out = original_feed(embeds, return_logits=return_logits)
        if return_logits:
            rows[-1]["native_logits"] = out[0].detach().float().cpu()
            rows[-1]["native_hidden_last"] = out[1][:, -1, :].detach().float().cpu()
        return out

    duplex.decoder.feed = feed
    if fast:
        duplex.decoder.get_cache_length = lambda: cursor
    try:
        with torch.no_grad():
            model.reset_session()
            cursor = 0
            duplex.prepare(
                prefix_system_prompt=trace["system_prompt"],
                ref_audio=model._load_default_reference_audio()[0],
            )
            for item in trace["units"]:
                unit = item
                generation = False
                prepared = duplex.streaming_prefill(
                    audio_waveform=wave[
                        item["input_start_sample"] : item["input_end_sample"]
                    ],
                    text_list=item["input_observations"] or None,
                )
                if not prepared["success"]:
                    raise ValueError("native streaming prefill failed")
                generation = True
                raw_cursor = 0
                tokens = iter(item["target_ids"][:-1])

                def decode(logits, **kwargs):
                    return torch.tensor([next(tokens)], device=duplex.device)

                duplex.decoder.decode = decode
                before = len(duplex.total_ids)
                out = duplex.streaming_generate(
                    decode_mode="greedy",
                    max_new_speak_tokens_per_chunk=trace[
                        "max_new_speak_tokens_per_chunk"
                    ],
                )
                if duplex.total_ids[before:] != item["target_ids"]:
                    raise ValueError("native dynamic-tail unit replay mismatch")
                if raw_cursor != len(item["target_ids"]):
                    raise ValueError("native feed did not consume every gold token")
                if (
                    out["is_listen"] != item["is_listen"]
                    or out["end_of_turn"] != item["end_of_turn"]
                ):
                    raise ValueError("native control state mismatch")
            actual = [
                (row["target_token"], row["kind"]) for row in rows if row["target_mask"]
            ]
            if actual != list(supervised_events(trace)):
                raise ValueError("stored label/loss mask differs from the native feed")
            if (
                sum(row["target_mask"] for row in rows)
                != trace["effective_loss_label_count"]
            ):
                raise ValueError("effective loss label count changed")
            if rows[0]["target_token"] is not None:
                raise ValueError("first feed must be an input position")
        return rows
    finally:
        duplex.decoder.feed = original_feed
        duplex.decoder.get_cache_length = original_length
        duplex.decoder.decode = original_decode


def compact(records, metadata: dict | None = None) -> dict:
    """Concatenate the causal inputs and keep only effective CE target positions."""
    if isinstance(records, dict):
        return records
    embeddings = torch.cat([row["embeds"] for row in records])
    offset = 0
    positions, targets, kinds = [], [], []
    for index, row in enumerate(records[:-1]):
        offset += len(row["embeds"])
        following = records[index + 1]
        if following.get("target_mask", following.get("target_token") is not None):
            if following["target_token"] is None:
                raise ValueError("masked position without a target token")
            positions.append(offset - 1)
            targets.append(following["target_token"])
            kinds.append(following["kind"])
    if (
        not targets
        or embeddings.dtype != torch.float32
        or not torch.isfinite(embeddings).all()
    ):
        raise ValueError("invalid compacted capture")
    return {
        "embeds": embeddings.contiguous(),
        "positions": torch.tensor(positions, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "kinds": kinds,
        "metadata": metadata or {},
    }


def tensors(records, device):
    packed = compact(records)
    return (
        packed["embeds"].to(device).unsqueeze(0),
        packed["positions"].to(device),
        packed["targets"].to(device),
        packed["kinds"],
    )


def causal_forward(model, inputs_embeds):
    length = inputs_embeds.shape[1]
    mask = torch.full(
        (length, length),
        torch.finfo(inputs_embeds.dtype).min,
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )
    mask = torch.triu(mask, diagonal=1)[None, None]
    return model.llm.model(
        inputs_embeds=inputs_embeds,
        position_ids=torch.arange(length, device=inputs_embeds.device)[None],
        attention_mask=mask,
        use_cache=False,
        return_dict=True,
    )


def token_losses(model, records, *, chunk_size: int = 64):
    device = next(model.llm.parameters()).device
    inputs, positions, targets, kinds = tensors(records, device)
    out = causal_forward(model, inputs)
    parts = []
    for start in range(0, len(targets), chunk_size):
        logits = model.llm.lm_head(
            out.last_hidden_state[:, positions[start : start + chunk_size], :]
        )[0]
        parts.append(
            torch.nn.functional.cross_entropy(
                logits.float(), targets[start : start + chunk_size], reduction="none"
            )
        )
    return torch.cat(parts), kinds


def loss(model, records, weights: dict, *, chunk_size: int = 64):
    values, kinds = token_losses(model, records, chunk_size=chunk_size)
    weight = torch.tensor(
        [weights[kind] for kind in kinds], device=values.device, dtype=torch.float32
    )
    if not torch.isfinite(weight).all() or not (weight > 0).all():
        raise ValueError("loss weights must be positive and finite")
    return (values * weight).sum() / weight.sum()


def split_loss(model, records, weights: dict, *, chunk_size: int = 64) -> dict:
    values, kinds = token_losses(model, records, chunk_size=chunk_size)
    weight = torch.tensor(
        [weights[kind] for kind in kinds], device=values.device, dtype=torch.float32
    )
    if (
        not torch.isfinite(weight).all()
        or not (weight > 0).all()
        or not torch.isfinite(values).all()
    ):
        raise ValueError("invalid validation loss or supervision weights")
    out = {"total": (values * weight).sum() / weight.sum()}
    for kind in sorted(set(kinds)):
        selected = torch.tensor([item == kind for item in kinds], device=values.device)
        out[kind] = values[selected].mean()
    return out
