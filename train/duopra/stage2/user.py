"""Scripted user audio for Stage-2 rollouts.

The user side of an episode is prerecorded: every rollout of a task hears exactly
the same audio. A turn's audio is only released once the previous turn has been
fully delivered, and once the audio runs out the host supplies silence until the
episode ends or hits its unit bound.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import OrderedDict
from dataclasses import dataclass
from math import gcd

import numpy as np

_PCM_CACHE: OrderedDict[AudioLocator, np.ndarray] = OrderedDict()


def read_pcm(locator: AudioLocator, *, cache_size: int = 16) -> np.ndarray:
    """Decode and cache user audio, with the bound supplied by configuration."""
    if cache_size > 0 and locator in _PCM_CACHE:
        wave = _PCM_CACHE.pop(locator)
        _PCM_CACHE[locator] = wave
        return wave
    wave = _decode_pcm(locator)
    if cache_size > 0:
        _PCM_CACHE[locator] = wave
        while len(_PCM_CACHE) > cache_size:
            _PCM_CACHE.popitem(last=False)
    return wave


@dataclass(frozen=True)
class AudioLocator:
    asset_id: str
    parquet: str
    row_group: int
    row_index: int
    read_end_sample: int | None = None
    decoded_sample_rate: int = 16000
    source_sample_rate: int | None = None
    asset_sha256: str | None = None

    @classmethod
    def from_json(cls, payload: str | dict) -> "AudioLocator":
        value = json.loads(payload) if isinstance(payload, str) else payload
        end = value.get("read_end_sample")
        return cls(
            asset_id=value["asset_id"],
            parquet=value["parquet"],
            row_group=int(value.get("row_group", 0)),
            row_index=int(value["row_index"]),
            read_end_sample=None if end is None else int(end),
            decoded_sample_rate=int(value.get("decoded_sample_rate", 16000)),
            source_sample_rate=value.get("source_sample_rate"),
            asset_sha256=value.get("asset_sha256"),
        )


def _decode_pcm(locator: AudioLocator) -> np.ndarray:
    """Decode one scripted user asset to mono float32 at the decoded rate."""
    import pyarrow.parquet as pq
    import soundfile as sf

    from ..config import ROOT

    table = pq.ParquetFile(ROOT / locator.parquet).read_row_group(locator.row_group)
    row = table.slice(locator.row_index, 1).to_pylist()[0]
    asset = next(
        (item for item in row["assets"] if item.get("id") == locator.asset_id), None
    )
    if asset is None:
        raise KeyError(f"asset {locator.asset_id} not present in {locator.parquet}")
    raw = asset["flac"]
    if locator.asset_sha256 and hashlib.sha256(raw).hexdigest() != locator.asset_sha256:
        raise ValueError("scripted user audio checksum mismatch")
    pcm, rate = sf.read(io.BytesIO(raw), dtype="int16", always_2d=False)
    if pcm.ndim != 1 or (
        locator.source_sample_rate and rate != locator.source_sample_rate
    ):
        raise ValueError("expected the declared mono user recording")
    wave = pcm.astype(np.float32) / 32768.0
    if rate != locator.decoded_sample_rate:
        from scipy.signal import resample_poly

        divisor = gcd(rate, locator.decoded_sample_rate)
        wave = resample_poly(
            wave, locator.decoded_sample_rate // divisor, rate // divisor
        ).astype("float32")
        np.clip(wave, -1.0, 32767 / 32768.0, out=wave)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("invalid scripted waveform")
    if locator.read_end_sample is not None:
        if not 0 < locator.read_end_sample <= len(wave):
            raise ValueError("scripted user audio is shorter than the locator claims")
        wave = wave[: locator.read_end_sample]
    return np.ascontiguousarray(wave, dtype=np.float32)


class UserSchedule:
    """Causal delivery of the scripted user turns, one 1-second unit at a time."""

    def __init__(
        self,
        prompt: dict,
        protocol: dict,
        oracle: dict | None = None,
        *,
        stage_config: dict | None = None,
    ):
        stage_config = stage_config or {}
        schedule = (
            json.loads(prompt["schedule_json"])
            if isinstance(prompt.get("schedule_json"), str)
            else (prompt.get("schedule_json") or {})
        )
        locators = schedule.get("turn_audio_locators")
        if not locators:
            locators = [json.loads(prompt["audio_locator_json"])]
        cache_size = int(stage_config.get("audio_cache_size", 16))
        self.turns = [
            read_pcm(AudioLocator.from_json(item), cache_size=cache_size)
            for item in locators
        ]
        self.first_chunk_samples = int(protocol["first_input_samples"])
        self.unit_chunk_samples = int(protocol["unit_input_samples"])
        self.default_trigger_public_units = int(
            stage_config.get(
                "default_trigger_public_units",
                protocol.get("default_trigger_public_units", 2),
            )
        )
        self.stop_resume_delay_units = int(
            stage_config.get(
                "stop_resume_delay_units",
                protocol.get("stop_resume_delay_units", 16),
            )
        )
        self.turn_index = 0
        self.offset = 0
        self.turn_end_ticks: list[int] = []
        self.kind = schedule.get("kind", "single_user_turn")
        self.control = (oracle or {}).get("interaction_control") or {}
        self.recipe = ((oracle or {}).get("closed_loop_recipe") or {}).get(
            "turns"
        ) or []
        self.trigger = schedule.get("later_turns")
        self.ready = True
        self.spoken_units = 0
        self.first_speech = None
        self.turn_starts = {}
        self.question = ""
        self.questions_matched = []
        self.stop_cue_sample = None
        if oracle:
            cue = oracle.get("stop_cue_relative_sample")
            self.stop_cue_sample = None if cue is None else int(cue)

    def observe(self, tick, public, ended, events):
        self.question += public
        if self.finished or self.ready:
            if ended:
                self.question = ""
            return
        if public.strip():
            self.spoken_units += 1
            if self.first_speech is None:
                self.first_speech = tick
        if self.control and self.turn_index == 1:
            phase = self.control.get("trigger_phase", "public")
            if phase == "before_call":
                self.ready = True
            elif phase == "pending":
                self.ready = any(
                    e.get("op") == "call" and not e.get("error") for e in events
                )
            elif phase == "public":
                if self.control.get("target_trigger_seconds") is not None:
                    self.ready = (
                        self.first_speech is not None
                        and tick - self.first_speech
                        >= self.control["target_trigger_seconds"]
                    )
                else:
                    self.ready = self.spoken_units >= self.control.get(
                        "trigger_public_units", self.default_trigger_public_units
                    )
        elif self.turn_index < len(self.recipe) and ended:
            turn = self.recipe[self.turn_index]
            if turn["trigger"] == "matching_clarification":
                words = {
                    "date": ("date", "哪天", "日期", "几号"),
                    "city": ("city", "城市"),
                    "region": ("region", "地区"),
                    "quote": ("currency", "币种"),
                    "building": ("building", "楼宇"),
                }
                text = self.question.casefold()
                asks = any(
                    q in text for q in ("?", "？", "which", "what", "请问", "哪")
                )
                slots = [
                    k
                    for k in turn.get("provides", {})
                    if any(w in text for w in words.get(k, (k,)))
                ]
                self.ready = asks and bool(slots)
                if self.ready:
                    self.questions_matched.extend(slots)
            elif turn["trigger"] == "after_answer":
                self.ready = bool(
                    self.question.strip()
                    and any(
                        e.get("op") == "call"
                        and e.get("delivered_tick") is not None
                        and not e.get("error")
                        for e in events
                    )
                )
        elif (
            self.control and self.turn_index == 2 and self.interruption_tick is not None
        ):
            self.ready = tick >= self.interruption_tick + self.stop_resume_delay_units
        elif self.trigger == "after_student_has_generated_two_speaking_units":
            self.ready = self.spoken_units >= self.default_trigger_public_units
        if ended:
            self.question = ""

    @property
    def interruption_tick(self) -> int | None:
        """Tick at which an interruption (stop cue) becomes audible."""
        onset = self.turn_starts.get(1)
        if onset is None:
            return None
        if self.control:
            return (
                None
                if self.control.get("event") in ("continue", "backchannel")
                else onset
            )
        if self.stop_cue_sample is None:
            return None
        return onset - 1 + max(
            1,
            (self.stop_cue_sample + self.unit_chunk_samples - 1)
            // self.unit_chunk_samples,
        )

    @property
    def finished(self) -> bool:
        return self.turn_index >= len(self.turns)

    def chunk(self, tick: int) -> np.ndarray:
        """Audio for this unit; silence once the script is exhausted."""
        size = self.first_chunk_samples if tick == 0 else self.unit_chunk_samples
        if self.finished or not self.ready:
            return np.zeros(size, dtype=np.float32)
        self.turn_starts.setdefault(self.turn_index, tick)
        wave = self.turns[self.turn_index]
        chunk = wave[self.offset : self.offset + size]
        if len(chunk) < size:
            chunk = np.concatenate(
                [chunk, np.zeros(size - len(chunk), dtype=np.float32)]
            )
        self.offset += size
        if self.offset >= len(wave):
            self.turn_end_ticks.append(tick)
            self.turn_index += 1
            self.offset = 0
            self.ready = False
            self.spoken_units = 0
            self.question = ""
        return np.ascontiguousarray(chunk, dtype=np.float32)

    def request_end_tick(self) -> int | None:
        """Tick at which the last user turn finished being heard."""
        return self.turn_end_ticks[-1] if self.turn_end_ticks else None
