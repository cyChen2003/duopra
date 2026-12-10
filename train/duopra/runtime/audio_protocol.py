"""Audio-native duplex protocol: packaged reference voice and private-span masking.

The private `<delegate>` span carries tool actions that must never be voiced.
Every private token still participates in the thinker KV context; only the
hand-off to the (frozen, unused in training) speech stack is filtered.
"""
from __future__ import annotations

import types
from pathlib import Path


def filter_private(results, state, open_id, close_id):
    kept = []
    for item in results:
        token = item[0]
        if token == open_id:
            state["inside"] = True
        elif token == close_id:
            state["inside"] = False
        elif not state["inside"]:
            kept.append(item)
    if any(item[2] for item in results):
        state["inside"] = False
    return kept


def _load_reference_audio(path: Path, sample_rate: int = 16000):
    """Read the packaged reference voice without pulling in an ASR dependency."""
    import numpy as np
    import soundfile as sf

    wave, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if rate != sample_rate:
        from scipy.signal import resample_poly
        from math import gcd
        divisor = gcd(rate, sample_rate)
        wave = resample_poly(wave, sample_rate // divisor, rate // divisor).astype("float32")
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError(f"invalid reference waveform: {path}")
    return wave


def install(
    model,
    duplex,
    model_path: str,
    *,
    reference_audio: str = "assets/HT_ref_audio.wav",
    sample_rate: int = 16000,
    protocol: dict | None = None,
) -> None:
    protocol = protocol or {}
    if not hasattr(model, "_load_default_reference_audio"):
        ref_path = Path(reference_audio)
        reference = ref_path if ref_path.is_absolute() else Path(model_path) / ref_path
        if not reference.is_file():
            raise FileNotFoundError(reference)

        def load_reference(self):
            return _load_reference_audio(reference, sample_rate=sample_rate), str(reference)

        model._load_default_reference_audio = types.MethodType(load_reference, model)

    if type(duplex).__name__ != "MiniCPMODuplex":
        return

    from .audio_duplex_generate import streaming_generate

    duplex._duopra_protocol = protocol
    duplex.streaming_generate = types.MethodType(streaming_generate, duplex)
    original = duplex._convert_results_to_tts_input
    original_reset = duplex._reset_streaming_state
    state = {"inside": False}
    open_id = duplex.tokenizer.convert_tokens_to_ids("<delegate>")
    close_id = duplex.tokenizer.convert_tokens_to_ids("</delegate>")

    def convert(self, results):
        state["inside"] = getattr(self, "_delegate_tts_skip", state["inside"])
        had_private = state["inside"] or any(x[0] in (open_id, close_id) for x in results)
        kept = filter_private(results, state, open_id, close_id)
        self._delegate_tts_skip = state["inside"]
        if had_private and not kept:
            return None
        return original(kept)

    def reset(self, *args, **kwargs):
        state["inside"] = False
        self._delegate_tts_skip = False
        self._delegate_turn_preflushed = False
        return original_reset(*args, **kwargs)

    duplex._convert_results_to_tts_input = types.MethodType(convert, duplex)
    duplex._reset_streaming_state = types.MethodType(reset, duplex)
