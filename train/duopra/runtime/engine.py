"""Load RV-Audio for training: frozen front-end, trainable thinker.

Only the pieces that training needs are instantiated: no vision tower and no
speech stack (`init_tts=False`, `generate_audio=False`). The duplex loop itself
is the model's own `MiniCPMODuplex`, so the 1-second unit protocol is unchanged.
"""
from __future__ import annotations

import sys
import types

import torch


_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _resolve_dtype(value: torch.dtype | str) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value in _DTYPES:
        return _DTYPES[value]
    raise ValueError(f"unsupported dtype: {value!r}")


class Engine:
    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        thinker_dtype: torch.dtype | str = torch.float32,
        frontend_dtype: torch.dtype | str = torch.bfloat16,
        attn_implementation: str = "sdpa",
        reference_audio: str = "assets/HT_ref_audio.wav",
        protocol: dict | None = None,
    ):
        from transformers import AutoConfig, AutoModel

        protocol = protocol or {}
        resolved_thinker = _resolve_dtype(thinker_dtype)
        resolved_frontend = _resolve_dtype(frontend_dtype)
        config = AutoConfig.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        config.init_vision = False
        config.init_tts = False
        self.model = AutoModel.from_pretrained(
            model_path,
            config=config,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=resolved_frontend,
            attn_implementation=attn_implementation,
        ).eval()
        self.model = self.model.to(device)
        if resolved_thinker == torch.float32:
            self.model.llm.float()
        self.model.requires_grad_(False)
        # Training never synthesises speech; keep the TTS entry point inert.
        self.model.init_tts = types.MethodType(lambda self, **kwargs: None, self.model)

        module = sys.modules[type(self.model).__module__]
        duplex_cls = getattr(module, "MiniCPMODuplex", None) or getattr(
            module, "RealtimeVenusOmniDuplex"
        )
        self.duplex = duplex_cls.from_existing_model(
            self.model,
            generate_audio=False,
            force_listen_count=int(protocol.get("force_listen_count", 0)),
            sliding_window_mode=str(protocol.get("sliding_window_mode", "off")),
        )

        from .audio_protocol import install

        install(
            self.model,
            self.duplex,
            model_path,
            reference_audio=reference_audio,
            sample_rate=int(protocol.get("sample_rate", 16000)),
            protocol=protocol,
        )

        if next(self.model.llm.parameters()).dtype == torch.float32:
            original_feed = self.duplex.decoder.feed

            def feed(embeds, return_logits=False):
                return original_feed(embeds.float(), return_logits=return_logits)

            self.duplex.decoder.feed = feed

        self.device = device
        self.audio = False
        self.model_path = model_path

    # -- convenience -------------------------------------------------------
    def release_frontend(self) -> None:
        """Move every non-thinker module to host memory.

        Stage 1 and Stage 3 train on captured embeddings, so the audio encoder
        and the speech stack are not needed on the accelerator.
        """
        for name, child in self.model.named_children():
            if name != "llm":
                child.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
