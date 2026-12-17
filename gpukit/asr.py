"""Two independent transcribers.

A: Whisper large-v3 (faster-whisper / CTranslate2), forced to the LID language,
   temperature 0 with no fallback so its confidence numbers are honest.
B: AI4Bharat IndicConformer 600M (Conformer, hybrid CTC + RNNT), 22 Indian languages.
   Both its RNNT and CTC outputs are kept: they share an encoder but decode
   differently, so their disagreement is a cheap per-segment confidence signal.
"""
from __future__ import annotations

import numpy as np

from .utils import log

WHISPER_LANGS = {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "pa", "sa", "sd", "ta", "te", "ur"}
INDIC_LANGS = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or",
               "pa", "sa", "sat", "sd", "ta", "te", "ur"}


class Whisper:
    def __init__(self, cfg: dict, device: str):
        from faster_whisper import WhisperModel
        self.cfg = cfg
        self.model = WhisperModel(cfg["model"], device=device,
                                  compute_type=cfg["compute_type"] if device == "cuda" else "int8")

    def __call__(self, wav: np.ndarray, language: str | None) -> dict:
        lang = language if language in WHISPER_LANGS else None
        segs, info = self.model.transcribe(
            wav, language=lang, beam_size=self.cfg["beam_size"], temperature=self.cfg["temperature"],
            condition_on_previous_text=False, vad_filter=False, without_timestamps=True)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        w = [max(s.end - s.start, 1e-3) for s in segs]

        def wavg(attr):
            return round(float(np.average([getattr(s, attr) for s in segs], weights=w)), 4) if segs else None
        return {
            "whisper_text": text,
            "whisper_language_forced": lang,
            "whisper_detected_language": info.language,
            "whisper_detected_prob": round(float(info.language_probability), 4),
            "whisper_avg_logprob": wavg("avg_logprob"),
            "whisper_compression_ratio": wavg("compression_ratio"),
            "whisper_no_speech_prob": wavg("no_speech_prob"),
            "whisper_n_chunks": len(segs),
        }


class IndicConformer:
    def __init__(self, cfg: dict, device: str):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"], trust_remote_code=True)
        try:
            self.model.to(device)
        except Exception:  # the ONNX wrapper picks its own execution provider
            pass

    def __call__(self, wav: np.ndarray, language: str) -> dict:
        if language not in INDIC_LANGS:
            return {"indic_skipped": f"language {language} not supported"}
        x = self.torch.from_numpy(wav)[None]
        out = {}
        for mode in ("rnnt", "ctc"):
            try:
                t = self.model(x, language, mode)
                out[f"indic_{mode}_text"] = (t[0] if isinstance(t, (list, tuple)) else str(t)).strip()
            except Exception as e:  # keep going; one failure must not lose the run
                log.warning("IndicConformer %s failed: %s", mode, e)
                out[f"indic_{mode}_text"] = None
                out[f"indic_{mode}_error"] = str(e)[:200]
        return out
