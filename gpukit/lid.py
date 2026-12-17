"""Spoken language ID with two acoustic models, restricted to a candidate language set,
then smoothed with a per-speaker prior (short turns inherit their speaker's language)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .utils import SR

# ISO 639-3 (MMS) -> ISO 639-1/-3 codes used everywhere else in the kit
ISO3 = {"asm": "as", "ben": "bn", "brx": "brx", "doi": "doi", "eng": "en", "guj": "gu", "hin": "hi",
        "kan": "kn", "kok": "kok", "gom": "kok", "kas": "ks", "mai": "mai", "mal": "ml", "mni": "mni",
        "mar": "mr", "nep": "ne", "npi": "ne", "ory": "or", "pan": "pa", "san": "sa", "sat": "sat",
        "snd": "sd", "tam": "ta", "tel": "te", "urd": "ur"}


def _normalize(p: dict[str, float], langs: list[str]) -> dict[str, float]:
    eps = 1e-6
    q = {lang: p.get(lang, 0.0) + eps for lang in langs}
    z = sum(q.values())
    return {k: v / z for k, v in q.items()}


class MMSLID:
    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.device = device
        self.labels = self.model.config.id2label
        self.torch = torch

    def __call__(self, wav: np.ndarray) -> dict[str, float]:
        x = self.fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        if self.device == "cuda":
            x = x.half()
        with self.torch.inference_mode():
            p = self.model(x).logits.float().softmax(-1)[0].cpu().numpy()
        out: dict[str, float] = defaultdict(float)
        for i, v in enumerate(p):
            code = ISO3.get(self.labels[i])
            if code:
                out[code] += float(v)
        return out


class VoxLingua:
    def __init__(self, name: str, device: str, savedir: str):
        from speechbrain.inference.classifiers import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        self.clf = EncoderClassifier.from_hparams(source=name, savedir=savedir, run_opts={"device": device},
                                                  local_strategy=LocalStrategy.COPY)  # no symlinks (Windows)
        self.labels = [self.clf.hparams.label_encoder.ind2lab[i].split(":")[0].strip()
                       for i in range(len(self.clf.hparams.label_encoder.ind2lab))]
        import torch
        self.torch = torch

    def __call__(self, wav: np.ndarray) -> dict[str, float]:
        with self.torch.inference_mode():
            logp = self.clf.classify_batch(self.torch.from_numpy(wav)[None])[0][0]
        p = logp.exp().cpu().numpy()
        return {lab: float(v) for lab, v in zip(self.labels, p)}


def combine(segments: list[dict], langs: list[str], weights: dict[str, float], prior_cfg: dict,
            min_conf: float) -> None:
    """Adds lid_* fields in place. Per model: renormalize over `langs`; fuse log-linearly;
    then multiply by the speaker prior built from the speaker's longer segments."""
    for s in segments:
        logp = {lang: 0.0 for lang in langs}
        for m, w in weights.items():
            if s.get(f"lid_{m}"):
                q = _normalize(s[f"lid_{m}"], langs)
                for lang in langs:
                    logp[lang] += w * math.log(q[lang])
        s["_logp"] = logp

    prior: dict[str, dict[str, float]] = {}
    by_spk = defaultdict(list)
    for s in segments:
        if s["kind"] != "clip" and s["duration"] >= prior_cfg["min_sec_for_prior"]:
            by_spk[s["speaker"]].append(s)
    for spk, ss in by_spk.items():
        acc = {lang: 0.0 for lang in langs}
        for s in ss:
            post = _softmax(s["_logp"])
            for lang in langs:
                acc[lang] += s["duration"] * post[lang]
        z = sum(acc.values())
        prior[spk] = {k: v / z for k, v in acc.items()}

    for s in segments:
        own = _softmax(s.pop("_logp"))
        pr = prior.get(s["speaker"])
        if pr and prior_cfg["weight"] > 0:
            fused = {lang: math.log(own[lang]) + prior_cfg["weight"] * math.log(pr[lang] + 1e-6) for lang in langs}
            post = _softmax(fused)
        else:
            post = own
        top = sorted(post.items(), key=lambda kv: -kv[1])[:3]
        s["lid_language"] = top[0][0]
        s["lid_confidence"] = round(top[0][1], 4)
        s["lid_margin"] = round(top[0][1] - top[1][1], 4)
        s["lid_top3"] = [[k, round(v, 4)] for k, v in top]
        s["lid_own_top"] = max(own, key=own.get)
        s["lid_used_prior"] = bool(pr)
        s["lid_models_agree"] = len({max(_normalize(s[f"lid_{m}"], langs).items(), key=lambda kv: kv[1])[0]
                                     for m in weights if s.get(f"lid_{m}")}) == 1
        s["lid_uncertain"] = top[0][1] < min_conf


def _softmax(logp: dict[str, float]) -> dict[str, float]:
    m = max(logp.values())
    e = {k: math.exp(v - m) for k, v in logp.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}
