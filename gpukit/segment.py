"""VAD, diarization and utterance cutting.

Three source kinds:
  conversation (mono)  -> pyannote diarization (exclusive turns) x Silero VAD
  conversation channel -> one speaker per channel; crosstalk from the partner channel removed
  clip                 -> one utterance, trimmed to speech with a small pad
"""
from __future__ import annotations

import numpy as np

from .utils import SR, log

Interval = tuple[float, float]


# ----------------------------------------------------------------------------- VAD
class SileroVAD:
    def __init__(self, cfg: dict):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad(onnx=True)  # ONNX: independent of the torch version
        self.cfg = cfg

    def __call__(self, wav: np.ndarray) -> list[Interval]:
        import torch
        from silero_vad import get_speech_timestamps
        ts = get_speech_timestamps(
            torch.from_numpy(wav), self.model, sampling_rate=SR, threshold=self.cfg["threshold"],
            min_speech_duration_ms=self.cfg["min_speech_ms"], min_silence_duration_ms=self.cfg["min_silence_ms"],
            speech_pad_ms=self.cfg["speech_pad_ms"], return_seconds=True)
        return [(float(t["start"]), float(t["end"])) for t in ts]


# ----------------------------------------------------------------------------- diarization
class PyannoteDiarizer:
    def __init__(self, name: str, revision: str | None, device: str):
        import torch
        from pyannote.audio import Pipeline
        kw = {"revision": revision} if revision else {}
        self.pipe = Pipeline.from_pretrained(name, **kw)
        if self.pipe is None:
            raise RuntimeError(f"Could not load {name}: accept its terms on Hugging Face and run `hf auth login`.")
        self.pipe.to(torch.device(device))

    def __call__(self, wav: np.ndarray) -> tuple[list[tuple[float, float, str]], list[Interval]]:
        """Returns (exclusive speaker turns, overlapped-speech regions)."""
        import torch
        out = self.pipe({"waveform": torch.from_numpy(wav)[None], "sample_rate": SR})
        full = getattr(out, "speaker_diarization", out)            # pyannote 4.x | 3.x
        excl = getattr(out, "exclusive_speaker_diarization", None)
        if excl is None:  # 3.x: derive exclusive turns by dropping overlapped regions
            excl = full.extrude(full.get_overlap())
        turns = [(round(s.start, 3), round(s.end, 3), str(spk)) for s, _, spk in excl.itertracks(yield_label=True)]
        overlap = [(round(s.start, 3), round(s.end, 3)) for s in full.get_overlap()]
        return sorted(turns), overlap


# ----------------------------------------------------------------------------- cutting
def intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    out, i, j = [], 0, 0
    a, b = sorted(a), sorted(b)
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def covered(start: float, end: float, regions: list[Interval]) -> float:
    return sum(max(0.0, min(end, e) - max(start, s)) for s, e in regions)


def split_long(piece: Interval, wav: np.ndarray, max_sec: float) -> list[Interval]:
    """Split a speech run longer than max_sec at its quietest 100 ms frame (recursively)."""
    s, e = piece
    if e - s <= max_sec:
        return [piece]
    a, b = int((s + (e - s) * 0.25) * SR), int((s + (e - s) * 0.75) * SR)
    frame = SR // 10
    seg = wav[a:b]
    n = max(1, len(seg) // frame)
    energy = [float(np.mean(seg[k * frame:(k + 1) * frame] ** 2)) for k in range(n)]
    cut = (a + (int(np.argmin(energy)) + 0.5) * frame) / SR
    return split_long((s, cut), wav, max_sec) + split_long((cut, e), wav, max_sec)


def build_segments(pieces: list[tuple[float, float, str]], wav: np.ndarray, duration: float,
                   overlap: list[Interval], cfg: dict) -> list[dict]:
    """pieces: speech intervals already labelled with a speaker, sorted by start."""
    exploded = []
    for s, e, spk in pieces:
        exploded += [(a, b, spk) for a, b in split_long((s, e), wav, cfg["max_sec"])]

    merged: list[list] = []
    for s, e, spk in exploded:
        if merged and merged[-1][2] == spk and s - merged[-1][1] <= cfg["merge_gap_sec"] \
                and e - merged[-1][0] <= cfg["max_sec"]:
            merged[-1][1] = e
        else:
            merged.append([s, e, spk])

    segs = []
    for k, (s, e, spk) in enumerate(merged):
        prev_end = merged[k - 1][1] if k else 0.0
        next_start = merged[k + 1][0] if k + 1 < len(merged) else duration
        ps = max(s - cfg["pad_sec"], (prev_end + s) / 2, 0.0)   # never pad into a neighbour's speech
        pe = min(e + cfg["pad_sec"], (e + next_start) / 2, duration)
        dur = pe - ps
        flags = []
        if dur < cfg["min_sec"]:
            flags.append("too_short")
        elif dur < cfg["short_sec"]:
            flags.append("short")
        ov = covered(ps, pe, overlap) / dur if dur > 0 else 0.0
        if ov > cfg["max_overlap_ratio"]:
            flags.append("overlap")
        segs.append({"start": round(ps, 3), "end": round(pe, 3), "duration": round(dur, 3),
                     "speech_start": round(s, 3), "speech_end": round(e, 3), "speaker": spk,
                     "overlap_ratio": round(ov, 4), "flags": flags})
    return segs


def remove_crosstalk(speech: list[Interval], wav: np.ndarray, partner: np.ndarray, bleed_db: float) -> tuple[list[Interval], int]:
    """Drop speech regions that are much louder on the partner channel (the other speaker leaking in)."""
    keep, dropped = [], 0
    for s, e in speech:
        a, b = int(s * SR), int(e * SR)
        mine = 10 * np.log10(np.mean(wav[a:b] ** 2) + 1e-12)
        theirs = 10 * np.log10(np.mean(partner[a:b] ** 2) + 1e-12)
        if theirs - mine > bleed_db:
            dropped += 1
        else:
            keep.append((s, e))
    return keep, dropped


def noise_floor_dbfs(wav: np.ndarray, speech: list[Interval]) -> float | None:
    """RMS of the non-speech parts: used downstream for a VAD-based SNR estimate."""
    mask = np.ones(len(wav), dtype=bool)
    for s, e in speech:
        mask[int(s * SR):int(e * SR)] = False
    rest = wav[mask]
    if len(rest) < SR // 2:
        return None
    return round(10 * np.log10(np.mean(rest.astype(np.float64) ** 2) + 1e-12), 2)


def segment_source(src: dict, wav: np.ndarray, partner: np.ndarray | None, vad: SileroVAD,
                   diarizer, cfg: dict) -> tuple[list[dict], dict]:
    speech = vad(wav)
    info = {"source_id": src["source_id"], "kind": src["kind"], "speech_sec": round(sum(e - s for s, e in speech), 2),
            "noise_floor_dbfs": noise_floor_dbfs(wav, speech), "turns": [], "overlap": [], "crosstalk_dropped": 0}
    duration = len(wav) / SR
    overlap: list[Interval] = []
    if not speech:
        return [], info

    if src["kind"] == "clip":
        spk = f"{src['source_id']}_spk0"
        s0, e0 = speech[0][0], speech[-1][1]
        pieces = [(s0, e0, spk)]
        clip_cfg = {**cfg, "max_sec": max(cfg["max_sec"], e0 - s0 + 1)}  # a clip stays one utterance
        segs = build_segments(pieces, wav, duration, overlap, clip_cfg)
    elif src.get("channel") is not None:
        if partner is not None:
            speech, info["crosstalk_dropped"] = remove_crosstalk(speech, wav, partner, cfg["bleed_db"])
        spk = f"{src['source_id']}_spk0"
        segs = build_segments([(s, e, spk) for s, e in speech], wav, duration, overlap, cfg)
    else:
        turns, overlap = diarizer(wav)
        info["turns"], info["overlap"] = turns, overlap
        pieces = []
        for spk in sorted({t[2] for t in turns}):
            mine = [(s, e) for s, e, sp in turns if sp == spk]
            pieces += [(s, e, f"{src['source_id']}_{spk}") for s, e in intersect(speech, mine)]
        segs = build_segments(sorted(pieces), wav, duration, overlap, cfg)

    for s in segs:
        s["segment_id"] = f"{src['source_id']}__{int(s['start'] * 1000):08d}_{int(s['end'] * 1000):08d}"
        s["source_id"] = src["source_id"]
        s["kind"] = src["kind"]
    log.info("%s: %d segments (%.0fs speech)", src["source_id"], len(segs), info["speech_sec"])
    return segs, info
