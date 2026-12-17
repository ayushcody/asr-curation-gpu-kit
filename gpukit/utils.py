from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("gpukit")
SR = 16000


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> int:
    tmp = path.with_suffix(".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)  # atomic: an interrupted step never leaves a partial file
    return n


class AudioCache:
    """Keeps one source's waveform in memory at a time (sources are processed in order)."""

    def __init__(self, pack: Path):
        self.pack = pack
        self._id, self._wav = None, None

    def source(self, row: dict) -> np.ndarray:
        if self._id != row["source_id"]:
            wav, sr = sf.read(str(self.pack / row["audio"]), dtype="float32")
            assert sr == SR and wav.ndim == 1, f"{row['audio']}: expected 16 kHz mono"
            self._id, self._wav = row["source_id"], wav
        return self._wav

    def segment(self, src: dict, start: float, end: float) -> np.ndarray:
        wav = self.source(src)
        return wav[int(round(start * SR)): int(round(end * SR))]


class Timer:
    def __init__(self):
        self.t: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.time()
        yield
        self.t[name] = round(self.t.get(name, 0.0) + time.time() - t0, 2)


def step_done(out: Path, name: str) -> bool:
    return (out / f".{name}.done").exists()


def mark_done(out: Path, name: str) -> None:
    (out / f".{name}.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
