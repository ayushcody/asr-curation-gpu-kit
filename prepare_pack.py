"""Build audio_pack.zip from a folder of raw recordings (run on the data owner's machine).

- decodes any WAV/FLAC/MP3, removes DC offset, resamples to 16 kHz mono FLAC
- splits a stereo file into one source per channel when the channels are uncorrelated
  (call recordings: one speaker per channel); otherwise downmixes
- files longer than 60 s are `conversation`, shorter ones `clip`
- writes sources.jsonl describing every source; file names carry IDs only

Usage: python prepare_pack.py <raw_audio_dir> <out_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

TARGET_SR = 16000
CONVERSATION_MIN_SEC = 60.0
SPLIT_MAX_ABS_CORR = 0.3
MIN_CHANNEL_DBFS = -55.0
EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def dbfs(x: np.ndarray) -> float:
    return 20 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-10))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    step = max(1, len(a) // 2_000_000)
    a, b = a[::step].astype(np.float64), b[::step].astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 1.0


def main(raw_dir: Path, out_dir: Path) -> None:
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in EXT):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        dur = len(data) / sr
        kind = "conversation" if dur >= CONVERSATION_MIN_SEC else "clip"
        chans: list[tuple[int | None, np.ndarray]] = [(None, data.mean(axis=1))]
        c = None
        if data.shape[1] == 2:
            c = corr(data[:, 0], data[:, 1])
            if abs(c) <= SPLIT_MAX_ABS_CORR and min(dbfs(data[:, 0]), dbfs(data[:, 1])) > MIN_CHANNEL_DBFS:
                chans = [(0, data[:, 0]), (1, data[:, 1])]
        ids = [path.stem if ch is None else f"{path.stem}_ch{ch}" for ch, _ in chans]
        for (ch, sig), sid in zip(chans, ids):
            sig = sig - float(sig.mean())
            y = soxr.resample(sig, sr, TARGET_SR, quality="VHQ") if sr != TARGET_SR else sig
            sf.write(str(audio_dir / f"{sid}.flac"), np.clip(y, -1, 1), TARGET_SR, subtype="PCM_16")
            rows.append({
                "source_id": sid, "audio": f"audio/{sid}.flac", "kind": kind, "channel": ch,
                "partner_source_id": next((i for i in ids if i != sid), None),
                "orig_sr": sr, "orig_channels": data.shape[1], "stereo_corr": c,
                "duration": round(len(y) / TARGET_SR, 3),
            })
        print(f"{path.name}: {kind} {data.shape[1]}ch {sr}Hz {dur:.1f}s -> {', '.join(ids)}")

    (out_dir / "sources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    zpath = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # FLAC is already compressed
        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                z.write(f, Path("audio_pack") / f.relative_to(out_dir))
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    print(f"\n{len(rows)} sources, {sum(r['duration'] for r in rows) / 3600:.2f} h -> {zpath}\nsha256 {h}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
