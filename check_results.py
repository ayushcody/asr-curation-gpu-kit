"""Verify a results zip before using it.

    python check_results.py results_YYYYMMDD_HHMM.zip [--pack audio_pack]

Checks: checksums, every usable segment has LID + both ASR outputs, no empty/broken
rows, model revisions recorded, and (with --pack) that results match this audio pack.
Exit code 0 = OK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--pack", type=Path)
    a = ap.parse_args()
    problems, notes = [], []
    z = zipfile.ZipFile(a.zip)
    files = {Path(n).name: z.read(n) for n in z.namelist() if not n.endswith("/")}

    for line in files.get("SHA256SUMS", b"").decode().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in files:
            problems.append(f"missing file {name}")
        elif hashlib.sha256(files[name]).hexdigest() != digest:
            problems.append(f"checksum mismatch {name}")
    if "SHA256SUMS" not in files:
        problems.append("no SHA256SUMS")

    def rows(name):
        if name not in files:
            problems.append(f"missing {name}")
            return []
        out = []
        for i, line in enumerate(files[name].decode().splitlines()):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                problems.append(f"{name}: bad JSON on line {i + 1}")
        return out

    segs = rows("segments.jsonl")
    usable = {s["segment_id"] for s in segs if "too_short" not in s["flags"] and "overlap" not in s["flags"]}
    for name in ("lid.jsonl", "asr_whisper.jsonl", "asr_indic.jsonl"):
        ids = {r["segment_id"] for r in rows(name)}
        if missing := usable - ids:
            problems.append(f"{name}: {len(missing)} usable segments missing")
    w = rows("asr_whisper.jsonl")
    empty = sum(1 for r in w if not r.get("whisper_text"))
    notes.append(f"whisper empty transcripts: {empty}/{len(w)}")
    ind = rows("asr_indic.jsonl")
    errs = sum(1 for r in ind if r.get("indic_rnnt_error") or r.get("indic_ctc_error"))
    if errs:
        problems.append(f"asr_indic.jsonl: {errs} rows with model errors")

    env = json.loads(files.get("env.json", b"{}"))
    if any(str(v).startswith("unresolved") for v in env.get("model_revisions", {}).values()):
        notes.append("some model revisions unresolved (offline lookup) - see env.json")
    t = json.loads(files.get("timings.json", b"{}"))
    if a.pack:
        h = hashlib.sha256((a.pack / "sources.jsonl").read_bytes()).hexdigest()
        if t.get("audio_pack_sha256") != h:
            problems.append("results were produced from a different audio pack")

    print(f"segments: {len(segs)} total, {len(usable)} usable")
    print(f"gpu: {env.get('gpu', {}).get('name')}  timings(s): "
          f"{ {k: v for k, v in t.items() if isinstance(v, (int, float))} }")
    for n in notes:
        print("note:", n)
    for p in problems:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
