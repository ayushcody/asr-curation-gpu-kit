"""Run the GPU half of the ASR curation pipeline on an audio pack.

    python run.py --pack audio_pack --out results [--only diarize,lid,whisper,indic] [--limit N]

Steps (each resumable; a finished step is skipped on re-run):
  1. segment  Silero VAD + pyannote diarization -> segments.jsonl, sources_info.jsonl
  2. lid      MMS-LID-256 + VoxLingua107, speaker prior -> lid.jsonl
  3. whisper  Whisper large-v3 forced to the LID language -> asr_whisper.jsonl
  4. indic    IndicConformer RNNT + CTC -> asr_indic.jsonl
Then writes env.json, timings.json, SHA256SUMS and results.zip.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import platform
import sys
import time
import zipfile
from pathlib import Path

import yaml

from gpukit.utils import AudioCache, Timer, log, mark_done, read_jsonl, step_done, write_jsonl

STEPS = ["segment", "lid", "whisper", "indic"]


def device_of(pref: str) -> str:
    import torch
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    log.warning("No CUDA GPU found: running on CPU will be very slow.")
    return "cpu"


def free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def step_segment(cfg, pack, out, dev, sources, limit):
    from gpukit.segment import PyannoteDiarizer, SileroVAD, segment_source
    vad = SileroVAD(cfg["vad"])
    needs_diar = any(s["kind"] == "conversation" and s.get("channel") is None for s in sources)
    diar = PyannoteDiarizer(cfg["diarization"]["model"], cfg["diarization"]["revision"], dev) if needs_diar else None
    cache, partner_cache = AudioCache(pack), AudioCache(pack)
    by_id = {s["source_id"]: s for s in sources}
    segs, infos = [], []
    for src in sources:
        wav = cache.source(src)
        partner = partner_cache.source(by_id[src["partner_source_id"]]) if src.get("partner_source_id") else None
        ss, info = segment_source(src, wav, partner, vad, diar, cfg["segmentation"])
        segs += ss
        infos.append(info)
    write_jsonl(out / "sources_info.jsonl", infos)
    if limit:
        segs = segs[:limit]
    write_jsonl(out / "segments.jsonl", segs)
    del diar
    free_gpu()


def usable(segs):
    return [s for s in segs if "too_short" not in s["flags"] and "overlap" not in s["flags"]]


def step_lid(cfg, pack, out, dev, sources):
    from gpukit.lid import MMSLID, VoxLingua, combine
    segs = read_jsonl(out / "segments.jsonl")
    by_id = {s["source_id"]: s for s in sources}
    cache = AudioCache(pack)
    models = {}
    mcfg = cfg["lid"]["models"]
    models["mms"] = MMSLID(mcfg["mms"]["name"], dev)
    models["voxlingua"] = VoxLingua(mcfg["voxlingua"]["name"], dev, str(out.parent / ".cache" / "voxlingua"))
    todo = usable(segs)
    for i, s in enumerate(todo):
        wav = cache.segment(by_id[s["source_id"]], s["start"], s["end"])
        for name, m in models.items():
            p = m(wav)
            s[f"lid_{name}"] = {k: round(v, 5) for k, v in p.items() if v >= 1e-4}
        if i % 100 == 0:
            log.info("lid %d/%d", i, len(todo))
    combine(todo, cfg["lid"]["languages"], {k: v["weight"] for k, v in mcfg.items()},
            cfg["lid"]["prior"], cfg["lid"]["min_confidence"])
    keep = ("segment_id", "lid_mms", "lid_voxlingua", "lid_language", "lid_confidence", "lid_margin", "lid_top3",
            "lid_own_top", "lid_used_prior", "lid_models_agree", "lid_uncertain")
    write_jsonl(out / "lid.jsonl", ({k: s[k] for k in keep if k in s} for s in todo))
    del models
    free_gpu()


def step_asr(kind, cfg, pack, out, dev, sources):
    from gpukit.asr import IndicConformer, Whisper
    segs = {s["segment_id"]: s for s in read_jsonl(out / "segments.jsonl")}
    lid = read_jsonl(out / "lid.jsonl")
    by_id = {s["source_id"]: s for s in sources}
    cache = AudioCache(pack)
    model = Whisper(cfg["whisper"], dev) if kind == "whisper" else IndicConformer(cfg["indic"], dev)
    rows = []
    t0 = time.time()
    for i, l in enumerate(lid):
        s = segs[l["segment_id"]]
        wav = cache.segment(by_id[s["source_id"]], s["start"], s["end"])
        t = time.time()
        r = model(wav, l["lid_language"])
        rows.append({"segment_id": s["segment_id"], "language": l["lid_language"], **r,
                     f"{kind}_seconds": round(time.time() - t, 3)})
        if i % 100 == 0:
            log.info("%s %d/%d (%.0fs)", kind, i, len(lid), time.time() - t0)
    write_jsonl(out / f"asr_{kind}.jsonl", rows)
    del model
    free_gpu()


def env_info(cfg, dev) -> dict:
    import importlib
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "device": dev, "packages": {}}
    for m in ["torch", "faster_whisper", "ctranslate2", "pyannote.audio", "speechbrain", "transformers",
              "onnxruntime", "silero_vad"]:
        try:
            info["packages"][m] = importlib.import_module(m).__version__
        except Exception:
            info["packages"][m] = None
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 1),
                           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                           "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    except Exception:
        pass
    revs = {}
    try:
        from huggingface_hub import model_info
        for repo in [cfg["diarization"]["model"], cfg["lid"]["models"]["mms"]["name"],
                     cfg["lid"]["models"]["voxlingua"]["name"], f"Systran/faster-whisper-{cfg['whisper']['model']}",
                     cfg["indic"]["model"]]:
            try:
                revs[repo] = model_info(repo).sha
            except Exception as e:
                revs[repo] = f"unresolved: {type(e).__name__}"
    except Exception:
        pass
    info["model_revisions"] = revs
    return info


def finalize(out: Path, cfg, dev, timer: Timer, pack_hash: str, n_audio_sec: float):
    (out / "env.json").write_text(json.dumps(env_info(cfg, dev), indent=2))
    t = dict(timer.t)
    t["audio_hours"] = round(n_audio_sec / 3600, 3)
    t["real_time_factor"] = {k: round(v / n_audio_sec, 5) for k, v in timer.t.items()} if n_audio_sec else {}
    t["audio_pack_sha256"] = pack_hash
    (out / "timings.json").write_text(json.dumps(t, indent=2))
    files = sorted(p for p in out.iterdir() if p.is_file() and p.suffix in {".jsonl", ".json", ".log"})
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    (out / "SHA256SUMS").write_text(sums)
    zpath = out.parent / f"results_{time.strftime('%Y%m%d_%H%M')}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [out / "SHA256SUMS"]:
            z.write(p, Path("results") / p.name)
    log.info("DONE -> %s", zpath)
    return zpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="audio_pack", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--config", default="models.yaml", type=Path)
    ap.add_argument("--only", default=",".join(STEPS), help="comma list of steps")
    ap.add_argument("--limit", type=int, default=0, help="only the first N segments (smoke test)")
    ap.add_argument("--force", action="store_true", help="re-run steps already done")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(a.out / "run.log", encoding="utf-8")])
    cfg = yaml.safe_load(a.config.read_text())
    dev = device_of(cfg["device"])
    sources = read_jsonl(a.pack / "sources.jsonl")
    pack_hash = hashlib.sha256((a.pack / "sources.jsonl").read_bytes()).hexdigest()
    audio_sec = sum(s["duration"] for s in sources)
    log.info("device=%s sources=%d audio=%.2fh", dev, len(sources), audio_sec / 3600)

    timer = Timer()
    if (a.out / "timings_partial.json").exists():
        timer.t.update(json.loads((a.out / "timings_partial.json").read_text()))
    for step in [s for s in STEPS if s in a.only.split(",")]:
        if step_done(a.out, step) and not a.force:
            log.info("[%s] already done, skipping", step)
            continue
        log.info("[%s] start", step)
        with timer(step):
            if step == "segment":
                step_segment(cfg, a.pack, a.out, dev, sources, a.limit)
            elif step == "lid":
                step_lid(cfg, a.pack, a.out, dev, sources)
            else:
                step_asr(step, cfg, a.pack, a.out, dev, sources)
        mark_done(a.out, step)
        (a.out / "timings_partial.json").write_text(json.dumps(timer.t))
        log.info("[%s] done in %.0fs", step, timer.t[step])
    finalize(a.out, cfg, dev, timer, pack_hash, audio_sec)


if __name__ == "__main__":
    main()
