# ASR Curation GPU Kit

The GPU half of a pipeline that turns unlabelled, multi-speaker, multilingual
conversational audio into a supervised ASR dataset. This kit runs the neural
models: voice activity detection, diarization, language ID and two independent
transcribers. It returns their raw outputs in one verifiable zip. Validation,
scoring, the accept / review / reject decision and the dataset export run
separately on the data owner's machine.

Background, research and design reasoning: see [RESEARCH.md](RESEARCH.md). Read it first for context. Planned improvements after the baseline run: [ROADMAP.md](ROADMAP.md).

```
audio_pack.zip ──▶ run.py (NVIDIA GPU) ──▶ results_<date>.zip ──▶ check_results.py ──▶ curation stages
```

---

## 1. Prompt (paste this into Claude Code, or follow it by hand)

> You are running a GPU inference kit on this machine. Work in this repository folder.
>
> 1. Check the machine: run `nvidia-smi` and confirm an NVIDIA GPU with at least 8 GB VRAM
>    and a driver that supports CUDA 12.x. Confirm about 20 GB of free disk space.
>    Prefer WSL2 (Ubuntu) on Windows. Native Windows also works, through `run.ps1`.
> 2. Check that `audio_pack/` exists here and contains `sources.jsonl` and an `audio/`
>    folder of `.flac` files. If you only have `audio_pack.zip`, unzip it here.
>    Do not open, copy or upload the audio anywhere else.
> 3. Hugging Face access: the user must have accepted the terms of
>    `pyannote/speaker-diarization-community-1` and `ai4bharat/indic-conformer-600m-multilingual`
>    with their own account, and be logged in (`hf auth login`). Ask them to do this
>    themselves if `python -c "from huggingface_hub import whoami; print(whoami()['name'])"` fails.
>    Never ask for, print or store a token.
> 4. Run `./run.sh` (Linux/WSL) or `.\run.ps1` (Windows). It creates a virtualenv,
>    installs pinned dependencies with CUDA 12.4 wheels, runs a 20-segment smoke test,
>    then the full run. Steps are resumable: if anything stops, fix it and re-run
>    `python run.py --pack audio_pack --out results`. Finished steps are skipped.
> 5. If a step fails, read `results/run.log`. Fix the environment, not the code: wrong
>    CUDA wheel, missing cuDNN, or a gated model not accepted. Then re-run.
>    Do not change thresholds or model names in `models.yaml`.
> 6. When it finishes, run `python check_results.py results_*.zip --pack audio_pack` and
>    show its output. It must end with `OK`.
> 7. Report back in this format:
>    ```
>    GPU: <name, VRAM>     Driver/CUDA: <versions>
>    Total time: <min>     Per step (s): segment / lid / whisper / indic
>    Segments: <total> / <usable>      check_results: OK
>    File to send back: results_<date>.zip (<size> MB)
>    ```
> 8. Clean up after the user confirms they have received the results zip: delete
>    `audio_pack/`, `audio_pack.zip`, `results/` and the model cache folder
>    (`~/.cache/huggingface`, or only the models listed in `models.yaml`).

---

## 2. What runs

| Step | Model | What it produces |
|---|---|---|
| `segment` | Silero VAD + `pyannote/speaker-diarization-community-1` | single-speaker utterances (1–30 s), speaker labels, overlap ratio, noise floor |
| `lid` | `facebook/mms-lid-256` + `speechbrain/lang-id-voxlingua107-ecapa` | language posterior per segment, fused with a per-speaker prior |
| `whisper` | Whisper `large-v3` (faster-whisper, fp16) | transcript forced to the LID language + avg log-prob, compression ratio, no-speech prob |
| `indic` | `ai4bharat/indic-conformer-600m-multilingual` | RNNT and CTC transcripts (22 Indian languages) |

The models run one at a time, and audio is streamed one segment at a time,
so peak GPU memory stays around 5 GB. An 8 GB laptop GPU is enough.

### How audio becomes utterances

- **Mono conversation:** pyannote's *exclusive* diarization assigns every moment to
  one speaker. Silero VAD speech inside each turn is merged, splitting at the
  quietest 100 ms frame whenever a run exceeds 30 s. Segments with more than 10%
  overlapped speech are flagged `overlap` and are not transcribed.
- **Stereo call, split per channel:** one speaker per channel, so no diarization is
  needed. Speech that is more than 10 dB louder on the other channel is crosstalk and is removed.
- **Short clip:** one utterance, trimmed to speech with a 0.15 s pad.
- Pads never reach into a neighbouring speaker's speech. Segments shorter than 1 s are flagged
  `too_short`, and segments of 1–3 s are flagged `short`.

### Why two language-ID models and a prior

Whisper's own language ID labelled Indian-language clips as Korean, Japanese and
Spanish, and wrote Kannada in Tamil script. So the kit restricts the label space
to the 22 scheduled Indian languages plus English, fuses two acoustic models
log-linearly (weights 1.0 and 0.6), and multiplies by the language distribution
of the speaker's own longer turns. A 1.5 s turn then inherits its speaker's
language unless its own evidence is strong. Clips have no prior.

### Why two transcribers

The second transcriber is the main defence against fluent hallucinations. Whisper
can produce confident text that was never spoken, and its own confidence does not
reveal it. A model with a different architecture and different training data does
not repeat the same mistake. The two transcripts are compared downstream.
IndicConformer's RNNT and CTC heads add a third, cheap self-consistency check.

---

## 3. Inputs and outputs

**Input: `audio_pack/`** (built with `prepare_pack.py` on the data owner's machine)
```
audio_pack/
  sources.jsonl     # source_id, audio, kind (conversation|clip), channel, partner_source_id, duration, orig_sr ...
  audio/*.flac      # 16 kHz mono, IDs only in file names
```

**Output: `results_<date>.zip`**
```
results/
  segments.jsonl      # segment_id, source_id, start, end, duration, speaker, overlap_ratio, flags
  sources_info.jsonl  # per source: speech seconds, noise floor, diarization turns, overlap regions
  lid.jsonl           # per-model probabilities, fused language, confidence, margin, top-3, flags
  asr_whisper.jsonl   # text + decoding statistics
  asr_indic.jsonl     # RNNT text, CTC text
  env.json            # GPU, CUDA, package versions, resolved model commit SHAs
  timings.json        # seconds per step, real-time factor, audio-pack hash
  run.log
  SHA256SUMS
```
Every row is keyed by `segment_id` = `<source_id>__<start_ms>_<end_ms>`, which is
deterministic, so re-runs produce the same IDs.

---

## 4. Commands

```bash
# data owner: build the pack
python prepare_pack.py /path/to/raw_audio audio_pack

# GPU machine
./run.sh                                   # or .\run.ps1 on Windows
python run.py --pack audio_pack --out results --only whisper --force   # re-run one step
python run.py --pack audio_pack --out results --limit 20               # smoke test

# data owner: verify what came back
python check_results.py results_<date>.zip --pack audio_pack
```

## 5. Expected cost

About 20–30 minutes of GPU time per 5–6 hours of audio on an RTX 4070 laptop GPU.
These are estimates; `timings.json` records the measured numbers. Model downloads
total about 8 GB on the first run.

## 6. Data handling

- The kit reads only the audio pack and writes only to `results/`.
- It makes no network calls besides downloading model weights from Hugging Face.
- Audio never leaves the machine. Results contain transcripts and numbers, not audio.
- Delete the pack, the results folder and the model cache when done (prompt step 8).

---

Author: Ayush Chougula · MIT License
