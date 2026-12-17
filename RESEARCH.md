# Research and design notes

Background for the kit: what the problem is, what published pipelines do, which
tools were chosen and why, and the starting thresholds. Numbers marked
*starting point* come from published work on other languages and are meant to be
calibrated on a small hand-checked set of segments.

---

## 1. The problem

Several thousand hours of unlabelled, real-world conversational audio:
multiple languages and regional accents, background noise, overlapping speakers,
mixed recording conditions. The goal is a supervised ASR training set made of:

1. single-channel, single-speaker audio segments
2. validated transcripts
3. a language label
4. metadata (duration, sample rate, speaker ID, scores…)
5. confidence-based filtering and human-review flags

The final dataset must be scalable, reproducible, and reliable enough to train
multilingual ASR models.

### Core principle

Never trust a single model. Cheap checks run first, expensive ones later, and every
check produces a signal. Each segment then lands in **accept**, **human review** or
**reject**. With thousands of hours available, aim for **precision**: a wrong
transcript in training data costs more than a good segment thrown away.

---

## 2. Published pipelines this design follows

| Pipeline | What it does | What we take from it |
|---|---|---|
| **NVIDIA Granary** (25→48 languages) | segments, transcribes twice with Whisper-large-v3, verifies LID, filters hallucinations (repeated n-grams, long words, stock phrases, chars/sec, character set), restores punctuation with an LLM; kept ~61% of input | the hallucination rules, LID verification, chars/sec bounds |
| **Emilia-Pipe** | standardize → source separation → pyannote diarization → Silero VAD → 3–30 s utterances → WhisperX → DNSMOS ≥ 3.0 filter; kept ~39% of input | the diarize-then-VAD cutting recipe, 3–30 s length, DNSMOS gate |
| **OWSM v4** (YODAS cleaning) | realigns with a CTC model, filters by LID, then drops the bottom 10% CTC-confidence utterances **per language**; removed ~41% of hours, and without it decoding got stuck repeating tokens | per-language quantile thresholds for alignment confidence |
| **Sommelier** (2026) | Sortformer diarization, separates only overlapped regions, PANNs music filter (0.3), 3-model ROVER, n-gram repetition filter | music detection; separation helps overlaps but doesn't fully recover them |
| **IndicVoices** | maker → checker → super-checker transcription, two-level guidelines (verbatim + standardized), 89 non-speech tags | transcription conventions and the human-review workflow |

---

## 3. Stage by stage: the seven questions

### Q1. Segmenting long multi-speaker recordings

- **Standardize:** 16 kHz mono, DC removed. Keep the original sample rate, channel count
  and bit depth as metadata. Flag 8 kHz telephone audio, because narrowband codecs measurably hurt ASR.
- **Stereo calls:** when the two channels are uncorrelated and both carry signal, it's one
  speaker per channel. Split them, so no diarization is needed, and remove crosstalk (speech much louder
  on the other channel).
- **Diarization:** `pyannote/speaker-diarization-community-1`. It has lower DER than pyannote 3.1 on
  AMI (17.0 vs 18.8), CALLHOME (26.7 vs 28.5), DIHARD3 (20.2 vs 21.4) and AliMeeting (20.3 vs 24.5), and it handles
  any number of speakers. Its *exclusive* output gives each moment to one speaker.
  NVIDIA Sortformer is a good alternative but supports at most 4 speakers.
- **VAD:** Silero, the de-facto choice in Emilia and Granary. In one 2026 noisy-audio study it scored
  MCC 0.72 against WebRTC's 0.41.
- **Cutting:** merge same-speaker speech within a turn, and split at the quietest point when a segment would
  exceed 30 s (Whisper's window). Pad edges about 0.15 s, never into a neighbour's speech.
  Under 1 s → drop; 1–3 s → keep but flag.
- **Overlap:** drop or flag segments with more than about 10% overlapped speech. Separation adds insertion
  errors on clean speech, and no study shows separated audio is worth keeping for ASR training.

### Q2. Language ID, including short turns

Acoustic LID degrades sharply below about 3 s, and close pairs (Hindi/Urdu, Marathi/Hindi,
Assamese/Bengali) are the hardest. Whisper's built-in LID was unreliable on Indian
speech in our checks: it chose Korean, Japanese, Spanish or Tagalog for Indian clips, and wrote
Kannada in Tamil script and Gujarati or Bengali in Devanagari. Three layers fix this:

1. **Restrict the label space** to the 22 scheduled Indian languages + English.
2. **Two acoustic models, fused:** MMS-LID-256 (Meta) and VoxLingua107 ECAPA (SpeechBrain), log-linear
   with weights 1.0 / 0.6. MMS-LID is CC-BY-NC, so swap it for a commercial use.
3. **Speaker prior:** combine the speaker's longer turns into a language distribution and
   multiply it in, so a 1.5 s turn inherits its speaker's language unless its own evidence is strong.
   Clips have no prior.

Downstream, a **text check** (script of the transcript vs the expected script, or text LID such as
IndicLID) catches the rest. Low-confidence and code-mixed segments go to review, never a
forced label. Calibration matters: Indic-specific LID models such as Anuvani-LID (2026)
report strong 1-second accuracy and low calibration error.

### Q3. Generating transcripts

At least **two models with different architectures and training data**, each told the language:

- **Whisper large-v3:** strong general multilingual model. Run at temperature 0 with no fallback so
  its confidence numbers stay honest.
- **AI4Bharat IndicConformer 600M:** hybrid CTC + RNNT, 22 Indian languages, MIT licence.
  The CTC head also gives alignment scores.
- *Upgrades:* Indic-Transcribe-core (1.2B, Canary-based, 25 languages, handles code-mixing),
  Meta Omnilingual ASR (1,600+ languages, takes a language and script hint).

Keep the raw output and a normalized version (Unicode NFC, nukta and ZWJ/ZWNJ handling, digits,
punctuation stripped for comparison). Use **one script per language**. Transcripts in the wrong script are
rejected, not transliterated.

### Q4 and Q5. Is a transcript good enough? Catching wrong or invented text

Cheapest first:

| Check | Catches | Starting point |
|---|---|---|
| Whisper decode stats | loops, low-confidence garbage, silence | compression ratio ≤ 2.4, avg log-prob ≥ −1.0, no-speech prob < 0.6 |
| Word diversity (Granary) | repetition loops | unique words ÷ total > 0.4 |
| Longest word | gibberish tokens | Granary uses 25 chars; raise to ~40 for agglutinative Indic languages |
| Stock-phrase list, per language | silence hallucinations ("thanks for watching") | exact match, mined from your own outputs |
| Script purity | wrong script, junk characters | ≥ 90% of letters in the expected script |
| Characters per second | truncated or invented text | absolute bounds + per-language robust z-score (MAD) |
| **Cross-model CER** | fluent hallucinations that decode stats miss | accept ≤ ~15%, review 15–40%, reject > 40% |
| **CTC alignment score** | text that isn't in the audio, truncation | drop the bottom ~10% per language (OWSM) |
| Text LID vs acoustic LID | wrong language, wrong script | must be compatible |

Why cross-model agreement matters most:
- Whisper-large-v3 emits words on about 62% of pure room-noise clips.
- Its hallucinations are fluent, so its own confidence misses them.
- Comparing against a second model detected bad labels far better than model confidence did (AUC 0.82 vs 0.68 in uDistil-Whisper).
- Normalize and transliterate both transcripts to one script before comparing, or code-mixed text looks like disagreement.

### Q6. When validation signals disagree

**Hard vetoes** (any one means reject): no speech, a hallucination pattern, wrong script, too much overlap,
bottom alignment quantile. Then a **combined score**: a small logistic regression trained on a
hand-checked set gives a calibrated probability, split into accept / review / reject bands.

| Conflict | Likely meaning | Action |
|---|---|---|
| Models agree, alignment weak | boundary clips a word | re-cut with more padding, re-score; else review |
| Whisper confident, disagrees with the CTC model | classic Whisper hallucination | review; don't trust the confidence |
| Acoustic LID ≠ text LID | code-mixed speech or wrong LID | re-transcribe with the speaker's language; agree → accept + `code_mixed`; else review |
| Short turn, uncertain language | not enough audio | inherit the speaker prior |
| Clean audio, models disagree | hard accent or vocabulary | review; the most valuable segments to fix by hand |

A veto beats a score. When in doubt, review rather than accept.

### Q7. Metadata kept per segment

- **Identity and provenance:** `segment_id` (`<source>__<start_ms>_<end_ms>`, deterministic), source file and
  checksum, channel, start/end, duration, sample rate, original sample rate and channels, pipeline version, config hash,
  every model name with its pinned revision.
- **Speaker:** a local ID within the recording, plus a global cluster across recordings. Splits are assigned **by speaker** so
  no voice appears in both train and test.
- **Language:** label, confidence, margin, top-3, whether the prior was used, whether the models agreed, `code_mixed`, script.
- **Transcripts:** raw and normalized text from every model, plus the chosen one and why.
- **Scores:** DNSMOS, SNR (from VAD), clipping, overlap ratio, decode stats, chars/sec, cross-model CER, CTC score.
- **Decision:** status, reject reasons, review reason, combined probability, split.

---

## 4. Scale and reproducibility

- **Stages:** each stage reads one manifest and writes another, cached by the hash of its config and input,
  and resumable. NVIDIA NeMo-speech-data-processor (the Granary recipe) and NeMo Curator use the same pattern at scale.
- **Storage:** JSONL or Parquet metadata, FLAC audio. For training, Lhotse Shar shards (tar + CutSet), which
  stream sequentially and are checkpointable.
- **Reproducibility:** pinned model revisions and package versions, temperature-0 decoding, fixed seeds,
  data versioning (DVC), checksums on every hand-off.
- **Compute:** GPU memory holds one model plus one batch, never the whole corpus. Peak is about 5 GB, so
  an 8 GB GPU is enough. Transcription dominates the cost. Rough throughput is 15–45× real time per GPU per ASR model,
  or about 70–200 GPU-hours per model for 3,000 hours of audio. These are estimates; measure on your hardware.
  For thousands of hours, shard the sources across GPUs.

## 5. Proving the filter works

1. Build a **hand-transcribed gold set**: about 300–500 segments per language for production, 50–100 for a first pass.
2. Report **precision and recall of the accept decision** and the **CER/WER of the accepted set** against the gold set.
   Report CER as well as WER for Indian languages.
3. Show a **funnel**: hours surviving each stage, per language.
4. Run a **random audit of auto-accepted segments** to measure how often errors slip through.
5. Optional: fine-tune a small ASR model on raw vs filtered data and show that the filtered data wins.

## 6. Known limitations

- Thresholds start from English or European numbers until calibrated.
- IndicConformer has no English, so English segments rely on one strong transcriber.
- Forcing one language per segment makes code-mixed speech look like an error. Flag it, don't reject it.
- Two general multilingual models can share mistakes; an Indian-specific model is the stronger second opinion.

---

## Sources

- Granary: https://arxiv.org/html/2505.13404v2 ·
  hallucination rules: https://github.com/NVIDIA/NeMo-speech-data-processor ·
  Granary v2: https://huggingface.co/datasets/nvidia/granary-v2
- Emilia-Pipe: https://arxiv.org/pdf/2501.15907
- OWSM v4: https://arxiv.org/html/2506.00338
- Sommelier: https://arxiv.org/pdf/2603.25750
- How to Reduce Whisper Hallucination: https://arxiv.org/abs/2609.32560
- Careless Whisper: https://arxiv.org/abs/2402.08021
- Distil-Whisper: https://arxiv.org/html/2311.00430 · uDistil-Whisper: https://arxiv.org/html/2407.01257v1
- Multi-model CER filtering: https://arxiv.org/html/2506.03681v1 · NoRefER: https://arxiv.org/html/2306.12577v1
- pyannote community-1: https://huggingface.co/pyannote/speaker-diarization-community-1
- Anuvani-LID: https://arxiv.org/abs/2610.20263 · Indic LID study: https://arxiv.org/abs/2606.09317
- VoxLingua107 ECAPA: https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa · MMS-LID: https://huggingface.co/facebook/mms-lid-256
- IndicLID: https://arxiv.org/abs/2305.15814 · IndicVoices: https://arxiv.org/html/2403.01926v1
- IndicConformer: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual ·
  Indic-Transcribe-core: https://huggingface.co/bodhan-ai/indic-transcribe-core
- Omnilingual ASR: https://arxiv.org/abs/2511.09690 · Indic ASR factors: https://arxiv.org/abs/2606.09335 · VAANI: https://arxiv.org/abs/2603.28714
- NeMo Curator WER filtering: https://docs.nvidia.com/nemo/curator/main/curate-audio/process-data/quality-assessment/wer-filtering
- Lhotse / NeMo dataloaders: https://docs.nvidia.com/nemo/speech/latest/dataloaders.html · DVC: https://dvc.org/doc/user-guide/pipelines/defining-pipelines
