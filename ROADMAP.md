# Roadmap: improvements after the baseline run

The order matters: finish one complete baseline run first, record its numbers, then
add improvements one at a time and measure each against the baseline. Stages are
cached, so an improvement only re-runs the stage it touches and those after it.

---

## Phase 0: record the baseline (no code changes)

Save these from the first complete run. Every later improvement is reported against them.

- hours in → hours accepted / review / rejected, per language
- segments per stage (the funnel)
- time per stage and real-time factor
- reject reasons and how often each fired

---

## Already in the design

**1. Speaker prior for language ID on short turns**
A 1.5 s "haan, okay" is nearly impossible to identify alone, so it inherits the language of
the same speaker's longer turns. *Why:* short turns are where language ID fails.

**2. Model disagreement as the confidence signal**
Agreement between two different transcribers is trusted over either model's own confidence.
*Why:* Whisper is confidently wrong when it hallucinates.

---

## Phase 1: high value, low effort

**3. Salvage instead of reject.**
When two models agree on most of a segment but differ in one part, cut out the
disagreeing part with word timestamps and keep the rest.
*Why:* raises yield without lowering quality. *Metric:* accepted hours before vs after. *Re-runs:* validate → export.

**4. Cheap checks before expensive ones.**
Reject silence, music, overlap and very low-quality audio **before** transcription.
*Why:* anything a 1 ms check can reject never reaches a 1 s GPU model. *Metric:* GPU seconds saved.

**5. Length-bucketed batching.**
Sort segments by duration before batching (with fp16 or int8) so the GPU does not compute padding.
*Why:* commonly about 1.5–2× faster transcription for free. *Metric:* transcription time before vs after. *Re-runs:* transcription.

**6. Automatic hallucination-phrase mining.**
A sentence that appears word-for-word across many **unrelated** speakers and recordings is
almost certainly invented by the model. Mine these per language and add them to the reject list.
*Why:* real speech does not repeat across strangers, so the blacklist comes from the data itself.
*Metric:* phrases found, segments caught. *Re-runs:* validate → export.

**7. Speaker-disjoint train/dev/test splits.**
Cluster voice embeddings across recordings so one person never appears in two splits.
*Why:* otherwise test scores are inflated because the model has already heard the voice.

---

## Phase 2: needs a small hand-checked set

**8. Threshold with a statistical accuracy guarantee (conformal calibration).**
Hand-check about 50–100 segments, then choose the accept threshold so that, at a stated
confidence, at most X% of accepted segments are wrong.
*Why:* turns "a chosen threshold" into "a measured error ceiling".
*Metric:* precision of the accept decision, CER of accepted segments vs the hand-checked text. *Re-runs:* decide → export.

---

## Phase 3: designed next steps

**9. Active-learning review queue.**
Rank review segments by value: clean audio where the models disagree comes first, since hard accents and
vocabulary teach the model most. *Why:* human time is the most expensive resource.

**10. Self-improvement loop (noisy-student training).**
Fine-tune the Indian-language model on accepted segments, re-transcribe the review band, repeat.
*Why:* clean data trains a better labeller, which cleans more data.

**11. Code-mixed speech as a label, not an error.**
Detect the language per word, keep English words in Latin script, and tag segments `code_mixed`
instead of rejecting them. *Why:* mixing languages mid-sentence is normal speech.

---

## Schedule

| Phase | Work | Re-runs | Effort |
|---|---|---|---|
| 0 | Record baseline numbers | nothing | ~10 min |
| 1 | 6 phrase mining, 3 salvage | validate → export | ~2–3 h |
| 1 | 5 length batching, 4 cheap checks first | transcription | ~1–2 h |
| 1 | 7 speaker-disjoint splits | export | ~1 h |
| 2 | Hand-check ~50 segments, then 8 calibrated threshold | decide → export | ~2–3 h |
| 3 | Document 9, 10, 11 as next steps | none | ~1 h |

Report every improvement as a before-and-after row against Phase 0. If time is short, a
complete baseline with honest numbers beats a half-finished optimization.
