# Experiment log

One entry per change: what changed, why, scores, speed impact, decision. One variable at a time.
Everything here was measured on the owner's laptop (RTX 2050, 4 GB dedicated GPU memory).
Small samples are labelled as such.

## 2026-12-18: model speed and fit (measurements, no change made)

**Bot, llama3.2:3b, warm vs cold (one question, `ask.py`)**
- Cold: model load 9.45 s, Ollama total 11.30 s, whole bot call 15.21 s.
- Warm: model load 0.012 s, Ollama total 1.61 s, whole bot call 5.78 s.
- About 4 s per call sits outside Ollama (retrieval and process overhead). Split not measured.
- The 61 s seen in the first Langfuse trace was NOT reproduced. Cause unknown.

**Judge, gemma3:4b**
- Does not fit fully on the GPU: `ollama ps` showed 54% CPU / 46% GPU, 3.5 GB, context 4096.
- Through the API, prompt processing took 0.38 s for 56 tokens and 1.01 s for 920 tokens.
- One `ollama run` call showed 2.1 tokens/s for prompt processing. Not reproduced through the API. Cause unknown.
- First load took 36 s (fresh download), later loads about 9 to 10 s.

## 2026-12-18: judge probe, prompt j1 (7 questions, a smoke test, not proof)

Setup: bot answered one answerable question per paper plus q46 and q48 (unanswerable). Judge scored faithfulness and correctness. 14 judge calls, 0 errors, 0 malformed replies, mean 2.5 s per call (max 3.9 s). This is faster than the earlier estimate of about 5 s per call, so the earlier estimate was too high.

Findings against the rubric:
- q10: the bot refused an answerable question and the judge gave correctness 1.0. Wrong: the answer has none of the key facts. The refusal rule meant for unanswerable questions leaked onto answerable ones.
- q37: correctness 0.5 for an answer that does not give the three steps. Probably too generous, same cause.
- q37: faithfulness 0.0 for an answer that mostly copies a passage. Suspect. Needs the full answer and passages to judge.
- q46: unanswerable question, the bot gave a grounded but irrelevant answer (ARES hardware for a Ragas question). Judge gave faithfulness 1.0, correctness 0.0. The rubric table says a non-refusal on an unanswerable question scores 0 for faithfulness, but the faithfulness definition says "supported by the passages". The two conflict. Open decision for the owner.
- q19 and q28: scores look plausible but the probe printed answers cut off at 350 characters, so they could not be checked fully.

**Change (prompt j1 to j2):** the refusal rule in the correctness prompt is now chosen by plain code from the golden set's `answerable` flag. Answerable: a refusal scores 0. Unanswerable: a clear refusal scores 1, a hedge then guess 0.5, a confident answer 0. The `answerable` argument is required. The probe now prints full answers and the retrieved pages next to the gold page.

**Decision:** keep the custom judge for now. Rerun the probe with j2 on the same 7 questions before trusting it further. RAGAS comparison still to do.
