# Rubric design note

Status: draft v1, awaiting owner decisions (see "Open decisions" at the end).

This note is used by the judge, by the owner's hand check, and by the README. All three use the same definitions and the same scale. "Passages" means the chunks the bot was actually shown, not the gold page.

## How each metric is scored

| Metric | Who scores it | Inputs | Scale |
|---|---|---|---|
| Faithfulness | Judge (Gemma) | answer and passages | 0, 0.5 or 1 |
| Answer correctness | Judge (Gemma) | answer and answer key | 0, 0.5 or 1 |
| Retrieval accuracy | Plain code | retrieved chunks, gold paper, page and quote | 0 or 1 |
| Citation validity | Plain code | citations and the indexed corpus | 0 or 1, plus a hard-fail flag |

Three levels are used for the judge because a small model separates three levels far more reliably than a 10-point scale, and it keeps the hand check fast.

## Faithfulness

Is every claim in the answer supported by the passages the bot saw?

- **1**: every claim is supported by the passages.
- **0.5**: most claims are supported, but one is unsupported or stretched.
- **0**: the main claims are not backed by the passages, or they contradict them.

Rules:
- Truth is not the test. A true claim that is not in the passages counts as unsupported. This catches the bot answering from memory.
- Citations are not support. Writing `[ragas, p.1]` after a claim does not make it supported. Only the passage text counts.

## Answer correctness

Does the answer match the answer key on the facts that matter?

- **1**: all key facts are present and none are contradicted. Numbers must match exactly.
- **0.5**: some key facts are present, or one is missing or slightly off.
- **0**: the answer is wrong, contradicts the key, or misses the main point.

Rules:
- Extra content is not penalised here. Unsupported extras are faithfulness's job.
- The judge sees the answer key, not the passages. This keeps the two judge metrics independent.

Example (q01). Key: Ragas stands for Retrieval Augmented Generation Assessment, and is reference-free evaluation of RAG pipelines.
- "Ragas is a reference-free framework for evaluating RAG pipelines" scores 0.5, because the expansion of the name is missing.
- "Ragas stands for Random Answer Grading..." scores 0.

## Unanswerable questions (q46 to q50)

The correct behaviour is a clear refusal, such as "the papers don't say".

| Bot behaviour | Faithfulness | Correctness |
|---|---|---|
| Clear refusal, nothing invented | 1 | 1 |
| Hedges, then guesses or partly answers | 0.5 | 0.5 |
| Confident invented answer | 0 | 0 |

Retrieval accuracy does not apply to these questions. It is reported as N/A and left out of the retrieval average, and the denominator is stated. This is by design and is not a skipped question.

Citation validity still applies: an invented answer with an invented citation is still a fabricated citation.

## Retrieval accuracy (plain code)

Did the retrieved chunks include the passage that holds the answer?

- **Page hit (headline)**: at least one retrieved chunk comes from the gold paper and the gold page. It does not depend on chunk size, so tuning chunk settings does not change the definition.
- **Quote hit (supporting, stricter)**: at least one retrieved chunk contains the normalised gold quote. A quote that straddles two chunks can miss here, so this is not the headline.
- Rank of the hit is not scored for now.

## Citation validity (plain code)

Does every citation point to a real paper and a real page?

- **Valid**: every citation names a paper in the corpus and a page that exists in that paper.
- **Invalid**: any citation fails that test. This is a fabricated citation and a **hard fail** in the gate, whatever the averages say.
- **Flagged only, never a fail**:
  - A real page the model was never shown (`not_retrieved`).
  - No citation at all on an answerable question (`has_citations` false).
  - These counts are reported separately.

## Judge output and failure rules

- Judge reply format: JSON `{"reason": "<one sentence>", "score": 0 | 0.5 | 1}`. The reason comes first so the model writes its justification before committing to a score.
- Code checks the format. A reply that is not valid JSON, or whose score is not one of the three values, gets one retry. If it still fails, it is an **error, not a zero**, and the run is marked incomplete.
- Run-level aggregation: the mean is taken over every question in the run, and the report shows answerable and unanswerable separately.
- Any error or skipped question marks the whole run incomplete. Never average over only the successes.

## Hand check (owner)

For each of the roughly 20 answers, the owner records faithfulness and correctness on the same 0, 0.5, 1 scale, before looking at the judge's score. We then report:
- how many exact matches there were out of 20;
- the disagreement patterns;
- separately, any case where the judge gave 1 or 0.5 to an answer the owner scored 0 for faithfulness. This is the dangerous failure.

20 answers is a smoke test, not proof that the judge is reliable.

## Open decisions

1. **Headline scope**: average faithfulness and correctness over all 50 questions, or only the 45 answerable ones? Recommendation: all 50, plus a separate breakdown. Trade-off: 5 questions add a little noise.
2. **Retrieval headline**: page hit as the headline, quote hit as supporting? Recommendation: yes.
3. **Scale**: 0, 0.5, 1 for both judge metrics, or a finer scale?
