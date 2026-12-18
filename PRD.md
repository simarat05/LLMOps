# PRD: RAG Quality Gate (LLMOps Project)

**Owner:** Simarat  |  **Status:** Draft v4.3 (answering model changed to Llama 3.2 3B)  |  **Date:** 2026-12-08  |  **Target:** about 2 months; month 1 is the full-time build, month 2 is integration, repeat runs, documentation and polish

## 1. Problem

LLM apps change constantly: a prompt tweak, a model swap or a new chunking setting can make answers better or quietly worse. Most teams check by eyeballing a few examples, which is too small and too subjective to tell a real change from luck, so regressions reach users unnoticed.

**The one question this project answers:** *How do you know your RAG app got better, or worse, after a change?*

## 2. Target user

A developer on a small team shipping a RAG app, who needs to know whether a change helped or hurt before it merges.

## 3. What the product is

1. **The RAG bot.** RAG is a design pattern (retrieve passages, then generate an answer from them), not a model you train. The bot is a Python/FastAPI pipeline that searches ChromaDB for relevant chunks and hands them to an existing small local model, which writes an answer with citations (paper, page) pointing to the source passages.
2. **The ops layer (the real product).** Traces every request, scores the bot automatically against a golden test set, compares old versus new after every change, and blocks merges that reduce quality.

**Domain data:** the five papers already in the repo (original RAG, RAG survey, RAGAS, ARES, LLM-as-judge).

## 4. Scope

### Must-have
- Repeatable ingestion of the five papers with source metadata (section 7)
- RAG bot with verifiable citations (FastAPI + ChromaDB + local answering LLM)
- Tracing with Langfuse (free cloud tier): retrieved chunks, prompt, latency, tokens, errors per request
- Golden test set of about 50 questions, each with an ideal answer and its source passage
- Evaluation: deterministic code checks plus rubric-based LLM judge scoring (section 6)
- Judge validation by hand check, done before the baseline (section 9)
- Run manifest for every evaluation run, and a lightweight experiment log (section 8)
- CI gate with a hard-fail rule, a floor and a no-regression rule (section 10)
- **A/B prompt comparison**: two prompts or models on the same golden set, scores side by side (promoted from nice-to-have)
- Retries and explicit failure handling
- Docker Compose packaging; README with architecture diagram and a real before/after demo

### Optional (only after every must-have works end to end)
- Streamlit dashboard, launched from the terminal and opened via the local link in Chrome
- Hardware profiling test (record peak GPU memory, CPU offload and latency per model). Skipped for now; run it if evaluation runs turn painfully slow

### Stretch (last)
- Integration with the separate **llm-guardrails** project as a layer that checks incoming questions and outgoing answers. **The main project must work fully without it.**

### Out of scope
- Kubernetes, user accounts, fancy front ends
- Response caching (evaluation needs fresh answers, and stale answers would corrupt scores; revisit only if runs become painfully slow, and then key the cache on question + prompt version + model + retrieval settings, with a switch to turn it off for official runs)
- Fallback between model providers (everything runs locally)
- A hosted-model fallback as a requirement

**Cut line:** if time gets tight, drop optional features, never evaluation quality or documentation.

## 5. Model roles and hardware

| Role | Who | Notes |
|---|---|---|
| Answering LLM inside the bot | **Llama 3.2 3B** (4-bit, via Ollama) | Pretrained, not trained by you. Answers from retrieved passages, not memory |
| Judge | **Gemma 3, about 4B** (4-bit, via Ollama) | Different model and family from the bot. **Only scores, never writes answers.** Fallback option: Qwen 3 4B |
| Answer-key drafter | Claude | Writes the golden set; you spot-check a sample against the papers |

- Both models run at **low or zero temperature**, so score changes reflect your changes, not randomness. Some variation remains, which is why thresholds are set after measuring noise (section 10).
- GPU: RTX 2050 with **4 GB dedicated memory**. The roughly 6 GB "shared" figure in Task Manager is borrowed system RAM and does not count. The bot and judge run one after the other (generate all answers first, then score), never together. An 8B judge was ruled out. Partial CPU offload is possible for the judge and would only make runs slower; the model-size numbers are estimates until measured.
- Do not state any model-fit or speed claim in the README without a measurement behind it.

## 6. Evaluation contract

Define each metric before writing judge prompts. One short definition here; the full rubric lives in a separate design note, and **you and the judge grade by the same rubric**.

| Metric | Question it answers | Inputs | Who scores it |
|---|---|---|---|
| **Faithfulness** | Are the claims in the answer supported by the passages the bot was given? | answer, retrieved passages | Judge |
| **Answer correctness** | Does the answer match the answer key on the facts that matter? | answer, answer key | Judge |
| **Retrieval accuracy** | Did the retrieved passages include the one that contains the answer? | retrieved chunks, source passage ID from the golden set | Plain code, no judge |
| **Citation validity** | Does each citation point to a real paper and a real page? | citations, indexed corpus | Plain code, no judge |

Example faithfulness rubric: 1 = every claim supported; 0.5 = most supported but one unsupported or stretched; 0 = claims the passages do not back up, or that contradict them. The three judge/code metrics are not interchangeable: an answer can be correct but unsupported, retrieval can succeed while generation fails, and a citation can be wrong while the answer is right.

**Plain-code checks (never the judge):**
1. Every golden question has a question, an answer key and a source passage.
2. Every citation names a paper in the corpus and a page that exists.
3. Every score is a number in the allowed range.
4. The judge's reply is in the expected format (a garbled reply is an error, not a zero).
5. The run produced exactly one result per question; none silently skipped or failed.

Any failed check stops the run with a clear error. The judge is kept for semantic questions only, such as whether a passage supports a claim.

**Scoring toolkit (decision deferred):** RAGAS can compute the standard metrics, but it uses a judge model underneath and can be finicky with small judges. Test it early; if the 4B judge struggles with its structured outputs, write simple custom judge prompts instead. Either way, the quality gate (scripts, thresholds, CI, reports) is what you build.

## 7. Ingestion and citations

- Read each PDF **page by page** and attach metadata to every chunk: paper ID, short title, page number, chunk ID, chunk index. Do not invent a page or section; record missing metadata explicitly.
- Chunk IDs are **stable** (paper + page + position), so rerunning ingestion overwrites instead of duplicating. Running ingestion twice on unchanged input must give the same collection size.
- **Any change to chunk settings or the embedding model triggers a full wipe and rebuild** of the collection. Record the embedding model and chunk settings with each run.
- Acceptance test for citations: a deliberately wrong paper or page is detected even when the answer text is right.

## 8. Run manifest and experiment log

Every evaluation run saves a small manifest: git commit, prompt version, answering model and settings, judge model and settings, embedding model, chunk size and overlap, top-k, golden set version, evaluation prompt version, timestamp and run ID. Baseline and candidate runs use the same dataset and comparable settings.

Chunk size, overlap, embedding model and top-k are still unsettled. Tune them **one change at a time**, and log each experiment in a simple file: what changed, why, scores, speed impact, decision. This stops tuning by memory or by one lucky score.

## 9. Judge validation (before the baseline)

Order of work: build the bot, write the golden set, set up the judge, **hand-check about 20 answers, fix the judge if it disagrees too often, and only then run the official baseline.**

- The answers come from your bot. Include bad answers too (pick questions where the bot struggles, or create bad answers on purpose by weakening the prompt or adding a false claim) so you can see whether the judge catches them.
- Keep the 20 fixed so later judge-prompt changes can be compared. Report counts (for example 17 of 20 agreed), the kinds of disagreement, and especially any case where the judge gave a high score to an unsupported answer.
- 20 answers is a smoke test, not proof the judge is reliable. Say so in the README.

## 10. CI gate

**Local first, GitHub enforces.** The evaluation runs as a terminal command that exits pass or fail. You run it locally before opening a pull request; GitHub Actions then runs it on every pull request so the gate cannot be skipped and the result is visible on the repo.

**Where the models run:** GitHub's hosted runners cannot reach Ollama on your laptop. **Decided:** a **self-hosted runner on your laptop** runs the small subset (the machine must be on and connected, and the README must say so plainly).
- **Security:** your repo is public, and a self-hosted runner executes pull-request code on your own machine. Never let workflows from forks or outside contributors run on it: set GitHub's setting to require approval for outside contributors' workflows, run the job only for pull requests from branches in your own repo, keep secrets (such as the Langfuse keys) out of fork runs, and consider making the repo private while the runner is registered.
- The full 50-question run happens locally before important releases, with results saved in the repo.

**A change merges only if all of these pass:**
1. **Hard fail:** no fabricated citation (even one blocks the merge, whatever the averages).
2. **Floor:** scores stay above a minimum.
3. **No regression:** scores do not drop more than a margin versus the saved baseline, even if still above the floor.

- Margins use **absolute score points** everywhere (0.90 to 0.88 is a 0.02 drop, not "2%").
- The CI subset is **10-15 hand-picked questions**, fixed and version-controlled: spread across all five papers, mixed difficulty, some retrieval-sensitive, some citation-sensitive, plus any that exposed past failures. It is a smoke test and can miss a regression, which is why the full run exists.
- **Set numbers last:** build, measure the baseline, run the same version several times to measure noise, then set the floor just below baseline and a margin larger than the noise. The 0.80 floor and 2-3% margin used earlier are placeholders.
- **Baseline is a saved file in the repo, updated only deliberately through a reviewed pull request** after a good evaluation run. It is never replaced automatically by a merge.
- **Failure handling:** retry a model call a couple of times with a short pause; if it still fails, mark that question failed and the whole run incomplete. Never average over only the successful questions. Failures appear in logs, traces and the report.

## 11. Success metrics

**Headline (CV):**
- Faithfulness on the golden set (baseline vs final)
- p95 latency
- Estimated cost per 1,000 requests: a **notional price** computed by pricing measured token counts at a hosted model's rates, backed by the real measurements **tokens per answer** and **GPU seconds per request** (reported in the README)

**Supporting (README):** answer correctness, retrieval accuracy, citation validity, median latency, error and retry rate, judge agreement. Not in the PRD headline set for now.

**Reference points:** the RAGAS and ARES papers report scores on their own benchmarks; a no-retrieval run (model answers without the papers) shows what retrieval adds. A poor starting baseline is useful because it gives a bigger before/after story.

## 12. Demo: prove the whole loop

One real story, run through the same pipeline each time, nothing faked or hard-coded:
1. Show the normal version and its scores.
2. Deliberately break something (for example a weakened prompt or bad chunking).
3. Show the worse answer and its trace in Langfuse.
4. Show the evaluation catching it and the CI gate blocking the merge.
5. Fix the cause, rerun, and show quality recover.
6. Put before/after numbers and run configurations side by side in the README. Another person should be able to follow the README and reproduce it.

For prompt changes, show the comparison table (A vs B: faithfulness, correctness, latency, tokens). The value is the proof and the tradeoffs, not the obvious fact that a detailed prompt helps.

**CV bullet shape (problem, action, result):** "LLM app quality regressions went unnoticed after prompt changes, so I built an evaluation pipeline with a golden test set and a CI gate that blocks merges on score drops, raising faithfulness from X to Y." Numbers are placeholders until measured.

## 13. Tech stack

Python, FastAPI, ChromaDB, Langfuse (cloud free tier), Ollama (bot and judge), GitHub Actions (self-hosted runner, confirmed), Docker Compose, RAGAS (candidate scoring toolkit), Streamlit (optional).

## 14. Build order (not a weekly plan)

1. Repo setup: UTF-8 trimmed `requirements.txt`, README stub, branch workflow, PRD committed
2. Repeatable ingestion with metadata; RAG bot with citations and the citation check
3. Langfuse tracing
4. Golden set, rubric, judge, plain-code checks
5. Hand check of about 20 answers; fix the judge
6. Baseline, noise measurement, then floor, margin and baseline file
7. CI gate and local evaluation command
8. A/B prompt comparison
9. Docker Compose, README, real demo, experiment log
10. Optional: Streamlit dashboard, hardware profiling
11. Stretch, last: llm-guardrails integration

Do not start optional work until steps 1-9 work end to end. Month 2 rule: no new model family, vector database or framework unless the current approach is demonstrably blocked.

## 15. Decisions log

| Topic | Decision |
|---|---|
| Domain | Five papers on RAG and LLM evaluation |
| Answering model | Llama 3.2 3B via Ollama (changed from Qwen about 3B on 2026-12-08: already installed and working; Qwen kept as a possible model A/B test later) |
| Judge model | Gemma 3 about 4B via Ollama (different family from Llama; scores only) |
| Ollama timings | Load, prompt-eval, eval and total times recorded per answer; model warmed up before official runs so cold starts never enter latency numbers. Measured 2026-12-08: cold load 11.5 s, warm 0.02 s |
| Temperature | Low or zero for bot and judge |
| Answer key | Drafted by Claude, spot-checked by you |
| Metric definitions (G1) | Accepted; one rubric shared by judge and you |
| Citation check (G2) | Accepted; plain code; one fabricated citation fails the gate |
| Source metadata (G3) | Accepted; page-by-page reading |
| Safe-rerun ingestion (G4) | Accepted; stable IDs; wipe and rebuild on settings change |
| Run manifest (G5) | Accepted |
| Judge validation (G6) | Accepted; before baseline; report counts honestly |
| Plain-code checks (G7) | Accepted |
| CI execution (G8) | Accepted: local first, GitHub enforces; **self-hosted runner on your laptop confirmed**, with the public-repo security rules in section 10 |
| CI subset (G9) | Accepted: fixed, hand-picked 10-15 questions |
| Thresholds (G10) | Accepted: measure noise first, absolute points, hard-fail on bad citation |
| Hardware profiling (G11) | Optional, skipped for now |
| Failure handling (G12) | Accepted: retries, then incomplete run, no silent averaging |
| Baseline trust (G13) | Accepted: baseline file updated only via reviewed PR |
| Demo (G14) | Accepted |
| Experiment log (G15) | Accepted, lightweight |
| Optional-feature gate (G16) | Accepted, **A/B comparison promoted to must-have** |
| Caching, provider fallback | Dropped. Retries kept |
| Cost metric | Notional price headline; tokens and GPU seconds as support |
| Langfuse hosting | Free cloud tier, not self-hosted (self-hosting runs several extra services, too heavy beside two models on a 4 GB GPU). Question and passage text goes to Langfuse's servers, which is fine for public research papers only; never trace private data |
| Dashboard | Streamlit, optional |
| Guardrails | Separate project; optional last-stage integration |

## 16. Still to settle

1. **RAGAS vs custom judge prompts:** test RAGAS with the 4B judge early.
2. Chunk size, overlap, embedding model, top-k: tune with the evaluation, one change at a time.
3. Exact floor and margin: only after the baseline and noise measurement.
4. Golden set generation: Claude drafts, you spot-check about 20 against the papers.

## 17. Flow charts

### 17.1 Simple view

```mermaid
flowchart LR
    A["5 research papers<br/>RAG + LLM evaluation"] --> B["RAG bot<br/>FastAPI + ChromaDB + local LLM<br/>answers with citations"]
    B --> C["Tracing<br/>Langfuse"]
    B --> D["Evaluation<br/>golden set + code checks<br/>+ judge scoring"]
    D --> E{"CI gate<br/>no bad citation, above floor,<br/>no drop vs baseline?"}
    E -- "Yes" --> F["Merge allowed"]
    E -- "No" --> G["Merge blocked"]
    C -. "debug why" .-> G
    D --> H["A/B comparison<br/>prompt A vs B"]
    F --> I["Results: faithfulness,<br/>p95 latency, est. cost"]
```

### 17.2 Detailed view

```mermaid
flowchart TB
    subgraph DATA["1. Ingestion - repeatable"]
        direction LR
        P["5 arXiv papers"] --> PG["Read page by page"] --> CH["Chunk + keep metadata<br/>paper, page, chunk ID"] --> EM["Embed"] --> VS[("ChromaDB<br/>stable chunk IDs")]
    end

    subgraph APP["2. RAG bot - FastAPI"]
        direction LR
        Q["Question"] --> RET["Retrieve<br/>top chunks"] --> PR["Versioned<br/>prompt"] --> LLM["Llama 3.2 3B<br/>temperature low"] --> ANS["Answer +<br/>citations"]
    end

    TR["3. Tracing - Langfuse<br/>chunks, prompt, latency, tokens, errors"]

    subgraph EVAL["4. Evaluation"]
        direction LR
        GS["Golden set ~50 Qs<br/>drafted by Claude,<br/>spot-checked by you"] --> RUN["Run bot on<br/>every question<br/>retries, no silent skips"] --> CODE["Code checks<br/>citation exists, scores in range,<br/>one result per question"] --> JUDGE["Gemma ~4B judge<br/>faithfulness, correctness<br/>rubric-based"] --> SC["Scores + latency<br/>+ run manifest"]
        RET2["Retrieval accuracy<br/>by code"] --> SC
    end

    HC["Hand check ~20 answers<br/>BEFORE baseline<br/>report agreements honestly"]
    BASE["Measure noise, then set floor<br/>and baseline file<br/>updated only by reviewed PR"]

    subgraph CI["5. CI gate - local first, GitHub enforces"]
        direction LR
        PRQ["PR changes prompt,<br/>model or chunking"] --> SUB["Fixed subset<br/>10-15 questions"] --> H1{"Any bad<br/>citation?"}
        H1 -- Yes --> NO["Merge blocked"]
        H1 -- No --> R1{"Above<br/>floor?"}
        R1 -- No --> NO
        R1 -- Yes --> R2{"Drop vs baseline<br/>within margin?<br/>absolute points"}
        R2 -- No --> NO
        R2 -- Yes --> OK["Merge allowed"]
    end

    FULL["Full 50-question run locally<br/>before releases"]

    AB["6. A/B prompt comparison<br/>side-by-side scores, must-have"]

    subgraph SHIP["7. Packaging and proof"]
        direction LR
        DC["Docker Compose"] --> DEMO["Real demo: break prompt,<br/>gate blocks, fix,<br/>numbers recover"] --> CV["README + CV bullet<br/>experiment log"]
    end

    subgraph EXTRA["Optional - only after all must-haves"]
        direction LR
        DASH["Streamlit dashboard"]
        GR["llm-guardrails<br/>integration, last"]
        PROF["Hardware profiling"]
    end

    DATA --> APP
    APP --> TR
    APP --> EVAL
    EVAL --> HC --> BASE --> CI
    EVAL --> FULL
    FULL -.-> BASE
    SC --> AB
    OK --> SHIP
    AB --> SHIP
    NO -.->|"use traces to find the cause"| TR
    SHIP -.-> EXTRA
```
