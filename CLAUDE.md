# CLAUDE.md

Project: **RAG Quality Gate** (LLMOps portfolio project). Full spec is in `PRD.md`; read it before making design decisions. This file holds the rules to follow while building.

## What this project is

A RAG bot over five research papers (RAG, RAG survey, RAGAS, ARES, LLM-as-judge) plus an ops layer that traces every request, scores the bot on a golden test set, compares versions, and blocks merges that lower quality. The one question it answers: *how do you know your RAG app got better or worse after a change?*

The ops layer is the product. The bot is the thing being tested.

## Stack (do not swap without a concrete blocking reason)

Python, FastAPI, ChromaDB, Ollama, Langfuse (free cloud tier, not self-hosted), GitHub Actions on a self-hosted runner, Docker Compose. RAGAS is a candidate scoring toolkit, to be tested with the small judge; fall back to simple custom judge prompts if it struggles. Streamlit is optional.

No LangChain or similar orchestration framework. Write retrieval and prompting directly.

## Models and hardware

- Answering bot: Qwen about 3B via Ollama. Judge: Gemma 3 about 4B via Ollama. Different model families on purpose. The judge only scores; it never writes answers.
- Both run at low or zero temperature.
- GPU is an RTX 2050 with **4 GB dedicated memory**. Shared GPU memory is just system RAM and does not count. Run the bot and judge one after the other, never together.
- Never claim a model fits or is fast without a measurement.

## Hard rules

1. **Never fake results.** No hard-coded scores, no faked CI outcomes, no invented benchmark numbers. The broken demo version and the fixed version run through the same pipeline.
2. **Never let failures inflate scores.** A failed or skipped question marks the run incomplete. Do not average over only the successes.
3. **Use plain code for anything code can check:** citation paper and page exist, scores are numbers in range, judge output is well-formed, exactly one result per question, golden items are complete. Use the judge only for semantic questions.
4. **A fabricated citation is a hard fail** in the gate, whatever the averages say.
5. **Do not invent metadata.** If a page number or section cannot be found, record it as missing.
6. **Scores and margins use absolute points** (0.90 to 0.88 is a 0.02 drop), never percentages.
7. **No threshold numbers until measured.** Floor and margin are set after the baseline and a noise measurement. 0.80 and 2-3% in earlier notes are placeholders.
8. **The baseline is a file in the repo, changed only by a reviewed pull request.** Never auto-update it on merge.
9. **No response caching.** Retries are in; provider fallback is out.
10. **Change one variable at a time** when tuning (chunk size, overlap, embedding model, top-k, prompt), and log each experiment in the experiment log.
11. **Optional work waits.** Do not start the Streamlit dashboard, hardware profiling or llm-guardrails integration until every must-have works end to end. The main project must work without guardrails.

## Ingestion rules

- Read PDFs page by page; every chunk carries paper ID, title, page, chunk ID and index.
- Chunk IDs are stable, so rerunning ingestion never duplicates chunks.
- Changing chunk settings or the embedding model means wipe and rebuild the collection.
- Record the embedding model and chunk settings with every run.

## Evaluation rules

- Metrics: faithfulness, answer correctness (judge); retrieval accuracy, citation validity (code). Definitions and rubric live in the design note; the same rubric is used by the judge and for the human hand check.
- Every evaluation run writes a manifest: git commit, prompt version, bot and judge models and settings, embedding model, chunk settings, top-k, golden set version, evaluation prompt version, timestamp, run ID.
- Order of work: build bot, write golden set, set up judge, hand-check about 20 answers, fix the judge, then run the official baseline. Report hand-check results as counts and disagreement patterns; 20 answers is a smoke test, not proof.
- The golden set is drafted by Claude and spot-checked by the owner against the papers. Never use the bot or judge to write the answer key.

## CI gate

Local command first (exits non-zero on failure), then GitHub Actions enforces it on pull requests via a self-hosted runner on the owner's laptop. The merge is blocked if any of: a fabricated citation, score below the floor, or a drop versus the saved baseline beyond the margin. CI runs a fixed, hand-picked subset of 10-15 questions; the full 50 run locally before important releases.

**Security:** the repo is public. Never let fork or outside-contributor workflows run on the self-hosted runner, and keep Langfuse keys out of them. Never expose Ollama to the internet.

## Working conventions

- Work on a branch per change; open a pull request so the gate can run. Small, frequent commits with clear messages.
- Keep it simple. A five-paper project does not need a large framework of abstractions; keep modules separate only where it helps testing.
- Do not commit `.env`, API keys, or the PDFs (`data/*.pdf` is gitignored).
- Langfuse cloud receives question and passage text: public papers only, never private data.
- Add or update tests with each change to ingestion, citation checking, scoring and the gate logic.

## Current repo state

Repo setup only: `download_papers.py` (fetches the five arXiv PDFs into `data/`), a UTF-8 `requirements.txt` of direct dependencies, `README.md`, `PRD.md` and this file. No app, evaluation or CI code exists yet.

## Build order

1. Repo setup: UTF-8 trimmed requirements, README stub, branch workflow, PRD committed
2. Repeatable ingestion with metadata; RAG bot with citations and the citation check
3. Langfuse tracing
4. Golden set, rubric, judge, plain-code checks
5. Hand check of about 20 answers; fix the judge
6. Baseline, noise measurement, then floor, margin and baseline file
7. CI gate and local evaluation command
8. A/B prompt comparison (must-have)
9. Docker Compose, README, real before/after demo, experiment log
10. Optional: Streamlit dashboard, hardware profiling
11. Stretch, last: llm-guardrails integration

## Commands

- Setup: `pip install -r requirements.txt` (inside a virtual environment)
- Download papers: `python download_papers.py`

Add new commands here (ingest, run API, run evaluation, run tests) as they are created; do not document commands that have not been built.
