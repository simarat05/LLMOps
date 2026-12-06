# RAG Quality Gate

How do you know your RAG app got better, or worse, after a change?

A RAG bot over five research papers on RAG and LLM evaluation, plus an ops layer that traces requests, scores the bot on a golden test set, compares versions and blocks merges that lower quality.

**Status:** repo setup. The bot, evaluation and CI gate are not built yet. See [PRD.md](PRD.md) for the plan.

## Setup

Needs Python 3.11 or newer. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_papers.py
```

On Linux or macOS, activate with `source .venv/bin/activate`.

The PDFs are saved to `data/` and are not committed.

## Branch workflow

One branch per change, then a pull request into `main`.
