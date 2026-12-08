"""The RAG bot: retrieve passages, ask the local model, return answer + citations."""

import re
import time

import httpx

from rag import tracing
from rag.citations import check_citations

OLLAMA_URL = "http://localhost:11434"
ANSWER_MODEL = "llama3.2:3b"
TEMPERATURE = 0
SEED = 0
TOP_K = 4
PROMPT_VERSION = "v1"
RETRIES = 3          # total attempts per model call
RETRY_PAUSE = 2.0    # seconds between attempts

PROMPTS = {
    "v1": (
        "You answer questions about research papers using ONLY the passages below.\n"
        "Cite every claim with the paper ID and page of the passage it came from, "
        "written exactly like [ragas, p.3].\n"
        "If the passages do not contain the answer, say that you cannot answer "
        "from the passages. Do not use outside knowledge.\n\n"
        "Passages:\n{passages}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
}

CITATION_PATTERN = re.compile(r"\[\s*([A-Za-z0-9_\-]+)\s*,\s*p\.?\s*(\d+)\s*\]")


WARMUP_PROMPT = "Reply with the single word: ready"


class AnswerError(Exception):
    """The model could not produce an answer after all retries."""


def retrieve(collection, question, top_k=TOP_K):
    """Return the top_k closest chunks, each with its metadata and distance."""
    result = collection.query(query_texts=[question], n_results=top_k)
    chunks = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "paper_id": meta["paper_id"],
                "title": meta["title"],
                "page": meta["page"],
                "text": text,
                "distance": distance,
            }
        )
    return chunks


def build_prompt(question, chunks, prompt_version=PROMPT_VERSION):
    """Fill the prompt template with labelled passages and the question."""
    passages = "\n\n".join(f"[{c['paper_id']}, p.{c['page']}]\n{c['text']}" for c in chunks)
    return PROMPTS[prompt_version].format(passages=passages, question=question)


def extract_citations(answer):
    """Find every [paper_id, p.N] in the answer. Duplicates are removed, order kept."""
    seen = []
    for paper_id, page in CITATION_PATTERN.findall(answer):
        citation = {"paper_id": paper_id, "page": int(page)}
        if citation not in seen:
            seen.append(citation)
    return seen


def ollama_timings(data):
    """Turn Ollama's nanosecond timing fields into seconds. Missing fields stay None.

    load = loading the model into memory (large on a cold start),
    prompt_eval = reading the prompt, eval = writing the answer, total = all of it.
    """
    timings = {}
    for name in ("load", "prompt_eval", "eval", "total"):
        nanoseconds = data.get(f"{name}_duration")
        timings[f"{name}_seconds"] = (
            round(nanoseconds / 1e9, 3) if isinstance(nanoseconds, (int, float)) else None
        )
    return timings


def ask_ollama(prompt, model=ANSWER_MODEL, http_client=None, retries=RETRIES, pause=RETRY_PAUSE):
    """Send the prompt to Ollama. Retries a few times, then raises AnswerError."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": TEMPERATURE, "seed": SEED},
    }
    client = http_client or httpx.Client(timeout=180)
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
            return {
                "text": data["message"]["content"].strip(),
                "prompt_tokens": data.get("prompt_eval_count"),
                "answer_tokens": data.get("eval_count"),
                "timings": ollama_timings(data),
            }
        except (httpx.HTTPError, KeyError, ValueError) as error:
            last_error = error
            if attempt < retries:
                time.sleep(pause)
    raise AnswerError(f"Model call failed after {retries} attempts: {last_error!r}")


def warm_up(model=ANSWER_MODEL, http_client=None, retries=RETRIES, pause=RETRY_PAUSE):
    """Load the model into memory with a tiny request, so real runs do not pay the load time.

    Returns the timings, so the caller can see how long the cold start took.
    """
    reply = ask_ollama(WARMUP_PROMPT, model=model, http_client=http_client,
                       retries=retries, pause=pause)
    return reply["timings"]


def answer_question(collection, question, top_k=TOP_K, prompt_version=PROMPT_VERSION,
                    http_client=None, pause=RETRY_PAUSE, corpus=None):
    """Full pipeline for one question. Returns everything needed to score or trace it.

    Pass `corpus` (from corpus_pages) to also run the citation check.
    """
    started = time.perf_counter()
    settings = {"prompt_version": prompt_version, "model": ANSWER_MODEL, "top_k": top_k}

    with tracing.observation("ask", input=question, metadata=settings) as root:
        trace_id = tracing.current_trace_id()

        with tracing.observation("retrieve", as_type="retriever", input=question) as step:
            chunks = retrieve(collection, question, top_k)
            step.update(output=chunks)

        prompt = build_prompt(question, chunks, prompt_version)

        with tracing.observation(
            "generate",
            as_type="generation",
            model=ANSWER_MODEL,
            model_parameters={"temperature": TEMPERATURE, "seed": SEED},
            input=prompt,
            metadata={"prompt_version": prompt_version},
        ) as step:
            try:
                reply = ask_ollama(prompt, http_client=http_client, pause=pause)
            except AnswerError as error:
                step.update(level="ERROR", status_message=str(error))
                root.update(level="ERROR", status_message=str(error))
                raise
            usage = {"input": reply["prompt_tokens"], "output": reply["answer_tokens"]}
            step.update(
                output=reply["text"],
                usage_details={k: v for k, v in usage.items() if isinstance(v, int)},
                metadata={"prompt_version": prompt_version, **reply["timings"]},
            )

        result = {
            "question": question,
            "answer": reply["text"],
            "citations": extract_citations(reply["text"]),
            "retrieved": chunks,
            "prompt": prompt,
            "prompt_version": prompt_version,
            "model": ANSWER_MODEL,
            "top_k": top_k,
            "prompt_tokens": reply["prompt_tokens"],
            "answer_tokens": reply["answer_tokens"],
            "ollama_timings": reply["timings"],
            "latency_seconds": round(time.perf_counter() - started, 3),
            "trace_id": trace_id,
        }

        summary = {"answer": result["answer"], "citations": result["citations"]}
        if corpus is not None:
            result["citation_check"] = check_citations(result["citations"], corpus, chunks)
            check = result["citation_check"]
            summary["citation_check"] = {
                "all_valid": check["all_valid"],
                "has_citations": check["has_citations"],
                "invalid": check["invalid"],
                "not_retrieved": check["not_retrieved"],
            }
            if not check["all_valid"]:
                root.update(level="WARNING", status_message="fabricated citation")
        root.update(output=summary)

    return result


if __name__ == "__main__":
    # `python -m rag.bot` loads the model and prints how long that took.
    print(f"Warming up {ANSWER_MODEL} ...")
    for name, seconds in warm_up().items():
        print(f"  {name:<22}{seconds}")