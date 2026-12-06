"""FastAPI service around the RAG bot."""

from contextlib import asynccontextmanager
from typing import Annotated

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from rag.bot import ANSWER_MODEL, RETRY_PAUSE, TOP_K, AnswerError, answer_question
from rag.citations import check_citations, corpus_pages
from rag.ingest import CHROMA_DIR, COLLECTION_NAME


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    top_k: int = Field(default=TOP_K, ge=1, le=20)


def create_app(collection=None, http_client=None, retry_pause=RETRY_PAUSE):
    """Build the app. Tests pass a ready collection; normally it is loaded from disk."""

    @asynccontextmanager
    async def lifespan(app):
        if app.state.collection is None:
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            try:
                app.state.collection = client.get_collection(
                    COLLECTION_NAME, embedding_function=DefaultEmbeddingFunction()
                )
            except Exception as error:
                raise RuntimeError("No indexed papers found. Run: python -m rag.ingest") from error
        app.state.corpus = corpus_pages(app.state.collection)
        yield

    app = FastAPI(title="RAG Quality Gate bot", lifespan=lifespan)
    app.state.collection = collection
    app.state.corpus = corpus_pages(collection) if collection is not None else None

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "chunks": app.state.collection.count(),
            "model": ANSWER_MODEL,
        }

    @app.post("/ask")
    def ask(request: AskRequest):
        try:
            result = answer_question(
                app.state.collection,
                request.question,
                top_k=request.top_k,
                http_client=http_client,
                pause=retry_pause,
            )
        except AnswerError as error:
            raise HTTPException(status_code=502, detail=str(error))

        result["citation_check"] = check_citations(
            result["citations"], app.state.corpus, result["retrieved"]
        )
        return result

    return app


app = create_app()