import sys

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from rag import tracing
from rag.bot import answer_question
from rag.citations import corpus_pages
from rag.ingest import CHROMA_DIR, COLLECTION_NAME

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME, embedding_function=DefaultEmbeddingFunction())

question = " ".join(sys.argv[1:]) or "What does faithfulness measure in RAGAS?"
result = answer_question(collection, question, corpus=corpus_pages(collection))

print("\nQUESTION:", result["question"])
print("\nRETRIEVED:")
for chunk in result["retrieved"]:
    print(f"  {chunk['paper_id']} p.{chunk['page']}  (distance {chunk['distance']:.3f})")
    print(f"     {chunk['text'][:300]}...")
print("\nANSWER:", result["answer"])
print("\nCITATIONS:", result["citations"])
print(f"\nTokens in/out: {result['prompt_tokens']}/{result['answer_tokens']}, "
      f"latency: {result['latency_seconds']}s")
print("\nCITATION CHECK:", result["citation_check"])
print("\nTRACE ID:", result["trace_id"])
print("OLLAMA TIMINGS:", result["ollama_timings"])

tracing.flush()