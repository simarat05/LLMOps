from rag.citations import check_citations, corpus_pages
import sys

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from rag.bot import answer_question
from rag.ingest import CHROMA_DIR, COLLECTION_NAME

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME, embedding_function=DefaultEmbeddingFunction())

question = " ".join(sys.argv[1:]) or "What does faithfulness measure in RAGAS?"
result = answer_question(collection, question)

print("\nQUESTION:", result["question"])
print("\nRETRIEVED:")
for chunk in result["retrieved"]:
    print(f"  {chunk['paper_id']} p.{chunk['page']}  (distance {chunk['distance']:.3f})")
    print(f"     {chunk['text'][:300]}...")

check = check_citations(result["citations"], corpus_pages(collection), result["retrieved"])
print("\nCITATION CHECK:", check)