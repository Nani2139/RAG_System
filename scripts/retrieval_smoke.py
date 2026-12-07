"""Retrieval-only smoke test (no LLM calls): python -m scripts.retrieval_smoke"""

from rag.query_processor import build_query_plan
from rag.retriever import HybridRetriever

QUERIES = [
    "What punishments can a Commanding Officer award summarily?",
    "Can my CO send a sailor to jail?",
    "What happens if a sailor goes AWOL?",
    "What does regulation 7A say?",
    "What are the dimensions of a cell?",
    "Who can convene a board of inquiry?",
    "Is drunkenness punished with a fine?",
    "When is a sailor marked Run?",
    "What is the ceremonial when a court-martial sits?",
    "Which form is used for the punishment warrant?",
    "What was old article 430 replaced by?",
    "What is the salary of a Lieutenant in the Indian Army?",
    "How do I bake a chocolate cake?",
    "What is the retirement age for naval officers?",
]


def main() -> None:
    retriever = HybridRetriever()
    for q in QUERIES:
        result = retriever.retrieve(build_query_plan(q), top_k=5)
        print(f"\nQ: {q}\n   best dense sim={result.best_dense_similarity:.3f} best bm25={result.best_bm25_score:.1f}"
              f" expansions={result.plan.expansions} direct={result.plan.direct_refs}")
        for e in result.chunks:
            sim = f"{e.dense_similarity:.3f}" if e.dense_similarity is not None else "  -  "
            print(f"   {e.role:10s} bm25#{str(e.bm25_rank):>4s} dense#{str(e.dense_rank):>4s} sim={sim} "
                  f"{e.chunk['key']:22s} {e.chunk['title'][:55]}")


if __name__ == "__main__":
    main()
