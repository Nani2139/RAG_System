"""Ask questions from the command line: python -m scripts.ask "question" ["question" ...]"""

import sys

from rag.pipeline import get_pipeline


def main() -> None:
    pipeline = get_pipeline()
    for question in sys.argv[1:]:
        r = pipeline.answer(question)
        print("=" * 100)
        print(f"Q: {question}")
        print(f"refused={r.refused} reason={r.refusal_reason} best_sim={r.best_dense_similarity:.3f} "
              f"time={r.timings.get('total', 0):.1f}s")
        print(r.answer)
        for s in r.cited_sources:
            print(f"   [{s.number}] {s.label} | {s.pages} | {s.role}")


if __name__ == "__main__":
    main()
