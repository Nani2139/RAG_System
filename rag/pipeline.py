"""Public entry point: `answer(query)` is used by the UI and, later, by the offline evals."""

import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import config
from rag.generator import GroundedGenerator, page_label, source_label
from rag.query_processor import build_query_plan
from rag.retriever import HybridRetriever, RetrievedChunk


@dataclass
class Source:
    number: int
    chunk_id: str
    doc_id: str
    doc_title: str
    label: str
    pages: str
    role: str
    text: str
    cited: bool
    fused_score: float
    bm25_rank: int | None
    dense_rank: int | None
    dense_similarity: float | None
    referenced_by: str | None


@dataclass
class RAGResponse:
    query: str
    answer: str
    refused: bool
    refusal_reason: str | None
    sources: list[Source]
    expansions: list[str] = field(default_factory=list)
    rewritten_queries: list[str] = field(default_factory=list)
    best_dense_similarity: float = 0.0
    timings: dict = field(default_factory=dict)

    @property
    def cited_sources(self) -> list[Source]:
        return [s for s in self.sources if s.cited]

    @property
    def contexts(self) -> list[str]:
        return [s.text for s in self.sources]

    def to_dict(self) -> dict:
        return asdict(self)


def _to_source(n: int, item: RetrievedChunk, cited: set[int]) -> Source:
    c = item.chunk
    return Source(
        number=n, chunk_id=c["chunk_id"], doc_id=c["doc_id"], doc_title=c["doc_title"], label=source_label(c),
        pages=page_label(c), role=item.role, text=c["body"], cited=n in cited, fused_score=item.fused_score,
        bm25_rank=item.bm25_rank, dense_rank=item.dense_rank, dense_similarity=item.dense_similarity,
        referenced_by=item.referenced_by,
    )


class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()
        self._generator: GroundedGenerator | None = None

    @property
    def generator(self) -> GroundedGenerator:
        if self._generator is None:
            self._generator = GroundedGenerator()
        return self._generator

    def answer(self, query: str, top_k: int = config.TOP_K, doc_ids: list[str] | None = None,
               bm25_weight: float = config.BM25_WEIGHT, use_xref: bool = True,
               use_multi_query: bool = False) -> RAGResponse:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        plan = build_query_plan(query, llm=self.generator.llm if use_multi_query else None,
                                use_multi_query=use_multi_query)
        timings["query_processing"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        retrieval = self.retriever.retrieve(plan, top_k=top_k, doc_ids=doc_ids, bm25_weight=bm25_weight,
                                            use_xref=use_xref)
        timings["retrieval"] = time.perf_counter() - t1

        has_direct = any(c.role == "direct" for c in retrieval.chunks)
        if not has_direct and retrieval.best_dense_similarity < config.MIN_DENSE_SIMILARITY:
            refused, answer_text, reason, cited = True, config.REFUSAL_MESSAGE, "low_retrieval_similarity", set()
        else:
            t2 = time.perf_counter()
            gen = self.generator.generate(plan.original, retrieval.chunks)
            timings["generation"] = time.perf_counter() - t2
            refused, answer_text, reason, cited = gen.refused, gen.answer, gen.refusal_reason, set(gen.cited_numbers)

        timings["total"] = time.perf_counter() - t0
        return RAGResponse(
            query=query, answer=answer_text, refused=refused, refusal_reason=reason,
            sources=[_to_source(n, item, cited) for n, item in enumerate(retrieval.chunks, start=1)],
            expansions=plan.expansions, rewritten_queries=plan.dense_queries[1:],
            best_dense_similarity=retrieval.best_dense_similarity, timings=timings,
        )


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def answer(query: str, **kwargs) -> RAGResponse:
    return get_pipeline().answer(query, **kwargs)
