import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

import config
from rag.query_processor import QueryPlan
from rag.store import get_vectorstore, load_chunks

STOPWORDS = set("""a an the and or of to in on for by with as at from is are was were be been being it its this that
these those shall may any such which who whom whose what when where how than then there their his her he she they them
not no nor if under into upon other all each every per same so do does did can could would should will""".split())


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


@dataclass
class RetrievedChunk:
    chunk: dict
    role: str  # direct | retrieved | referenced
    fused_score: float = 0.0
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_similarity: float | None = None
    referenced_by: str | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


@dataclass
class RetrievalResult:
    plan: QueryPlan
    chunks: list[RetrievedChunk]
    best_dense_similarity: float
    best_bm25_score: float
    candidates: list[RetrievedChunk] = field(default_factory=list)


class HybridRetriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.ids = [c["chunk_id"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.store = get_vectorstore()
        self.reg_index: dict[tuple[str, str], list[str]] = {}
        self.app_index: dict[tuple[str, str], list[str]] = {}
        self.key_index: dict[tuple[str, str], list[str]] = {}
        for c in self.chunks:
            if c["reg_no"]:
                self.reg_index.setdefault((c["doc_id"], c["reg_no"]), []).append(c["chunk_id"])
            if c["appendix"]:
                self.app_index.setdefault((c["doc_id"], c["appendix"]), []).append(c["chunk_id"])
            base_key = re.sub(r"-p\d+$", "", c["key"])
            self.key_index.setdefault((c["doc_id"], base_key), []).append(c["chunk_id"])

    @property
    def doc_ids(self) -> dict[str, str]:
        return {c["doc_id"]: c["doc_title"] for c in self.chunks}

    def _allowed(self, chunk: dict, plan: QueryPlan, doc_ids: list[str] | None) -> bool:
        if doc_ids and chunk["doc_id"] not in doc_ids:
            return False
        if chunk["doc_type"] == "concordance" and not plan.wants_concordance:
            return False
        return True

    def _chroma_filter(self, plan: QueryPlan, doc_ids: list[str] | None) -> dict | None:
        clauses = []
        if not plan.wants_concordance:
            clauses.append({"doc_type": {"$ne": "concordance"}})
        if doc_ids:
            clauses.append({"doc_id": {"$in": list(doc_ids)}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def _bm25_ranking(self, plan: QueryPlan, doc_ids) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(plan.bm25_query))
        ranked = sorted(
            ((cid, float(s)) for cid, s in zip(self.ids, scores)
             if s > 0 and self._allowed(self.by_id[cid], plan, doc_ids)),
            key=lambda x: x[1], reverse=True)
        return ranked[: config.CANDIDATES_PER_RETRIEVER]

    def _dense_ranking(self, query: str, plan: QueryPlan, doc_ids) -> list[tuple[str, float]]:
        hits = self.store.similarity_search_with_score(
            query, k=config.CANDIDATES_PER_RETRIEVER, filter=self._chroma_filter(plan, doc_ids))
        return [(doc.metadata["chunk_id"], 1.0 - float(dist)) for doc, dist in hits]

    def _resolve_direct(self, plan: QueryPlan, doc_ids) -> list[str]:
        found: list[str] = []
        for kind, value in plan.direct_refs:
            for doc_id in (doc_ids or self.doc_ids.keys()):
                if kind == "reg":
                    found += self.reg_index.get((doc_id, value), [])[:3]
                elif kind == "app":
                    found += self.app_index.get((doc_id, value), [])[:1]
                elif kind == "form":
                    found += (self.key_index.get((doc_id, f"app-I-form-{value}"))
                              or self.key_index.get((doc_id, f"app-I-form-{_to_roman(int(value))}"), []))[:1]
        return list(dict.fromkeys(found))

    def retrieve(self, plan: QueryPlan, top_k: int = config.TOP_K, doc_ids: list[str] | None = None,
                 bm25_weight: float = config.BM25_WEIGHT, use_xref: bool = True) -> RetrievalResult:
        dense_weight = 1.0 - bm25_weight
        bm25_ranked = self._bm25_ranking(plan, doc_ids)
        dense_lists = [self._dense_ranking(q, plan, doc_ids) for q in plan.dense_queries]

        info: dict[str, RetrievedChunk] = {}

        def entry(cid: str) -> RetrievedChunk:
            if cid not in info:
                info[cid] = RetrievedChunk(chunk=self.by_id[cid], role="retrieved")
            return info[cid]

        for rank, (cid, score) in enumerate(bm25_ranked, start=1):
            e = entry(cid)
            e.bm25_rank, e.bm25_score = rank, score
            e.fused_score += bm25_weight / (config.RRF_K + rank)
        for qi, ranked in enumerate(dense_lists):
            for rank, (cid, sim) in enumerate(ranked, start=1):
                e = entry(cid)
                if qi == 0:
                    e.dense_rank = rank
                e.dense_similarity = max(e.dense_similarity or 0.0, sim)
                e.fused_score += (dense_weight / len(dense_lists)) / (config.RRF_K + rank)

        candidates = sorted(info.values(), key=lambda e: e.fused_score, reverse=True)

        selected: list[RetrievedChunk] = []
        for cid in self._resolve_direct(plan, doc_ids):
            e = entry(cid)
            e.role = "direct"
            selected.append(e)
        chosen = {e.chunk_id for e in selected}
        for e in candidates:
            if len(selected) >= top_k:
                break
            if e.chunk_id not in chosen:
                selected.append(e)
                chosen.add(e.chunk_id)

        if use_xref:
            selected += self._expand_xrefs(selected, info)

        best_dense = max((s for lst in dense_lists for _, s in lst[:1]), default=0.0)
        best_bm25 = bm25_ranked[0][1] if bm25_ranked else 0.0
        return RetrievalResult(plan=plan, chunks=selected, best_dense_similarity=best_dense,
                               best_bm25_score=best_bm25, candidates=candidates)

    def _expand_xrefs(self, selected: list[RetrievedChunk], info: dict[str, RetrievedChunk]) -> list[RetrievedChunk]:
        have = {e.chunk_id for e in selected}
        extra: list[RetrievedChunk] = []
        sources = [e for e in selected if e.role == "direct"]
        sources += [e for e in selected if e.role == "retrieved"][:config.XREF_FROM_TOP_N]
        for source in sources:
            if source.chunk["doc_type"] == "concordance":
                continue
            for ref in sorted(source.chunk["refs_out"], key=lambda r: not r.startswith("reg:")):
                if len(extra) >= config.MAX_XREF_CHUNKS:
                    return extra
                kind, value = ref.split(":", 1)
                index = self.reg_index if kind == "reg" else self.app_index
                parts = index.get((source.chunk["doc_id"], value), [])
                if not parts or any(p in have for p in parts):
                    continue
                best = max(parts, key=lambda p: info[p].fused_score if p in info else 0.0)
                e = RetrievedChunk(chunk=self.by_id[best], role="referenced", referenced_by=source.chunk_id)
                if best in info:
                    e.fused_score, e.bm25_rank, e.dense_rank = info[best].fused_score, info[best].bm25_rank, info[best].dense_rank
                    e.dense_similarity, e.bm25_score = info[best].dense_similarity, info[best].bm25_score
                extra.append(e)
                have.add(best)
        return extra


def _to_roman(n: int) -> str:
    numerals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for value, sym in numerals:
        while n >= value:
            out += sym
            n -= value
    return out
