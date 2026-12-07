import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

import config

REG_REF_RE = re.compile(r"\b(?:regulations?|regs?\.?|rule)\s*(?:no\.?\s*)?(\d{1,3})(?:-?([A-Za-z]))?\b", re.IGNORECASE)
APPENDIX_REF_RE = re.compile(r"\bappendix\s+([ivxl]+)\b", re.IGNORECASE)
FORM_REF_RE = re.compile(r"\bform\s*(?:no\.?)?\s*(\d{1,2})\b", re.IGNORECASE)
CONCORDANCE_RE = re.compile(
    r"\b(?:old|previous|former|earlier)\s+(?:article|regulation|reg|number)|\bconcordance\b|"
    r"\bregs\.?\s*i\.?\s*n\b|\barticles?\s+\d", re.IGNORECASE)


@dataclass
class QueryPlan:
    original: str
    dense_queries: list[str]
    bm25_query: str
    expansions: list[str] = field(default_factory=list)
    direct_refs: list[tuple[str, str]] = field(default_factory=list)  # ("reg", "7A") | ("app", "III") | ("form", "10")
    wants_concordance: bool = False


@lru_cache(maxsize=1)
def _glossary() -> list[tuple[re.Pattern, list[str]]]:
    if not config.GLOSSARY_PATH.exists():
        return []
    raw = json.loads(config.GLOSSARY_PATH.read_text(encoding="utf-8"))
    return [(re.compile(rf"(?<![\w.]){re.escape(term)}(?![\w])", re.IGNORECASE), phrases)
            for term, phrases in raw.items() if not term.startswith("_")]


def expand_with_glossary(query: str) -> list[str]:
    expansions: list[str] = []
    for pattern, phrases in _glossary():
        if pattern.search(query):
            expansions.extend(p for p in phrases if p.lower() not in query.lower() and p not in expansions)
    return expansions


def parse_direct_refs(query: str) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for num, suffix in REG_REF_RE.findall(query):
        refs.append(("reg", f"{int(num)}{suffix.upper()}"))
    refs.extend(("app", roman.upper()) for roman in APPENDIX_REF_RE.findall(query))
    refs.extend(("form", num) for num in FORM_REF_RE.findall(query))
    return list(dict.fromkeys(refs))


REWRITE_PROMPT = """You rewrite search queries for a retrieval system over formal regulations.
Rewrite the user question into {n} alternative search queries that use the formal, legal vocabulary
such regulations would use (for example "imprisonment" instead of "jail", "Commanding Officer" instead
of "CO", "absentee"/"deserter" instead of "AWOL"). Keep each under 25 words. Do not answer the question.
Return one query per line, no numbering.

Question: {question}"""


def rewrite_queries(question: str, llm, n: int = 3) -> list[str]:
    response = llm.invoke(REWRITE_PROMPT.format(n=n, question=question))
    text = response.content if isinstance(response.content, str) else str(response.content)
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", l).strip() for l in text.splitlines()]
    return [l for l in lines if l][:n]


def build_query_plan(query: str, llm=None, use_multi_query: bool = False) -> QueryPlan:
    query = query.strip()
    expansions = expand_with_glossary(query)
    dense_queries = [query]
    if use_multi_query and llm is not None:
        try:
            dense_queries += rewrite_queries(query, llm)
        except Exception:
            pass  # retrieval still works on the original query
    return QueryPlan(
        original=query,
        dense_queries=dense_queries,
        # Synonym expansion goes to BM25 only; dense search already handles paraphrase and extra
        # terms would dilute the embedding.
        bm25_query=" ".join([query, *expansions]),
        expansions=expansions,
        direct_refs=parse_direct_refs(query),
        wants_concordance=bool(CONCORDANCE_RE.search(query)),
    )
