import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip().strip('"').strip("'")
    return default


GOOGLE_API_KEY = _env("GOOGLE_API_KEY", "gemini_key", "GEMINI_API_KEY")

# Paths
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
CHUNK_REPORT_PATH = PROCESSED_DIR / "chunk_report.json"
CHROMA_DIR = ROOT / "chroma_db"
CHROMA_COLLECTION = "corpus"

# Embeddings (local, sentence-transformers)
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# bge-base truncates at 512 tokens; keep headroom for the context header.
MAX_CHUNK_TOKENS = 450
FALLBACK_OVERLAP_TOKENS = 60

# Retrieval
CANDIDATES_PER_RETRIEVER = 20
TOP_K = 5
BM25_WEIGHT = 0.5
DENSE_WEIGHT = 0.5
RRF_K = 60
MAX_XREF_CHUNKS = 3
XREF_FROM_TOP_N = 3
# Cosine similarity of the best dense hit below which we refuse without calling the LLM.
# Off-topic queries score ~0.41 and the lowest legitimate ones seen score ~0.52 with bge-base;
# near-domain unanswerable questions score higher and are left to the LLM's refusal rule.
MIN_DENSE_SIMILARITY = 0.42

# Generation
GENERATION_MODEL = _env("GENERATION_MODEL", default="gemini-3.5-flash")
GENERATION_TEMPERATURE = 0.0
REFUSAL_MESSAGE = "I could not find the answer to this in the provided documents."

GLOSSARY_PATH = ROOT / "data" / "glossary.json"
