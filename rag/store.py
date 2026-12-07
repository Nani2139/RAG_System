import json
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": config.EMBEDDING_QUERY_INSTRUCTION},
    )


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def chunk_metadata(chunk: dict) -> dict:
    """Chroma metadata must be scalar; lists are stored comma-joined."""
    keys = ("chunk_id", "doc_id", "doc_title", "source_file", "doc_type", "key", "title", "reg_no", "chapter",
            "chapter_title", "section", "section_title", "appendix", "page_start", "page_end", "part", "n_parts",
            "n_tokens", "header")
    meta = {k: chunk[k] for k in keys}
    meta["refs_out"] = ",".join(chunk["refs_out"])
    return meta


def chunk_to_document(chunk: dict) -> Document:
    return Document(page_content=chunk["text"], metadata=chunk_metadata(chunk), id=chunk["chunk_id"])


def load_chunks() -> list[dict]:
    if not config.CHUNKS_PATH.exists():
        raise FileNotFoundError(f"{config.CHUNKS_PATH} not found. Run: python -m ingest.build_index")
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
