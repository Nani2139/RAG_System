"""Ingest every PDF in data/raw into chunks.jsonl and the Chroma collection.

Usage:
    python -m ingest.build_index            # incremental: only new/changed documents are re-embedded
    python -m ingest.build_index --rebuild  # drop the collection and re-embed everything
    python -m ingest.build_index --chunks-only
"""

import argparse
import hashlib
import json
import re
import shutil
import statistics
from collections import Counter
from pathlib import Path

import config
from ingest.chunker import (TokenCounter, build_chunks, segment_generic_document,
                            segment_regulations_document)
from ingest.clean import clean_lines
from ingest.extract import extract_lines


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _doc_settings(path: Path, overrides: dict, metadata: dict) -> dict:
    settings = overrides.get(path.name, {})
    doc_id = settings.get("doc_id") or re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    title = settings.get("title") or metadata.get("title") or path.stem
    return {"doc_id": doc_id, "title": title, "parser": settings.get("parser", "auto")}


def chunk_document(path: Path, overrides: dict, count) -> list[dict]:
    raw_lines, metadata = extract_lines(path)
    lines = clean_lines(raw_lines)
    settings = _doc_settings(path, overrides, metadata)
    parser = settings["parser"]
    units = []
    if parser in ("regulations", "auto"):
        units = segment_regulations_document(lines)
        n_regs = sum(1 for u in units if u.kind == "regulation")
        if parser == "auto" and n_regs < 5:
            units = []
    if not units:
        units = segment_generic_document(lines, settings["title"])
    chunks = build_chunks(units, settings["doc_id"], settings["title"], path.name, count,
                          config.MAX_CHUNK_TOKENS, config.FALLBACK_OVERLAP_TOKENS)
    return [c.to_dict() for c in chunks]


def _reg_number_gaps(chunks: list[dict]) -> list[int]:
    numbers = {int(re.match(r"\d+", c["reg_no"]).group()) for c in chunks if c["reg_no"]}
    if not numbers:
        return []
    return [n for n in range(1, max(numbers) + 1) if n not in numbers]


def validation_report(chunks: list[dict]) -> dict:
    report: dict = {"total_chunks": len(chunks), "documents": {}}
    for doc_id in sorted({c["doc_id"] for c in chunks}):
        doc_chunks = [c for c in chunks if c["doc_id"] == doc_id]
        tokens = [c["n_tokens"] for c in doc_chunks]
        buckets = Counter(min(t // 100 * 100, 500) for t in tokens)
        resolvable = {f"reg:{c['reg_no']}" for c in doc_chunks if c["reg_no"]} | \
                     {f"app:{c['appendix']}" for c in doc_chunks if c["appendix"]}
        unresolved = Counter(r for c in doc_chunks for r in c["refs_out"] if r not in resolvable)
        report["documents"][doc_id] = {
            "chunks": len(doc_chunks),
            "by_type": dict(Counter(c["doc_type"] for c in doc_chunks)),
            "regulations": len({c["reg_no"] for c in doc_chunks if c["reg_no"]}),
            "split_regulations": sorted({c["reg_no"] for c in doc_chunks if c["reg_no"] and c["n_parts"] > 1},
                                        key=lambda r: (int(re.match(r"\d+", r).group()), r)),
            "tokens": {"min": min(tokens), "median": int(statistics.median(tokens)), "max": max(tokens)},
            "token_histogram": {f"{k}-{k + 99}" if k < 500 else "500+": v for k, v in sorted(buckets.items())},
            "over_token_limit": [c["chunk_id"] for c in doc_chunks if c["n_tokens"] > config.MAX_CHUNK_TOKENS],
            "missing_regulation_numbers": _reg_number_gaps(doc_chunks),
            "unresolved_refs": dict(unresolved.most_common(20)),
            "duplicate_ids": [k for k, v in Counter(c["chunk_id"] for c in doc_chunks).items() if v > 1],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--chunks-only", action="store_true")
    args = parser.parse_args()

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    overrides_path = config.RAW_DIR / "docs.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")) if config.MANIFEST_PATH.exists() else {}
    previous: dict[str, list[dict]] = {}
    if config.CHUNKS_PATH.exists() and not args.rebuild:
        for line in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunk = json.loads(line)
                previous.setdefault(chunk["source_file"], []).append(chunk)

    count = TokenCounter(config.EMBEDDING_MODEL)
    pdfs = sorted(config.RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.RAW_DIR}")

    all_chunks: list[dict] = []
    changed: list[str] = []
    new_manifest: dict = {}
    for pdf in pdfs:
        digest = _file_hash(pdf)
        if not args.rebuild and manifest.get(pdf.name, {}).get("sha256") == digest and pdf.name in previous:
            print(f"unchanged: {pdf.name}")
            chunks = previous[pdf.name]
        else:
            print(f"chunking: {pdf.name}")
            chunks = chunk_document(pdf, overrides, count)
            changed.append(pdf.name)
        new_manifest[pdf.name] = {"sha256": digest, "doc_id": chunks[0]["doc_id"], "chunks": len(chunks)}
        all_chunks.extend(chunks)
    removed = [name for name in manifest if name not in new_manifest]

    with config.CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    report = validation_report(all_chunks)
    config.CHUNK_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.chunks_only:
        return

    from rag.store import chunk_to_document, get_vectorstore

    if args.rebuild and config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)
    store = get_vectorstore()
    for name in changed + removed:
        stale = store.get(where={"source_file": name}, include=[])["ids"]
        if stale:
            store.delete(ids=stale)
            print(f"removed {len(stale)} stale vectors for {name}")
    to_embed = [c for c in all_chunks if c["source_file"] in changed]
    batch = 64
    for start in range(0, len(to_embed), batch):
        docs = [chunk_to_document(c) for c in to_embed[start:start + batch]]
        store.add_documents(docs, ids=[d.id for d in docs])
        print(f"embedded {min(start + batch, len(to_embed))}/{len(to_embed)}")
    config.MANIFEST_PATH.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    print(f"collection size: {store._collection.count()}")


if __name__ == "__main__":
    main()
