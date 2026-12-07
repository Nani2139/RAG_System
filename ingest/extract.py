from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Line:
    text: str
    page: int  # 1-based


def extract_lines(pdf_path: Path) -> tuple[list[Line], dict]:
    """Return every text line in reading order with its page number, plus PDF metadata."""
    lines: list[Line] = []
    with pymupdf.open(pdf_path) as doc:
        metadata = dict(doc.metadata or {})
        metadata["page_count"] = doc.page_count
        for page_index, page in enumerate(doc):
            text = page.get_text("text", sort=True)
            for raw in text.splitlines():
                lines.append(Line(text=raw, page=page_index + 1))
    return lines, metadata
