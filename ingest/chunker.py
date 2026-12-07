"""Structure-aware chunking.

`parse_regulations` understands documents laid out as Chapter > Section > numbered
Regulation > sub-regulation, followed by Appendices and Concordance tables.
`parse_generic` is the fallback for documents without that layout.
"""

import re
from dataclasses import asdict, dataclass, field

from ingest.extract import Line

CHAPTER_RE = re.compile(r"^CHAPTER\s*[-:]?\s*([IVXL]+[A-Z]?)\b\s*[-:]?\s*(.*)$")
SECTION_RE = re.compile(r"^SECTION\s+([IVXL]+)\b\s*[-:.]*\s*(.*)$")
REGULATION_RE = re.compile(r"^(\d{1,3})(?:\s*-?\s*([A-Z]))?\s*(\.|\s)\s*(.*)$")
APPENDIX_RE = re.compile(r"^appendix\s*[-.:]?\s*([IVXL]+)\s*$", re.IGNORECASE)
CONCORDANCE_RE = re.compile(r"^CONCORDANCE\s*$")
FORM_RE = re.compile(r"^FORM\s*/?\s*No\.?\s*([IVXL]+|\d{1,2})\b\.?\s*(.*)$", re.IGNORECASE)
NUMBERED_PARA_RE = re.compile(r"^(\d{1,2})\.\s+\S")
SEE_REF_RE = re.compile(r"^\(?\s*See\b", re.IGNORECASE)
TITLE_ONLY_LINE_RE = re.compile(r"^[A-Z][^.()]{2,60}:\s*-?\s*$")
SUBHEADING_EXCLUDE_RE = re.compile(r"^(?:\(|NOTE|EXPLANATION|ILLUSTRATION|EXCEPTION|PROVIDED|\d)")

SUBREG_RE = re.compile(r"^\((\d{1,2})\)")
CLAUSE_RE = re.compile(r"^\((?:[a-z]{1,2}|[ivx]{1,5})\)")
NEW_LINE_MARKERS = re.compile(r"^(?:\(\w{1,5}\)|Provided|Explanation|Note|NOTE|Illustration|Exception)")

REG_REF_RE = re.compile(
    r"\bregulations?\s*((?:\d{1,3}(?:\s*-?\s*[A-Z](?![a-z]))?(?:\s*\([^)]{1,6}\))*"
    r"(?:\s*(?:,|and|or|to|&)\s*)?)+)",
    re.IGNORECASE,
)
REG_NUM_RE = re.compile(r"(\d{1,3})(?:\s*-?\s*([A-Z])(?![a-z]))?")
REG_RANGE_RE = re.compile(r"(\d{1,3})\s*to\s*(\d{1,3})", re.IGNORECASE)
APPENDIX_REF_RE = re.compile(r"\bAppendix\s+([IVXL]+)\b")


@dataclass
class Unit:
    kind: str  # regulation | appendix | form | concordance | contents | chapter_overview | generic
    key: str
    title: str = ""
    reg_no: str = ""
    chapter: str = ""
    chapter_title: str = ""
    section: str = ""
    section_title: str = ""
    appendix: str = ""
    appendix_title: str = ""
    subheading: str = ""
    lines: list[Line] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    source_file: str
    doc_type: str
    key: str
    title: str
    reg_no: str
    chapter: str
    chapter_title: str
    section: str
    section_title: str
    appendix: str
    page_start: int
    page_end: int
    part: int
    n_parts: int
    refs_out: list[str]
    header: str
    body: str
    text: str
    n_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def _is_upper_line(text: str) -> bool:
    letters = [c for c in re.sub(r"\([^)]*\)", "", text) if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.9


def _split_title(rest: str) -> tuple[str, str]:
    head = rest[:140]
    colon = head.find(":")
    if colon > 0:
        return rest[:colon].strip(" -"), rest[colon + 1 :].lstrip(" -")
    sub = re.search(r"\s\(1\)\s", head)
    if sub:
        return rest[: sub.start()].strip(" -"), rest[sub.start() :].strip()
    dash = re.search(r"\s-\s", head)
    if dash and dash.start() < 100:
        return rest[: dash.start()].strip(), rest[dash.end() :].strip()
    return "", rest


def _reg_sort_key(num: int, suffix: str) -> tuple[int, str]:
    return num, suffix or ""


def segment_regulations_document(lines: list[Line]) -> list[Unit]:
    units: list[Unit] = []
    mode = "front"
    chapter = chapter_title = section = section_title = ""
    appendix = appendix_title = ""
    last_reg = (0, "")
    last_para = 0
    subheading: list[str] = []
    last_was_subheading = False
    current = Unit(kind="contents", key="contents", title="Table of contents")
    units.append(current)
    i = 0

    def start(unit: Unit) -> Unit:
        units.append(unit)
        return unit

    while i < len(lines):
        line = lines[i]
        text = line.text

        if CONCORDANCE_RE.match(text):
            mode = "concordance"
            subtitle = lines[i + 1].text if i + 1 < len(lines) else ""
            n = sum(1 for u in units if u.kind == "concordance") + 1
            current = start(Unit(kind="concordance", key=f"concordance-{n}", title=f"Concordance {subtitle.title()}".strip()))
            current.lines.append(line)
            i += 1
            continue

        if mode == "concordance":
            current.lines.append(line)
            i += 1
            continue

        app = APPENDIX_RE.match(text)
        if app:
            mode = "appendix"
            new_appendix = app.group(1).upper()
            title_lines = []
            j = i + 1
            while j < len(lines) and len(title_lines) < 5:
                t = lines[j].text
                if SEE_REF_RE.match(t) or re.fullmatch(r"[IVX&()\d\s]+", t):
                    j += 1
                    continue
                if _is_upper_line(t) or (not title_lines and len(t) < 60 and not FORM_RE.match(t)):
                    title_lines.append(t)
                    j += 1
                    continue
                break
            if new_appendix != appendix or title_lines:
                appendix_title = " ".join(title_lines).title() or appendix_title
            appendix = new_appendix
            last_para = 0
            n = sum(1 for u in units if u.appendix == appendix)
            current = start(Unit(kind="appendix", key=f"app-{appendix}-intro{'-' + str(n) if n else ''}",
                                 title=appendix_title, appendix=appendix, appendix_title=appendix_title))
            current.lines.append(line)
            i += 1
            continue

        if mode == "appendix":
            form = FORM_RE.match(text)
            if form:
                form_no = form.group(1)
                title_lines = [form.group(2)] if form.group(2) else []
                j = i + 1
                while j < len(lines) and len(title_lines) < 3 and _is_upper_line(lines[j].text):
                    title_lines.append(lines[j].text)
                    j += 1
                n = sum(1 for u in units if u.key.startswith(f"app-{appendix}-form-{form_no}"))
                current = start(Unit(kind="form", key=f"app-{appendix}-form-{form_no}{'-' + str(n) if n else ''}",
                                     title=f"Form No. {form_no}: " + " ".join(title_lines).title(),
                                     appendix=appendix, appendix_title=appendix_title))
                current.lines.append(line)
                i += 1
                continue
            para = NUMBERED_PARA_RE.match(text)
            para_no = int(para.group(1)) if para else 0
            # Appendices often leave paragraph 1 unnumbered and start at "2.".
            if para and (para_no == last_para + 1 or (last_para == 0 and para_no == 2)) and current.kind != "form":
                last_para = int(para.group(1))
                current = start(Unit(kind="appendix", key=f"app-{appendix}-para-{last_para}",
                                     title=appendix_title, appendix=appendix, appendix_title=appendix_title))
                current.lines.append(line)
                i += 1
                continue
            current.lines.append(line)
            i += 1
            continue

        chap = CHAPTER_RE.match(text)
        if chap:
            mode = "regs"
            chapter = chap.group(1)
            title_parts = [chap.group(2)] if chap.group(2) else []
            j = i + 1
            while j < len(lines) and len(title_parts) < 4 and _is_upper_line(lines[j].text) \
                    and not SECTION_RE.match(lines[j].text):
                title_parts.append(lines[j].text)
                j += 1
            chapter_title = " ".join(title_parts).strip(" -").title()
            section = section_title = ""
            subheading = []
            current = start(Unit(kind="chapter_overview", key=f"chapter-{chapter}-overview",
                                 title=f"Chapter {chapter} overview", chapter=chapter, chapter_title=chapter_title))
            current.lines.extend(lines[i:j])
            i = j
            continue

        sec = SECTION_RE.match(text)
        if sec and mode == "regs":
            section = sec.group(1)
            title = sec.group(2).strip(" -")
            j = i + 1
            continues = re.search(r"\b(OF|AND|CONCERNING|FOR|THE|TO|IN|ON)$", title) or \
                (j < len(lines) and re.match(r"(AND|OR|OF)\b", lines[j].text))
            if continues and j < len(lines) and _is_upper_line(lines[j].text) and not REGULATION_RE.match(lines[j].text):
                title = f"{title} {lines[j].text}"
                j += 1
            section_title = title.strip(" ,").title()
            subheading = []
            i = j
            continue

        if (mode == "regs" and current.kind == "regulation" and _is_upper_line(text) and len(text) < 80
                and not SUBHEADING_EXCLUDE_RE.match(text)):
            if "BLANK" not in text:
                if not last_was_subheading:
                    subheading = []
                subheading.append(text.title())
                last_was_subheading = True
            i += 1
            continue
        last_was_subheading = False

        reg = REGULATION_RE.match(text) if mode == "regs" else None
        if reg:
            num, suffix, sep, rest = int(reg.group(1)), (reg.group(2) or ""), reg.group(3), reg.group(4).strip()
            candidate = _reg_sort_key(num, suffix)
            in_sequence = candidate > last_reg and num <= last_reg[0] + 12
            looks_like_heading = not rest or rest[0].isupper() or rest[0] == '"'
            if sep != ".":
                # "120 Disposal of personal effects:- ..." - no period, so require a "Title:-" heading.
                looks_like_heading = looks_like_heading and bool(re.match(r"[A-Z][^:]{2,120}:", rest))
            if in_sequence and looks_like_heading:
                last_reg = candidate
                reg_no = f"{num}{suffix}"
                title, body_start = _split_title(rest)
                lookahead = rest
                for k in (1, 2):
                    if title or i + k >= len(lines) or REGULATION_RE.match(lines[i + k].text):
                        break
                    lookahead = f"{lookahead} {lines[i + k].text}"
                    colon = lookahead.find(":")
                    if 0 < colon <= 220:
                        title = lookahead[:colon].strip(" -")
                if not title and current.lines and TITLE_ONLY_LINE_RE.match(current.lines[-1].text):
                    title = current.lines.pop().text.rstrip(" :-")
                current = start(Unit(kind="regulation", key=f"reg-{reg_no}", title=title or f"Regulation {reg_no}",
                                     reg_no=reg_no, chapter=chapter, chapter_title=chapter_title,
                                     section=section, section_title=section_title,
                                     subheading=" ".join(subheading)))
                current.lines.append(Line(text=f"{reg_no}. {rest}", page=line.page))
                i += 1
                continue

        current.lines.append(line)
        i += 1

    return [u for u in units if _has_content(u)]


def _has_content(unit: Unit) -> bool:
    body = " ".join(l.text for l in unit.lines)
    if unit.kind == "regulation" and re.fullmatch(r"\s*\d+[A-Z]?\.\s*BLANK\s*", body, re.IGNORECASE):
        return False
    return len(body.strip()) > 20


def extract_refs(body: str, own_reg: str = "") -> list[str]:
    refs: list[str] = []
    for match in REG_REF_RE.finditer(body):
        group = re.sub(r"\([^)]*\)", " ", match.group(1))
        for a, b in REG_RANGE_RE.findall(group):
            lo, hi = int(a), int(b)
            if 0 < hi - lo <= 15:
                refs.extend(f"reg:{n}" for n in range(lo, hi + 1))
        for num, suffix in REG_NUM_RE.findall(group):
            refs.append(f"reg:{int(num)}{suffix}")
    for roman in APPENDIX_REF_RE.findall(body):
        refs.append(f"app:{roman}")
    own = f"reg:{own_reg}" if own_reg else None
    return sorted({r for r in refs if r != own})


def join_lines(lines: list[Line]) -> str:
    out = ""
    for line in lines:
        if not out:
            out = line.text
        elif NEW_LINE_MARKERS.match(line.text) or SUBREG_RE.match(line.text):
            out += "\n" + line.text
        else:
            out += " " + line.text
    return out


class TokenCounter:
    def __init__(self, model_name: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def __call__(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True))


def _header(doc_title: str, unit: Unit) -> str:
    parts = [doc_title]
    if unit.kind in ("regulation", "chapter_overview"):
        if unit.chapter:
            parts.append(f"Chapter {unit.chapter}" + (f": {unit.chapter_title}" if unit.chapter_title else ""))
        if unit.section:
            parts.append(f"Section {unit.section}" + (f": {unit.section_title}" if unit.section_title else ""))
        if unit.subheading:
            parts.append(unit.subheading)
        if unit.kind == "regulation":
            parts.append(f"Regulation {unit.reg_no}: {unit.title}")
        else:
            parts.append("Chapter overview")
    elif unit.kind in ("appendix", "form"):
        parts.append(f"Appendix {unit.appendix}" + (f": {unit.appendix_title}" if unit.appendix_title else ""))
        if unit.kind == "form":
            parts.append(unit.title)
    else:
        parts.append(unit.title)
    return " > ".join(p for p in parts if p)


def _split_lines(lines: list[Line], pattern: re.Pattern) -> list[list[Line]]:
    groups: list[list[Line]] = []
    for line in lines:
        if not groups or pattern.match(line.text):
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def _split_to_budget(lines: list[Line], budget: int, count, overlap: int) -> list[list[Line]]:
    """Split at sub-regulations, then clauses, then lines, so each piece fits the budget."""
    if count(join_lines(lines)) <= budget:
        return [lines]
    for pattern in (SUBREG_RE, CLAUSE_RE):
        groups = _split_lines(lines, pattern)
        if len(groups) > 1:
            pieces: list[list[Line]] = []
            for g in groups:
                pieces.extend(_split_to_budget(g, budget, count, overlap) if count(join_lines(g)) > budget else [g])
            return _pack(pieces, budget, count)
    return _line_windows(lines, budget, count, overlap)


def _line_windows(lines: list[Line], budget: int, count, overlap: int) -> list[list[Line]]:
    windows: list[list[Line]] = []
    window: list[Line] = []
    for line in lines:
        if window and count(join_lines(window + [line])) > budget:
            windows.append(window)
            carry: list[Line] = []
            for prev in reversed(window):
                if count(join_lines([prev] + carry)) > overlap:
                    break
                carry.insert(0, prev)
            window = carry
        window.append(line)
    if window:
        windows.append(window)
    return windows


def _pack(pieces: list[list[Line]], budget: int, count) -> list[list[Line]]:
    packed: list[list[Line]] = []
    for piece in pieces:
        if packed and count(join_lines(packed[-1] + piece)) <= budget:
            packed[-1] = packed[-1] + piece
        else:
            packed.append(list(piece))
    return packed


def _merge_small_appendix_units(units: list[Unit], budget: int, count) -> list[Unit]:
    merged: list[Unit] = []
    for unit in units:
        prev = merged[-1] if merged else None
        if (prev and unit.kind == "appendix" and prev.kind == "appendix" and prev.appendix == unit.appendix
                and count(join_lines(prev.lines + unit.lines)) <= budget):
            prev.lines.extend(unit.lines)
            continue
        merged.append(unit)
    return merged


def build_chunks(units: list[Unit], doc_id: str, doc_title: str, source_file: str,
                 count, max_tokens: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    units = _merge_small_appendix_units(units, max_tokens // 2, count)
    seen: dict[str, int] = {}
    for unit in units:
        header = _header(doc_title, unit)
        budget = max_tokens - count(header) - 12
        pieces = _split_to_budget(unit.lines, budget, count, overlap)
        key = unit.key
        if key in seen:
            seen[key] += 1
            key = f"{key}-{seen[key]}"
        else:
            seen[key] = 1
        unit_refs = extract_refs(join_lines(unit.lines), unit.reg_no)
        for idx, piece in enumerate(pieces, start=1):
            body = join_lines(piece)
            part_header = header + (f" (part {idx} of {len(pieces)})" if len(pieces) > 1 else "")
            text = f"{part_header}\n{body}"
            chunk_key = key if len(pieces) == 1 else f"{key}-p{idx}"
            chunks.append(Chunk(
                chunk_id=f"{doc_id}::{chunk_key}", doc_id=doc_id, doc_title=doc_title, source_file=source_file,
                doc_type=unit.kind, key=chunk_key, title=unit.title, reg_no=unit.reg_no,
                chapter=unit.chapter, chapter_title=unit.chapter_title, section=unit.section,
                section_title=unit.section_title, appendix=unit.appendix,
                page_start=min(l.page for l in piece), page_end=max(l.page for l in piece),
                part=idx, n_parts=len(pieces), refs_out=unit_refs,
                header=part_header, body=body, text=text, n_tokens=count(text),
            ))
    return chunks


def segment_generic_document(lines: list[Line], title: str) -> list[Unit]:
    """Fallback: one unit per page; build_chunks then splits/packs to the token budget."""
    units: list[Unit] = []
    for line in lines:
        if not units or units[-1].lines[-1].page != line.page:
            units.append(Unit(kind="generic", key=f"page-{line.page}", title=f"{title}, page {line.page}"))
        units[-1].lines.append(line)
    return units
