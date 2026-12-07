import re

from ingest.extract import Line

PAGE_MARKER = re.compile(r"^\s*--\s*\d+\s+of\s+\d+\s*--\s*$")
BARE_PAGE_NUMBER = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE)
SPACED_CAPS = re.compile(r"\b(?:[A-Z] ){2,}[A-Z]\b")
MULTISPACE = re.compile(r"[ \t\u00a0]+")
FILL_IN_LEADERS = re.compile(r"(?:\.\s?){4,}|\u2026{2,}|_{3,}|-{4,}")

# Line-break hyphens are dropped ("Appren-\ntices" -> "Apprentices") unless the first
# fragment is a prefix that is genuinely hyphenated in this kind of text.
KEEP_HYPHEN_PREFIXES = {
    "court", "sub", "non", "self", "ex", "vice", "co", "re", "pre", "half", "full",
    "ill", "well", "inter", "post", "cross", "counter", "under", "over", "quasi",
}

QUOTE_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def _normalise(text: str) -> str:
    text = text.translate(QUOTE_MAP)
    text = SPACED_CAPS.sub(lambda m: m.group(0).replace(" ", ""), text)
    text = FILL_IN_LEADERS.sub(" ___ ", text)
    return MULTISPACE.sub(" ", text).strip()


def clean_lines(lines: list[Line]) -> list[Line]:
    cleaned: list[Line] = []
    for line in lines:
        if PAGE_MARKER.match(line.text) or BARE_PAGE_NUMBER.match(line.text):
            continue
        text = _normalise(line.text)
        if text:
            cleaned.append(Line(text=text, page=line.page))
    return _join_hyphenated(cleaned)


def _join_hyphenated(lines: list[Line]) -> list[Line]:
    out: list[Line] = []
    i = 0
    while i < len(lines):
        current = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        match = re.search(r"([A-Za-z]+)-$", current.text)
        if match and nxt and re.match(r"[a-z]", nxt.text):
            fragment = match.group(1).lower()
            joiner = "-" if fragment in KEEP_HYPHEN_PREFIXES else ""
            first_word, _, rest = nxt.text.partition(" ")
            merged = current.text[:-1] + joiner + first_word
            out.append(Line(text=merged, page=current.page))
            if rest:
                lines[i + 1] = Line(text=rest, page=nxt.page)
                i += 1
            else:
                i += 2
            continue
        out.append(current)
        i += 1
    return out
