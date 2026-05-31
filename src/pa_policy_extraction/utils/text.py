from __future__ import annotations

import hashlib
import re
from typing import Iterable


WHITESPACE_RE = re.compile(r"\s+")
NON_ASCII_SAFE_RE = re.compile(r"[^\x09\x0A\x0D\x20-\x7E]")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
BOILERPLATE_LINE_PATTERNS = (
    re.compile(r"^wellmark blue cross and blue shield is an independent licensee", re.IGNORECASE),
    re.compile(r"^coverage policy\s*-\s*", re.IGNORECASE),
    re.compile(r"^pharmacy policy bulletin[:\s-]", re.IGNORECASE),
    re.compile(r"^this policy (does not|may not) constitute medical advice", re.IGNORECASE),
    re.compile(r"^\d{4}\s+wellmark.*all rights reserved\.?$", re.IGNORECASE),
    re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.IGNORECASE),
)

UNICODE_SAFE_REPLACEMENTS = {
    "\u2265": ">=",
    "\u2264": "<=",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
}


def normalize_space(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_key(text: str) -> str:
    base = normalize_space(text).lower()
    base = NON_ASCII_SAFE_RE.sub("", base)
    return base


def preprocess_extracted_text(text: str | None, preserve_linebreaks: bool = False) -> str:
    if text is None:
        return ""
    cleaned = str(text)

    for src, dst in UNICODE_SAFE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)

    # Some fallbacks can include escaped controls as literal text.
    cleaned = cleaned.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    cleaned = CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = NON_ASCII_SAFE_RE.sub(" ", cleaned)

    raw_lines = [normalize_space(line) for line in cleaned.splitlines()]
    lines = [line for line in raw_lines if line and not _is_boilerplate_line(line)]

    if preserve_linebreaks:
        return "\n".join(lines)

    return normalize_space(" ".join(lines))


def _is_boilerplate_line(line: str) -> bool:
    normalized = normalize_key(line)
    if not normalized:
        return True
    for pattern in BOILERPLATE_LINE_PATTERNS:
        if pattern.search(line):
            return True
    if len(normalized) < 28 and normalized.startswith("page "):
        if re.fullmatch(r"page\s+\d+(\s+of\s+\d+)?", normalized):
            return True
    return False


def short_hash(text: str, size: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:size]


def window_words(words: list[str], max_words: int, overlap_words: int) -> Iterable[list[str]]:
    if not words:
        return []
    out: list[list[str]] = []
    start = 0
    step = max(max_words - overlap_words, 1)
    while start < len(words):
        out.append(words[start : start + max_words])
        start += step
    return out


def safe_int(text: str | int | float | None) -> int | None:
    if text is None:
        return None
    if isinstance(text, int):
        return text
    if isinstance(text, float):
        return int(text)
    nums = re.findall(r"\d+", str(text))
    if not nums:
        return None
    return int(nums[0])
