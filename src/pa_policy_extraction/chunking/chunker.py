from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Any

from pa_policy_extraction.config import ChunkingConfig
from pa_policy_extraction.models import ChunkRecord, DocumentParseResult, SectionRecord, TableRecord
from pa_policy_extraction.utils.io import write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash, window_words

LOGGER = get_logger(__name__)


SECTION_RULES = {
    "approval_criteria": [
        "approval criteria",
        "coverage criteria",
        "prior authorization criteria",
        "criteria are met",
        "all of the following",
        "criteria for use",
        "medical necessity",
    ],
    "initial_authorization": [
        "initial authorization",
        "length of authorization",
        "authorization of",
        "authorization may be granted",
        "initial request",
        "approved for",
    ],
    "reauthorization": [
        "reauthorization",
        "renewal",
        "continuation",
        "continuation requests",
        "chart notes",
        "positive clinical response",
        "continued therapy",
        "recertification",
    ],
    "quantity_limit": [
        "quantity limit",
        "quantity limitations",
        "medication quantity limit",
        "induction therapy",
        "maintenance therapy",
        "ql",
        "days supply",
        "dose limit",
        "units",
    ],
    "step_therapy": [
        "step therapy",
        "trial and failure",
        "preferred product",
        "non-preferred",
    ],
    "formulary_table": [
        "targeted immune modulators",
        "drug name",
        "diagnosis",
        "maintenance therapy",
        "indication",
    ],
    "references": [
        "references",
        "bibliography",
        "et al",
        "uptodate",
        "cochrane",
        "press release",
    ],
    "background": [
        "background",
        "fda",
        "clinical trial",
    ],
}

SECTION_PRIORITY = {
    "quantity_limit": 0.22,
    "step_therapy": 0.20,
    "approval_criteria": 0.18,
    "initial_authorization": 0.14,
    "reauthorization": 0.13,
    "formulary_table": 0.10,
    "references": -0.30,
    "background": 0.0,
    "unknown": -0.05,
}


def _section_score(text: str) -> tuple[str, float, float]:
    lowered = normalize_key(text)
    label_scores: dict[str, float] = {}
    for label, terms in SECTION_RULES.items():
        hits = sum(1 for term in terms if term in lowered)
        if hits > 0:
            score = min(1.0, hits / max(len(terms), 1) + 0.35)
            label_scores[label] = score

    if not label_scores:
        return "unknown", 0.0, 0.0

    if "background" in label_scores and any(
        marker in lowered
        for marker in [
            "approval criteria",
            "step therapy",
            "quantity limit",
            "authorization of",
            "continuation requests",
        ]
    ):
        label_scores["background"] = max(0.0, label_scores["background"] - 0.35)

    best_label = max(
        label_scores.keys(),
        key=lambda label: (label_scores[label], SECTION_PRIORITY.get(label, 0.0)),
    )
    best_rule = float(label_scores.get(best_label, 0.0))

    # Lightweight semantic proxy: token overlap with section rule terms.
    tokens = set(lowered.split())
    term_tokens = set(" ".join(SECTION_RULES[best_label]).split())
    semantic = len(tokens & term_tokens) / max(len(term_tokens), 1)
    semantic = round(min(1.0, semantic + 0.15), 3)
    return best_label, round(best_rule, 3), semantic


def _looks_like_references_page(text: str) -> bool:
    lowered = normalize_key(text)
    if not lowered:
        return False
    if "references" in lowered or "bibliography" in lowered:
        return True
    citation_pattern_hits = len(re.findall(r"\b\d{1,3}\(\d{1,3}\):\d{1,5}\b", lowered))
    numbered_ref_hits = len(re.findall(r"\b\d{1,3}\.\s+[a-z]", lowered))
    marker_hits = 0
    for marker in ["et al", "uptodate", "cochrane", "press release", "doi", "revised "]:
        if marker in lowered:
            marker_hits += 1
    return citation_pattern_hits >= 2 or numbered_ref_hits >= 4 or marker_hits >= 3


def _primary_heading(headings: list[str], normalized_text: str, page_num: int) -> str:
    candidates = [normalize_space(h) for h in headings if normalize_space(h)]
    if not candidates:
        return f"Page {page_num}"
    prioritized = []
    for heading in candidates:
        heading_norm = normalize_key(heading)
        if not heading_norm:
            continue
        score = 0.0
        if len(heading) <= 120:
            score += 0.2
        if len(heading.split()) <= 16:
            score += 0.2
        if any(term in heading_norm for terms in SECTION_RULES.values() for term in terms):
            score += 0.7
        if "wellmark blue cross" in heading_norm or "independent licensee" in heading_norm:
            score -= 0.5
        if "coverage policy -" in heading_norm:
            score -= 0.4
        if "page " in heading_norm and len(heading.split()) <= 3:
            score -= 0.2
        prioritized.append((score, heading))
    if prioritized:
        prioritized.sort(key=lambda x: x[0], reverse=True)
        return prioritized[0][1]
    preview = normalize_space(normalized_text[:120])
    return preview if preview else f"Page {page_num}"


class ChunkSectionBuilder:
    def __init__(self, cfg: ChunkingConfig) -> None:
        self.cfg = cfg

    def build_for_document(
        self,
        parsed: DocumentParseResult,
        known_brands: list[str] | None = None,
    ) -> tuple[list[SectionRecord], list[ChunkRecord]]:
        sections = self._build_sections(parsed)
        chunks = self._build_chunks(parsed, sections, known_brands or [])
        return sections, chunks

    def write_artifacts(
        self,
        sections_by_doc: dict[str, list[SectionRecord]],
        chunks_by_doc: dict[str, list[ChunkRecord]],
        out_dir: str | Path,
    ) -> None:
        out_dir = Path(out_dir)
        all_sections = [s.to_dict() for rows in sections_by_doc.values() for s in rows]
        all_chunks = [c.to_dict() for rows in chunks_by_doc.values() for c in rows]
        write_jsonl(out_dir / "section_records.jsonl", all_sections)
        write_jsonl(out_dir / "chunk_records.jsonl", all_chunks)

    def _build_sections(self, parsed: DocumentParseResult) -> list[SectionRecord]:
        sections: list[SectionRecord] = []
        current_pages: list[int] = []
        current_heading = ""
        current_label = "unknown"
        current_rule = 0.0
        current_sem = 0.0

        for page in parsed.pages:
            heading = _primary_heading(page.headings, page.normalized_text, page.page)
            base_text = f"{heading} {page.normalized_text[:1200]}"
            label, rule_score, semantic_score = _section_score(base_text)
            lowered = normalize_key(base_text)
            if _looks_like_references_page(page.normalized_text) and not any(
                marker in lowered
                for marker in [
                    "approval criteria",
                    "coverage criteria",
                    "step therapy",
                    "quantity limit",
                    "authorization of",
                    "continuation requests",
                ]
            ):
                label = "references"
                rule_score = max(rule_score, 0.82)
                semantic_score = max(semantic_score, 0.62)

            should_split = False
            if not current_pages:
                should_split = True
            elif heading and heading != current_heading:
                should_split = True
            elif label != "unknown" and label != current_label and rule_score >= 0.5:
                should_split = True

            if should_split and current_pages:
                sections.append(
                    self._finalize_section(
                        parsed.filename,
                        current_pages,
                        current_heading,
                        current_label,
                        current_rule,
                        current_sem,
                        continuation=0.0,
                        entity=0.0,
                    )
                )
                current_pages = []

            if not current_pages:
                current_heading = heading or f"Page {page.page}"
                current_label = label
                current_rule = rule_score
                current_sem = semantic_score

            current_pages.append(page.page)

        if current_pages:
            sections.append(
                self._finalize_section(
                    parsed.filename,
                    current_pages,
                    current_heading,
                    current_label,
                    current_rule,
                    current_sem,
                    continuation=0.0,
                    entity=0.0,
                )
            )

        # Update continuation score post-hoc for neighboring same-type sections.
        for i in range(1, len(sections)):
            prev = sections[i - 1]
            curr = sections[i]
            if prev.section_type == curr.section_type and curr.start_page == prev.end_page + 1:
                curr.continuation_score = 0.9
                curr.confidence = round(min(1.0, curr.confidence + 0.1), 3)

        return sections

    def _build_chunks(
        self,
        parsed: DocumentParseResult,
        sections: list[SectionRecord],
        known_brands: list[str],
    ) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        page_by_num = {p.page: p for p in parsed.pages}
        section_by_page: dict[int, SectionRecord] = {}
        for section in sections:
            for p in range(section.start_page, section.end_page + 1):
                section_by_page[p] = section

        # Page chunks
        for page in parsed.pages:
            section = section_by_page.get(page.page)
            section_id = section.section_id if section else f"{parsed.filename}::section::page{page.page}"
            section_type = section.section_type if section else "unknown"
            chunks.append(
                ChunkRecord(
                    filename=parsed.filename,
                    chunk_id=f"{section_id}::page_chunk::{page.page}",
                    section_id=section_id,
                    page_start=page.page,
                    page_end=page.page,
                    heading=section.heading if section else "",
                    section_type=section_type,
                    chunk_type="page_chunk",
                    text=page.normalized_text,
                    word_count=len(page.normalized_text.split()),
                    parser_quality=page.parser_quality,
                )
            )

        # Section + sliding chunks
        for section in sections:
            text_parts = [page_by_num[p].normalized_text for p in range(section.start_page, section.end_page + 1) if p in page_by_num]
            merged_text = normalize_space(" ".join(text_parts))
            sec_chunk_id = f"{section.section_id}::section_chunk::{short_hash(merged_text)}"
            chunks.append(
                ChunkRecord(
                    filename=parsed.filename,
                    chunk_id=sec_chunk_id,
                    section_id=section.section_id,
                    page_start=section.start_page,
                    page_end=section.end_page,
                    heading=section.heading,
                    section_type=section.section_type,
                    chunk_type="section_chunk",
                    text=merged_text,
                    word_count=len(merged_text.split()),
                    parser_quality="easy" if section.confidence >= 0.75 else "medium",
                )
            )

            words = merged_text.split()
            for i, win in enumerate(window_words(words, self.cfg.max_chunk_words, self.cfg.overlap_words)):
                if len(win) < self.cfg.min_chunk_words:
                    continue
                win_text = " ".join(win)
                chunks.append(
                    ChunkRecord(
                        filename=parsed.filename,
                        chunk_id=f"{section.section_id}::slide::{i}::{short_hash(win_text)}",
                        section_id=section.section_id,
                        page_start=section.start_page,
                        page_end=section.end_page,
                        heading=section.heading,
                        section_type=section.section_type,
                        chunk_type="sliding_window",
                        text=win_text,
                        word_count=len(win),
                        parser_quality="easy" if section.confidence >= 0.75 else "medium",
                    )
                )

        # Table-row chunks
        chunks.extend(self._table_row_chunks(parsed.filename, parsed.tables, section_by_page))

        # Brand window chunks
        if known_brands:
            chunks.extend(self._brand_window_chunks(parsed.filename, sections, chunks, known_brands))

        # De-duplicate by id then by text hash.
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        grouped: dict[tuple[str, str, int, int], ChunkRecord] = {}
        for chunk in by_id.values():
            key = (
                chunk.filename,
                short_hash(chunk.text),
                chunk.page_start,
                chunk.page_end,
            )
            if key not in grouped:
                grouped[key] = chunk
        return list(grouped.values())

    @staticmethod
    def _table_row_chunks(
        filename: str,
        tables: list[TableRecord],
        section_by_page: dict[int, SectionRecord],
    ) -> list[ChunkRecord]:
        rows: list[ChunkRecord] = []
        for table in tables:
            if not ChunkSectionBuilder._is_policy_table(table):
                continue
            section = section_by_page.get(table.page)
            section_id = section.section_id if section else f"{filename}::section::page{table.page}"
            section_type = section.section_type if section else "formulary_table"
            table_text = normalize_key(" ".join(table.headers) + " " + table.nearby_text)
            if "quantity limit" in table_text or "quantity limitations" in table_text:
                section_type = "quantity_limit"
            elif section_type == "unknown":
                if any(k in table_text for k in ["diagnosis", "induction therapy", "maintenance therapy", "drug"]):
                    section_type = "formulary_table"
            header_line = " | ".join(table.headers)
            for i, row in enumerate(table.rows):
                row_line = " | ".join(row)
                text = f"TABLE HEADER: {header_line}\nTABLE ROW: {row_line}\nCONTEXT: {table.nearby_text[:600]}"
                rows.append(
                    ChunkRecord(
                        filename=filename,
                        chunk_id=f"{table.table_id}::row::{i}::{short_hash(row_line)}",
                        section_id=section_id,
                        page_start=table.page,
                        page_end=table.page,
                        heading=section.heading if section else "Table",
                        section_type=section_type,
                        chunk_type="table_row_chunk",
                        text=text,
                        word_count=len(text.split()),
                        parser_quality="easy",
                        table_context={"table_id": table.table_id, "row_index": i},
                    )
                )
        return rows

    @staticmethod
    def _is_policy_table(table: TableRecord) -> bool:
        rows_count = len(table.rows)
        if rows_count == 0:
            return False
        combined = normalize_key(" ".join(table.headers) + " " + table.nearby_text + " " + table.caption)
        if not combined:
            return False
        noise_terms = [
            "references",
            "policy history",
            "clinical trial",
            "et al",
            "cochrane",
            "journal",
            "lancet",
            "double blind",
            "randomized",
        ]
        if any(term in combined for term in noise_terms):
            return False
        if rows_count > 180 and "quantity limit" not in combined:
            return False
        policy_terms = [
            "approval criteria",
            "quantity limit",
            "quantity limitations",
            "diagnosis",
            "induction therapy",
            "maintenance therapy",
            "authorization",
            "member",
            "step therapy",
            "tb",
            "specialist",
            "drug",
        ]
        if any(term in combined for term in policy_terms):
            return True
        return False

    @staticmethod
    def _brand_window_chunks(
        filename: str,
        sections: list[SectionRecord],
        chunks: list[ChunkRecord],
        known_brands: list[str],
    ) -> list[ChunkRecord]:
        out: list[ChunkRecord] = []
        keys = [normalize_key(x) for x in known_brands if x]
        for chunk in chunks:
            lowered = normalize_key(chunk.text)
            if not any(k and k in lowered for k in keys):
                continue
            words = chunk.text.split()
            if len(words) <= 500:
                continue
            half = 250
            mid = len(words) // 2
            window = words[max(0, mid - half) : min(len(words), mid + half)]
            text = " ".join(window)
            section = next((s for s in sections if s.section_id == chunk.section_id), None)
            out.append(
                ChunkRecord(
                    filename=filename,
                    chunk_id=f"{chunk.chunk_id}::brand_window::{short_hash(text)}",
                    section_id=chunk.section_id,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    heading=chunk.heading,
                    section_type=chunk.section_type,
                    chunk_type="brand_window_chunk",
                    text=text,
                    word_count=len(window),
                    parser_quality=chunk.parser_quality,
                    scope_hint="brand_specific" if section and section.section_type in {"step_therapy", "approval_criteria"} else "unknown",
                )
            )
        return out

    @staticmethod
    def _finalize_section(
        filename: str,
        pages: list[int],
        heading: str,
        section_type: str,
        rule_score: float,
        semantic_score: float,
        continuation: float,
        entity: float,
    ) -> SectionRecord:
        start = min(pages)
        end = max(pages)
        base = f"{filename}::{start}::{end}::{normalize_key(heading)}::{section_type}"
        section_id = f"{filename}::section::{short_hash(base)}"
        confidence = round(
            min(
                1.0,
                (0.45 * rule_score) + (0.35 * semantic_score) + (0.10 * continuation) + (0.10 * entity),
            ),
            3,
        )
        return SectionRecord(
            filename=filename,
            section_id=section_id,
            start_page=start,
            end_page=end,
            heading=heading,
            section_type=section_type,
            rule_score=rule_score,
            semantic_score=semantic_score,
            continuation_score=continuation,
            entity_score=entity,
            confidence=confidence,
        )


def summarize_section_types(sections: list[SectionRecord]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for section in sections:
        out[section.section_type] += 1
    return dict(out)
