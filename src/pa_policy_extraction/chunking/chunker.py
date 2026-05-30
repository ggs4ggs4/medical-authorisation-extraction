from __future__ import annotations

from collections import defaultdict
from pathlib import Path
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
        "criteria for use",
        "medical necessity",
    ],
    "initial_authorization": [
        "initial authorization",
        "length of authorization",
        "initial request",
        "approved for",
    ],
    "reauthorization": [
        "reauthorization",
        "renewal",
        "continuation",
        "continued therapy",
        "recertification",
    ],
    "quantity_limit": [
        "quantity limit",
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
        "indication",
    ],
    "background": [
        "background",
        "references",
        "fda",
        "clinical trial",
    ],
}


def _section_score(text: str) -> tuple[str, float, float]:
    lowered = normalize_key(text)
    best_label = "unknown"
    best_rule = 0.0
    for label, terms in SECTION_RULES.items():
        hits = sum(1 for term in terms if term in lowered)
        if hits > 0:
            score = min(1.0, hits / max(len(terms), 1) + 0.35)
            if score > best_rule:
                best_rule = score
                best_label = label

    if best_label == "unknown":
        return best_label, 0.0, 0.0

    # Lightweight semantic proxy: token overlap with section rule terms.
    tokens = set(lowered.split())
    term_tokens = set(" ".join(SECTION_RULES[best_label]).split())
    semantic = len(tokens & term_tokens) / max(len(term_tokens), 1)
    semantic = round(min(1.0, semantic + 0.15), 3)
    return best_label, round(best_rule, 3), semantic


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
            heading = page.headings[0] if page.headings else ""
            base_text = f"{heading} {page.normalized_text[:700]}"
            label, rule_score, semantic_score = _section_score(base_text)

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
            section = section_by_page.get(table.page)
            section_id = section.section_id if section else f"{filename}::section::page{table.page}"
            section_type = section.section_type if section else "formulary_table"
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

