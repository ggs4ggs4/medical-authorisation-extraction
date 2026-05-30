from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
import pdfplumber

from pa_policy_extraction.models import DocumentParseResult, PageRecord, TableRecord
from pa_policy_extraction.utils.io import write_json, write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_space, preprocess_extracted_text, short_hash

LOGGER = get_logger(__name__)


def _detect_headings(page_text: str) -> list[str]:
    lines = [normalize_space(line) for line in page_text.splitlines()]
    out: list[str] = []
    for line in lines:
        if not line:
            continue
        if line.isupper() and 3 <= len(line) <= 120:
            out.append(line)
            continue
        heading_keys = [
            "approval criteria",
            "coverage criteria",
            "step therapy",
            "quantity limit",
            "length of authorization",
            "authorization",
            "reauthorization",
            "renewal",
            "continuation",
            "targeted immune modulators",
        ]
        lowered = line.lower()
        if any(key in lowered for key in heading_keys) and len(line) <= 140:
            out.append(line)
    return out[:8]


def _parser_quality(raw_text: str, cleaned_text: str) -> tuple[str, list[str], float]:
    flags: list[str] = []
    cleaned = normalize_space(cleaned_text)
    length = len(cleaned)
    if length < 45:
        flags.append("low_text")
    odd_chars = sum(1 for ch in raw_text if ord(ch) > 127)
    odd_ratio = (odd_chars / max(len(raw_text), 1)) if raw_text else 0.0
    if odd_ratio > 0.25:
        flags.append("garbled_text")
    if not cleaned:
        flags.append("empty_text")

    if "empty_text" in flags:
        return "hard", flags, 0.15
    if "garbled_text" in flags:
        return "hard", flags, 0.25
    if "low_text" in flags:
        return "medium", flags, 0.55
    return "easy", flags, 0.9


def _table_to_markdown(table: list[list[Any]]) -> str:
    if not table:
        return ""
    str_rows = [[normalize_space("" if cell is None else str(cell)) for cell in row] for row in table]
    width = max(len(row) for row in str_rows)
    padded = [row + [""] * (width - len(row)) for row in str_rows]
    header = padded[0]
    sep = ["---"] * width
    body = padded[1:] if len(padded) > 1 else []
    out_lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for row in body:
        out_lines.append("| " + " | ".join(row) + " |")
    return "\n".join(out_lines)


class PDFParser:
    def __init__(self, pdf_dir: str | Path) -> None:
        self.pdf_dir = Path(pdf_dir)

    def parse_document(self, filename: str) -> DocumentParseResult:
        pdf_path = self.pdf_dir / filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        pages: list[PageRecord] = []
        tables: list[TableRecord] = []

        doc = fitz.open(pdf_path)
        page_scores: list[float] = []
        parse_flags: set[str] = set()
        try:
            for i in range(doc.page_count):
                page = doc.load_page(i)
                raw_text = page.get_text("text") or ""
                # First preprocessing step: normalize text before any downstream use.
                clean_multiline = preprocess_extracted_text(raw_text, preserve_linebreaks=True)
                normalized = preprocess_extracted_text(raw_text)
                quality, flags, score = _parser_quality(raw_text, normalized)
                headings = _detect_headings(clean_multiline)
                pages.append(
                    PageRecord(
                        filename=filename,
                        page=i + 1,
                        text=clean_multiline,
                        normalized_text=normalized,
                        text_length=len(normalized),
                        headings=headings,
                        parser_quality=quality,
                        quality_flags=flags,
                    )
                )
                page_scores.append(score)
                for flag in flags:
                    parse_flags.add(flag)

            tables.extend(self._extract_tables(filename, pdf_path, pages))
        finally:
            doc.close()

        score = sum(page_scores) / max(len(page_scores), 1)
        parse_status = "success" if pages else "failed"
        result = DocumentParseResult(
            filename=filename,
            pdf_path=str(pdf_path),
            page_count=len(pages),
            pages=pages,
            tables=tables,
            parse_status=parse_status,
            parse_quality_score=round(score, 3),
            parse_flags=sorted(parse_flags),
        )
        return result

    def parse_many(self, filenames: list[str]) -> list[DocumentParseResult]:
        results: list[DocumentParseResult] = []
        for name in filenames:
            try:
                parsed = self.parse_document(name)
                LOGGER.info(
                    "Parsed %s | pages=%s | tables=%s | score=%.3f",
                    name,
                    parsed.page_count,
                    len(parsed.tables),
                    parsed.parse_quality_score,
                )
                results.append(parsed)
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Failed to parse %s: %s", name, exc)
        return results

    def write_artifacts(self, results: list[DocumentParseResult], output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        per_page_rows: list[dict[str, Any]] = []
        parser_report_rows: list[dict[str, Any]] = []
        for result in results:
            write_json(output_dir / "parsed_docs" / f"{result.filename}.json", result.to_dict())
            for page in result.pages:
                per_page_rows.append(page.to_dict())
            parser_report_rows.append(
                {
                    "filename": result.filename,
                    "page_count": result.page_count,
                    "table_count": len(result.tables),
                    "parse_status": result.parse_status,
                    "parse_quality_score": result.parse_quality_score,
                    "parse_flags": ";".join(result.parse_flags),
                }
            )

        write_jsonl(output_dir / "page_records.jsonl", per_page_rows)
        write_jsonl(output_dir / "table_records.jsonl", [t.to_dict() for r in results for t in r.tables])
        write_json(output_dir / "parser_report.json", parser_report_rows)

    def _extract_tables(self, filename: str, pdf_path: Path, pages: list[PageRecord]) -> list[TableRecord]:
        tables: list[TableRecord] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                try:
                    extracted = page.extract_tables() or []
                except Exception:  # noqa: BLE001
                    extracted = []
                for t_idx, table in enumerate(extracted):
                    if not table:
                        continue
                    clean_table = [
                        [preprocess_extracted_text("" if cell is None else str(cell)) for cell in row]
                        for row in table
                    ]
                    markdown = _table_to_markdown(clean_table)
                    row_count = len(clean_table)
                    col_count = max((len(row) for row in clean_table), default=0)
                    nearby_text = pages[page_index - 1].normalized_text[:1200] if page_index - 1 < len(pages) else ""
                    headers = clean_table[0] if row_count > 0 else []
                    rows = [
                        [normalize_space(cell) for cell in row]
                        for row in clean_table[1:]
                    ]
                    table_id = f"{filename}::page{page_index}::table{t_idx}::{short_hash(markdown)}"
                    caption = f"rows={row_count}, cols={col_count}"
                    tables.append(
                        TableRecord(
                            filename=filename,
                            table_id=table_id,
                            page=page_index,
                            headers=headers,
                            rows=rows,
                            markdown=markdown,
                            caption=caption,
                            nearby_text=nearby_text,
                        )
                    )
        return tables
