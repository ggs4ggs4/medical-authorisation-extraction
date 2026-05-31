from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pa_policy_extraction.models import ChunkRecord, EntityMention
from pa_policy_extraction.utils.io import write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash

LOGGER = get_logger(__name__)


REQUIREMENT_SIGNALS = [
    "must try",
    "trial and failure",
    "therapeutic failure",
    "experienced therapeutic failure",
    "failed",
    "inadequate response",
    "inadequate response or intolerance",
    "contraindication",
    "intolerance",
    "all of the following",
    "criteria are met",
    "preferred product",
    "non-preferred",
    "step therapy",
    "prior authorization",
    "documentation",
    "positive clinical response",
    "chart notes",
    "renewal",
    "continuation",
    "reauthorization",
]

SPECIALIST_TERMS = [
    "dermatologist",
    "rheumatologist",
    "gastroenterologist",
    "hematologist",
    "oncologist",
    "allergist",
    "immunologist",
    "prescribed by",
    "in consultation with",
    "specialist",
]

THERAPY_TERMS = [
    "methotrexate",
    "leflunomide",
    "sulfasalazine",
    "cyclosporine",
    "acitretin",
    "topical",
    "dmard",
    "non-biologic dmard",
    "biologic",
    "systemic therapy",
    "phototherapy",
    "uvb",
    "puva",
]

TEST_TERMS = [
    "tb test",
    "tuberculosis",
    "latent tb",
    "negative tb",
    "tst",
    "ppd",
    "igra",
    "tuberculin",
]

QUANTITY_SIGNAL_TERMS = [
    "quantity limit",
    "quantity limits",
    "quantity limitations",
    "days supply",
    "induction therapy",
    "maintenance therapy",
    "autoinjectors",
    "prefilled syringes",
]

AGE_PAT = re.compile(
    r"(?:(>=?\s*\d{1,2})\s*(?:years?|yrs?)\s*(?:of age)?(?:\s*or older)?)|(?:adult patients?)",
    flags=re.IGNORECASE,
)
DURATION_PAT = re.compile(
    r"(?:(\d{1,2})\s*(?:months?|mos?))|(?:(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+year)",
    flags=re.IGNORECASE,
)
QUANTITY_PAT = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:mg|ml|units?|vials?|syringes?|pens?|autoinjectors?)\s*(?:per|\/)\s*(?:\d+\s*(?:days?|weeks?|months?)|week|month|year)",
    flags=re.IGNORECASE,
)
QUANTITY_FREQ_PAT = re.compile(
    r"(?:within\s+the\s+first\s+\d+\s*(?:days?|weeks?|months?))|(?:every\s+\d+\s*(?:days?|weeks?|months?))",
    flags=re.IGNORECASE,
)

NUM_WORD_TO_INT = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


class EntityTagger:
    def __init__(self, alias_registry: dict[str, Any]) -> None:
        self.alias_registry = alias_registry
        self.alias_to_brand = self._build_alias_index(alias_registry)
        self.brand_name_set = {normalize_key(x) for x in alias_registry.get("brands", {}).keys()}
        self.all_brand_aliases = sorted(self.alias_to_brand.keys(), key=len, reverse=True)

    def tag_chunks(
        self,
        filename: str,
        chunks: list[ChunkRecord],
    ) -> tuple[list[ChunkRecord], list[EntityMention]]:
        mentions: list[EntityMention] = []
        enriched_chunks: list[ChunkRecord] = []

        for chunk in chunks:
            chunk_mentions = self._tag_chunk(filename, chunk)
            mentions.extend(chunk_mentions)
            enriched_chunks.append(self._attach_scope_hint(chunk, chunk_mentions))

        LOGGER.info(
            "Entity tagging complete | file=%s | chunks=%s | mentions=%s",
            filename,
            len(chunks),
            len(mentions),
        )
        return enriched_chunks, mentions

    def write_artifacts(
        self,
        mentions_by_doc: dict[str, list[EntityMention]],
        chunks_by_doc: dict[str, list[ChunkRecord]],
        out_dir: str | Path,
    ) -> None:
        out_dir = Path(out_dir)
        all_mentions = [m.to_dict() for rows in mentions_by_doc.values() for m in rows]
        all_chunks = [c.to_dict() for rows in chunks_by_doc.values() for c in rows]
        write_jsonl(out_dir / "entity_mentions.jsonl", all_mentions)
        write_jsonl(out_dir / "enriched_chunks.jsonl", all_chunks)

    def _tag_chunk(self, filename: str, chunk: ChunkRecord) -> list[EntityMention]:
        text = chunk.text
        mentions: list[EntityMention] = []

        # Brand/generic aliases.
        for alias in self.all_brand_aliases:
            pattern = re.compile(rf"\b{re.escape(alias)}\b", flags=re.IGNORECASE)
            for m in pattern.finditer(text):
                brand = self.alias_to_brand[alias]
                alias_norm = normalize_key(alias)
                is_brand = alias_norm in self.brand_name_set
                entity_type = "brand_drug" if is_brand else "generic_drug"
                canonical_id = f"drug::{normalize_key(brand)}" if is_brand else f"generic::{alias_norm}"
                mentions.append(
                    self._mk_mention(
                        filename=filename,
                        chunk=chunk,
                        entity_type=entity_type,
                        surface_text=m.group(0),
                        canonical_id=canonical_id,
                        start=m.start(),
                        end=m.end(),
                        source_layer="deterministic",
                        confidence=0.95,
                        matched_pattern="alias",
                    )
                )

        # Requirement signals.
        mentions.extend(self._tag_terms(filename, chunk, REQUIREMENT_SIGNALS, "step_requirement_signal", 0.92))
        mentions.extend(self._tag_terms(filename, chunk, SPECIALIST_TERMS, "specialist_type", 0.9))
        mentions.extend(self._tag_terms(filename, chunk, THERAPY_TERMS, "therapy", 0.85))
        mentions.extend(self._tag_terms(filename, chunk, TEST_TERMS, "tb_test", 0.9))
        mentions.extend(self._tag_terms(filename, chunk, QUANTITY_SIGNAL_TERMS, "quantity_limit", 0.84))

        for m in AGE_PAT.finditer(text):
            raw = m.group(0)
            mentions.append(
                self._mk_mention(
                    filename=filename,
                    chunk=chunk,
                    entity_type="age_eligibility",
                    surface_text=raw,
                    canonical_id=None,
                    start=m.start(),
                    end=m.end(),
                    source_layer="deterministic",
                    confidence=0.88,
                    matched_pattern="age_regex",
                )
            )

        for m in DURATION_PAT.finditer(text):
            raw = m.group(0)
            mentions.append(
                self._mk_mention(
                    filename=filename,
                    chunk=chunk,
                    entity_type="authorization_duration",
                    surface_text=raw,
                    canonical_id=None,
                    start=m.start(),
                    end=m.end(),
                    source_layer="deterministic",
                    confidence=0.84,
                    matched_pattern="duration_regex",
                )
            )

        for m in QUANTITY_PAT.finditer(text):
            raw = m.group(0)
            mentions.append(
                self._mk_mention(
                    filename=filename,
                    chunk=chunk,
                    entity_type="quantity_limit",
                    surface_text=raw,
                    canonical_id=None,
                    start=m.start(),
                    end=m.end(),
                    source_layer="deterministic",
                    confidence=0.86,
                    matched_pattern="quantity_regex",
                )
            )
        for m in QUANTITY_FREQ_PAT.finditer(text):
            raw = m.group(0)
            mentions.append(
                self._mk_mention(
                    filename=filename,
                    chunk=chunk,
                    entity_type="quantity_limit",
                    surface_text=raw,
                    canonical_id=None,
                    start=m.start(),
                    end=m.end(),
                    source_layer="deterministic",
                    confidence=0.82,
                    matched_pattern="quantity_frequency_regex",
                )
            )

        # Deduplicate near-identical mentions.
        uniq: dict[tuple[str, str, int, int], EntityMention] = {}
        for mention in mentions:
            key = (
                mention.chunk_id,
                mention.entity_type,
                mention.start_char,
                mention.end_char,
            )
            uniq[key] = mention
        return list(uniq.values())

    @staticmethod
    def _tag_terms(
        filename: str,
        chunk: ChunkRecord,
        terms: list[str],
        entity_type: str,
        confidence: float,
    ) -> list[EntityMention]:
        out: list[EntityMention] = []
        text = chunk.text
        for term in terms:
            pattern = re.compile(rf"\b{re.escape(term)}\b", flags=re.IGNORECASE)
            for m in pattern.finditer(text):
                out.append(
                    EntityMention(
                        filename=filename,
                        chunk_id=chunk.chunk_id,
                        entity_id=f"{entity_type}::{short_hash(term)}::{m.start()}",
                        entity_type=entity_type,
                        surface_text=normalize_space(m.group(0)),
                        canonical_id=f"{entity_type}::{normalize_key(term)}",
                        page=chunk.page_start,
                        start_char=m.start(),
                        end_char=m.end(),
                        source_layer="deterministic",
                        confidence=confidence,
                        matched_pattern="term_list",
                    )
                )
        return out

    @staticmethod
    def _mk_mention(
        filename: str,
        chunk: ChunkRecord,
        entity_type: str,
        surface_text: str,
        canonical_id: str | None,
        start: int,
        end: int,
        source_layer: str,
        confidence: float,
        matched_pattern: str,
    ) -> EntityMention:
        entity_id = f"{entity_type}::{short_hash(surface_text)}::{start}"
        return EntityMention(
            filename=filename,
            chunk_id=chunk.chunk_id,
            entity_id=entity_id,
            entity_type=entity_type,
            surface_text=normalize_space(surface_text),
            canonical_id=canonical_id,
            page=chunk.page_start,
            start_char=start,
            end_char=end,
            source_layer=source_layer,
            confidence=confidence,
            matched_pattern=matched_pattern,
        )

    @staticmethod
    def _attach_scope_hint(chunk: ChunkRecord, mentions: list[EntityMention]) -> ChunkRecord:
        types = [m.entity_type for m in mentions]
        if "brand_drug" in types:
            scope = "brand_specific"
        elif "generic_drug" in types:
            scope = "generic_specific"
        elif "quantity_limit" in types and chunk.section_type in {"quantity_limit", "formulary_table"}:
            scope = "brand_specific"
        elif "step_requirement_signal" in types and chunk.section_type in {"step_therapy", "approval_criteria"}:
            scope = "class_wide_includes_brand"
        elif chunk.section_type in {"background", "references"}:
            scope = "general_policy"
        else:
            scope = chunk.scope_hint if chunk.scope_hint else "unknown"
        new_chunk = ChunkRecord(**chunk.to_dict())
        new_chunk.scope_hint = scope
        return new_chunk

    @staticmethod
    def _build_alias_index(alias_registry: dict[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for brand, aliases in alias_registry.get("brands", {}).items():
            out[normalize_space(brand)] = brand
            for alias in aliases:
                out[normalize_space(alias)] = brand
        return out


def entity_summary(mentions: list[EntityMention]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for mention in mentions:
        out[mention.entity_type] += 1
    return dict(sorted(out.items()))
