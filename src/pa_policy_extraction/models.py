from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


OUTPUT_COLUMNS = [
    "Filename",
    "Brand",
    "Age",
    "Step Therapy Requirements Documented in Policy",
    "Number of Steps through Brands",
    "Number of Steps through Generic",
    "Step through-Phototherapy",
    "TB Test required",
    "Quantity Limits",
    "Specialist Types",
    "Initial Authorization Duration(in-months)",
    "Reauthorization Duration(in-months)",
    "Reauthorization Required",
    "Reauthorization Requirements Documented in Policy",
    "Access Score",
]


@dataclass
class SubmissionRow:
    row_index: int
    filename: str
    brand: str


@dataclass
class WorkbookContext:
    submissions: list[SubmissionRow]
    output_columns: list[str]
    business_rules_registry: dict[str, Any]
    reference_examples: list[dict[str, Any]]


@dataclass
class PageRecord:
    filename: str
    page: int
    text: str
    normalized_text: str
    text_length: int
    headings: list[str]
    parser_quality: str
    quality_flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TableRecord:
    filename: str
    table_id: str
    page: int
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    caption: str
    nearby_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentParseResult:
    filename: str
    pdf_path: str
    page_count: int
    pages: list[PageRecord]
    tables: list[TableRecord]
    parse_status: str
    parse_quality_score: float
    parse_flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pages"] = [p.to_dict() for p in self.pages]
        payload["tables"] = [t.to_dict() for t in self.tables]
        return payload


@dataclass
class SectionRecord:
    filename: str
    section_id: str
    start_page: int
    end_page: int
    heading: str
    section_type: str
    rule_score: float
    semantic_score: float
    continuation_score: float
    entity_score: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    filename: str
    chunk_id: str
    section_id: str
    page_start: int
    page_end: int
    heading: str
    section_type: str
    chunk_type: str
    text: str
    word_count: int
    parser_quality: str
    scope_hint: str = "unknown"
    table_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EntityMention:
    filename: str
    chunk_id: str
    entity_id: str
    entity_type: str
    surface_text: str
    canonical_id: str | None
    page: int
    start_char: int
    end_char: int
    source_layer: str
    confidence: float
    matched_pattern: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphNode:
    node_id: str
    node_type: str
    filename: str
    page: int | None
    section_id: str | None
    text: str | None
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str
    filename: str
    page: int | None
    section_id: str | None
    confidence: str
    weight: float
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalCandidate:
    canonical_id: str
    candidate_type: str
    filename: str
    page: int
    section_id: str
    section_type: str
    text: str
    scope_hint: str
    entities: list[str]
    retrieval_routes: list[str]
    route_scores: dict[str, float]
    graph_paths: list[list[str]]
    dense_score: float
    keyword_hits: list[str]
    entity_hits: list[str]
    final_score: float
    kept_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidencePacket:
    filename: str
    brand: str
    indication_assumption: str
    parameter_family: str
    aliases: list[str]
    business_rules: dict[str, Any]
    snippets: list[dict[str, Any]]
    validator_concerns: list[str]
    graph_paths: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FieldValue:
    field_name: str
    value: Any
    evidence_pages: list[int]
    evidence_quotes: list[str]
    scope: str
    confidence: str
    flags: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionResult:
    filename: str
    brand: str
    indication: str
    fields: dict[str, FieldValue]
    model_name: str
    raw_output: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fields"] = {k: v.to_dict() for k, v in self.fields.items()}
        return payload


@dataclass
class ValidationIssue:
    field_name: str
    validator: str
    severity: str
    code: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    filename: str
    brand: str
    issues: list[ValidationIssue]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "brand": self.brand,
            "status": self.status,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass
class AtomicFact:
    fact_id: str
    filename: str
    brand: str
    indication: str
    fact_type: str
    value: Any
    normalized_value: Any
    scope: str
    requirement_mode: str
    entity_refs: list[str]
    evidence_span_ids: list[str]
    validator_status: str
    confidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DerivedField:
    field_id: str
    filename: str
    brand: str
    indication: str
    field_name: str
    value: Any
    derived_from_fact_ids: list[str]
    supporting_evidence_span_ids: list[str]
    validator_status: str
    confidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingRecord:
    filename: str
    brand: str
    parameter_family: str
    parse_quality_score: float
    dictionary_confidence: float
    section_confidence: float
    graph_path_strength: float
    retrieval_coverage: float
    evidence_map_completeness: float
    extraction_confidence: float
    validator_status: str
    conflict_count: int
    score_sensitivity: float
    routing_decision: str
    recommended_next_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
