from __future__ import annotations

from pathlib import Path
from typing import Any

from pa_policy_extraction.models import AtomicFact, DerivedField, ExtractionResult, FieldValue, ValidationReport
from pa_policy_extraction.utils.io import append_jsonl, write_jsonl
from pa_policy_extraction.utils.text import normalize_key, short_hash


FIELD_TO_FACT_TYPE = {
    "Age": "age_requirement",
    "Step Therapy Requirements Documented in Policy": "step_requirement",
    "Number of Steps through Brands": "step_requirement",
    "Number of Steps through Generic": "step_requirement",
    "Step through-Phototherapy": "step_requirement",
    "TB Test required": "tb_requirement",
    "Quantity Limits": "quantity_limit",
    "Specialist Types": "specialist_requirement",
    "Initial Authorization Duration(in-months)": "initial_authorization_duration",
    "Reauthorization Duration(in-months)": "reauthorization_duration",
    "Reauthorization Required": "reauthorization_requirement",
    "Reauthorization Requirements Documented in Policy": "reauthorization_requirement",
}


class FactGraphBuilder:
    def __init__(self) -> None:
        self.fact_nodes: list[dict[str, Any]] = []
        self.fact_edges: list[dict[str, Any]] = []

    def commit_row(
        self,
        extraction: ExtractionResult,
        validation: ValidationReport,
    ) -> tuple[list[AtomicFact], list[DerivedField]]:
        errors = {i.field_name for i in validation.issues if i.severity == "error"}
        facts: list[AtomicFact] = []
        derived_fields: list[DerivedField] = []

        for field_name, fv in extraction.fields.items():
            if field_name in errors:
                status = "rejected"
            elif validation.status == "warn":
                status = "accepted_with_warnings"
            else:
                status = "accepted"

            fact_type = FIELD_TO_FACT_TYPE.get(field_name, "policy_fact")
            fact_id = f"fact::{normalize_key(extraction.filename)}::{normalize_key(extraction.brand)}::{short_hash(field_name)}"
            scope = fv.scope if fv.scope else "unclear"
            requirement_mode = _requirement_mode(field_name, fv)
            evidence_span_ids = [f"{extraction.filename}::page::{p}::field::{short_hash(field_name)}" for p in fv.evidence_pages]

            fact = AtomicFact(
                fact_id=fact_id,
                filename=extraction.filename,
                brand=extraction.brand,
                indication=extraction.indication,
                fact_type=fact_type,
                value=fv.value,
                normalized_value=_normalize_value(field_name, fv.value),
                scope=scope,
                requirement_mode=requirement_mode,
                entity_refs=[],
                evidence_span_ids=evidence_span_ids,
                validator_status=status,
                confidence=fv.confidence,
            )
            facts.append(fact)

            field_id = f"field::{normalize_key(extraction.filename)}::{normalize_key(extraction.brand)}::{short_hash(field_name + str(fv.value))}"
            derived = DerivedField(
                field_id=field_id,
                filename=extraction.filename,
                brand=extraction.brand,
                indication=extraction.indication,
                field_name=field_name,
                value=fv.value,
                derived_from_fact_ids=[fact.fact_id],
                supporting_evidence_span_ids=evidence_span_ids,
                validator_status=status,
                confidence=fv.confidence,
            )
            derived_fields.append(derived)

        self._add_graph_rows(facts, derived_fields)
        return facts, derived_fields

    def write_graph_artifacts(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        write_jsonl(out_dir / "fact_nodes.jsonl", self.fact_nodes)
        write_jsonl(out_dir / "fact_edges.jsonl", self.fact_edges)

    def append_row_artifacts(self, out_dir: str | Path, facts: list[AtomicFact], derived_fields: list[DerivedField]) -> None:
        out_dir = Path(out_dir)
        for fact in facts:
            append_jsonl(out_dir / "fact_nodes.jsonl", _fact_node_row(fact))
        for dfield in derived_fields:
            append_jsonl(out_dir / "fact_nodes.jsonl", _field_node_row(dfield))
            for fact_id in dfield.derived_from_fact_ids:
                append_jsonl(
                    out_dir / "fact_edges.jsonl",
                    {
                        "source": fact_id,
                        "target": dfield.field_id,
                        "edge_type": "supports_field",
                        "confidence": dfield.confidence,
                    },
                )

    def _add_graph_rows(self, facts: list[AtomicFact], derived_fields: list[DerivedField]) -> None:
        for fact in facts:
            self.fact_nodes.append(_fact_node_row(fact))
        for dfield in derived_fields:
            self.fact_nodes.append(_field_node_row(dfield))
            for fact_id in dfield.derived_from_fact_ids:
                self.fact_edges.append(
                    {
                        "source": fact_id,
                        "target": dfield.field_id,
                        "edge_type": "supports_field",
                        "confidence": dfield.confidence,
                    }
                )
            for span_id in dfield.supporting_evidence_span_ids:
                self.fact_edges.append(
                    {
                        "source": dfield.field_id,
                        "target": span_id,
                        "edge_type": "field_supported_by_evidence",
                        "confidence": dfield.confidence,
                    }
                )


def _normalize_value(field_name: str, value: Any) -> Any:
    if field_name in {"Initial Authorization Duration(in-months)", "Reauthorization Duration(in-months)"}:
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return value


def _requirement_mode(field_name: str, fv: FieldValue) -> str:
    if field_name == "Step through-Phototherapy":
        return "mandatory" if fv.value == "Yes" else "optional_alternative"
    if field_name in {"Number of Steps through Brands", "Number of Steps through Generic"}:
        if isinstance(fv.value, int) and fv.value > 0:
            return "mandatory"
        return "not_applicable"
    if field_name in {"TB Test required", "Reauthorization Required"}:
        return "mandatory" if fv.value == "Yes" else "not_applicable"
    return "unclear"


def _fact_node_row(fact: AtomicFact) -> dict[str, Any]:
    return {
        "node_id": fact.fact_id,
        "node_type": "Fact",
        "filename": fact.filename,
        "brand": fact.brand,
        "indication": fact.indication,
        "fact_type": fact.fact_type,
        "value": fact.value,
        "normalized_value": fact.normalized_value,
        "scope": fact.scope,
        "validator_status": fact.validator_status,
        "confidence": fact.confidence,
    }


def _field_node_row(dfield: DerivedField) -> dict[str, Any]:
    return {
        "node_id": dfield.field_id,
        "node_type": "Field",
        "filename": dfield.filename,
        "brand": dfield.brand,
        "indication": dfield.indication,
        "field_name": dfield.field_name,
        "value": dfield.value,
        "validator_status": dfield.validator_status,
        "confidence": dfield.confidence,
    }

