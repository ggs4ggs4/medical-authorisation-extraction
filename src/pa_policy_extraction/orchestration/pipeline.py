from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from pa_policy_extraction.chunking.chunker import ChunkSectionBuilder, summarize_section_types
from pa_policy_extraction.config import PipelineConfig
from pa_policy_extraction.dictionary.dictionary_builder import DictionaryBuilder, flatten_alias_registry
from pa_policy_extraction.extraction.evidence_packet import build_evidence_packet
from pa_policy_extraction.extraction.extractor import ExtractionEngine
from pa_policy_extraction.graph.evidence_graph import EvidenceGraphBuilder
from pa_policy_extraction.graph.fact_graph import FactGraphBuilder
from pa_policy_extraction.ingestion.workbook_ingestor import WorkbookIngestor
from pa_policy_extraction.models import OUTPUT_COLUMNS, SubmissionRow
from pa_policy_extraction.ner.entity_tagger import EntityTagger, entity_summary
from pa_policy_extraction.parsing.pdf_parser import PDFParser
from pa_policy_extraction.retrieval.retriever import DocumentRetrievalIndex
from pa_policy_extraction.scoring.access_score import AccessScorer
from pa_policy_extraction.utils.io import append_jsonl, ensure_dir, write_json, write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.orchestration.sanity import run_sanity_suite
from pa_policy_extraction.validation.llm_critic import LLMCriticAgent
from pa_policy_extraction.validation.repair import propose_repair_actions
from pa_policy_extraction.validation.validators import DeterministicValidator

LOGGER = get_logger(__name__)

PARAMETER_FAMILIES = [
    "age",
    "step",
    "quantity",
    "specialist",
    "tb",
    "authorization",
    "reauthorization",
]


class PipelineRunner:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.workbook_ingestor = WorkbookIngestor(config.paths.workbook)
        self.pdf_parser = PDFParser(config.paths.pdf_dir)
        self.chunk_builder = ChunkSectionBuilder(config.chunking)
        self.dict_builder = DictionaryBuilder(enable_rxnorm=config.runtime.enable_rxnorm)
        self.validator = DeterministicValidator()
        self.critic = LLMCriticAgent(model_name=config.models.adjudicator)
        self.fact_graph_builder = FactGraphBuilder()
        self.scorer = AccessScorer(config.scoring)
        self.outputs_dir = ensure_dir(config.paths.outputs_dir)
        self.audit_dir = ensure_dir(self.outputs_dir / "audit")
        self.intermediate_dir = ensure_dir(self.outputs_dir / "intermediate")
        self.report_dir = ensure_dir(self.outputs_dir / "reports")

        self.alias_registry: dict[str, Any] = {}
        self.alias_map_flat: dict[str, list[str]] = {}
        self.doc_parsed: dict[str, Any] = {}
        self.doc_sections: dict[str, Any] = {}
        self.doc_chunks: dict[str, Any] = {}
        self.doc_mentions: dict[str, Any] = {}
        self.doc_nodes: dict[str, Any] = {}
        self.doc_edges: dict[str, Any] = {}
        self.doc_retrieval_indexes: dict[str, DocumentRetrievalIndex] = {}

    def run(self, mode: str = "all", row_index: int | None = None, limit_rows: int | None = None) -> dict[str, Any]:
        workbook = self.workbook_ingestor.read()
        self.workbook_ingestor.write_artifacts(workbook, self.report_dir)

        targets = workbook.submissions
        if mode == "one":
            if row_index is None:
                row_index = 0
            targets = [workbook.submissions[row_index]]
        elif limit_rows:
            targets = targets[:limit_rows]
        elif self.config.runtime.max_rows:
            targets = targets[: self.config.runtime.max_rows]

        unique_filenames = sorted({row.filename for row in targets})
        LOGGER.info("Pipeline starting | mode=%s | rows=%s | unique_pdfs=%s", mode, len(targets), len(unique_filenames))

        # Phase 3: Parse PDFs.
        parsed_docs = self.pdf_parser.parse_many(unique_filenames)
        self.pdf_parser.write_artifacts(parsed_docs, self.intermediate_dir)
        self.doc_parsed = {doc.filename: doc for doc in parsed_docs}
        self._write_parser_report_csv(parsed_docs)

        # Phase 2 Dictionary (depends on parsing and workbook).
        concepts, alias_registry = self.dict_builder.build(workbook, parsed_docs)
        self.alias_registry = alias_registry
        self.alias_map_flat = flatten_alias_registry(alias_registry)
        self.dict_builder.write_artifacts(concepts, alias_registry, self.report_dir)

        # Build section/chunk, NER, graph, retrieval indexes per document.
        entity_tagger = EntityTagger(alias_registry)
        graph_builder = EvidenceGraphBuilder()
        for doc in parsed_docs:
            known_brands = sorted(self.alias_registry.get("brands", {}).keys())
            sections, chunks = self.chunk_builder.build_for_document(doc, known_brands=known_brands)
            enriched_chunks, mentions = entity_tagger.tag_chunks(doc.filename, chunks)
            nodes, edges = graph_builder.build_document_graph(doc, sections, enriched_chunks, mentions, alias_registry)

            self.doc_sections[doc.filename] = sections
            self.doc_chunks[doc.filename] = enriched_chunks
            self.doc_mentions[doc.filename] = mentions
            self.doc_nodes[doc.filename] = nodes
            self.doc_edges[doc.filename] = edges
            self.doc_retrieval_indexes[doc.filename] = DocumentRetrievalIndex(
                filename=doc.filename,
                chunks=enriched_chunks,
                sections=sections,
                mentions=mentions,
                nodes=nodes,
                edges=edges,
                retrieval_cfg=self.config.retrieval,
                enable_dense=self.config.runtime.enable_dense_retrieval,
                dense_model=self.config.models.dense_model,
            )
            graph_builder.write_document_graph(doc.filename, nodes, edges, self.intermediate_dir)
            append_jsonl(
                self.audit_dir / "doc_stats.jsonl",
                {
                    "filename": doc.filename,
                    "sections": len(sections),
                    "chunks": len(enriched_chunks),
                    "mentions": len(mentions),
                    "section_types": summarize_section_types(sections),
                    "entity_summary": entity_summary(mentions),
                },
            )

        # Row orchestration.
        extractor = ExtractionEngine(
            alias_registry=self.alias_registry,
            enable_llm=self.config.runtime.enable_llm,
            model_name=self.config.models.primary_extractor,
        )

        result_rows: list[dict[str, Any]] = []
        validation_rows: list[dict[str, Any]] = []
        score_rows: list[dict[str, Any]] = []
        unresolved_rows: list[dict[str, Any]] = []

        for idx, target in enumerate(targets, start=1):
            LOGGER.info("Processing row %s/%s | %s | %s", idx, len(targets), target.filename, target.brand)
            if target.filename not in self.doc_retrieval_indexes:
                unresolved_rows.append(
                    {"filename": target.filename, "brand": target.brand, "reason": "missing_parsed_document"}
                )
                continue

            row_out = self._process_row(
                target=target,
                workbook=workbook,
                extractor=extractor,
            )
            result_rows.append(row_out["result_row"])
            validation_rows.extend(row_out["validation_rows"])
            score_rows.append(row_out["score_row"])
            if row_out["status"] != "ok":
                unresolved_rows.append(
                    {
                        "filename": target.filename,
                        "brand": target.brand,
                        "reason": row_out["status"],
                    }
                )

        # Final output writes.
        result_df = pd.DataFrame(result_rows)
        for col in OUTPUT_COLUMNS:
            if col not in result_df.columns:
                result_df[col] = ""
        result_df = result_df[OUTPUT_COLUMNS]
        result_df.to_csv(self.outputs_dir / "result.csv", index=False)

        sanity = run_sanity_suite(result_df=result_df, expected_rows=len(targets))
        write_json(self.report_dir / "sanity_report.json", sanity)

        pd.DataFrame(validation_rows).to_csv(self.report_dir / "validation_report.csv", index=False)
        pd.DataFrame(score_rows).to_csv(self.report_dir / "score_breakdown.csv", index=False)
        pd.DataFrame(unresolved_rows).to_csv(self.report_dir / "unresolved_rows.csv", index=False)
        self.fact_graph_builder.write_graph_artifacts(self.audit_dir)

        summary = {
            "rows_requested": len(targets),
            "rows_output": len(result_rows),
            "unresolved": len(unresolved_rows),
            "sanity_status": sanity["status"],
            "result_csv": str(self.outputs_dir / "result.csv"),
        }
        write_json(self.report_dir / "run_summary.json", summary)
        LOGGER.info("Pipeline completed | rows_output=%s | unresolved=%s", len(result_rows), len(unresolved_rows))
        return summary

    def _process_row(
        self,
        target: SubmissionRow,
        workbook: Any,
        extractor: ExtractionEngine,
    ) -> dict[str, Any]:
        index = self.doc_retrieval_indexes[target.filename]
        aliases = self.alias_map_flat.get(target.brand, [target.brand])

        evidence_maps: dict[str, dict[str, Any]] = {}
        packets: dict[str, dict[str, Any]] = {}
        for family in PARAMETER_FAMILIES:
            emap = index.build_evidence_map(target.brand, family, aliases)
            evidence_maps[family] = emap.to_dict()
            append_jsonl(
                self.audit_dir / "retrieval_debug.jsonl",
                {
                    "filename": target.filename,
                    "brand": target.brand,
                    "parameter_family": family,
                    "coverage_status": emap.coverage_status,
                    "candidate_count": len(emap.candidate_spans),
                    "top_candidates": [c.to_dict() for c in emap.candidate_spans[:5]],
                },
            )
            packet = build_evidence_packet(
                filename=target.filename,
                brand=target.brand,
                indication_assumption=self.config.runtime.indication_default,
                parameter_family=family,
                aliases=aliases,
                business_rules=workbook.business_rules_registry,
                evidence_map=emap,
                validator_concerns=[],
            )
            packets[family] = packet.to_dict()

        extraction = extractor.extract(
            filename=target.filename,
            brand=target.brand,
            indication=self.config.runtime.indication_default,
            packets_by_family=packets,
        )
        self._append_model_and_trace_audit(target=target, extraction=extraction, run_label="initial")

        validation = self.validator.validate(extraction, evidence_maps)
        repair = propose_repair_actions(validation)

        critic_outcome = self.critic.run(
            target=target,
            brand_aliases=aliases,
            index=index,
            extractor=extractor,
            validator=self.validator,
            extraction=extraction,
            validation=validation,
            repair=repair,
            packets=packets,
            evidence_maps=evidence_maps,
        )
        append_jsonl(self.audit_dir / "llm_validator_report.jsonl", critic_outcome.report)
        if critic_outcome.used_candidate:
            extraction = critic_outcome.extraction
            validation = critic_outcome.validation
            repair = critic_outcome.repair
            packets = critic_outcome.packets
            evidence_maps = critic_outcome.evidence_maps
            self._append_model_and_trace_audit(target=target, extraction=extraction, run_label="critic_rerun")
            LOGGER.info(
                "Critic accepted candidate | file=%s | brand=%s | validation=%s",
                target.filename,
                target.brand,
                validation.status,
            )
        else:
            LOGGER.info(
                "Critic kept baseline | file=%s | brand=%s | reason=%s",
                target.filename,
                target.brand,
                critic_outcome.report.get("skip_reason", "candidate_not_better"),
            )

        facts, derived = self.fact_graph_builder.commit_row(extraction, validation)
        self.fact_graph_builder.append_row_artifacts(self.audit_dir, facts, derived)

        field_values = {name: fv.value for name, fv in extraction.fields.items()}
        score_result = self.scorer.score_row(field_values)
        field_values["Access Score"] = score_result.score
        field_values["Filename"] = target.filename
        field_values["Brand"] = target.brand

        validation_rows = []
        for issue in validation.issues:
            validation_rows.append(
                {
                    "filename": target.filename,
                    "brand": target.brand,
                    "status": validation.status,
                    "field_name": issue.field_name,
                    "validator": issue.validator,
                    "severity": issue.severity,
                    "code": issue.code,
                    "message": issue.message,
                }
            )
        if not validation_rows:
            validation_rows.append(
                {
                    "filename": target.filename,
                    "brand": target.brand,
                    "status": "pass",
                    "field_name": "",
                    "validator": "",
                    "severity": "",
                    "code": "",
                    "message": "no_issues",
                }
            )

        score_row = {
            "filename": target.filename,
            "brand": target.brand,
            "access_score": score_result.score,
            "penalty_count": len(score_result.penalties),
            "penalties": "; ".join([f"{p['feature']}:{p['penalty']}" for p in score_result.penalties]),
        }

        audit_row = {
            "filename": target.filename,
            "brand": target.brand,
            "values": field_values,
            "validation_status": validation.status,
            "validation_issues": [asdict(x) for x in validation.issues],
            "repair_plan": repair,
            "critic_status": {
                "invoked": bool(critic_outcome.report.get("invoked", False)),
                "candidate_used": bool(critic_outcome.report.get("candidate_used", False)),
                "trigger_reasons": critic_outcome.report.get("trigger_reasons", []),
                "skip_reason": critic_outcome.report.get("skip_reason", ""),
            },
            "score": score_result.to_dict(),
        }
        append_jsonl(self.audit_dir / "audit_rows.jsonl", audit_row)

        status = "ok"
        if validation.status == "fail":
            status = "validation_fail"
        elif validation.status == "warn":
            status = "validation_warn"
        if repair["status"] == "manual_review_candidate":
            status = "manual_review_candidate"

        return {
            "result_row": _coerce_result_row(field_values),
            "validation_rows": validation_rows,
            "score_row": score_row,
            "status": status,
        }

    def _write_parser_report_csv(self, parsed_docs: list[Any]) -> None:
        rows = []
        for doc in parsed_docs:
            rows.append(
                {
                    "filename": doc.filename,
                    "page_count": doc.page_count,
                    "table_count": len(doc.tables),
                    "parse_status": doc.parse_status,
                    "parse_quality_score": doc.parse_quality_score,
                    "parse_flags": ";".join(doc.parse_flags),
                }
            )
        pd.DataFrame(rows).to_csv(self.report_dir / "parser_report.csv", index=False)

    def _append_model_and_trace_audit(self, target: SubmissionRow, extraction: Any, run_label: str) -> None:
        append_jsonl(self.audit_dir / "model_outputs.jsonl", extraction.to_dict())
        llm_trace = extraction.raw_output.get("llm_trace", {})
        append_jsonl(
            self.audit_dir / "llm_trace.jsonl",
            {
                "filename": target.filename,
                "brand": target.brand,
                "run_label": run_label,
                "model_name": extraction.model_name,
                "llm_called": llm_trace.get("llm_called"),
                "llm_success": llm_trace.get("llm_success"),
                "fallback_reason": llm_trace.get("fallback_reason", ""),
                "fallback_reason_detail": llm_trace.get("fallback_reason_detail", ""),
                "llm_fields_used_count": llm_trace.get("llm_fields_used_count"),
                "heuristic_fields_used_count": llm_trace.get("heuristic_fields_used_count"),
                "field_sources": llm_trace.get("field_sources", {}),
                "llm_payload_keys": llm_trace.get("llm_payload_keys", []),
                "llm_diagnostics": llm_trace.get("llm_diagnostics", {}),
                "llm_meta": extraction.raw_output.get("llm_meta", {}),
            },
        )
        LOGGER.info(
            "LLM status | file=%s | brand=%s | run=%s | called=%s | success=%s | llm_used=%s | heuristic_used=%s | fallback=%s",
            target.filename,
            target.brand,
            run_label,
            llm_trace.get("llm_called"),
            llm_trace.get("llm_success"),
            llm_trace.get("llm_fields_used_count"),
            llm_trace.get("heuristic_fields_used_count"),
            llm_trace.get("fallback_reason", ""),
        )


def _coerce_result_row(raw_fields: dict[str, Any]) -> dict[str, Any]:
    row = {}
    for col in OUTPUT_COLUMNS:
        val = raw_fields.get(col, "")
        if val == "not_found":
            val = ""
        row[col] = val
    # Ensure integer columns are numeric where possible.
    for col in ["Number of Steps through Brands", "Number of Steps through Generic", "Access Score"]:
        if row[col] in {"", None}:
            continue
        try:
            row[col] = int(row[col])
        except Exception:  # noqa: BLE001
            pass
    return row
