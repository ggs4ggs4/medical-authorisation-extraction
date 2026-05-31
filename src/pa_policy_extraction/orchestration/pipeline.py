from __future__ import annotations

import datetime as dt
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from pa_policy_extraction.utils.logging import configure_file_logging, get_logger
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
        self.critic = LLMCriticAgent(
            model_name=config.models.adjudicator,
            model_provider_override=config.models.llama_provider,
            tool_call_max_workers=config.parallelism.critic_tool_call_max_workers,
            llm_call_delay_seconds=config.parallelism.llm_call_delay_seconds,
        )
        self.fact_graph_builder = FactGraphBuilder()
        self.scorer = AccessScorer(config.scoring)
        self.outputs_dir = ensure_dir(config.paths.outputs_dir)
        run_stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = ensure_dir(self.outputs_dir / "logs" / f"run-{run_stamp}")
        self.audit_dir = ensure_dir(self.run_dir / "audit")
        self.intermediate_dir = ensure_dir(self.run_dir / "intermediate")
        self.report_dir = ensure_dir(self.run_dir / "reports")
        self.row_logs_dir = ensure_dir(self.run_dir / "rows")
        self.stage_log_path = self.audit_dir / "pipeline_stage_logs.jsonl"
        configure_file_logging(self.run_dir / "pipeline.log")

        self.alias_registry: dict[str, Any] = {}
        self.alias_map_flat: dict[str, list[str]] = {}
        self.doc_parsed: dict[str, Any] = {}
        self.doc_sections: dict[str, Any] = {}
        self.doc_chunks: dict[str, Any] = {}
        self.doc_mentions: dict[str, Any] = {}
        self.doc_nodes: dict[str, Any] = {}
        self.doc_edges: dict[str, Any] = {}
        self.doc_retrieval_indexes: dict[str, DocumentRetrievalIndex] = {}
        self._io_lock = threading.Lock()
        self._fact_lock = threading.Lock()

    def run(
        self,
        mode: str = "all",
        row_index: int | None = None,
        limit_rows: int | None = None,
        start_row: int | None = None,
        end_row: int | None = None,
    ) -> dict[str, Any]:
        workbook = self.workbook_ingestor.read()
        self._append_stage_log(
            stage="workbook_loaded",
            payload={
                "submission_rows": len(workbook.submissions),
                "business_rules_keys": sorted(workbook.business_rules_registry.keys()),
                "reference_examples": len(workbook.reference_examples),
            },
        )
        self.workbook_ingestor.write_artifacts(workbook, self.report_dir)
        workbook_field_rules = workbook.business_rules_registry.get("field_rules", {})
        self.critic.set_field_rules(workbook_field_rules)
        rules_consistency = workbook.business_rules_registry.get("consistency", {})
        write_json(self.report_dir / "rules_consistency.json", rules_consistency)
        self._append_stage_log(
            stage="business_rules_consistency",
            payload=rules_consistency,
        )
        missing_rule_fields = rules_consistency.get("missing_rules_for_output_fields", [])
        unknown_rule_fields = rules_consistency.get("unknown_rule_fields", [])
        if missing_rule_fields or unknown_rule_fields:
            LOGGER.warning(
                "Business rule consistency mismatch | missing_output_rules=%s | unknown_workbook_rules=%s",
                ",".join(missing_rule_fields),
                ",".join(unknown_rule_fields),
            )

        indexed_targets = list(enumerate(workbook.submissions))
        if mode == "one":
            if row_index is None:
                row_index = 0
            if row_index < 0 or row_index >= len(indexed_targets):
                raise ValueError(f"row_index out of range: {row_index}")
            indexed_targets = [indexed_targets[row_index]]
        else:
            if start_row is not None or end_row is not None:
                start = 0 if start_row is None else max(0, int(start_row))
                end = len(indexed_targets) - 1 if end_row is None else min(int(end_row), len(indexed_targets) - 1)
                if start > end:
                    raise ValueError(f"Invalid row range: start_row={start} > end_row={end}")
                indexed_targets = [item for item in indexed_targets if start <= item[0] <= end]
            if limit_rows:
                indexed_targets = indexed_targets[:limit_rows]
            elif self.config.runtime.max_rows:
                indexed_targets = indexed_targets[: self.config.runtime.max_rows]

        targets = [row for _, row in indexed_targets]
        unique_filenames = sorted({row.filename for row in targets})
        LOGGER.info(
            "Pipeline starting | mode=%s | rows=%s | unique_pdfs=%s | run_dir=%s",
            mode,
            len(targets),
            len(unique_filenames),
            self.run_dir,
        )
        self._append_stage_log(
            stage="run_started",
            payload={
                "mode": mode,
                "rows_targeted": len(targets),
                "unique_pdfs": len(unique_filenames),
                "row_range": {
                    "start_row": start_row,
                    "end_row": end_row,
                },
                "parallelism": {
                    "row_batch_size": self.config.parallelism.row_batch_size,
                    "row_max_workers": self.config.parallelism.row_max_workers,
                    "extraction_family_max_workers": self.config.parallelism.extraction_family_max_workers,
                    "critic_tool_call_max_workers": self.config.parallelism.critic_tool_call_max_workers,
                    "llm_call_delay_seconds": self.config.parallelism.llm_call_delay_seconds,
                },
                "models": {
                    "primary_extractor": self.config.models.primary_extractor,
                    "adjudicator": self.config.models.adjudicator,
                    "llama_provider": self.config.models.llama_provider,
                },
            },
        )

        # Phase 3: Parse PDFs.
        parsed_docs = self.pdf_parser.parse_many(unique_filenames)
        self.pdf_parser.write_artifacts(parsed_docs, self.intermediate_dir)
        self.doc_parsed = {doc.filename: doc for doc in parsed_docs}
        self._write_parser_report_csv(parsed_docs)
        self._append_stage_log(
            stage="pdf_parsing_complete",
            payload={
                "parsed_docs": len(parsed_docs),
                "docs": [
                    {
                        "filename": doc.filename,
                        "page_count": doc.page_count,
                        "table_count": len(doc.tables),
                        "parse_status": doc.parse_status,
                        "parse_quality_score": doc.parse_quality_score,
                    }
                    for doc in parsed_docs
                ],
            },
        )

        # Phase 2 Dictionary (depends on parsing and workbook).
        concepts, alias_registry = self.dict_builder.build(workbook, parsed_docs)
        self.alias_registry = alias_registry
        self.alias_map_flat = flatten_alias_registry(alias_registry)
        self.dict_builder.write_artifacts(concepts, alias_registry, self.report_dir)
        self._append_stage_log(
            stage="dictionary_built",
            payload={
                "concepts": len(concepts),
                "brands": len(alias_registry.get("brands", {})),
                "aliases": len(alias_registry.get("aliases", {})),
            },
        )

        # Build section/chunk, NER, graph, retrieval indexes per document.
        entity_tagger = EntityTagger(alias_registry)
        graph_builder = EvidenceGraphBuilder()
        for doc in parsed_docs:
            known_brands = sorted(self.alias_registry.get("brands", {}).keys())
            sections, chunks = self.chunk_builder.build_for_document(doc, known_brands=known_brands)
            chunk_type_counts = dict(Counter(c.chunk_type for c in chunks))
            section_type_counts = dict(Counter(s.section_type for s in sections))
            self._append_stage_log(
                stage="chunking_complete",
                filename=doc.filename,
                payload={
                    "sections": len(sections),
                    "chunks": len(chunks),
                    "chunk_type_counts": chunk_type_counts,
                    "section_type_counts": section_type_counts,
                    "sample_chunk_ids": [c.chunk_id for c in chunks[:8]],
                },
            )
            enriched_chunks, mentions = entity_tagger.tag_chunks(doc.filename, chunks)
            mention_summary = entity_summary(mentions)
            mention_type_counts = dict(Counter(m.entity_type for m in mentions))
            self._append_stage_log(
                stage="ner_complete",
                filename=doc.filename,
                payload={
                    "mentions": len(mentions),
                    "entity_summary": mention_summary,
                    "entity_type_counts": mention_type_counts,
                    "sample_mentions": [
                        {
                            "chunk_id": m.chunk_id,
                            "entity_type": m.entity_type,
                            "surface_text": m.surface_text,
                            "page": m.page,
                        }
                        for m in mentions[:12]
                    ],
                },
            )
            nodes, edges = graph_builder.build_document_graph(doc, sections, enriched_chunks, mentions, alias_registry)
            node_type_counts = dict(Counter(n.node_type for n in nodes))
            edge_type_counts = dict(Counter(e.edge_type for e in edges))
            self._append_stage_log(
                stage="graph_built",
                filename=doc.filename,
                payload={
                    "nodes": len(nodes),
                    "edges": len(edges),
                    "node_type_counts": node_type_counts,
                    "edge_type_counts": edge_type_counts,
                },
            )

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
            idx = self.doc_retrieval_indexes[doc.filename]
            self._append_stage_log(
                stage="retrieval_index_built",
                filename=doc.filename,
                payload={
                    "chunks_indexed": len(idx.chunks),
                    "sections_indexed": len(idx.sections),
                    "mentions_indexed": len(idx.mentions),
                    "neural_enabled": idx.neural_enabled,
                    "neural_disabled_reason": idx.neural_disabled_reason,
                    "dense_model": idx.dense_model,
                },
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

        result_rows: list[dict[str, Any]] = []
        validation_rows: list[dict[str, Any]] = []
        score_rows: list[dict[str, Any]] = []
        unresolved_rows: list[dict[str, Any]] = []

        row_batch_size = max(1, int(self.config.parallelism.row_batch_size))
        for batch_start in range(0, len(indexed_targets), row_batch_size):
            batch_targets = indexed_targets[batch_start : batch_start + row_batch_size]
            LOGGER.info(
                "Processing row batch %s-%s / %s",
                batch_start + 1,
                min(batch_start + len(batch_targets), len(targets)),
                len(targets),
            )
            pending: list[tuple[int, SubmissionRow]] = []
            for workbook_idx, target in batch_targets:
                if target.filename not in self.doc_retrieval_indexes:
                    unresolved_rows.append(
                        {
                            "row_index": workbook_idx,
                            "filename": target.filename,
                            "brand": target.brand,
                            "reason": "missing_parsed_document",
                        }
                    )
                    continue
                pending.append((workbook_idx, target))

            batch_outputs: dict[int, tuple[SubmissionRow, dict[str, Any]]] = {}
            if pending:
                workers = max(1, min(int(self.config.parallelism.row_max_workers), len(pending)))
                LOGGER.info(
                    "Row batch parallel plan | rows=%s | workers=%s",
                    len(pending),
                    workers,
                )
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = {
                        executor.submit(
                            self._process_row,
                            row_index=workbook_idx,
                            target=target,
                            workbook=workbook,
                        ): (workbook_idx, target)
                        for workbook_idx, target in pending
                    }
                    for future in as_completed(futures):
                        workbook_idx, target = futures[future]
                        try:
                            row_out = future.result()
                        except Exception as exc:  # noqa: BLE001
                            LOGGER.exception(
                                "Row processing failed | row=%s | file=%s | brand=%s",
                                workbook_idx,
                                target.filename,
                                target.brand,
                            )
                            unresolved_rows.append(
                                {
                                    "row_index": workbook_idx,
                                    "filename": target.filename,
                                    "brand": target.brand,
                                    "reason": f"row_exception:{exc.__class__.__name__}",
                                }
                            )
                            continue
                        batch_outputs[workbook_idx] = (target, row_out)

            for workbook_idx, target in batch_targets:
                item = batch_outputs.get(workbook_idx)
                if not item:
                    continue
                _, row_out = item
                result_rows.append(row_out["result_row"])
                validation_rows.extend(row_out["validation_rows"])
                score_rows.append(row_out["score_row"])
                if row_out["status"] != "ok":
                    unresolved_rows.append(
                        {
                            "row_index": workbook_idx,
                            "filename": target.filename,
                            "brand": target.brand,
                            "reason": row_out["status"],
                        }
                    )

            # Flush result.csv after each completed row pair.
            self._write_result_csv(result_rows)

        # Final output writes.
        result_df = self._write_result_csv(result_rows)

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
            "run_dir": str(self.run_dir),
        }
        self._append_stage_log(stage="run_completed", payload=summary)
        write_json(self.report_dir / "run_summary.json", summary)
        LOGGER.info("Pipeline completed | rows_output=%s | unresolved=%s", len(result_rows), len(unresolved_rows))
        return summary

    def _process_row(
        self,
        row_index: int,
        target: SubmissionRow,
        workbook: Any,
    ) -> dict[str, Any]:
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="row_start",
            payload={"filename": target.filename, "brand": target.brand},
        )
        extractor = ExtractionEngine(
            alias_registry=self.alias_registry,
            enable_llm=self.config.runtime.enable_llm,
            model_name=self.config.models.primary_extractor,
            model_provider_override=self.config.models.llama_provider,
            family_max_workers=self.config.parallelism.extraction_family_max_workers,
            llm_call_delay_seconds=self.config.parallelism.llm_call_delay_seconds,
            field_rules=workbook.business_rules_registry.get("field_rules", {}),
        )
        index = self.doc_retrieval_indexes[target.filename]
        aliases = self.alias_map_flat.get(target.brand, [target.brand])

        evidence_maps: dict[str, dict[str, Any]] = {}
        packets: dict[str, dict[str, Any]] = {}
        for family in PARAMETER_FAMILIES:
            self._append_row_log(
                row_index=row_index,
                target=target,
                event="retrieval_family_start",
                payload={
                    "family": family,
                    "brand_aliases": aliases,
                },
            )
            emap = index.build_evidence_map(target.brand, family, aliases)
            emap_dict = emap.to_dict()
            evidence_maps[family] = emap_dict
            emap_debug = emap_dict.get("debug", {})
            self._append_jsonl_locked(
                self.audit_dir / "retrieval_debug.jsonl",
                {
                    "filename": target.filename,
                    "brand": target.brand,
                    "parameter_family": family,
                    "coverage_status": emap.coverage_status,
                    "candidate_count": len(emap.candidate_spans),
                    "top_candidates": [c.to_dict() for c in emap.candidate_spans[:5]],
                    "query_text": emap_debug.get("query_text", ""),
                    "query_variants": emap_debug.get("query_variants", []),
                    "entity_filters": emap_debug.get("entity_filters", []),
                    "section_type_filters": emap_debug.get("section_type_filters", []),
                    "graph_debug": emap_debug.get("graph", {}),
                    "hybrid_debug": emap_debug.get("hybrid", {}),
                    "fusion_debug": emap_debug.get("fusion", {}),
                },
            )
            self._append_row_log(
                row_index=row_index,
                target=target,
                event="retrieval_family_result",
                payload={
                    "family": family,
                    "coverage_status": emap.coverage_status,
                    "required_slots": emap.required_slots,
                    "candidate_count": len(emap.candidate_spans),
                    "query_text": emap_debug.get("query_text", ""),
                    "query_variants": emap_debug.get("query_variants", []),
                    "entity_filters": emap_debug.get("entity_filters", []),
                    "section_type_filters": emap_debug.get("section_type_filters", []),
                    "graph_hit_count": emap_debug.get("graph", {}).get("hit_count", 0),
                    "graph_candidate_count": emap_debug.get("graph", {}).get("candidate_count", 0),
                    "hybrid_merged_candidate_count": emap_debug.get("hybrid", {}).get("merged_candidate_count", 0),
                    "fusion_ranked_count": emap_debug.get("fusion", {}).get("ranked_after_merge_count", 0),
                    "fusion_selected_after_route_balancing": emap_debug.get("fusion", {}).get(
                        "selected_after_route_balancing_count",
                        0,
                    ),
                    "final_selected_count": emap_debug.get("final", {}).get("selected_count", len(emap.candidate_spans)),
                    "final_selected_top": emap_debug.get("final", {}).get("selected_top", [])[:6],
                    "hybrid_variant_results": emap_debug.get("hybrid", {}).get("variant_results", []),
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
            self._append_row_log(
                row_index=row_index,
                target=target,
                event="packet_family_built",
                payload={
                    "family": family,
                    "snippet_count": len(packet.snippets),
                    "graph_path_count": len(packet.graph_paths),
                    "first_snippet_ids": [s.get("canonical_id", "") for s in packet.snippets[:5]],
                },
            )
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="retrieval_complete",
            payload={
                "coverage": {fam: evidence_maps[fam].get("coverage_status", "") for fam in PARAMETER_FAMILIES},
                "candidate_counts": {fam: len(evidence_maps[fam].get("candidate_spans", [])) for fam in PARAMETER_FAMILIES},
            },
        )

        extraction = extractor.extract(
            filename=target.filename,
            brand=target.brand,
            indication=self.config.runtime.indication_default,
            packets_by_family=packets,
        )
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="extraction_complete",
            payload={
                "model_name": extraction.model_name,
                "fields_present": sorted(list(extraction.fields.keys())),
                "llm_trace_summary": extraction.raw_output.get("llm_trace", {}),
            },
        )
        self._append_model_and_trace_audit(target=target, extraction=extraction, run_label="initial")
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="initial_extraction",
            payload=extraction.raw_output.get("llm_trace", {}),
        )

        validation = self.validator.validate(extraction, evidence_maps)
        repair = propose_repair_actions(validation)
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="validation_complete",
            payload={
                "status": validation.status,
                "issue_count": len(validation.issues),
                "issues": [asdict(issue) for issue in validation.issues],
                "repair_status": repair.get("status", ""),
            },
        )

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
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="critic_complete",
            payload={
                "candidate_used": bool(critic_outcome.used_candidate),
                "invoked": bool(critic_outcome.report.get("invoked", False)),
                "trigger_reasons": critic_outcome.report.get("trigger_reasons", []),
                "skip_reason": critic_outcome.report.get("skip_reason", ""),
                "quality_compare": critic_outcome.report.get("quality_compare", {}),
                "line_log": critic_outcome.report.get("line_log", []),
            },
        )
        self._append_jsonl_locked(self.audit_dir / "llm_validator_report.jsonl", critic_outcome.report)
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
            self._append_row_log(
                row_index=row_index,
                target=target,
                event="critic_decision",
                payload={
                    "used_candidate": True,
                    "validation_status": validation.status,
                    "skip_reason": critic_outcome.report.get("skip_reason", ""),
                },
            )
        else:
            LOGGER.info(
                "Critic kept baseline | file=%s | brand=%s | reason=%s",
                target.filename,
                target.brand,
                critic_outcome.report.get("skip_reason", "candidate_not_better"),
            )
            self._append_row_log(
                row_index=row_index,
                target=target,
                event="critic_decision",
                payload={
                    "used_candidate": False,
                    "validation_status": validation.status,
                    "skip_reason": critic_outcome.report.get("skip_reason", "candidate_not_better"),
                },
            )

        with self._fact_lock:
            facts, derived = self.fact_graph_builder.commit_row(extraction, validation)
            self.fact_graph_builder.append_row_artifacts(self.audit_dir, facts, derived)

        field_values = {name: fv.value for name, fv in extraction.fields.items()}
        score_result = self.scorer.score_row(field_values)
        field_values["Access Score"] = score_result.score
        field_values["Filename"] = target.filename
        field_values["Brand"] = target.brand
        self._append_row_log(
            row_index=row_index,
            target=target,
            event="scoring_complete",
            payload={
                "access_score": score_result.score,
                "penalties": score_result.penalties,
            },
        )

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
        self._append_jsonl_locked(self.audit_dir / "audit_rows.jsonl", audit_row)

        status = "ok"
        if validation.status == "fail":
            status = "validation_fail"
        elif validation.status == "warn":
            status = "validation_warn"
        if repair["status"] == "manual_review_candidate":
            status = "manual_review_candidate"

        self._append_row_log(
            row_index=row_index,
            target=target,
            event="row_complete",
            payload={
                "status": status,
                "validation_status": validation.status,
                "access_score": score_result.score,
            },
        )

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
        self._append_jsonl_locked(self.audit_dir / "model_outputs.jsonl", extraction.to_dict())
        llm_trace = extraction.raw_output.get("llm_trace", {})
        self._append_jsonl_locked(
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

    def _append_jsonl_locked(self, path: Path, row: dict[str, Any]) -> None:
        with self._io_lock:
            append_jsonl(path, row)

    def _append_stage_log(
        self,
        *,
        stage: str,
        payload: dict[str, Any],
        filename: str | None = None,
    ) -> None:
        row = {
            "stage": stage,
            "filename": filename or "",
            "payload": payload,
        }
        self._append_jsonl_locked(self.stage_log_path, row)

    def _append_row_log(
        self,
        *,
        row_index: int,
        target: SubmissionRow,
        event: str,
        payload: dict[str, Any],
    ) -> None:
        safe_file = self._safe_log_component(target.filename.replace(".pdf", ""))
        safe_brand = self._safe_log_component(target.brand)
        row_log_path = self.row_logs_dir / f"row-{row_index:04d}__{safe_file}__{safe_brand}.jsonl"
        self._append_jsonl_locked(
            row_log_path,
            {
                "event": event,
                "row_index": row_index,
                "filename": target.filename,
                "brand": target.brand,
                "payload": payload,
            },
        )

    @staticmethod
    def _safe_log_component(value: str, max_len: int = 80) -> str:
        cleaned = "".join(ch if ch.isalnum() else "_" for ch in (value or ""))
        cleaned = cleaned.strip("_")
        if not cleaned:
            cleaned = "unknown"
        return cleaned[:max_len]

    def _write_result_csv(self, result_rows: list[dict[str, Any]]) -> pd.DataFrame:
        result_df = pd.DataFrame(result_rows)
        for col in OUTPUT_COLUMNS:
            if col not in result_df.columns:
                result_df[col] = ""
        result_df = result_df[OUTPUT_COLUMNS]
        result_df.to_csv(self.outputs_dir / "result.csv", index=False)
        return result_df


def _coerce_result_row(raw_fields: dict[str, Any]) -> dict[str, Any]:
    row = {}
    required_not_found_fields = set(OUTPUT_COLUMNS) - {"Filename", "Brand", "Access Score"}
    for col in OUTPUT_COLUMNS:
        val = raw_fields.get(col, "")
        if col in required_not_found_fields:
            if val is None or str(val).strip() == "":
                val = "not_found"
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
