from __future__ import annotations

import copy
import difflib
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from pa_policy_extraction.extraction.extractor import TARGET_FIELDS
from pa_policy_extraction.models import ExtractionResult, SubmissionRow, ValidationReport
from pa_policy_extraction.retrieval.retriever import (
    PARAMETER_ENTITY_TYPES,
    PARAMETER_QUERIES,
    PARAMETER_SECTION_FILTERS,
    DocumentRetrievalIndex,
)
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.secrets import resolve_google_api_key
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash
from pa_policy_extraction.validation.repair import propose_repair_actions
from pa_policy_extraction.validation.validators import DeterministicValidator

LOGGER = get_logger(__name__)

FIELD_FAMILY = {
    "Age": "age",
    "Step Therapy Requirements Documented in Policy": "step",
    "Number of Steps through Brands": "step",
    "Number of Steps through Generic": "step",
    "Step through-Phototherapy": "step",
    "TB Test required": "tb",
    "Quantity Limits": "quantity",
    "Specialist Types": "specialist",
    "Initial Authorization Duration(in-months)": "authorization",
    "Reauthorization Duration(in-months)": "reauthorization",
    "Reauthorization Required": "reauthorization",
    "Reauthorization Requirements Documented in Policy": "reauthorization",
}

FAMILY_NAMES = {"age", "step", "quantity", "specialist", "tb", "authorization", "reauthorization"}

TOOL_NAMES = {
    "graph_traverse",
    "hybrid_search",
    "get_chunk",
    "get_section",
    "get_table_context",
    "get_page_window",
    "find_entity",
    "check_quote",
    "get_fact_graph_row",
    "list_open_questions",
}

STATUS_RANK = {"fail": 0, "warn": 1, "pass": 2}


@dataclass
class CriticRunOutcome:
    extraction: ExtractionResult
    validation: ValidationReport
    repair: dict[str, Any]
    packets: dict[str, dict[str, Any]]
    evidence_maps: dict[str, dict[str, Any]]
    used_candidate: bool
    report: dict[str, Any]


class LLMCriticAgent:
    def __init__(self, model_name: str = "gemini-2.5-flash", max_tool_calls: int = 8) -> None:
        self.model_name = model_name
        self.max_tool_calls = max(1, max_tool_calls)

    def run(
        self,
        *,
        target: SubmissionRow,
        brand_aliases: list[str],
        index: DocumentRetrievalIndex,
        extractor: Any,
        validator: DeterministicValidator,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
        packets: dict[str, dict[str, Any]],
        evidence_maps: dict[str, dict[str, Any]],
    ) -> CriticRunOutcome:
        open_questions = self._list_open_questions(extraction=extraction, validation=validation, repair=repair)
        trigger_reasons = self._trigger_reasons(validation=validation, repair=repair, open_questions=open_questions)
        api_key, api_key_source = resolve_google_api_key()
        fact_row_snapshot = self._build_fact_row_snapshot(extraction=extraction, validation=validation)
        line_log: list[str] = []
        report: dict[str, Any] = {
            "filename": target.filename,
            "brand": target.brand,
            "model_name": self.model_name,
            "api_key_source": api_key_source,
            "trigger_reasons": trigger_reasons,
            "open_questions": open_questions,
            "invoked": False,
            "plan": {},
            "tool_calls": [],
            "supplemental_snippets_by_family": {},
            "candidate_used": False,
            "baseline": self._snapshot_quality(extraction=extraction, validation=validation, repair=repair),
            "line_log": line_log,
        }
        line_log.append(
            f"route_check: validation={validation.status}, repair={repair.get('status','')}, open_questions={len(open_questions)}"
        )
        if not trigger_reasons:
            report["skip_reason"] = "row_not_routed_for_critic"
            line_log.append("skip: row_not_routed_for_critic")
            return CriticRunOutcome(
                extraction=extraction,
                validation=validation,
                repair=repair,
                packets=packets,
                evidence_maps=evidence_maps,
                used_candidate=False,
                report=report,
            )
        if not api_key:
            report["skip_reason"] = "missing_google_api_key"
            line_log.append("skip: missing_google_api_key")
            return CriticRunOutcome(
                extraction=extraction,
                validation=validation,
                repair=repair,
                packets=packets,
                evidence_maps=evidence_maps,
                used_candidate=False,
                report=report,
            )

        report["invoked"] = True
        LOGGER.info(
            "Critic invoked | file=%s | brand=%s | trigger_reasons=%s",
            target.filename,
            target.brand,
            ",".join(trigger_reasons),
        )
        plan = self._plan_tool_calls(
            api_key=api_key,
            target=target,
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
            packets=packets,
        )
        report["plan"] = plan
        line_log.append(
            f"planner: mode={plan.get('planner_mode','unknown')}, recommendation={plan.get('recommendation','')}"
        )
        tool_calls = list(plan.get("tool_calls", []))
        if not tool_calls:
            report["skip_reason"] = "critic_returned_no_tool_calls"
            line_log.append("skip: critic_returned_no_tool_calls")
            return CriticRunOutcome(
                extraction=extraction,
                validation=validation,
                repair=repair,
                packets=packets,
                evidence_maps=evidence_maps,
                used_candidate=False,
                report=report,
            )

        supplemental_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        call_logs: list[dict[str, Any]] = []
        for call in tool_calls[: self.max_tool_calls]:
            result = self._execute_tool_call(
                call=call,
                target=target,
                brand_aliases=brand_aliases,
                index=index,
                open_questions=open_questions,
                fact_row_snapshot=fact_row_snapshot,
            )
            call_logs.append(result.get("log", {}))
            for family, snippets in result.get("snippets_by_family", {}).items():
                supplemental_by_family[family].extend(snippets)
            call_log = result.get("log", {})
            line_log.append(
                "tool_call: "
                f"tool={call_log.get('tool','')}, status={call_log.get('status','')}, "
                f"families={','.join(call_log.get('families', []))}, snippets_added={call_log.get('snippets_added', 0)}"
            )

        report["tool_calls"] = call_logs
        report["supplemental_snippets_by_family"] = {
            family: len(snippets) for family, snippets in supplemental_by_family.items()
        }
        line_log.append(
            "supplemental_summary: "
            + ", ".join(
                [f"{family}={count}" for family, count in sorted(report["supplemental_snippets_by_family"].items())]
            )
        )

        if not supplemental_by_family:
            report["skip_reason"] = "tool_calls_produced_no_supplemental_snippets"
            line_log.append("skip: tool_calls_produced_no_supplemental_snippets")
            return CriticRunOutcome(
                extraction=extraction,
                validation=validation,
                repair=repair,
                packets=packets,
                evidence_maps=evidence_maps,
                used_candidate=False,
                report=report,
            )

        augmented_packets = self._augment_packets(base_packets=packets, supplemental_by_family=supplemental_by_family)
        augmented_evidence_maps = self._augment_evidence_maps(
            base_maps=evidence_maps,
            supplemental_by_family=supplemental_by_family,
        )

        candidate_extraction = extractor.extract(
            filename=target.filename,
            brand=target.brand,
            indication=extraction.indication,
            packets_by_family=augmented_packets,
        )
        candidate_validation = validator.validate(candidate_extraction, augmented_evidence_maps)
        candidate_repair = propose_repair_actions(candidate_validation)
        report["candidate"] = self._snapshot_quality(
            extraction=candidate_extraction,
            validation=candidate_validation,
            repair=candidate_repair,
        )

        baseline_quality = self._quality_tuple(extraction=extraction, validation=validation)
        candidate_quality = self._quality_tuple(extraction=candidate_extraction, validation=candidate_validation)
        use_candidate = candidate_quality > baseline_quality
        report["candidate_used"] = use_candidate
        report["quality_compare"] = {
            "baseline": baseline_quality,
            "candidate": candidate_quality,
        }
        line_log.append(
            "quality_compare: "
            f"baseline={baseline_quality}, candidate={candidate_quality}, candidate_used={use_candidate}"
        )

        if use_candidate:
            LOGGER.info("Critic candidate accepted | file=%s | brand=%s", target.filename, target.brand)
            return CriticRunOutcome(
                extraction=candidate_extraction,
                validation=candidate_validation,
                repair=candidate_repair,
                packets=augmented_packets,
                evidence_maps=augmented_evidence_maps,
                used_candidate=True,
                report=report,
            )
        LOGGER.info("Critic candidate rejected | file=%s | brand=%s", target.filename, target.brand)
        return CriticRunOutcome(
            extraction=extraction,
            validation=validation,
            repair=repair,
            packets=packets,
            evidence_maps=evidence_maps,
            used_candidate=False,
            report=report,
        )

    @staticmethod
    def _trigger_reasons(
        *,
        validation: ValidationReport,
        repair: dict[str, Any],
        open_questions: list[dict[str, Any]],
    ) -> list[str]:
        reasons: list[str] = []
        if validation.status in {"fail", "warn"}:
            reasons.append(f"validation_{validation.status}")
        if repair.get("status") == "repair_needed":
            reasons.append("deterministic_repair_needed")
        if open_questions:
            reasons.append("open_questions_present")
        return reasons

    @staticmethod
    def _list_open_questions(
        *,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
    ) -> list[dict[str, Any]]:
        questions: list[dict[str, Any]] = []
        for field_name in TARGET_FIELDS:
            field = extraction.fields.get(field_name)
            if field is None:
                questions.append(
                    {
                        "question_id": f"missing_field::{field_name}",
                        "field_name": field_name,
                        "family": FIELD_FAMILY.get(field_name, ""),
                        "reason": "field_missing",
                        "source": "extraction",
                    }
                )
                continue
            value_norm = normalize_key(str(field.value))
            if value_norm in {"not_found", "na", "n/a", "none", ""}:
                questions.append(
                    {
                        "question_id": f"not_found::{field_name}",
                        "field_name": field_name,
                        "family": FIELD_FAMILY.get(field_name, ""),
                        "reason": "field_value_not_found",
                        "source": "extraction",
                    }
                )

        for issue in validation.issues:
            family = issue.field_name if issue.field_name in FAMILY_NAMES else FIELD_FAMILY.get(issue.field_name, "")
            questions.append(
                {
                    "question_id": f"issue::{issue.validator}::{issue.code}::{issue.field_name}",
                    "field_name": issue.field_name,
                    "family": family,
                    "reason": issue.message,
                    "severity": issue.severity,
                    "source": "validator",
                }
            )

        for action in repair.get("actions", []):
            target = str(action.get("target", ""))
            questions.append(
                {
                    "question_id": f"repair::{action.get('action','')}::{target}",
                    "field_name": target,
                    "family": target if target in FAMILY_NAMES else FIELD_FAMILY.get(target, ""),
                    "reason": action.get("reason", ""),
                    "source": "repair_plan",
                }
            )

        deduped: list[dict[str, Any]] = []
        seen = set()
        for item in questions:
            key = (item.get("field_name"), item.get("family"), item.get("reason"), item.get("source"))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped[:24]

    def _plan_tool_calls(
        self,
        *,
        api_key: str,
        target: SubmissionRow,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
        open_questions: list[dict[str, Any]],
        packets: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        llm_plan = self._call_planner_llm(
            api_key=api_key,
            target=target,
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
            packets=packets,
        )
        if llm_plan is not None:
            return llm_plan
        return self._fallback_plan(open_questions=open_questions, repair=repair, packets=packets)

    def _call_planner_llm(
        self,
        *,
        api_key: str,
        target: SubmissionRow,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
        open_questions: list[dict[str, Any]],
        packets: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        try:
            from google import genai
            from google.genai import types
        except Exception:
            return None

        prompt = self._build_planner_prompt(
            target=target,
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
            packets=packets,
        )
        schema = {
            "type": "object",
            "properties": {
                "recommendation": {"type": "string"},
                "target_fields": {"type": "array", "items": {"type": "string"}},
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string"},
                            "arguments": {"type": "object"},
                            "reason": {"type": "string"},
                        },
                        "required": ["tool", "arguments"],
                    },
                },
                "notes": {"type": "string"},
            },
            "required": ["tool_calls", "target_fields"],
        }
        try:
            client = genai.Client(api_key=api_key)
            started = time.perf_counter()
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    temperature=0.0,
                ),
            )
            _ = int((time.perf_counter() - started) * 1000)
            payload: dict[str, Any] | None = None
            if hasattr(response, "parsed") and isinstance(getattr(response, "parsed"), dict):
                payload = getattr(response, "parsed")
            else:
                text = str(getattr(response, "text", "") or "")
                payload = self._parse_json_loose(text)
            if not isinstance(payload, dict):
                return None
            tool_calls = []
            for call in payload.get("tool_calls", []):
                if not isinstance(call, dict):
                    continue
                name = str(call.get("tool", "")).strip()
                if name not in TOOL_NAMES:
                    continue
                args = call.get("arguments", {})
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(
                    {
                        "tool": name,
                        "arguments": args,
                        "reason": str(call.get("reason", "")),
                    }
                )
            target_fields = self._resolve_target_fields(payload.get("target_fields", []))
            return {
                "recommendation": str(payload.get("recommendation", "")),
                "target_fields": target_fields,
                "tool_calls": tool_calls[: self.max_tool_calls],
                "notes": str(payload.get("notes", "")),
                "planner_mode": "llm",
            }
        except Exception:
            return None

    def _fallback_plan(
        self,
        *,
        open_questions: list[dict[str, Any]],
        repair: dict[str, Any],
        packets: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        families: list[str] = []
        for action in repair.get("actions", []):
            target = str(action.get("target", ""))
            family = target if target in FAMILY_NAMES else FIELD_FAMILY.get(target, "")
            if family and family not in families:
                families.append(family)
        for question in open_questions:
            family = str(question.get("family", ""))
            if family and family in FAMILY_NAMES and family not in families:
                families.append(family)
        if not families:
            families = [family for family, packet in packets.items() if packet.get("snippets")]

        tool_calls: list[dict[str, Any]] = []
        for family in families[:4]:
            tool_calls.append(
                {
                    "tool": "hybrid_search",
                    "arguments": {
                        "parameter_family": family,
                        "query_text": PARAMETER_QUERIES.get(family, family),
                        "top_k": 8,
                    },
                    "reason": "fallback_retrieve_more",
                }
            )
            tool_calls.append(
                {
                    "tool": "graph_traverse",
                    "arguments": {
                        "parameter_family": family,
                        "max_depth": 5,
                        "top_k": 8,
                    },
                    "reason": "fallback_graph_expand",
                }
            )
        return {
            "recommendation": "retrieve_more_and_reextract",
            "target_fields": [],
            "tool_calls": tool_calls[: self.max_tool_calls],
            "notes": "deterministic_fallback_plan",
            "planner_mode": "fallback",
        }

    def _execute_tool_call(
        self,
        *,
        call: dict[str, Any],
        target: SubmissionRow,
        brand_aliases: list[str],
        index: DocumentRetrievalIndex,
        open_questions: list[dict[str, Any]],
        fact_row_snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        name = str(call.get("tool", "")).strip()
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        resolved_args: dict[str, Any] = dict(args)
        snippets_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        log: dict[str, Any] = {
            "tool": name,
            "arguments": args,
            "resolved_arguments": {},
            "status": "ok",
            "snippets_added": 0,
            "families": [],
        }
        try:
            if name == "hybrid_search":
                family = self._resolve_family(args.get("parameter_family", ""))
                if not family:
                    family = self._default_family_from_open_questions(open_questions)
                if family:
                    query_text = str(args.get("query_text", PARAMETER_QUERIES.get(family, family)))
                    top_k = _bounded_int(args.get("top_k", 8), 1, 12)
                    resolved_args["parameter_family"] = family
                    resolved_args["query_text"] = query_text
                    resolved_args["top_k"] = top_k
                    candidates = index.hybrid_search(
                        query_text=query_text,
                        brand=target.brand,
                        parameter_family=family,
                        entity_filters=PARAMETER_ENTITY_TYPES.get(family, set()),
                        section_type_filters=PARAMETER_SECTION_FILTERS.get(family, set()),
                        top_k=top_k,
                    )
                    snippets_by_family[family].extend(
                        [self._candidate_to_snippet(candidate, route_override="critic_hybrid") for candidate in candidates[:top_k]]
                    )
            elif name == "graph_traverse":
                family = self._resolve_family(args.get("parameter_family", ""))
                if not family:
                    family = self._default_family_from_open_questions(open_questions)
                if family:
                    max_depth = _bounded_int(args.get("max_depth", 5), 2, 6)
                    top_k = _bounded_int(args.get("top_k", 8), 1, 12)
                    resolved_args["parameter_family"] = family
                    resolved_args["max_depth"] = max_depth
                    resolved_args["top_k"] = top_k
                    brand_nodes = index._find_brand_nodes(brand_aliases)  # noqa: SLF001
                    graph_hits: list[dict[str, Any]] = []
                    for node_id in brand_nodes[:6]:
                        graph_hits.extend(
                            index.graph_traverse(
                                start_node=node_id,
                                target_types={"Chunk", "EvidenceSpan", "Section", "TableRow"},
                                max_depth=max_depth,
                                parameter_family=family,
                                top_k=top_k,
                            )
                        )
                    graph_hits = sorted(graph_hits, key=lambda x: x.get("score", 0.0), reverse=True)[: top_k * 2]
                    candidates = index._graph_hits_to_candidates(graph_hits)  # noqa: SLF001
                    if not candidates:
                        emap = index.build_evidence_map(target.brand, family, brand_aliases)
                        candidates = emap.candidate_spans[:top_k]
                    snippets_by_family[family].extend(
                        [self._candidate_to_snippet(candidate, route_override="critic_graph") for candidate in candidates[:top_k]]
                    )
            elif name == "get_chunk":
                chunk_id = str(args.get("chunk_id", "")).strip()
                family = self._resolve_family(args.get("parameter_family", ""))
                if chunk_id:
                    row = index.get_chunk(chunk_id)
                    snippet = self._chunk_like_to_snippet(row=row, source="critic_get_chunk")
                    if snippet:
                        snippets_by_family[family or "step"].append(snippet)
            elif name == "get_section":
                section_id = str(args.get("section_id", "")).strip()
                family = self._resolve_family(args.get("parameter_family", ""))
                if section_id:
                    row = index.get_section(
                        section_id=section_id,
                        include_previous=bool(args.get("include_previous", True)),
                        include_next=bool(args.get("include_next", True)),
                        max_pages=_bounded_int(args.get("max_pages", 6), 2, 10),
                    )
                    snippet = self._section_like_to_snippet(row=row, source="critic_get_section")
                    if snippet:
                        snippets_by_family[family or "step"].append(snippet)
            elif name == "get_table_context":
                table_or_row_id = str(args.get("table_or_row_id", "")).strip()
                family = self._resolve_family(args.get("parameter_family", ""))
                if table_or_row_id:
                    row = index.get_table_context(table_or_row_id=table_or_row_id, brand_or_generic=target.brand)
                    snippet = self._table_like_to_snippet(row=row, source="critic_get_table_context")
                    if snippet:
                        snippets_by_family[family or "quantity"].append(snippet)
            elif name == "get_page_window":
                page = _bounded_int(args.get("page", 0), 1, 2000)
                family = self._resolve_family(args.get("parameter_family", ""))
                row = index.get_page_window(
                    page=page,
                    window_before=_bounded_int(args.get("window_before", 1), 0, 3),
                    window_after=_bounded_int(args.get("window_after", 1), 0, 3),
                )
                snippet = self._page_window_to_snippet(row=row, source="critic_get_page_window")
                if snippet:
                    snippets_by_family[family or "step"].append(snippet)
            elif name == "find_entity":
                entity_text = str(args.get("entity_text", "")).strip()
                aliases = [str(x) for x in args.get("aliases", []) if str(x).strip()] if isinstance(args.get("aliases"), list) else []
                family = self._resolve_family(args.get("parameter_family", ""))
                rows = index.find_entity(entity_text=entity_text, aliases=aliases)
                for row in rows[:4]:
                    chunk = index.get_chunk(str(row.get("chunk_id", "")))
                    snippet = self._chunk_like_to_snippet(row=chunk, source="critic_find_entity")
                    if snippet:
                        snippets_by_family[family or "step"].append(snippet)
            elif name == "check_quote":
                quote = str(args.get("quote", "")).strip()
                candidate_ids = args.get("candidate_ids", [])
                if not isinstance(candidate_ids, list):
                    candidate_ids = []
                result = index.check_quote(quote=quote, candidate_ids=[str(x) for x in candidate_ids], fuzzy_match_threshold=0.8)
                log["result"] = result
            elif name == "get_fact_graph_row":
                log["result"] = fact_row_snapshot
            elif name == "list_open_questions":
                log["result"] = {"open_questions": open_questions}
            else:
                log["status"] = "ignored"
                log["reason"] = "unsupported_tool_name"
        except Exception as exc:  # noqa: BLE001
            log["status"] = "error"
            log["error"] = f"{exc.__class__.__name__}: {exc}"

        for family in list(snippets_by_family.keys()):
            snippets_by_family[family] = _dedupe_snippets(snippets_by_family[family], limit=12)
        log["families"] = sorted(snippets_by_family.keys())
        log["snippets_added"] = sum(len(v) for v in snippets_by_family.values())
        log["resolved_arguments"] = resolved_args
        return {"snippets_by_family": snippets_by_family, "log": log}

    def _augment_packets(
        self,
        *,
        base_packets: dict[str, dict[str, Any]],
        supplemental_by_family: dict[str, list[dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        out = copy.deepcopy(base_packets)
        for family, snippets in supplemental_by_family.items():
            packet = out.get(family)
            if packet is None:
                continue
            existing = list(packet.get("snippets", []))
            merged = _dedupe_snippets(existing + list(snippets), limit=22)
            packet["snippets"] = merged
            out[family] = packet
        return out

    def _augment_evidence_maps(
        self,
        *,
        base_maps: dict[str, dict[str, Any]],
        supplemental_by_family: dict[str, list[dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        out = copy.deepcopy(base_maps)
        for family, snippets in supplemental_by_family.items():
            if not snippets:
                continue
            emap = out.get(family)
            if emap is None:
                continue
            old = str(emap.get("coverage_status", "unknown"))
            if old in {"missing", "partial"}:
                emap["coverage_status"] = "complete"
            out[family] = emap
        return out

    @staticmethod
    def _quality_tuple(*, extraction: ExtractionResult, validation: ValidationReport) -> tuple[int, int, int, int]:
        status_rank = STATUS_RANK.get(validation.status, 0)
        error_count = sum(1 for issue in validation.issues if issue.severity == "error")
        warn_count = sum(1 for issue in validation.issues if issue.severity == "warning")
        missing_count = 0
        for field_name in TARGET_FIELDS:
            field = extraction.fields.get(field_name)
            if field is None:
                missing_count += 1
                continue
            norm = normalize_key(str(field.value))
            if norm in {"not_found", "na", "n/a", "none", ""}:
                missing_count += 1
        return (status_rank, -error_count, -warn_count, -missing_count)

    @staticmethod
    def _snapshot_quality(
        *,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
    ) -> dict[str, Any]:
        missing_fields: list[str] = []
        for field_name in TARGET_FIELDS:
            field = extraction.fields.get(field_name)
            if field is None:
                missing_fields.append(field_name)
                continue
            norm = normalize_key(str(field.value))
            if norm in {"not_found", "na", "n/a", "none", ""}:
                missing_fields.append(field_name)
        return {
            "validation_status": validation.status,
            "error_count": sum(1 for issue in validation.issues if issue.severity == "error"),
            "warning_count": sum(1 for issue in validation.issues if issue.severity == "warning"),
            "missing_fields": missing_fields,
            "repair_status": repair.get("status", ""),
        }

    @staticmethod
    def _resolve_family(raw_family: Any) -> str:
        family = normalize_key(str(raw_family or ""))
        if family in FAMILY_NAMES:
            return family
        close = difflib.get_close_matches(family, list(FAMILY_NAMES), n=1, cutoff=0.72)
        return close[0] if close else ""

    @staticmethod
    def _resolve_target_fields(raw_fields: Any) -> list[str]:
        if not isinstance(raw_fields, list):
            return []
        by_norm = {normalize_key(field): field for field in TARGET_FIELDS}
        out: list[str] = []
        for raw in raw_fields:
            norm = normalize_key(str(raw))
            field_name = by_norm.get(norm)
            if not field_name:
                close = difflib.get_close_matches(norm, list(by_norm.keys()), n=1, cutoff=0.72)
                if close:
                    field_name = by_norm[close[0]]
            if field_name and field_name not in out:
                out.append(field_name)
        return out

    @staticmethod
    def _default_family_from_open_questions(open_questions: list[dict[str, Any]]) -> str:
        for question in open_questions:
            family = normalize_key(str(question.get("family", "")))
            if family in FAMILY_NAMES:
                return family
        return "step"

    @staticmethod
    def _candidate_to_snippet(candidate: Any, route_override: str = "") -> dict[str, Any]:
        return {
            "canonical_id": str(getattr(candidate, "canonical_id", "")),
            "page": int(getattr(candidate, "page", 0) or 0),
            "section_id": str(getattr(candidate, "section_id", "")),
            "section_type": str(getattr(candidate, "section_type", "unknown")),
            "scope_hint": str(getattr(candidate, "scope_hint", "unknown")),
            "text": normalize_space(str(getattr(candidate, "text", ""))),
            "entities": list(getattr(candidate, "entities", []) or []),
            "graph_path": (getattr(candidate, "graph_paths", [[]]) or [[]])[0] if getattr(candidate, "graph_paths", None) else [],
            "graph_path_score": float((getattr(candidate, "route_scores", {}) or {}).get("graph", 0.0)),
            "retrieval_score": float(getattr(candidate, "final_score", 0.0) or 0.0),
            "route_scores": dict(getattr(candidate, "route_scores", {}) or {}),
            "dense_score": float(getattr(candidate, "dense_score", 0.0) or 0.0),
            "keyword_hits": list(getattr(candidate, "keyword_hits", []) or []),
            "retrieval_reason": route_override or ",".join(list(getattr(candidate, "retrieval_routes", []) or [])),
            "parser_quality": "unknown",
        }

    @staticmethod
    def _chunk_like_to_snippet(row: dict[str, Any], source: str) -> dict[str, Any] | None:
        if not row:
            return None
        text = normalize_space(str(row.get("text", "")))
        if not text:
            return None
        chunk_id = str(row.get("chunk_id", "")) or f"tool::{source}::{short_hash(text)}"
        return {
            "canonical_id": chunk_id,
            "page": int(row.get("page_start", row.get("page", 0)) or 0),
            "section_id": str(row.get("section_id", "")),
            "section_type": str(row.get("section_type", "unknown")),
            "scope_hint": str(row.get("scope_hint", "unknown")),
            "text": text,
            "entities": list(row.get("entities", []) or []),
            "graph_path": [],
            "graph_path_score": 0.0,
            "retrieval_score": 0.42,
            "route_scores": {"critic_tool": 1.0},
            "dense_score": 0.0,
            "keyword_hits": [],
            "retrieval_reason": source,
            "parser_quality": str(row.get("parser_quality", "unknown")),
        }

    @staticmethod
    def _section_like_to_snippet(row: dict[str, Any], source: str) -> dict[str, Any] | None:
        if not row:
            return None
        text = normalize_space(str(row.get("text", "")))
        if not text:
            return None
        section_id = str(row.get("section_id", ""))
        pages = row.get("pages", [])
        page = int(pages[0]) if isinstance(pages, list) and pages else 0
        return {
            "canonical_id": f"{section_id}::tool::{source}",
            "page": page,
            "section_id": section_id,
            "section_type": str(row.get("section_type", "unknown")),
            "scope_hint": "unknown",
            "text": text,
            "entities": [],
            "graph_path": [],
            "graph_path_score": 0.0,
            "retrieval_score": 0.40,
            "route_scores": {"critic_tool": 1.0},
            "dense_score": 0.0,
            "keyword_hits": [],
            "retrieval_reason": source,
            "parser_quality": "unknown",
        }

    @staticmethod
    def _table_like_to_snippet(row: dict[str, Any], source: str) -> dict[str, Any] | None:
        if not row:
            return None
        text = normalize_space(
            f"TABLE HEADER: {row.get('header','')} | TABLE ROW: {row.get('row_text','')} | CONTEXT: {row.get('context','')}"
        )
        if not text:
            return None
        rid = str(row.get("id", ""))
        return {
            "canonical_id": f"{rid}::tool::{source}",
            "page": int(row.get("page", 0) or 0),
            "section_id": str(row.get("section_id", "")),
            "section_type": "formulary_table",
            "scope_hint": "unknown",
            "text": text,
            "entities": [],
            "graph_path": [],
            "graph_path_score": 0.0,
            "retrieval_score": 0.44,
            "route_scores": {"critic_tool": 1.0},
            "dense_score": 0.0,
            "keyword_hits": [],
            "retrieval_reason": source,
            "parser_quality": "unknown",
        }

    @staticmethod
    def _page_window_to_snippet(row: dict[str, Any], source: str) -> dict[str, Any] | None:
        if not row:
            return None
        text = normalize_space(str(row.get("text", "")))
        if not text:
            return None
        page = int(row.get("page", 0) or 0)
        return {
            "canonical_id": f"{row.get('filename','')}::page{page}::tool::{source}",
            "page": page,
            "section_id": "",
            "section_type": "unknown",
            "scope_hint": "unknown",
            "text": text,
            "entities": [],
            "graph_path": [],
            "graph_path_score": 0.0,
            "retrieval_score": 0.35,
            "route_scores": {"critic_tool": 1.0},
            "dense_score": 0.0,
            "keyword_hits": [],
            "retrieval_reason": source,
            "parser_quality": "unknown",
        }

    def _build_planner_prompt(
        self,
        *,
        target: SubmissionRow,
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
        open_questions: list[dict[str, Any]],
        packets: dict[str, dict[str, Any]],
    ) -> str:
        field_values = {
            field_name: str(extraction.fields.get(field_name).value) if extraction.fields.get(field_name) else "not_found"
            for field_name in TARGET_FIELDS
        }
        packet_summary: dict[str, Any] = {}
        for family, packet in packets.items():
            snippets = packet.get("snippets", [])
            rows = []
            for snippet in snippets[:3]:
                rows.append(
                    {
                        "id": snippet.get("canonical_id", ""),
                        "page": snippet.get("page"),
                        "section_type": snippet.get("section_type", "unknown"),
                        "score": round(float(snippet.get("retrieval_score", 0.0)), 4),
                        "text": normalize_space(str(snippet.get("text", "")))[:240],
                    }
                )
            packet_summary[family] = rows

        tool_catalog = {
            "graph_traverse": {"arguments": {"parameter_family": "family", "max_depth": "2-6", "top_k": "1-12"}},
            "hybrid_search": {"arguments": {"parameter_family": "family", "query_text": "string", "top_k": "1-12"}},
            "get_chunk": {"arguments": {"chunk_id": "canonical chunk id", "parameter_family": "optional family"}},
            "get_section": {"arguments": {"section_id": "section id", "include_previous": "bool", "include_next": "bool", "max_pages": "2-10", "parameter_family": "optional family"}},
            "get_table_context": {"arguments": {"table_or_row_id": "id", "parameter_family": "optional family"}},
            "get_page_window": {"arguments": {"page": "int", "window_before": "0-3", "window_after": "0-3", "parameter_family": "optional family"}},
            "find_entity": {"arguments": {"entity_text": "string", "aliases": "string list", "parameter_family": "optional family"}},
            "check_quote": {"arguments": {"quote": "string", "candidate_ids": "string list"}},
            "get_fact_graph_row": {"arguments": {}},
            "list_open_questions": {"arguments": {}},
        }
        return (
            "You are an LLM validator/critic for PA extraction.\n"
            "Decide read-only retrieval tool calls to gather missing/conflicting evidence.\n"
            "Do not return final field values. Return only a JSON plan.\n\n"
            "Rules:\n"
            "1) Prioritize the minimum useful tool calls.\n"
            "2) Focus only on fields with not_found/conflicts.\n"
            "3) Use graph_traverse for connection gaps and hybrid_search for lexical/embedding gaps.\n"
            "4) Use get_chunk/get_section/get_table_context/get_page_window only for targeted expansion.\n"
            "5) Do not invent tool names or arguments outside the catalog.\n\n"
            f"Target Row: filename={target.filename}, brand={target.brand}\n"
            f"Validation Status: {validation.status}\n"
            f"Repair Plan: {json.dumps(repair, ensure_ascii=True)}\n"
            f"Current Field Values: {json.dumps(field_values, ensure_ascii=True)}\n"
            f"Open Questions: {json.dumps(open_questions, ensure_ascii=True)}\n"
            f"Current Evidence Packet Summary: {json.dumps(packet_summary, ensure_ascii=True)}\n"
            f"Tool Catalog: {json.dumps(tool_catalog, ensure_ascii=True)}\n\n"
            "Output JSON keys:\n"
            "- recommendation: short string\n"
            "- target_fields: list of field names to prioritize\n"
            "- tool_calls: list of {tool, arguments, reason}\n"
            "- notes: optional short string\n"
        )

    @staticmethod
    def _parse_json_loose(text: str) -> dict[str, Any] | None:
        raw = (text or "").strip()
        if not raw:
            return None
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except Exception:  # noqa: BLE001
            pass
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _build_fact_row_snapshot(
        *,
        extraction: ExtractionResult,
        validation: ValidationReport,
    ) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for field_name in TARGET_FIELDS:
            fv = extraction.fields.get(field_name)
            if fv is None:
                values[field_name] = "not_found"
            else:
                values[field_name] = fv.value
        return {
            "filename": extraction.filename,
            "brand": extraction.brand,
            "indication": extraction.indication,
            "validation_status": validation.status,
            "values": values,
            "issue_count": len(validation.issues),
        }


def _bounded_int(raw: Any, low: int, high: int) -> int:
    try:
        value = int(raw)
    except Exception:  # noqa: BLE001
        value = low
    return max(low, min(high, value))


def _dedupe_snippets(snippets: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen = set()
    for snippet in snippets:
        canonical_id = str(snippet.get("canonical_id", "")).strip()
        text_key = normalize_key(str(snippet.get("text", "")))
        key = canonical_id or f"{snippet.get('page',0)}::{short_hash(text_key)}"
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(snippet)
        if len(out) >= limit:
            break
    return out
