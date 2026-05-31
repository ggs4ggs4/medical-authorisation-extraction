from __future__ import annotations

import copy
import difflib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from pa_policy_extraction.extraction.extractor import TARGET_FIELDS
from pa_policy_extraction.models import ExtractionResult, FieldValue, SubmissionRow, ValidationReport
from pa_policy_extraction.retrieval.retriever import (
    PARAMETER_ENTITY_TYPES,
    PARAMETER_QUERIES,
    PARAMETER_SECTION_FILTERS,
    DocumentRetrievalIndex,
)
from pa_policy_extraction.utils.llm_json_client import call_llm_json
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.secrets import resolve_llm_api_key, validate_llm_model_selection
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
CRITIC_BATCH_SIZE = 4
DEFAULT_CRITIC_TOOL_CALL_MAX_WORKERS = 3
FAMILY_BATCH_ORDER = [
    "age",
    "step",
    "quantity",
    "specialist",
    "tb",
    "authorization",
    "reauthorization",
]
MISSING_VALUES = {"not_found", "na", "n/a", "none", ""}
YES_NO_FIELDS = {"Step through-Phototherapy", "TB Test required", "Reauthorization Required"}
INT_FIELDS = {"Number of Steps through Brands", "Number of Steps through Generic"}
MONTH_FIELDS = {"Initial Authorization Duration(in-months)", "Reauthorization Duration(in-months)"}
FIELD_VALUE_LIMITS = {
    "Step Therapy Requirements Documented in Policy": 1800,
    "Quantity Limits": 700,
    "Specialist Types": 240,
    "Reauthorization Requirements Documented in Policy": 2200,
}
FALLBACK_FIELD_SOURCES = {
    "heuristic_when_llm_not_found",
    "heuristic_missing_llm_key",
    "heuristic_invalid_llm_value",
}
SET_UNION_FIELDS = {"Specialist Types"}
CONTROLLED_TEXT_FIELDS = {
    "Step Therapy Requirements Documented in Policy",
    "Quantity Limits",
    "Reauthorization Requirements Documented in Policy",
}
FIELD_TEXT_LIMITS = {
    "Step Therapy Requirements Documented in Policy": 1800,
    "Quantity Limits": 700,
    "Reauthorization Requirements Documented in Policy": 2200,
}
CONTROLLED_TEXT_KEYWORDS = {
    "Step Therapy Requirements Documented in Policy": {
        "step",
        "therapy",
        "trial",
        "failure",
        "intolerance",
        "contraindication",
        "preferred",
        "biologic",
        "phototherapy",
        "systemic",
        "methotrexate",
    },
    "Quantity Limits": {
        "quantity",
        "limit",
        "days",
        "supply",
        "vial",
        "syringe",
        "pen",
        "kit",
        "loading",
        "maintenance",
        "mg",
    },
    "Reauthorization Requirements Documented in Policy": {
        "reauthorization",
        "renewal",
        "continuation",
        "clinical",
        "response",
        "improvement",
        "chart",
        "notes",
        "criteria",
    },
}
NOISE_TEXT_KEYWORDS = {
    "references",
    "cochrane",
    "lancet",
    "uptodate",
    "randomized",
    "double blind",
    "systematic review",
    "study authors",
    "et al",
}
KNOWN_SPECIALIST_ALIASES = {
    "dermatology": "Dermatologist",
    "dermatologist": "Dermatologist",
    "rheumatology": "Rheumatologist",
    "rheumatologist": "Rheumatologist",
    "gastroenterology": "Gastroenterologist",
    "gastroenterologist": "Gastroenterologist",
    "hematology": "Hematologist",
    "hematologist": "Hematologist",
    "oncology": "Oncologist",
    "oncologist": "Oncologist",
    "immunology": "Immunologist",
    "immunologist": "Immunologist",
    "allergy": "Allergist",
    "allergist": "Allergist",
}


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
    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile",
        model_provider_override: str = "",
        max_tool_calls: int = 12,
        tool_call_max_workers: int = DEFAULT_CRITIC_TOOL_CALL_MAX_WORKERS,
        llm_call_delay_seconds: float = 0.0,
        field_rules: dict[str, str] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_provider_override = str(model_provider_override or "").strip()
        self.max_tool_calls = max(1, max_tool_calls)
        self.tool_call_max_workers = max(1, int(tool_call_max_workers))
        self.llm_call_delay_seconds = max(0.0, float(llm_call_delay_seconds))
        self.field_rules = self._canonicalize_field_rules(field_rules or {})

    @staticmethod
    def _canonicalize_field_rules(field_rules: dict[str, str]) -> dict[str, str]:
        canonical: dict[str, str] = {}
        by_norm = {normalize_key(field): field for field in TARGET_FIELDS}
        for raw_name, raw_rule in field_rules.items():
            norm_name = normalize_key(str(raw_name))
            field_name = by_norm.get(norm_name)
            if field_name is None:
                close = difflib.get_close_matches(norm_name, list(by_norm.keys()), n=1, cutoff=0.8)
                if close:
                    field_name = by_norm[close[0]]
            if field_name is None:
                continue
            rule = normalize_space(str(raw_rule))
            if not rule:
                continue
            existing = canonical.get(field_name, "")
            canonical[field_name] = rule if len(rule) >= len(existing) else existing
        return canonical

    def set_field_rules(self, field_rules: dict[str, str]) -> None:
        self.field_rules = self._canonicalize_field_rules(field_rules)

    def _rule_for_field(self, field_name: str) -> str:
        workbook_rule = self.field_rules.get(field_name, "")
        base_rule = self._field_rewrite_rule(field_name)
        if workbook_rule:
            return f"{base_rule} Workbook rule: {workbook_rule}"
        return base_rule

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
        trigger_reasons = self._trigger_reasons(
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
        )
        model_ok, model_error = validate_llm_model_selection(
            self.model_name,
            provider_override=self.model_provider_override,
        )
        api_key, api_key_source = resolve_llm_api_key(
            self.model_name,
            provider_override=self.model_provider_override,
        )
        fact_row_snapshot = self._build_fact_row_snapshot(extraction=extraction, validation=validation)
        line_log: list[str] = []
        report: dict[str, Any] = {
            "filename": target.filename,
            "brand": target.brand,
            "model_name": self.model_name,
            "model_provider_override": self.model_provider_override,
            "api_key_source": api_key_source,
            "trigger_reasons": trigger_reasons,
            "open_questions": open_questions,
            "invoked": False,
            "plan": {},
            "tool_calls": [],
            "supplemental_snippets_by_family": {},
            "candidate_used": False,
            "baseline": self._snapshot_quality(extraction=extraction, validation=validation, repair=repair),
            "target_field_batches": [],
            "batch_runs": [],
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
        if not model_ok:
            report["skip_reason"] = "invalid_llm_model_selection"
            line_log.append(f"skip: invalid_llm_model_selection:{model_error}")
            report["model_error"] = model_error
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
            report["skip_reason"] = "missing_llm_api_key"
            line_log.append("skip: missing_llm_api_key")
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
        current_extraction = extraction
        current_validation = validation
        current_repair = repair
        current_packets = packets
        current_evidence_maps = evidence_maps
        current_open_questions = open_questions

        target_fields = self._resolve_target_fields_for_critic(
            extraction=extraction,
            open_questions=open_questions,
            repair=repair,
        )
        target_batches = self._batch_fields_by_family(target_fields)
        report["target_field_batches"] = target_batches
        line_log.append(
            "batch_plan: "
            f"target_fields={len(target_fields)}, batches={len(target_batches)}, mode=family_grouped"
        )
        if not target_batches:
            report["skip_reason"] = "no_target_fields_for_critic"
            line_log.append("skip: no_target_fields_for_critic")
            return CriticRunOutcome(
                extraction=extraction,
                validation=validation,
                repair=repair,
                packets=packets,
                evidence_maps=evidence_maps,
                used_candidate=False,
                report=report,
            )

        aggregate_call_logs: list[dict[str, Any]] = []
        aggregate_supplemental: dict[str, int] = defaultdict(int)
        updated_any_field = False
        final_plan: dict[str, Any] = {}

        for batch_index, batch_fields in enumerate(target_batches, start=1):
            batch_open_questions = self._subset_open_questions(open_questions=current_open_questions, target_fields=batch_fields)
            batch_report: dict[str, Any] = {
                "batch_index": batch_index,
                "target_fields": batch_fields,
                "open_question_count": len(batch_open_questions),
                "plan": {},
                "tool_calls": [],
                "supplemental_snippets_by_family": {},
                "column_rewrites": {},
                "field_decisions": {},
                "accepted_fields": [],
                "quality_compare": {},
                "accepted": False,
                "skip_reason": "",
            }
            line_log.append(
                "batch_start: "
                f"index={batch_index}, fields={','.join(batch_fields)}, open_questions={len(batch_open_questions)}"
            )

            plan = self._plan_tool_calls(
                api_key=api_key,
                target=target,
                extraction=current_extraction,
                validation=current_validation,
                repair=current_repair,
                open_questions=batch_open_questions or current_open_questions,
                packets=current_packets,
                target_fields=batch_fields,
            )
            final_plan = plan
            batch_report["plan"] = plan
            line_log.append(
                f"planner: batch={batch_index}, mode={plan.get('planner_mode','unknown')}, recommendation={plan.get('recommendation','')}"
            )

            tool_calls = list(plan.get("tool_calls", []))
            if not tool_calls:
                batch_report["skip_reason"] = "critic_returned_no_tool_calls"
                line_log.append(f"batch_skip: index={batch_index}, reason=critic_returned_no_tool_calls")
                report["batch_runs"].append(batch_report)
                continue

            scheduled_tool_calls = tool_calls[: self.max_tool_calls]
            tool_workers = max(1, min(self.tool_call_max_workers, len(scheduled_tool_calls)))
            batch_report["tool_parallel_workers"] = tool_workers
            line_log.append(
                "tool_parallel_plan: "
                f"batch={batch_index}, calls={len(scheduled_tool_calls)}, workers={tool_workers}"
            )

            supplemental_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
            call_logs: list[dict[str, Any]] = []
            call_results = self._execute_tool_calls_parallel(
                calls=scheduled_tool_calls,
                target=target,
                brand_aliases=brand_aliases,
                index=index,
                open_questions=batch_open_questions or current_open_questions,
                fact_row_snapshot=fact_row_snapshot,
                max_workers=tool_workers,
            )
            for call_idx, result in enumerate(call_results, start=1):
                call_log = result.get("log", {})
                call_logs.append(call_log)
                aggregate_call_logs.append(call_log)
                for family, snippets in result.get("snippets_by_family", {}).items():
                    supplemental_by_family[family].extend(snippets)
                line_log.append(
                    "tool_call: "
                    f"batch={batch_index}, idx={call_idx}, tool={call_log.get('tool','')}, status={call_log.get('status','')}, "
                    f"families={','.join(call_log.get('families', []))}, snippets_added={call_log.get('snippets_added', 0)}"
                )

            for family in list(supplemental_by_family.keys()):
                supplemental_by_family[family] = _dedupe_snippets(supplemental_by_family[family], limit=14)
            batch_report["tool_calls"] = call_logs
            batch_report["supplemental_snippets_by_family"] = {
                family: len(snippets) for family, snippets in supplemental_by_family.items()
            }
            line_log.append(
                "supplemental_summary: "
                f"batch={batch_index}, "
                + ", ".join(
                    [f"{family}={count}" for family, count in sorted(batch_report["supplemental_snippets_by_family"].items())]
                )
            )
            for family, count in batch_report["supplemental_snippets_by_family"].items():
                aggregate_supplemental[family] += int(count)

            if not supplemental_by_family:
                batch_report["skip_reason"] = "tool_calls_produced_no_supplemental_snippets"
                line_log.append(f"batch_skip: index={batch_index}, reason=tool_calls_produced_no_supplemental_snippets")
                report["batch_runs"].append(batch_report)
                continue

            augmented_packets = self._augment_packets(
                base_packets=current_packets,
                supplemental_by_family=supplemental_by_family,
            )
            augmented_evidence_maps = self._augment_evidence_maps(
                base_maps=current_evidence_maps,
                supplemental_by_family=supplemental_by_family,
            )
            candidate_fields, rewrite_logs = self._rewrite_fields_with_selected_evidence(
                api_key=api_key,
                target=target,
                extraction=current_extraction,
                packets=augmented_packets,
                target_fields=batch_fields,
            )
            batch_report["column_rewrites"] = rewrite_logs
            line_log.append(
                "column_rewrite_summary: "
                f"batch={batch_index}, candidates={len(candidate_fields)}, fields={','.join(sorted(candidate_fields.keys()))}"
            )
            if not candidate_fields:
                batch_report["skip_reason"] = "no_valid_column_rewrites"
                line_log.append(f"batch_skip: index={batch_index}, reason=no_valid_column_rewrites")
                report["batch_runs"].append(batch_report)
                continue

            candidate_extraction = self._apply_candidate_fields(
                base_extraction=current_extraction,
                candidate_fields=candidate_fields,
                target_fields=batch_fields,
            )
            candidate_validation = validator.validate(candidate_extraction, augmented_evidence_maps)
            candidate_repair = propose_repair_actions(candidate_validation)

            patched_fields = [field_name for field_name in batch_fields if field_name in candidate_fields]
            merged_extraction, field_decisions = self._merge_candidate_fields(
                base_extraction=current_extraction,
                candidate_extraction=candidate_extraction,
                base_validation=current_validation,
                candidate_validation=candidate_validation,
                target_fields=patched_fields,
            )
            merged_validation = validator.validate(merged_extraction, augmented_evidence_maps)
            merged_repair = propose_repair_actions(merged_validation)

            accepted_fields = [field_name for field_name, decision in field_decisions.items() if decision.get("accepted")]
            baseline_quality = self._quality_tuple(extraction=current_extraction, validation=current_validation)
            merged_quality = self._quality_tuple(extraction=merged_extraction, validation=merged_validation)
            batch_accepted = bool(accepted_fields) and (merged_quality >= baseline_quality)
            batch_report["field_decisions"] = field_decisions
            batch_report["accepted_fields"] = accepted_fields
            batch_report["quality_compare"] = {
                "baseline": baseline_quality,
                "candidate": self._quality_tuple(extraction=candidate_extraction, validation=candidate_validation),
                "merged": merged_quality,
            }
            batch_report["accepted"] = batch_accepted

            if batch_accepted:
                current_extraction = merged_extraction
                current_validation = merged_validation
                current_repair = merged_repair
                current_packets = augmented_packets
                current_evidence_maps = augmented_evidence_maps
                current_open_questions = self._list_open_questions(
                    extraction=current_extraction,
                    validation=current_validation,
                    repair=current_repair,
                )
                updated_any_field = True
                line_log.append(
                    "batch_accept: "
                    f"index={batch_index}, fields={','.join(accepted_fields)}, merged_quality={merged_quality}"
                )
            else:
                line_log.append(
                    "batch_reject: "
                    f"index={batch_index}, accepted_fields={len(accepted_fields)}, baseline_quality={baseline_quality}, merged_quality={merged_quality}"
                )
            report["batch_runs"].append(batch_report)

        report["plan"] = final_plan
        report["tool_calls"] = aggregate_call_logs
        report["supplemental_snippets_by_family"] = {family: count for family, count in sorted(aggregate_supplemental.items())}
        if not report["tool_calls"]:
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

        if not report["supplemental_snippets_by_family"]:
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

        report["candidate"] = self._snapshot_quality(
            extraction=current_extraction,
            validation=current_validation,
            repair=current_repair,
        )
        baseline_quality = self._quality_tuple(extraction=extraction, validation=validation)
        candidate_quality = self._quality_tuple(extraction=current_extraction, validation=current_validation)
        use_candidate = updated_any_field and (candidate_quality >= baseline_quality)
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
                extraction=current_extraction,
                validation=current_validation,
                repair=current_repair,
                packets=current_packets,
                evidence_maps=current_evidence_maps,
                used_candidate=True,
                report=report,
            )
        LOGGER.info("Critic candidate rejected | file=%s | brand=%s", target.filename, target.brand)
        if not updated_any_field:
            report["skip_reason"] = report.get("skip_reason", "no_field_level_improvement")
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
        extraction: ExtractionResult,
        validation: ValidationReport,
        repair: dict[str, Any],
        open_questions: list[dict[str, Any]],
    ) -> list[str]:
        reasons: list[str] = ["always_on_critic"]
        if validation.status in {"fail", "warn"}:
            reasons.append(f"validation_{validation.status}")
        if repair.get("status") == "repair_needed":
            reasons.append("deterministic_repair_needed")
        if open_questions:
            reasons.append("open_questions_present")
        llm_trace = extraction.raw_output.get("llm_trace", {}) if isinstance(extraction.raw_output, dict) else {}
        if isinstance(llm_trace, dict):
            fallback_reason = str(llm_trace.get("fallback_reason", "")).strip()
            if fallback_reason and fallback_reason != "llm_disabled":
                reasons.append("llm_fallback_present")
            field_sources = llm_trace.get("field_sources", {})
            if isinstance(field_sources, dict):
                if any(str(source) in FALLBACK_FIELD_SOURCES for source in field_sources.values()):
                    reasons.append("llm_field_fallback_present")
        if any(
            str(field.value) not in {"", "not_found", "none"}
            and str(field.confidence).lower() == "low"
            for field in extraction.fields.values()
        ):
            reasons.append("low_confidence_fields_present")
        out: list[str] = []
        seen = set()
        for reason in reasons:
            if reason in seen:
                continue
            seen.add(reason)
            out.append(reason)
        return out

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

        llm_trace = extraction.raw_output.get("llm_trace", {}) if isinstance(extraction.raw_output, dict) else {}
        if isinstance(llm_trace, dict):
            field_sources = llm_trace.get("field_sources", {})
            if isinstance(field_sources, dict):
                for field_name, source in field_sources.items():
                    if field_name not in TARGET_FIELDS:
                        continue
                    source_name = str(source)
                    if source_name not in FALLBACK_FIELD_SOURCES:
                        continue
                    questions.append(
                        {
                            "question_id": f"llm_trace::{source_name}::{field_name}",
                            "field_name": field_name,
                            "family": FIELD_FAMILY.get(field_name, ""),
                            "reason": f"llm_field_source_{source_name}",
                            "source": "llm_trace",
                        }
                    )

        for field_name, field_value in extraction.fields.items():
            if field_name not in TARGET_FIELDS:
                continue
            value_norm = normalize_key(str(field_value.value))
            if value_norm in MISSING_VALUES:
                continue
            if str(field_value.confidence).lower() == "low":
                questions.append(
                    {
                        "question_id": f"confidence::low::{field_name}",
                        "field_name": field_name,
                        "family": FIELD_FAMILY.get(field_name, ""),
                        "reason": "low_confidence_value_present",
                        "source": "confidence",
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
        target_fields: list[str],
    ) -> dict[str, Any]:
        llm_plan = self._call_planner_llm(
            api_key=api_key,
            target=target,
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
            packets=packets,
            target_fields_hint=target_fields,
        )
        if llm_plan is not None:
            return self._finalize_plan(
                plan=llm_plan,
                target_fields=target_fields,
                open_questions=open_questions,
                packets=packets,
            )
        return self._finalize_plan(
            plan=self._fallback_plan(
                open_questions=open_questions,
                repair=repair,
                packets=packets,
                target_fields=target_fields,
            ),
            target_fields=target_fields,
            open_questions=open_questions,
            packets=packets,
        )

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
        target_fields_hint: list[str],
    ) -> dict[str, Any] | None:
        prompt = self._build_planner_prompt(
            target=target,
            extraction=extraction,
            validation=validation,
            repair=repair,
            open_questions=open_questions,
            packets=packets,
            target_fields=target_fields_hint,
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
            call_out = call_llm_json(
                model_name=self.model_name,
                api_key=api_key,
                prompt=prompt,
                schema=schema,
                temperature=0.0,
                min_delay_seconds=self.llm_call_delay_seconds,
                provider_override=self.model_provider_override,
            )
            if call_out is None:
                return None
            payload, _meta = call_out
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
            resolved_target_fields = self._resolve_target_fields(payload.get("target_fields", []))
            if not resolved_target_fields:
                resolved_target_fields = list(target_fields_hint)
            return {
                "recommendation": str(payload.get("recommendation", "")),
                "target_fields": resolved_target_fields,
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
        target_fields: list[str],
    ) -> dict[str, Any]:
        families: list[str] = []
        for field_name in target_fields:
            family = FIELD_FAMILY.get(field_name, "")
            if family and family not in families:
                families.append(family)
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
            "target_fields": target_fields,
            "tool_calls": tool_calls[: self.max_tool_calls],
            "notes": "deterministic_fallback_plan",
            "planner_mode": "fallback",
        }

    def _finalize_plan(
        self,
        *,
        plan: dict[str, Any],
        target_fields: list[str],
        open_questions: list[dict[str, Any]],
        packets: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        resolved_targets = self._resolve_target_fields(plan.get("target_fields", []))
        if not resolved_targets:
            resolved_targets = list(target_fields)
        target_families = self._families_from_fields(resolved_targets)
        default_family = ""
        if target_families:
            default_family = target_families[0]
        else:
            default_family = self._default_family_from_open_questions(open_questions)

        normalized_calls: list[dict[str, Any]] = []
        for call in plan.get("tool_calls", []):
            if not isinstance(call, dict):
                continue
            name = str(call.get("tool", "")).strip()
            if name not in TOOL_NAMES:
                continue
            args = call.get("arguments", {})
            if not isinstance(args, dict):
                args = {}
            args = dict(args)
            family = self._resolve_family(args.get("parameter_family", ""))
            if name in {
                "hybrid_search",
                "graph_traverse",
                "get_chunk",
                "get_section",
                "get_table_context",
                "get_page_window",
                "find_entity",
            }:
                if not family:
                    family = default_family
                if family:
                    args["parameter_family"] = family
            normalized_calls.append(
                {
                    "tool": name,
                    "arguments": args,
                    "reason": str(call.get("reason", "")),
                }
            )
        normalized_calls = self._dedupe_tool_calls(normalized_calls)
        normalized_calls = self._ensure_tool_diversity(
            tool_calls=normalized_calls,
            target_fields=resolved_targets,
            open_questions=open_questions,
            packets=packets,
        )
        normalized_calls = self._dedupe_tool_calls(normalized_calls)[: self.max_tool_calls]
        return {
            "recommendation": str(plan.get("recommendation", "")),
            "target_fields": resolved_targets,
            "tool_calls": normalized_calls,
            "notes": str(plan.get("notes", "")),
            "planner_mode": str(plan.get("planner_mode", "unknown")),
        }

    def _ensure_tool_diversity(
        self,
        *,
        tool_calls: list[dict[str, Any]],
        target_fields: list[str],
        open_questions: list[dict[str, Any]],
        packets: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        calls = list(tool_calls)
        target_families = self._families_from_fields(target_fields)
        if not target_families:
            target_families = self._families_from_open_questions(open_questions)[:3]
        if not target_families:
            target_families = [family for family, packet in packets.items() if packet.get("snippets")][:3]
        if not target_families:
            target_families = ["step"]

        covered_families = self._families_from_calls(calls)
        for family in target_families:
            if family in covered_families:
                continue
            calls.append(
                {
                    "tool": "hybrid_search",
                    "arguments": {
                        "parameter_family": family,
                        "query_text": PARAMETER_QUERIES.get(family, family),
                        "top_k": 8,
                    },
                    "reason": "family_coverage_backfill_hybrid",
                }
            )
            covered_families.add(family)
            if len(calls) >= self.max_tool_calls:
                break

        tool_types = {str(call.get("tool", "")) for call in calls}
        if "graph_traverse" not in tool_types and len(calls) < self.max_tool_calls:
            family = target_families[0]
            calls.append(
                {
                    "tool": "graph_traverse",
                    "arguments": {
                        "parameter_family": family,
                        "max_depth": 5,
                        "top_k": 8,
                    },
                    "reason": "graph_coverage_backfill",
                }
            )

        tool_types = {str(call.get("tool", "")) for call in calls}
        if len(tool_types) < 3 and len(calls) < self.max_tool_calls:
            probe = self._build_probe_tool_call(target_families=target_families, packets=packets)
            if probe:
                calls.append(probe)

        # Cap families per plan so a single family does not consume every call.
        family_budgets: dict[str, int] = defaultdict(int)
        out: list[dict[str, Any]] = []
        for call in calls:
            args = call.get("arguments", {})
            family = ""
            if isinstance(args, dict):
                family = self._resolve_family(args.get("parameter_family", ""))
            if family:
                if family_budgets[family] >= 5:
                    continue
                family_budgets[family] += 1
            out.append(call)
            if len(out) >= self.max_tool_calls:
                break
        return out

    def _build_probe_tool_call(
        self,
        *,
        target_families: list[str],
        packets: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        for family in target_families:
            packet = packets.get(family, {})
            snippets = packet.get("snippets", []) if isinstance(packet, dict) else []
            if not isinstance(snippets, list):
                continue
            for snippet in snippets[:4]:
                if not isinstance(snippet, dict):
                    continue
                section_id = str(snippet.get("section_id", "")).strip()
                if section_id:
                    return {
                        "tool": "get_section",
                        "arguments": {
                            "parameter_family": family,
                            "section_id": section_id,
                            "include_previous": True,
                            "include_next": True,
                            "max_pages": 6,
                        },
                        "reason": "section_probe_for_context_expansion",
                    }
                page = snippet.get("page")
                try:
                    page_num = int(page)
                except Exception:  # noqa: BLE001
                    page_num = 0
                if page_num > 0:
                    return {
                        "tool": "get_page_window",
                        "arguments": {
                            "parameter_family": family,
                            "page": page_num,
                            "window_before": 1,
                            "window_after": 1,
                        },
                        "reason": "page_probe_for_context_expansion",
                    }
        return None

    def _dedupe_tool_calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen = set()
        for call in calls:
            if not isinstance(call, dict):
                continue
            tool = str(call.get("tool", "")).strip()
            args = call.get("arguments", {})
            if not isinstance(args, dict):
                args = {}
            key = (tool, json.dumps(args, sort_keys=True, ensure_ascii=True))
            if not tool or key in seen:
                continue
            seen.add(key)
            out.append({"tool": tool, "arguments": args, "reason": str(call.get("reason", ""))})
        return out

    @staticmethod
    def _families_from_calls(calls: list[dict[str, Any]]) -> set[str]:
        families: set[str] = set()
        for call in calls:
            args = call.get("arguments", {})
            if not isinstance(args, dict):
                continue
            family = normalize_key(str(args.get("parameter_family", "")))
            if family in FAMILY_NAMES:
                families.add(family)
        return families

    @staticmethod
    def _families_from_fields(fields: list[str]) -> list[str]:
        out: list[str] = []
        for field_name in fields:
            family = FIELD_FAMILY.get(field_name, "")
            if family and family not in out:
                out.append(family)
        return out

    @staticmethod
    def _families_from_open_questions(open_questions: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for question in open_questions:
            family = normalize_key(str(question.get("family", "")))
            if family in FAMILY_NAMES and family not in out:
                out.append(family)
        return out

    def _execute_tool_calls_parallel(
        self,
        *,
        calls: list[dict[str, Any]],
        target: SubmissionRow,
        brand_aliases: list[str],
        index: DocumentRetrievalIndex,
        open_questions: list[dict[str, Any]],
        fact_row_snapshot: dict[str, Any],
        max_workers: int,
    ) -> list[dict[str, Any]]:
        if not calls:
            return []
        workers = max(1, min(max_workers, len(calls)))
        if workers == 1:
            return [
                self._execute_tool_call(
                    call=call,
                    target=target,
                    brand_aliases=brand_aliases,
                    index=index,
                    open_questions=open_questions,
                    fact_row_snapshot=fact_row_snapshot,
                )
                for call in calls
            ]

        ordered_results: list[dict[str, Any] | None] = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(
                    self._execute_tool_call,
                    call=call,
                    target=target,
                    brand_aliases=brand_aliases,
                    index=index,
                    open_questions=open_questions,
                    fact_row_snapshot=fact_row_snapshot,
                ): idx
                for idx, call in enumerate(calls)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                call = calls[idx]
                try:
                    ordered_results[idx] = future.result()
                except Exception as exc:  # noqa: BLE001
                    ordered_results[idx] = {
                        "snippets_by_family": {},
                        "log": {
                            "tool": str(call.get("tool", "")),
                            "arguments": call.get("arguments", {}),
                            "resolved_arguments": {},
                            "status": "error",
                            "error": f"parallel_wrapper_exception:{exc.__class__.__name__}:{exc}",
                            "snippets_added": 0,
                            "families": [],
                        },
                    }

        out: list[dict[str, Any]] = []
        for idx, maybe_result in enumerate(ordered_results):
            if isinstance(maybe_result, dict):
                out.append(maybe_result)
                continue
            call = calls[idx]
            out.append(
                {
                    "snippets_by_family": {},
                    "log": {
                        "tool": str(call.get("tool", "")),
                        "arguments": call.get("arguments", {}),
                        "resolved_arguments": {},
                        "status": "error",
                        "error": "parallel_wrapper_missing_result",
                        "snippets_added": 0,
                        "families": [],
                    },
                }
            )
        return out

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
                    start_nodes = index.get_graph_start_nodes(
                        brand_aliases=brand_aliases,
                        parameter_family=family,
                        max_nodes=18,
                    )
                    resolved_args["start_nodes_count"] = len(start_nodes)
                    graph_hits: list[dict[str, Any]] = []
                    for node_id in start_nodes[:10]:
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
                    candidates = index._augment_with_parent_child(  # noqa: SLF001
                        candidates,
                        parameter_family=family,
                    )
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

    def _rewrite_fields_with_selected_evidence(
        self,
        *,
        api_key: str,
        target: SubmissionRow,
        extraction: ExtractionResult,
        packets: dict[str, dict[str, Any]],
        target_fields: list[str],
    ) -> tuple[dict[str, FieldValue], dict[str, dict[str, Any]]]:
        candidate_fields: dict[str, FieldValue] = {}
        logs: dict[str, dict[str, Any]] = {}
        for field_name in target_fields:
            base_field = extraction.fields.get(field_name)
            if base_field is None:
                logs[field_name] = {"status": "skip", "reason": "missing_base_field"}
                continue
            snippet_pool = self._build_field_snippet_pool(
                field_name=field_name,
                packets=packets,
                max_candidates=12,
            )
            if not snippet_pool:
                logs[field_name] = {"status": "skip", "reason": "empty_snippet_pool"}
                continue

            selected_ids, select_meta = self._select_evidence_ids_for_field(
                api_key=api_key,
                target=target,
                field_name=field_name,
                old_value=base_field.value,
                snippets=snippet_pool,
            )
            selected_set = set(selected_ids)
            selected_snippets = [s for s in snippet_pool if str(s.get("canonical_id", "")) in selected_set]
            if not selected_snippets:
                selected_snippets = snippet_pool[:2]

            rewritten_raw, rewrite_meta = self._rewrite_field_value_from_selected(
                api_key=api_key,
                target=target,
                field_name=field_name,
                old_value=base_field.value,
                base_field=base_field,
                selected_snippets=selected_snippets,
            )
            normalized_value, valid = self._normalize_rewritten_value(
                field_name=field_name,
                raw_value=rewritten_raw,
            )
            if not valid:
                logs[field_name] = {
                    "status": "skip",
                    "reason": "invalid_rewrite_value",
                    "selected_ids": selected_ids,
                    "selection_meta": select_meta,
                    "rewrite_meta": rewrite_meta,
                    "rewritten_raw_preview": normalize_space(str(rewritten_raw))[:160],
                }
                continue

            candidate_field = self._build_candidate_field_from_selected(
                field_name=field_name,
                value=normalized_value,
                base_field=base_field,
                selected_snippets=selected_snippets,
            )
            candidate_fields[field_name] = candidate_field
            logs[field_name] = {
                "status": "ok",
                "selected_ids": selected_ids,
                "selected_count": len(selected_snippets),
                "selection_meta": select_meta,
                "rewrite_meta": rewrite_meta,
                "old_value_preview": self._value_preview(base_field.value),
                "new_value_preview": self._value_preview(candidate_field.value),
            }
        return candidate_fields, logs

    def _apply_candidate_fields(
        self,
        *,
        base_extraction: ExtractionResult,
        candidate_fields: dict[str, FieldValue],
        target_fields: list[str],
    ) -> ExtractionResult:
        merged_fields = copy.deepcopy(base_extraction.fields)
        for field_name in target_fields:
            candidate = candidate_fields.get(field_name)
            if candidate is None:
                continue
            merged_fields[field_name] = candidate
        raw_output = copy.deepcopy(base_extraction.raw_output)
        if not isinstance(raw_output, dict):
            raw_output = {}
        raw_output["critic_column_rewrite"] = {
            "target_fields": target_fields,
            "candidate_fields": sorted(candidate_fields.keys()),
        }
        return ExtractionResult(
            filename=base_extraction.filename,
            brand=base_extraction.brand,
            indication=base_extraction.indication,
            fields=merged_fields,
            model_name=base_extraction.model_name,
            raw_output=raw_output,
        )

    def _build_field_snippet_pool(
        self,
        *,
        field_name: str,
        packets: dict[str, dict[str, Any]],
        max_candidates: int = 12,
    ) -> list[dict[str, Any]]:
        family = FIELD_FAMILY.get(field_name, "")
        packet = packets.get(family, {})
        if not isinstance(packet, dict):
            return []
        snippets = packet.get("snippets", [])
        if not isinstance(snippets, list):
            return []
        ranked = sorted(
            [s for s in snippets if isinstance(s, dict)],
            key=lambda s: float(s.get("retrieval_score", 0.0) or 0.0),
            reverse=True,
        )
        return _dedupe_snippets(ranked, limit=max_candidates)

    def _select_evidence_ids_for_field(
        self,
        *,
        api_key: str,
        target: SubmissionRow,
        field_name: str,
        old_value: Any,
        snippets: list[dict[str, Any]],
    ) -> tuple[list[str], dict[str, Any]]:
        allowed_ids = [str(s.get("canonical_id", "")) for s in snippets if str(s.get("canonical_id", ""))]
        fallback = allowed_ids[:2]
        if not allowed_ids:
            return [], {"mode": "fallback", "reason": "no_allowed_ids"}

        snippet_rows = []
        for snippet in snippets[:12]:
            snippet_rows.append(
                {
                    "id": str(snippet.get("canonical_id", "")),
                    "page": int(snippet.get("page", 0) or 0),
                    "section_type": str(snippet.get("section_type", "unknown")),
                    "text": normalize_space(str(snippet.get("text", "")))[:420],
                }
            )
        field_rule = self._rule_for_field(field_name)
        prompt = (
            "You are selecting evidence snippets for a single field.\n"
            "Return only snippet ids that are directly useful for this field.\n"
            "No ranking, no explanations outside JSON.\n\n"
            f"Row: filename={target.filename}, brand={target.brand}\n"
            f"Field: {field_name}\n"
            f"Field rule: {field_rule}\n"
            f"Current value (may be wrong): {json.dumps(old_value, ensure_ascii=True)}\n"
            f"Candidate snippets: {json.dumps(snippet_rows, ensure_ascii=True)}\n\n"
            "Return JSON: {\"selected_ids\": [\"id1\", \"id2\", ...]}"
        )
        schema = {
            "type": "object",
            "properties": {
                "selected_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["selected_ids"],
        }
        try:
            call_out = call_llm_json(
                model_name=self.model_name,
                api_key=api_key,
                prompt=prompt,
                schema=schema,
                temperature=0.0,
                min_delay_seconds=self.llm_call_delay_seconds,
                provider_override=self.model_provider_override,
            )
            if call_out is None:
                return fallback, {"mode": "fallback", "reason": "selection_unparsed"}
            payload, meta = call_out
            latency_ms = int(meta.get("latency_ms") or 0)
            parse_mode = str(meta.get("parse_mode") or "")
            if not isinstance(payload, dict):
                return fallback, {"mode": "fallback", "reason": "selection_unparsed", "latency_ms": latency_ms}
            raw_ids = payload.get("selected_ids", [])
            if not isinstance(raw_ids, list):
                raw_ids = []
            selected: list[str] = []
            allowed = set(allowed_ids)
            for raw_id in raw_ids:
                sid = str(raw_id).strip()
                if sid and sid in allowed and sid not in selected:
                    selected.append(sid)
                if len(selected) >= 5:
                    break
            if not selected:
                selected = fallback
                mode = "fallback"
                reason = "selection_empty"
            else:
                mode = "llm"
                reason = ""
            return selected, {
                "mode": mode,
                "reason": reason,
                "latency_ms": latency_ms,
                "parse_mode": parse_mode,
                "candidate_count": int(meta.get("candidate_count") or 0),
                "provider": str(meta.get("provider") or ""),
            }
        except Exception as exc:  # noqa: BLE001
            return fallback, {"mode": "fallback", "reason": f"selection_exception:{exc.__class__.__name__}"}

    def _rewrite_field_value_from_selected(
        self,
        *,
        api_key: str,
        target: SubmissionRow,
        field_name: str,
        old_value: Any,
        base_field: FieldValue,
        selected_snippets: list[dict[str, Any]],
    ) -> tuple[Any, dict[str, Any]]:
        if not selected_snippets:
            return "not_found", {"mode": "fallback", "reason": "no_selected_snippets"}

        snippet_rows = []
        for snippet in selected_snippets[:6]:
            snippet_rows.append(
                {
                    "id": str(snippet.get("canonical_id", "")),
                    "page": int(snippet.get("page", 0) or 0),
                    "section_type": str(snippet.get("section_type", "unknown")),
                    "text": normalize_space(str(snippet.get("text", "")))[:760],
                }
            )
        rule = self._rule_for_field(field_name)
        current_evidence = {
            "pages": list(base_field.evidence_pages)[:6],
            "quotes": [normalize_space(str(q))[:220] for q in list(base_field.evidence_quotes)[:2]],
        }
        prompt = (
            "You rewrite exactly one field from selected evidence.\n"
            "The current value may be correct or incorrect. Compare current value against evidence first.\n"
            "If selected evidence supports the current value and does not clearly contradict it, KEEP it unchanged.\n"
            "Only replace when selected evidence clearly supports a different value.\n"
            "If evidence is insufficient, return not_found.\n\n"
            f"Row: filename={target.filename}, brand={target.brand}\n"
            f"Field: {field_name}\n"
            f"Rule: {rule}\n"
            f"Current value (may be wrong): {json.dumps(old_value, ensure_ascii=True)}\n"
            f"Current value evidence snapshot: {json.dumps(current_evidence, ensure_ascii=True)}\n"
            f"Selected snippets: {json.dumps(snippet_rows, ensure_ascii=True)}\n\n"
            "Return JSON only: {\"value\": \"...\"}"
        )
        schema = {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }
        try:
            call_out = call_llm_json(
                model_name=self.model_name,
                api_key=api_key,
                prompt=prompt,
                schema=schema,
                temperature=0.0,
                min_delay_seconds=self.llm_call_delay_seconds,
                provider_override=self.model_provider_override,
            )
            if call_out is None:
                return "not_found", {"mode": "fallback", "reason": "rewrite_unparsed"}
            payload, meta = call_out
            latency_ms = int(meta.get("latency_ms") or 0)
            parse_mode = str(meta.get("parse_mode") or "")
            if not isinstance(payload, dict):
                return "not_found", {"mode": "fallback", "reason": "rewrite_unparsed", "latency_ms": latency_ms}
            return payload.get("value", "not_found"), {
                "mode": "llm",
                "latency_ms": latency_ms,
                "parse_mode": parse_mode,
                "candidate_count": int(meta.get("candidate_count") or 0),
                "provider": str(meta.get("provider") or ""),
            }
        except Exception as exc:  # noqa: BLE001
            return "not_found", {"mode": "fallback", "reason": f"rewrite_exception:{exc.__class__.__name__}"}

    def _normalize_rewritten_value(self, *, field_name: str, raw_value: Any) -> tuple[Any, bool]:
        text = normalize_space(str(raw_value))
        norm = normalize_key(text)
        if norm in MISSING_VALUES:
            return "not_found", True
        if field_name in YES_NO_FIELDS:
            if norm in {"na", "n/a", "notapplicable", "not applicable"}:
                return "not_found", True
            if norm in {"yes", "y", "true", "required"}:
                return "Yes", True
            if norm in {"no", "n", "false", "notrequired", "not_required"}:
                return "No", True
            if "yes" in norm or "required" in norm:
                return "Yes", True
            if "no" in norm or "not required" in text.lower():
                return "No", True
            return "not_found", False
        if field_name in INT_FIELDS:
            if norm in {"na", "n/a", "not_found", "none"}:
                return "not_found", True
            match = re.search(r"\d{1,2}", text)
            if not match:
                return "not_found", False
            try:
                value = int(match.group(0))
            except Exception:  # noqa: BLE001
                return "not_found", False
            if value < 0:
                return "not_found", False
            return value, True
        if field_name in MONTH_FIELDS:
            match = re.search(r"\d{1,2}", text)
            if not match:
                return "not_found", True
            try:
                value = int(match.group(0))
            except Exception:  # noqa: BLE001
                return "not_found", False
            if value < 0:
                return "not_found", False
            return value, True
        if field_name == "Age":
            m = re.search(r">=\s*(\d{1,2})", text)
            if not m:
                m = re.search(r"\b(\d{1,2})\b", text)
            if not m:
                return "not_found", False
            return f">={int(m.group(1))}", True
        max_len = int(FIELD_VALUE_LIMITS.get(field_name, 1200))
        cleaned = normalize_space(text)
        if len(cleaned) > max_len:
            cleaned = cleaned[:max_len].rstrip()
        if not cleaned:
            return "not_found", True
        return cleaned, True

    @staticmethod
    def _build_candidate_field_from_selected(
        *,
        field_name: str,
        value: Any,
        base_field: FieldValue,
        selected_snippets: list[dict[str, Any]],
    ) -> FieldValue:
        pages: list[int] = []
        quotes: list[str] = []
        for snippet in selected_snippets:
            page = snippet.get("page")
            try:
                page_num = int(page)
            except Exception:  # noqa: BLE001
                page_num = 0
            if page_num > 0:
                pages.append(page_num)
            text = normalize_space(str(snippet.get("text", "")))
            if text:
                quotes.append(text[:260])
        return FieldValue(
            field_name=field_name,
            value=value,
            evidence_pages=sorted(set(pages))[:10] or list(base_field.evidence_pages),
            evidence_quotes=quotes[:3] or list(base_field.evidence_quotes),
            scope=base_field.scope,
            confidence="medium" if pages else "low",
            flags=list(base_field.flags),
            notes="critic_column_rewrite",
        )

    @staticmethod
    def _field_rewrite_rule(field_name: str) -> str:
        if field_name in YES_NO_FIELDS:
            return "Output exactly one of: Yes, No, not_found."
        if field_name in INT_FIELDS:
            return "Output a non-negative integer count only. Use not_found if unclear."
        if field_name in MONTH_FIELDS:
            return "Output an integer month count only. Use not_found if unclear."
        if field_name == "Age":
            return "Output in format >=N (for example >=18). Use not_found if policy does not state a numeric age."
        if field_name == "Specialist Types":
            return "Output specialist types as semicolon-separated text. Keep concise."
        if field_name == "Quantity Limits":
            return "Output concise quantity limit text only (dosing/units/frequency)."
        return "Output concise field value text grounded in selected snippets only."

    def _resolve_target_fields_for_critic(
        self,
        *,
        extraction: ExtractionResult,
        open_questions: list[dict[str, Any]],
        repair: dict[str, Any],
    ) -> list[str]:
        _ = extraction
        _ = open_questions
        _ = repair
        return list(TARGET_FIELDS)

    @staticmethod
    def _batch_fields(fields: list[str], batch_size: int = CRITIC_BATCH_SIZE) -> list[list[str]]:
        if not fields:
            return []
        out: list[list[str]] = []
        for idx in range(0, len(fields), max(1, batch_size)):
            out.append(fields[idx : idx + max(1, batch_size)])
        return out

    def _batch_fields_by_family(self, fields: list[str]) -> list[list[str]]:
        if not fields:
            return []
        selected_set = set(fields)
        selected = [field_name for field_name in TARGET_FIELDS if field_name in selected_set]
        out: list[list[str]] = []
        for family in FAMILY_BATCH_ORDER:
            family_fields = [f for f in selected if FIELD_FAMILY.get(f, "") == family]
            if family_fields:
                out.append(family_fields)
        used = {field for batch in out for field in batch}
        leftovers = [f for f in selected if f not in used]
        for field_name in leftovers:
            out.append([field_name])
        return out

    def _subset_open_questions(self, *, open_questions: list[dict[str, Any]], target_fields: list[str]) -> list[dict[str, Any]]:
        if not open_questions:
            return []
        field_set = set(target_fields)
        family_set = {FIELD_FAMILY.get(field_name, "") for field_name in target_fields}
        family_set = {family for family in family_set if family}
        out: list[dict[str, Any]] = []
        for question in open_questions:
            field_name = str(question.get("field_name", ""))
            family = self._resolve_family(question.get("family", ""))
            if field_name in field_set or family in family_set:
                out.append(question)
        return out

    @staticmethod
    def _fields_for_family(family: str) -> list[str]:
        out: list[str] = []
        for field_name in TARGET_FIELDS:
            if FIELD_FAMILY.get(field_name) == family:
                out.append(field_name)
        return out

    def _merge_candidate_fields(
        self,
        *,
        base_extraction: ExtractionResult,
        candidate_extraction: ExtractionResult,
        base_validation: ValidationReport,
        candidate_validation: ValidationReport,
        target_fields: list[str],
    ) -> tuple[ExtractionResult, dict[str, dict[str, Any]]]:
        merged_fields = copy.deepcopy(base_extraction.fields)
        field_decisions: dict[str, dict[str, Any]] = {}

        base_issue_score = self._field_issue_scores(base_validation)
        candidate_issue_score = self._field_issue_scores(candidate_validation)

        for field_name in target_fields:
            base_field = base_extraction.fields.get(field_name)
            candidate_field = candidate_extraction.fields.get(field_name)
            if base_field is None or candidate_field is None:
                field_decisions[field_name] = {
                    "accepted": False,
                    "reason": "field_absent_in_base_or_candidate",
                }
                continue

            base_missing = self._is_semantic_missing_value(base_field.value)
            candidate_missing = self._is_semantic_missing_value(candidate_field.value)
            base_issues = int(base_issue_score.get(field_name, 0))
            candidate_issues = int(candidate_issue_score.get(field_name, 0))
            policy = self._field_merge_policy(field_name)
            decision = self._build_field_patch_decision(
                field_name=field_name,
                policy=policy,
                base_field=base_field,
                candidate_field=candidate_field,
                base_missing=base_missing,
                candidate_missing=candidate_missing,
                base_issues=base_issues,
                candidate_issues=candidate_issues,
            )
            merged_field_obj = decision.get("merged_field")
            field_decisions[field_name] = {k: v for k, v in decision.items() if k != "merged_field"}
            if decision.get("accepted"):
                if merged_field_obj is not None:
                    merged_fields[field_name] = merged_field_obj

        merged_raw = copy.deepcopy(base_extraction.raw_output)
        if not isinstance(merged_raw, dict):
            merged_raw = {}
        merged_raw["critic_trace"] = {
            "target_fields": target_fields,
            "field_decisions": {
                field: {k: v for k, v in payload.items() if k != "merged_field"}
                for field, payload in field_decisions.items()
            },
        }
        merged_extraction = ExtractionResult(
            filename=base_extraction.filename,
            brand=base_extraction.brand,
            indication=base_extraction.indication,
            fields=merged_fields,
            model_name=base_extraction.model_name,
            raw_output=merged_raw,
        )
        return merged_extraction, field_decisions

    def _build_field_patch_decision(
        self,
        *,
        field_name: str,
        policy: str,
        base_field: Any,
        candidate_field: Any,
        base_missing: bool,
        candidate_missing: bool,
        base_issues: int,
        candidate_issues: int,
    ) -> dict[str, Any]:
        if policy == "set_union":
            return self._build_set_union_decision(
                field_name=field_name,
                base_field=base_field,
                candidate_field=candidate_field,
                base_missing=base_missing,
                candidate_missing=candidate_missing,
                base_issues=base_issues,
                candidate_issues=candidate_issues,
            )
        if policy == "controlled_text_merge":
            return self._build_controlled_text_merge_decision(
                field_name=field_name,
                base_field=base_field,
                candidate_field=candidate_field,
                base_missing=base_missing,
                candidate_missing=candidate_missing,
                base_issues=base_issues,
                candidate_issues=candidate_issues,
            )
        return self._build_replace_decision(
            field_name=field_name,
            base_field=base_field,
            candidate_field=candidate_field,
            base_missing=base_missing,
            candidate_missing=candidate_missing,
            base_issues=base_issues,
            candidate_issues=candidate_issues,
        )

    def _build_replace_decision(
        self,
        *,
        field_name: str,
        base_field: Any,
        candidate_field: Any,
        base_missing: bool,
        candidate_missing: bool,
        base_issues: int,
        candidate_issues: int,
    ) -> dict[str, Any]:
        base_ev = len(base_field.evidence_pages)
        candidate_ev = len(candidate_field.evidence_pages)
        base_text = normalize_space(str(base_field.value))
        candidate_text = normalize_space(str(candidate_field.value))

        accepted = False
        reason = "replace_policy_no_clear_improvement"
        action = "keep"

        if candidate_missing and not base_missing:
            accepted = False
            reason = "candidate_missing_would_overwrite_present_value"
        elif base_missing and not candidate_missing:
            accepted = True
            reason = "candidate_fills_missing_field"
            action = "replace"
        elif candidate_issues > base_issues:
            accepted = False
            reason = "candidate_increases_field_issue_count"
        elif (not candidate_missing) and (not base_missing) and candidate_text != base_text:
            if candidate_issues < base_issues:
                accepted = True
                reason = "candidate_reduces_field_issue_count"
                action = "replace"
            else:
                accepted = False
                reason = "candidate_change_without_issue_reduction"
        elif (not candidate_missing) and (candidate_text == base_text) and candidate_ev > base_ev:
            accepted = True
            reason = "same_value_with_more_evidence"
            action = "replace"

        merged_field = copy.deepcopy(candidate_field) if accepted else copy.deepcopy(base_field)
        if accepted:
            merged_field.notes = "critic_column_update_replace"
        return self._decision_payload(
            field_name=field_name,
            policy="replace",
            action=action,
            accepted=accepted,
            reason=reason,
            base_field=base_field,
            candidate_field=candidate_field,
            merged_field=merged_field,
            base_missing=base_missing,
            candidate_missing=candidate_missing,
            base_issues=base_issues,
            candidate_issues=candidate_issues,
        )

    def _build_set_union_decision(
        self,
        *,
        field_name: str,
        base_field: Any,
        candidate_field: Any,
        base_missing: bool,
        candidate_missing: bool,
        base_issues: int,
        candidate_issues: int,
    ) -> dict[str, Any]:
        base_terms = self._normalize_specialist_terms(base_field.value)
        candidate_terms = self._normalize_specialist_terms(candidate_field.value)
        merged_terms = self._ordered_unique(candidate_terms + base_terms)
        merged_value = "; ".join(merged_terms) if merged_terms else "not_found"
        merged_missing = self._is_semantic_missing_value(merged_value)
        base_value_text = normalize_space(str(base_field.value))
        merged_value_text = normalize_space(str(merged_value))

        accepted = False
        reason = "set_union_no_change"
        action = "keep"
        if base_missing and not merged_missing:
            accepted = True
            reason = "set_union_fills_missing_field"
            action = "merge"
        elif not base_missing and merged_missing:
            accepted = False
            reason = "set_union_would_drop_present_value"
        elif candidate_issues > (base_issues + 2):
            accepted = False
            reason = "set_union_candidate_issue_penalty_too_high"
        elif merged_value_text != base_value_text:
            accepted = True
            reason = "set_union_adds_or_normalizes_specialist_terms"
            action = "merge"

        merged_field = self._build_field_from_merge(
            field_name=field_name,
            value=merged_value if accepted else base_field.value,
            base_field=base_field,
            candidate_field=candidate_field,
            note="critic_column_update_set_union" if accepted else base_field.notes,
        )
        return self._decision_payload(
            field_name=field_name,
            policy="set_union",
            action=action,
            accepted=accepted,
            reason=reason,
            base_field=base_field,
            candidate_field=candidate_field,
            merged_field=merged_field,
            base_missing=base_missing,
            candidate_missing=candidate_missing,
            base_issues=base_issues,
            candidate_issues=candidate_issues,
        )

    def _build_controlled_text_merge_decision(
        self,
        *,
        field_name: str,
        base_field: Any,
        candidate_field: Any,
        base_missing: bool,
        candidate_missing: bool,
        base_issues: int,
        candidate_issues: int,
    ) -> dict[str, Any]:
        merged_value, stats = self._controlled_text_merge(
            field_name=field_name,
            base_value=base_field.value,
            candidate_value=candidate_field.value,
        )
        merged_missing = self._is_semantic_missing_value(merged_value)
        base_value_text = normalize_space(str(base_field.value))
        merged_value_text = normalize_space(str(merged_value))

        accepted = False
        reason = "controlled_text_no_change"
        action = "keep"
        if base_missing and not merged_missing:
            accepted = True
            reason = "controlled_text_fills_missing_field"
            action = "merge"
        elif not base_missing and merged_missing:
            accepted = False
            reason = "controlled_text_would_drop_present_value"
        elif candidate_issues > (base_issues + 2):
            accepted = False
            reason = "controlled_text_candidate_issue_penalty_too_high"
        elif merged_value_text != base_value_text and not merged_missing:
            accepted = True
            reason = "controlled_text_additive_merge"
            action = "merge"

        merged_field = self._build_field_from_merge(
            field_name=field_name,
            value=merged_value if accepted else base_field.value,
            base_field=base_field,
            candidate_field=candidate_field,
            note="critic_column_update_controlled_text_merge" if accepted else base_field.notes,
        )
        payload = self._decision_payload(
            field_name=field_name,
            policy="controlled_text_merge",
            action=action,
            accepted=accepted,
            reason=reason,
            base_field=base_field,
            candidate_field=candidate_field,
            merged_field=merged_field,
            base_missing=base_missing,
            candidate_missing=candidate_missing,
            base_issues=base_issues,
            candidate_issues=candidate_issues,
        )
        payload["merge_stats"] = stats
        return payload

    @staticmethod
    def _field_merge_policy(field_name: str) -> str:
        if field_name in SET_UNION_FIELDS:
            return "set_union"
        if field_name in CONTROLLED_TEXT_FIELDS:
            return "controlled_text_merge"
        return "replace"

    def _build_field_from_merge(
        self,
        *,
        field_name: str,
        value: Any,
        base_field: Any,
        candidate_field: Any,
        note: str,
    ) -> Any:
        merged_field = copy.deepcopy(base_field)
        merged_field.field_name = field_name
        merged_field.value = value
        merged_field.evidence_pages = sorted(set(list(base_field.evidence_pages) + list(candidate_field.evidence_pages)))[:10]
        merged_field.evidence_quotes = self._ordered_unique(
            list(candidate_field.evidence_quotes) + list(base_field.evidence_quotes)
        )[:4]
        merged_field.scope = candidate_field.scope or base_field.scope
        merged_field.confidence = "medium" if merged_field.evidence_pages else "low"
        merged_field.flags = self._ordered_unique(list(base_field.flags) + list(candidate_field.flags))
        merged_field.notes = note
        return merged_field

    def _decision_payload(
        self,
        *,
        field_name: str,
        policy: str,
        action: str,
        accepted: bool,
        reason: str,
        base_field: Any,
        candidate_field: Any,
        merged_field: Any,
        base_missing: bool,
        candidate_missing: bool,
        base_issues: int,
        candidate_issues: int,
    ) -> dict[str, Any]:
        return {
            "field_name": field_name,
            "merge_policy": policy,
            "proposed_action": action,
            "accepted": accepted,
            "reason": reason,
            "base_value": base_field.value,
            "candidate_value": candidate_field.value,
            "merged_value": merged_field.value,
            "base_value_preview": self._value_preview(base_field.value),
            "candidate_value_preview": self._value_preview(candidate_field.value),
            "merged_value_preview": self._value_preview(merged_field.value),
            "base_missing": base_missing,
            "candidate_missing": candidate_missing,
            "base_issue_score": base_issues,
            "candidate_issue_score": candidate_issues,
            "base_evidence_pages": len(base_field.evidence_pages),
            "candidate_evidence_pages": len(candidate_field.evidence_pages),
            "merged_evidence_pages": len(merged_field.evidence_pages),
            "merged_field": merged_field,
        }

    def _controlled_text_merge(self, *, field_name: str, base_value: Any, candidate_value: Any) -> tuple[str, dict[str, Any]]:
        base_text = normalize_space(str(base_value))
        candidate_text = normalize_space(str(candidate_value))
        segments_candidate = self._split_text_segments(candidate_text)
        segments_base = self._split_text_segments(base_text)
        max_len = int(FIELD_TEXT_LIMITS.get(field_name, 1600))

        kept: list[str] = []
        seen_norm: set[str] = set()
        dropped = 0
        for segment in segments_candidate + segments_base:
            cleaned = normalize_space(segment).strip(" ;,|:-")
            if not cleaned:
                continue
            if not self._segment_relevant(field_name=field_name, segment=cleaned):
                dropped += 1
                continue
            norm = normalize_key(cleaned)
            if not norm:
                dropped += 1
                continue
            if norm in seen_norm:
                continue
            kept.append(cleaned)
            seen_norm.add(norm)

        if not kept:
            fallback = candidate_text if candidate_text else base_text
            fallback = self._truncate_text(fallback, max_len=max_len)
            return (
                fallback if fallback else "not_found",
                {
                    "segments_kept": 0,
                    "segments_dropped": dropped,
                    "fallback_used": True,
                    "max_len": max_len,
                },
            )

        joiner = "; " if field_name == "Quantity Limits" else " "
        merged = self._truncate_text(joiner.join(kept), max_len=max_len)
        return (
            merged if merged else "not_found",
            {
                "segments_kept": len(kept),
                "segments_dropped": dropped,
                "fallback_used": False,
                "max_len": max_len,
            },
        )

    def _segment_relevant(self, *, field_name: str, segment: str) -> bool:
        norm = normalize_key(segment)
        if not norm:
            return False
        if any(noise in norm for noise in NOISE_TEXT_KEYWORDS):
            return False
        keywords = CONTROLLED_TEXT_KEYWORDS.get(field_name, set())
        if field_name == "Quantity Limits":
            if re.search(r"\b\d+\b", norm):
                return True
            return any(keyword in norm for keyword in keywords)
        if len(norm) < 12:
            return False
        if not keywords:
            return True
        return any(keyword in norm for keyword in keywords)

    @staticmethod
    def _split_text_segments(text: str) -> list[str]:
        if not text:
            return []
        chunks = re.split(r"[\n\r;]+|(?<=\.)\s+", text)
        out: list[str] = []
        for chunk in chunks:
            cleaned = normalize_space(chunk).strip(" ;,|:-")
            if cleaned:
                out.append(cleaned)
        return out

    def _normalize_specialist_terms(self, value: Any) -> list[str]:
        text = normalize_space(str(value))
        if self._is_semantic_missing_value(text):
            return []
        out: list[str] = []
        parts = re.split(r"[;,\|\n]+|\band\b", text, flags=re.IGNORECASE)
        for part in parts:
            cleaned = normalize_space(part)
            if not cleaned:
                continue
            norm = normalize_key(cleaned)
            canonical = KNOWN_SPECIALIST_ALIASES.get(norm)
            if canonical:
                out.append(canonical)
                continue
            match = re.search(
                r"(dermatolog(?:ist|y)|rheumatolog(?:ist|y)|gastroenterolog(?:ist|y)|hematolog(?:ist|y)|oncolog(?:ist|y)|immunolog(?:ist|y)|allerg(?:ist|y))",
                norm,
            )
            if match:
                alias = KNOWN_SPECIALIST_ALIASES.get(match.group(1), "")
                if alias:
                    out.append(alias)
                    continue
            if len(cleaned.split()) <= 4 and len(cleaned) <= 42:
                out.append(cleaned.title())
        return self._ordered_unique(out)

    @staticmethod
    def _truncate_text(text: str, *, max_len: int) -> str:
        cleaned = normalize_space(text)
        if len(cleaned) <= max_len:
            return cleaned
        cut = cleaned[:max_len]
        split_idx = max(cut.rfind("; "), cut.rfind(". "), cut.rfind(", "))
        if split_idx >= int(max_len * 0.55):
            cut = cut[: split_idx + 1]
        return normalize_space(cut)

    @staticmethod
    def _value_preview(value: Any, max_len: int = 220) -> str:
        return normalize_space(str(value))[:max_len]

    @staticmethod
    def _ordered_unique(items: list[Any]) -> list[Any]:
        out: list[Any] = []
        seen = set()
        for item in items:
            norm = normalize_key(str(item))
            if not norm or norm in seen:
                continue
            seen.add(norm)
            out.append(item)
        return out

    def _field_issue_scores(self, validation: ValidationReport) -> dict[str, int]:
        scores: dict[str, int] = defaultdict(int)
        for issue in validation.issues:
            weight = 3 if issue.severity == "error" else 1
            target_fields: list[str] = []
            if issue.field_name in TARGET_FIELDS:
                target_fields.append(issue.field_name)
            else:
                family = self._resolve_family(issue.field_name)
                if family:
                    target_fields.extend(self._fields_for_family(family))
                else:
                    family = FIELD_FAMILY.get(issue.field_name, "")
                    if family:
                        target_fields.extend(self._fields_for_family(family))
            for field_name in target_fields:
                scores[field_name] += weight
        return scores

    @staticmethod
    def _is_semantic_missing_value(value: Any) -> bool:
        return normalize_key(str(value)) in MISSING_VALUES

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
            if norm in MISSING_VALUES:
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
            if norm in MISSING_VALUES:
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
        target_fields: list[str],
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
            "hybrid_search": {
                "use_when": "Need lexical+embedding recall for likely missing facts",
                "best_for": ["age", "step", "quantity", "specialist", "tb", "authorization", "reauthorization"],
                "arguments": {"parameter_family": "family", "query_text": "string", "top_k": "1-12"},
            },
            "graph_traverse": {
                "use_when": "Need linked context from brand nodes, section links, or table relationships",
                "best_for": ["step", "quantity", "authorization", "reauthorization", "specialist"],
                "arguments": {"parameter_family": "family", "max_depth": "2-6", "top_k": "1-12"},
            },
            "get_section": {
                "use_when": "Top hit looks relevant but needs surrounding section context",
                "arguments": {
                    "section_id": "section id",
                    "include_previous": "bool",
                    "include_next": "bool",
                    "max_pages": "2-10",
                    "parameter_family": "optional family",
                },
            },
            "get_page_window": {
                "use_when": "Need nearby page context around a known page",
                "arguments": {"page": "int", "window_before": "0-3", "window_after": "0-3", "parameter_family": "optional family"},
            },
            "get_table_context": {
                "use_when": "Evidence seems table-heavy (quantity limits, dosing rows)",
                "arguments": {"table_or_row_id": "id", "parameter_family": "optional family"},
            },
            "get_chunk": {
                "use_when": "Need exact raw chunk text for a known chunk id",
                "arguments": {"chunk_id": "canonical chunk id", "parameter_family": "optional family"},
            },
            "find_entity": {
                "use_when": "Need to chase mentions of specific entities or aliases",
                "arguments": {"entity_text": "string", "aliases": "string list", "parameter_family": "optional family"},
            },
            "check_quote": {
                "use_when": "Need quote verification for candidate ids",
                "arguments": {"quote": "string", "candidate_ids": "string list"},
            },
            "get_fact_graph_row": {"use_when": "Inspect current row facts and values", "arguments": {}},
            "list_open_questions": {"use_when": "Inspect unresolved questions", "arguments": {}},
        }
        target_families = self._families_from_fields(target_fields)
        target_field_rules = {
            field_name: self.field_rules.get(field_name, "")
            for field_name in target_fields
            if self.field_rules.get(field_name)
        }
        return (
            "You are an LLM validator/critic for PA extraction.\n"
            "Decide read-only retrieval tool calls to gather missing/conflicting evidence.\n"
            "Do not return final field values. Return only a JSON plan.\n\n"
            "Rules:\n"
            "1) Focus on TARGET_FIELDS_PRIORITY first.\n"
            "2) Use at least 2 tool types when >1 family is unresolved.\n"
            "3) Prefer hybrid_search + graph_traverse as complementary retrieval, not repeated duplicates.\n"
            "4) If quantity/authorization text is unclear, add get_section or get_page_window for context expansion.\n"
            "5) Do not invent tool names or arguments outside the catalog.\n"
            "6) Plan multiple calls if needed, but avoid redundant duplicates.\n\n"
            f"Target Row: filename={target.filename}, brand={target.brand}\n"
            f"Validation Status: {validation.status}\n"
            f"TARGET_FIELDS_PRIORITY: {json.dumps(target_fields, ensure_ascii=True)}\n"
            f"TARGET_FAMILIES_PRIORITY: {json.dumps(target_families, ensure_ascii=True)}\n"
            f"Workbook Field Rules: {json.dumps(target_field_rules, ensure_ascii=True)}\n"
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
