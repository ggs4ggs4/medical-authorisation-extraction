from __future__ import annotations

import datetime as dt
import difflib
import json
import logging
import os
import re
import time
from typing import Any

from pa_policy_extraction.models import ExtractionResult, FieldValue
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space

from .heuristic_extractor import HeuristicExtractor

LOGGER = get_logger(__name__)

TARGET_FIELDS = [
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
]

YES_NO_FIELDS = {"Step through-Phototherapy", "TB Test required", "Reauthorization Required"}
INT_FIELDS = {"Number of Steps through Brands", "Number of Steps through Generic"}
MONTH_FIELDS = {"Initial Authorization Duration(in-months)", "Reauthorization Duration(in-months)"}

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

NOT_FOUND_MARKERS = {"", "none", "null", "n/a", "na", "not found", "not_found", "unknown", "unspecified"}

TEXT_FIELD_MAXLEN = {
    "Step Therapy Requirements Documented in Policy": 1800,
    "Quantity Limits": 700,
    "Specialist Types": 240,
    "Reauthorization Requirements Documented in Policy": 2200,
}

FAMILY_KEYWORDS = {
    "age": ["age", "year", "older", "adult", "pediatric"],
    "step": ["step therapy", "failure", "intolerance", "contraindication", "preferred", "non-preferred", "phototherapy"],
    "tb": ["tb", "tuberculosis", "latent tb", "igra", "tuberculin", "screening"],
    "quantity": ["quantity", "limit", "ql", "days supply", "loading", "maintenance", "syringe", "pen", "vial"],
    "specialist": ["specialist", "dermatologist", "rheumatologist", "gastroenterologist", "prescriber"],
    "authorization": ["initial authorization", "authorization", "approved for", "months"],
    "reauthorization": ["reauthorization", "renewal", "continuation", "positive clinical response", "months"],
}

FIELD_KEYWORDS = {
    "Age": ["age", "years", "older", "adult", "pediatric"],
    "Step Therapy Requirements Documented in Policy": [
        "step therapy",
        "therapeutic failure",
        "intolerance",
        "contraindicated",
        "must try",
        "required",
    ],
    "Number of Steps through Brands": ["preferred biologic", "non-preferred biologic", "trial", "step"],
    "Number of Steps through Generic": ["methotrexate", "dmard", "systemic therapy", "generic", "step"],
    "Step through-Phototherapy": ["phototherapy", "puva", "uvb", "step therapy"],
    "TB Test required": ["tuberculosis", "tb test", "igra", "tuberculin", "latent tb", "screening"],
    "Quantity Limits": ["quantity", "limit", "ql", "days supply", "loading", "maintenance", "syringe", "vial", "pen"],
    "Specialist Types": ["specialist", "dermatologist", "rheumatologist", "gastroenterologist"],
    "Initial Authorization Duration(in-months)": ["initial authorization", "approved for", "authorization", "months"],
    "Reauthorization Duration(in-months)": ["reauthorization", "renewal", "continuation", "months"],
    "Reauthorization Required": ["reauthorization", "renewal", "continuation required", "must reauthorize"],
    "Reauthorization Requirements Documented in Policy": [
        "positive clinical response",
        "continued improvement",
        "reauthorization criteria",
        "continuation criteria",
    ],
}

NEGATIVE_SNIPPET_KEYWORDS = [
    "references",
    "source:",
    "et al",
    "experimental, investigational, or unproven",
    "cpt code",
    "dosage and administration",
]

SECTION_TYPE_PRIORITIES = {
    "approval_criteria": 0.42,
    "coverage_criteria": 0.40,
    "step_therapy": 0.45,
    "quantity_limit": 0.45,
    "initial_authorization": 0.45,
    "reauthorization": 0.45,
    "continuation": 0.40,
    "formulary_table": 0.28,
    "unknown": 0.12,
    "background": -0.42,
    "references": -0.50,
}

SCOPE_PRIORITIES = {
    "brand_specific": 0.32,
    "generic_specific": 0.26,
    "class_wide_includes_brand": 0.15,
    "general_policy": 0.06,
    "unknown": 0.0,
}

RETRIEVAL_ROUTE_PRIORITIES = {
    "graph": 0.12,
    "entity": 0.10,
    "keyword": 0.06,
    "dense": 0.05,
}

PASS_PLAN = [
    {
        "name": "pass1_broad",
        "max_snippets_per_family": 7,
        "max_total_snippets": 40,
        "max_context_chars": 95000,
    },
    {
        "name": "pass2_targeted",
        "max_snippets_per_family": 9,
        "max_total_snippets": 34,
        "max_context_chars": 90000,
    },
    {
        "name": "pass3_recovery",
        "max_snippets_per_family": 11,
        "max_total_snippets": 46,
        "max_context_chars": 120000,
    },
]


class ExtractionEngine:
    def __init__(
        self,
        alias_registry: dict[str, Any],
        enable_llm: bool = False,
        model_name: str = "gemini-2.5-flash-lite",
    ) -> None:
        self.alias_registry = alias_registry
        self.enable_llm = enable_llm
        self.model_name = model_name
        self.heuristic = HeuristicExtractor(alias_registry)
        self._last_llm_diagnostics: dict[str, Any] = {}

    def extract(
        self,
        filename: str,
        brand: str,
        indication: str,
        packets_by_family: dict[str, dict[str, Any]],
    ) -> ExtractionResult:
        heuristic_result = self.heuristic.extract_all_fields(filename, brand, indication, packets_by_family)
        trace = {
            "timestamp_utc": dt.datetime.utcnow().isoformat(),
            "enable_llm": self.enable_llm,
            "api_key_present": bool(os.getenv("GOOGLE_API_KEY")),
            "model_requested": self.model_name,
            "llm_called": False,
            "llm_success": False,
            "fallback_reason": "",
            "field_sources": {},
            "llm_fields_used_count": 0,
            "heuristic_fields_used_count": len(TARGET_FIELDS),
            "fallback_reason_detail": "",
            "llm_diagnostics": {},
            "llm_passes": [],
        }

        if not self.enable_llm:
            trace["fallback_reason"] = "llm_disabled"
            heuristic_result.raw_output = {"llm_trace": trace}
            return heuristic_result

        if not os.getenv("GOOGLE_API_KEY"):
            trace["fallback_reason"] = "missing_google_api_key"
            heuristic_result.raw_output = {"llm_trace": trace}
            return heuristic_result

        self._last_llm_diagnostics = {}
        llm_out = self._try_gemini_extraction(filename, brand, indication, packets_by_family)
        trace["llm_called"] = True
        trace["llm_diagnostics"] = dict(self._last_llm_diagnostics)
        if llm_out is None:
            trace["fallback_reason"] = "llm_call_failed_or_unparsed"
            trace["fallback_reason_detail"] = str(self._last_llm_diagnostics.get("failure_reason", "unknown"))
            LOGGER.warning(
                "LLM fallback engaged | file=%s | brand=%s | reason=%s",
                filename,
                brand,
                trace["fallback_reason_detail"],
            )
            heuristic_result.raw_output = {"llm_trace": trace}
            return heuristic_result

        payload, llm_meta = llm_out
        merged_fields, merge_report = self._merge_llm_with_heuristic(
            llm_payload=payload,
            heuristic_fields=heuristic_result.fields,
            packets_by_family=packets_by_family,
        )

        trace["llm_success"] = True
        trace["fallback_reason"] = ""
        trace["field_sources"] = merge_report["field_sources"]
        trace["llm_fields_used_count"] = merge_report["llm_fields_used_count"]
        trace["heuristic_fields_used_count"] = merge_report["heuristic_fields_used_count"]
        trace["llm_payload_keys"] = sorted(payload.keys())
        trace["llm_passes"] = llm_meta.get("passes", [])
        trace["llm_diagnostics"] = {
            **dict(self._last_llm_diagnostics),
            **{
                "latency_ms": llm_meta.get("latency_ms"),
                "parse_mode": llm_meta.get("parse_mode"),
                "candidate_count": llm_meta.get("candidate_count"),
                "pass_count": len(llm_meta.get("passes", [])),
                "usage_metadata_present": bool(llm_meta.get("usage_metadata")),
            },
        }

        LOGGER.info(
            "LLM merge complete | file=%s | brand=%s | llm_fields_used=%s | heuristic_fallback=%s",
            filename,
            brand,
            trace["llm_fields_used_count"],
            trace["heuristic_fields_used_count"],
        )

        return ExtractionResult(
            filename=filename,
            brand=brand,
            indication=indication,
            fields=merged_fields,
            model_name=self.model_name,
            raw_output={
                "llm_output": payload,
                "llm_meta": llm_meta,
                "llm_trace": trace,
            },
        )

    def _try_gemini_extraction(
        self,
        filename: str,
        brand: str,
        indication: str,
        packets_by_family: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        diagnostics: dict[str, Any] = {
            "model": self.model_name,
            "filename": filename,
            "brand": brand,
            "packet_families": sorted(packets_by_family.keys()),
        }

        try:
            from google import genai
            from google.genai import types
        except Exception as exc:  # noqa: BLE001
            diagnostics["failure_reason"] = "package_unavailable"
            diagnostics["exception_class"] = exc.__class__.__name__
            diagnostics["exception"] = str(exc)
            self._last_llm_diagnostics = diagnostics
            LOGGER.warning("Gemini package unavailable, falling back to heuristics: %s", exc)
            return None

        try:
            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
            llm_out = self._run_multi_pass_extraction(
                client=client,
                types_mod=types,
                filename=filename,
                brand=brand,
                indication=indication,
                packets_by_family=packets_by_family,
            )
            if llm_out is None:
                diagnostics["failure_reason"] = "no_successful_llm_pass"
                self._last_llm_diagnostics = diagnostics
                return None

            canonical_payload, llm_meta = llm_out
            diagnostics["latency_ms"] = llm_meta.get("latency_ms")
            diagnostics["candidate_count"] = llm_meta.get("candidate_count")
            diagnostics["parse_mode"] = llm_meta.get("parse_mode")
            diagnostics["response_text_chars"] = llm_meta.get("response_text_chars")
            diagnostics["prompt_chars"] = llm_meta.get("prompt_chars")
            diagnostics["canonical_key_count"] = len(canonical_payload)
            diagnostics["canonical_keys"] = sorted(canonical_payload.keys())
            diagnostics["passes"] = llm_meta.get("passes", [])
            diagnostics["success"] = True
            self._last_llm_diagnostics = diagnostics
            return canonical_payload, llm_meta
        except Exception as exc:  # noqa: BLE001
            diagnostics["failure_reason"] = "request_exception"
            diagnostics["exception_class"] = exc.__class__.__name__
            diagnostics["exception"] = str(exc)
            self._last_llm_diagnostics = diagnostics
            LOGGER.warning("Gemini extraction failed; fallback to heuristics: %s", exc)
            return None

    def _run_multi_pass_extraction(
        self,
        client: Any,
        types_mod: Any,
        filename: str,
        brand: str,
        indication: str,
        packets_by_family: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        combined_payload: dict[str, Any] = {}
        pass_records: list[dict[str, Any]] = []
        usage_passes: list[Any] = []
        total_latency = 0
        total_candidates = 0
        total_prompt_chars = 0
        total_response_chars = 0
        parse_modes: list[str] = []

        for pass_cfg in PASS_PLAN:
            missing_fields = self._fields_still_missing(combined_payload)
            if pass_cfg["name"] == "pass1_broad":
                target_fields = list(TARGET_FIELDS)
            else:
                target_fields = list(missing_fields)

            if not target_fields:
                break

            LOGGER.debug(
                "LLM pass targets | file=%s | brand=%s | pass=%s | missing_before=%s | target_fields=%s",
                filename,
                brand,
                pass_cfg["name"],
                len(missing_fields),
                ",".join(target_fields),
            )

            ranked_packets = self._rerank_packets_for_llm(
                packets_by_family=packets_by_family,
                target_fields=target_fields,
                max_snippets_per_family=int(pass_cfg["max_snippets_per_family"]),
            )
            llm_context, ctx_stats = self._build_llm_context(
                ranked_packets=ranked_packets,
                target_fields=target_fields,
                max_total_snippets=int(pass_cfg["max_total_snippets"]),
                max_context_chars=int(pass_cfg["max_context_chars"]),
            )
            if LOGGER.isEnabledFor(logging.DEBUG):
                self._log_context_snapshot(
                    filename=filename,
                    brand=brand,
                    pass_name=str(pass_cfg["name"]),
                    llm_context=llm_context,
                )
            prompt = self._build_prompt(
                filename=filename,
                brand=brand,
                indication=indication,
                target_fields=target_fields,
                llm_context=llm_context,
                pass_name=str(pass_cfg["name"]),
            )

            LOGGER.info(
                "LLM pass start | file=%s | brand=%s | pass=%s | target_fields=%s | snippets=%s | context_chars=%s | prompt_chars=%s",
                filename,
                brand,
                pass_cfg["name"],
                len(target_fields),
                ctx_stats["snippets_used"],
                ctx_stats["context_chars"],
                len(prompt),
            )

            call_out = self._call_gemini_json(
                client=client,
                types_mod=types_mod,
                prompt=prompt,
                target_fields=target_fields,
            )

            pass_record = {
                "pass_name": pass_cfg["name"],
                "target_fields": target_fields,
                "context_stats": ctx_stats,
                "prompt_chars": len(prompt),
            }

            if call_out is None:
                pass_record["success"] = False
                pass_record["failure_reason"] = "request_or_parse_failure"
                pass_record["missing_after_pass"] = self._fields_still_missing(combined_payload)
                pass_records.append(pass_record)
                LOGGER.warning(
                    "LLM pass failed | file=%s | brand=%s | pass=%s",
                    filename,
                    brand,
                    pass_cfg["name"],
                )
                continue

            pass_payload, pass_meta = call_out
            combined_payload = self._merge_pass_payload(
                existing_payload=combined_payload,
                incoming_payload=pass_payload,
                target_fields=target_fields,
            )

            missing_after = self._fields_still_missing(combined_payload)
            total_latency += int(pass_meta.get("latency_ms") or 0)
            total_candidates += int(pass_meta.get("candidate_count") or 0)
            total_prompt_chars += int(pass_meta.get("prompt_chars") or 0)
            total_response_chars += int(pass_meta.get("response_text_chars") or 0)
            if pass_meta.get("parse_mode"):
                parse_modes.append(str(pass_meta["parse_mode"]))
            usage_passes.append(pass_meta.get("usage_metadata"))

            pass_record["success"] = True
            pass_record["candidate_count"] = pass_meta.get("candidate_count")
            pass_record["latency_ms"] = pass_meta.get("latency_ms")
            pass_record["parse_mode"] = pass_meta.get("parse_mode")
            pass_record["incoming_keys"] = sorted(pass_payload.keys())
            pass_record["missing_after_pass"] = missing_after
            pass_records.append(pass_record)
            LOGGER.debug(
                "LLM pass result | file=%s | brand=%s | pass=%s | incoming_keys=%s | missing_after=%s",
                filename,
                brand,
                pass_cfg["name"],
                ",".join(sorted(pass_payload.keys())),
                ",".join(missing_after),
            )

            LOGGER.info(
                "LLM pass complete | file=%s | brand=%s | pass=%s | keys=%s | remaining_missing=%s",
                filename,
                brand,
                pass_cfg["name"],
                len(pass_payload),
                len(missing_after),
            )

            if not missing_after:
                break

        if not combined_payload:
            return None

        LOGGER.debug(
            "LLM multi-pass complete | file=%s | brand=%s | resolved_fields=%s | remaining_missing=%s",
            filename,
            brand,
            len(combined_payload),
            ",".join(self._fields_still_missing(combined_payload)),
        )
        llm_meta = {
            "candidate_count": total_candidates,
            "usage_metadata": {"passes": usage_passes},
            "latency_ms": total_latency,
            "parse_mode": "+".join(parse_modes) if parse_modes else "none",
            "prompt_chars": total_prompt_chars,
            "response_text_chars": total_response_chars,
            "passes": pass_records,
        }
        return combined_payload, llm_meta

    def _call_gemini_json(
        self,
        client: Any,
        types_mod: Any,
        prompt: str,
        target_fields: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        schema = {
            "type": "object",
            "properties": {
                "Age": {"type": "string"},
                "Step Therapy Requirements Documented in Policy": {"type": "string"},
                "Number of Steps through Brands": {"type": "integer"},
                "Number of Steps through Generic": {"type": "integer"},
                "Step through-Phototherapy": {"type": "string"},
                "TB Test required": {"type": "string"},
                "Quantity Limits": {"type": "string"},
                "Specialist Types": {"type": "string"},
                "Initial Authorization Duration(in-months)": {"type": "string"},
                "Reauthorization Duration(in-months)": {"type": "string"},
                "Reauthorization Required": {"type": "string"},
                "Reauthorization Requirements Documented in Policy": {"type": "string"},
            },
            "required": [],
        }
        try:
            started = time.perf_counter()
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types_mod.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    temperature=0.0,
                ),
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            candidate_count = len(getattr(response, "candidates", []) or [])

            payload: dict[str, Any] | None = None
            parse_mode = "none"
            raw_text = ""
            if hasattr(response, "parsed") and isinstance(getattr(response, "parsed"), dict):
                payload = getattr(response, "parsed")
                parse_mode = "parsed_attr"
            else:
                try:
                    raw_text = str(getattr(response, "text", "") or "")
                except Exception:  # noqa: BLE001
                    raw_text = ""
                if raw_text.strip():
                    payload = self._parse_json_loose(raw_text)
                    parse_mode = "text_json"

            if payload is None:
                return None

            canonical_payload = self._canonicalize_payload(payload)
            filtered_payload = {k: v for k, v in canonical_payload.items() if k in target_fields}
            if not filtered_payload:
                filtered_payload = canonical_payload

            meta = {
                "candidate_count": candidate_count,
                "usage_metadata": self._safe_model_dump(getattr(response, "usage_metadata", None)),
                "latency_ms": latency_ms,
                "parse_mode": parse_mode,
                "prompt_chars": len(prompt),
                "response_text_chars": len(raw_text),
            }
            return filtered_payload, meta
        except Exception:  # noqa: BLE001
            return None

    def _fields_still_missing(self, payload: dict[str, Any]) -> list[str]:
        missing: list[str] = []
        for field_name in TARGET_FIELDS:
            if field_name not in payload:
                missing.append(field_name)
                continue
            normalized, valid = self._normalize_llm_value(field_name, payload.get(field_name))
            if (not valid) or self._is_semantic_missing(normalized):
                missing.append(field_name)
        return missing

    def _merge_pass_payload(
        self,
        existing_payload: dict[str, Any],
        incoming_payload: dict[str, Any],
        target_fields: list[str],
    ) -> dict[str, Any]:
        merged = dict(existing_payload)
        for field_name in target_fields:
            if field_name not in incoming_payload:
                continue
            incoming = incoming_payload[field_name]
            if field_name not in merged:
                merged[field_name] = incoming
                continue
            existing_norm, existing_valid = self._normalize_llm_value(field_name, merged[field_name])
            incoming_norm, incoming_valid = self._normalize_llm_value(field_name, incoming)
            existing_missing = (not existing_valid) or self._is_semantic_missing(existing_norm)
            incoming_missing = (not incoming_valid) or self._is_semantic_missing(incoming_norm)
            if existing_missing and not incoming_missing:
                merged[field_name] = incoming
        return merged

    def _rerank_packets_for_llm(
        self,
        packets_by_family: dict[str, dict[str, Any]],
        target_fields: list[str],
        max_snippets_per_family: int,
    ) -> dict[str, dict[str, Any]]:
        by_family_targets: dict[str, list[str]] = {}
        for field_name in target_fields:
            family = FIELD_FAMILY.get(field_name)
            if not family:
                continue
            by_family_targets.setdefault(family, []).append(field_name)

        out: dict[str, dict[str, Any]] = {}
        for family, packet in packets_by_family.items():
            snippets = packet.get("snippets", [])
            scoped_fields = by_family_targets.get(family, [])
            scored: list[dict[str, Any]] = []
            for snippet in snippets:
                snippet_copy = dict(snippet)
                llm_score = self._score_snippet_for_fields(
                    family=family,
                    snippet=snippet_copy,
                    scoped_fields=scoped_fields,
                )
                snippet_copy["llm_rank_score"] = round(llm_score, 6)
                scored.append(snippet_copy)

            scored.sort(key=lambda x: x.get("llm_rank_score", 0.0), reverse=True)
            deduped: list[dict[str, Any]] = []
            seen = set()
            for snippet in scored:
                text_key = normalize_key(str(snippet.get("text", "")))
                if not text_key or text_key in seen:
                    continue
                seen.add(text_key)
                deduped.append(snippet)
                if len(deduped) >= max_snippets_per_family:
                    break

            for idx, snippet in enumerate(deduped, start=1):
                snippet["llm_rank_order"] = idx

            out[family] = {
                "filename": packet.get("filename"),
                "brand": packet.get("brand"),
                "parameter_family": packet.get("parameter_family", family),
                "snippets": deduped,
            }
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "LLM rerank summary | file=%s | brand=%s | family=%s | target_fields=%s | input_snippets=%s | kept=%s",
                    packet.get("filename"),
                    packet.get("brand"),
                    family,
                    ",".join(scoped_fields),
                    len(snippets),
                    len(deduped),
                )
                for rank, snippet in enumerate(deduped[:6], start=1):
                    LOGGER.debug(
                        "LLM rerank top | file=%s | brand=%s | family=%s | rank=%s | page=%s | section=%s | score=%.4f | retrieval_score=%.4f | graph_score=%.4f | reason=%s | id=%s | text=%s",
                        packet.get("filename"),
                        packet.get("brand"),
                        family,
                        rank,
                        snippet.get("page"),
                        snippet.get("section_type"),
                        float(snippet.get("llm_rank_score", 0.0)),
                        float(snippet.get("retrieval_score", 0.0)),
                        float(snippet.get("graph_path_score", 0.0)),
                        snippet.get("retrieval_reason", ""),
                        snippet.get("canonical_id", ""),
                        self._preview_text(str(snippet.get("text", "")), 200),
                    )
        return out

    def _score_snippet_for_fields(
        self,
        family: str,
        snippet: dict[str, Any],
        scoped_fields: list[str],
    ) -> float:
        text = normalize_space(str(snippet.get("text", "")))
        text_norm = normalize_key(text)
        if not text_norm:
            return -9.0

        score = 0.0
        score += float(snippet.get("retrieval_score", 0.0)) * 1.65
        score += float(snippet.get("graph_path_score", 0.0)) * 0.95

        section_type = normalize_key(str(snippet.get("section_type", "unknown")))
        score += SECTION_TYPE_PRIORITIES.get(section_type, 0.0)

        scope_hint = normalize_key(str(snippet.get("scope_hint", "unknown")))
        score += SCOPE_PRIORITIES.get(scope_hint, 0.0)

        retrieval_reason = normalize_key(str(snippet.get("retrieval_reason", "")))
        for route, bonus in RETRIEVAL_ROUTE_PRIORITIES.items():
            if route in retrieval_reason:
                score += bonus

        keywords = set(FAMILY_KEYWORDS.get(family, []))
        for field_name in scoped_fields:
            keywords.update(FIELD_KEYWORDS.get(field_name, []))

        keyword_hits = 0
        for keyword in keywords:
            norm_keyword = normalize_key(keyword)
            if norm_keyword and norm_keyword in text_norm:
                keyword_hits += 1
        score += min(keyword_hits, 8) * 0.23

        penalty = 0.0
        for marker in NEGATIVE_SNIPPET_KEYWORDS:
            if marker in text_norm:
                penalty += 0.21
        if len(text) > 1500:
            penalty += 0.30
        if len(text) < 35:
            penalty += 0.24

        return score - penalty

    def _build_llm_context(
        self,
        ranked_packets: dict[str, dict[str, Any]],
        target_fields: list[str],
        max_total_snippets: int,
        max_context_chars: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        fields_by_family: dict[str, list[str]] = {}
        for field_name in target_fields:
            family = FIELD_FAMILY.get(field_name)
            if family:
                fields_by_family.setdefault(family, []).append(field_name)

        family_order = sorted(
            ranked_packets.keys(),
            key=lambda fam: (0 if fam in fields_by_family else 1, fam),
        )

        used_chars = 0
        used_snippets = 0
        context_families: dict[str, Any] = {}

        for family in family_order:
            packet = ranked_packets.get(family, {})
            snippets = packet.get("snippets", [])
            if not snippets:
                continue

            family_rows: list[dict[str, Any]] = []
            truncated_count = 0
            for snippet in snippets:
                if used_snippets >= max_total_snippets:
                    break
                cleaned_text = self._clean_llm_text(
                    "Step Therapy Requirements Documented in Policy",
                    str(snippet.get("text", "")),
                )
                was_truncated = False
                if len(cleaned_text) > 820:
                    cut = cleaned_text[:820]
                    sentence_cut = cut.rfind(". ")
                    if sentence_cut > 300:
                        cut = cut[: sentence_cut + 1]
                    cleaned_text = cut.strip()
                    was_truncated = True
                    truncated_count += 1
                row = {
                    "snippet_id": snippet.get("canonical_id", ""),
                    "page": snippet.get("page"),
                    "section_type": snippet.get("section_type", "unknown"),
                    "scope_hint": snippet.get("scope_hint", "unknown"),
                    "rank_score": round(float(snippet.get("llm_rank_score", 0.0)), 4),
                    "retrieval_reason": snippet.get("retrieval_reason", ""),
                    "text": cleaned_text,
                    "text_truncated": was_truncated,
                }
                row_chars = len(json.dumps(row, ensure_ascii=True))
                if (used_chars + row_chars) > max_context_chars:
                    break
                used_chars += row_chars
                used_snippets += 1
                family_rows.append(row)

            if family_rows:
                context_families[family] = {
                    "target_fields": fields_by_family.get(family, []),
                    "snippets": family_rows,
                }
                LOGGER.debug(
                    "LLM context family | family=%s | target_fields=%s | kept_snippets=%s | truncated_snippets=%s",
                    family,
                    ",".join(fields_by_family.get(family, [])),
                    len(family_rows),
                    truncated_count,
                )

            if used_snippets >= max_total_snippets or used_chars >= max_context_chars:
                break

        llm_context = {
            "target_fields": target_fields,
            "families": context_families,
        }
        stats = {
            "families_used": len(context_families),
            "snippets_used": used_snippets,
            "context_chars": used_chars,
        }
        return llm_context, stats

    def _log_context_snapshot(
        self,
        filename: str,
        brand: str,
        pass_name: str,
        llm_context: dict[str, Any],
    ) -> None:
        families = llm_context.get("families", {})
        for family, payload in families.items():
            snippets = payload.get("snippets", [])
            for rank, snippet in enumerate(snippets[:4], start=1):
                LOGGER.debug(
                    "LLM context top | file=%s | brand=%s | pass=%s | family=%s | rank=%s | page=%s | section=%s | score=%s | truncated=%s | id=%s | text=%s",
                    filename,
                    brand,
                    pass_name,
                    family,
                    rank,
                    snippet.get("page"),
                    snippet.get("section_type"),
                    snippet.get("rank_score"),
                    snippet.get("text_truncated", False),
                    snippet.get("snippet_id"),
                    self._preview_text(str(snippet.get("text", "")), 220),
                )

    @staticmethod
    def _preview_text(text: str, max_len: int = 180) -> str:
        return normalize_space(text)[:max_len]

    def _merge_llm_with_heuristic(
        self,
        llm_payload: dict[str, Any],
        heuristic_fields: dict[str, FieldValue],
        packets_by_family: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, FieldValue], dict[str, Any]]:
        merged: dict[str, FieldValue] = {}
        field_sources: dict[str, str] = {}
        llm_used = 0
        heuristic_used = 0

        for field_name in TARGET_FIELDS:
            base = heuristic_fields[field_name]
            if field_name not in llm_payload:
                merged[field_name] = base
                field_sources[field_name] = "heuristic_missing_llm_key"
                heuristic_used += 1
                LOGGER.debug(
                    "Field decision | field=%s | source=%s | llm_value=%s | merged_value=%s",
                    field_name,
                    "heuristic_missing_llm_key",
                    None,
                    base.value,
                )
                continue

            normalized_value, valid = self._normalize_llm_value(field_name, llm_payload[field_name])
            if not valid:
                merged[field_name] = base
                field_sources[field_name] = "heuristic_invalid_llm_value"
                heuristic_used += 1
                LOGGER.debug(
                    "Field decision | field=%s | source=%s | llm_value=%s | merged_value=%s",
                    field_name,
                    "heuristic_invalid_llm_value",
                    llm_payload[field_name],
                    base.value,
                )
                continue

            if self._is_semantic_missing(normalized_value) and not self._is_semantic_missing(base.value):
                merged[field_name] = base
                field_sources[field_name] = "heuristic_when_llm_not_found"
                heuristic_used += 1
                LOGGER.debug(
                    "Field decision | field=%s | source=%s | llm_value=%s | merged_value=%s",
                    field_name,
                    "heuristic_when_llm_not_found",
                    llm_payload[field_name],
                    base.value,
                )
                continue

            evidence_pages, evidence_quotes = self._find_evidence_for_field_value(
                field_name=field_name,
                value=normalized_value,
                packets_by_family=packets_by_family,
                fallback=base,
            )

            merged[field_name] = FieldValue(
                field_name=field_name,
                value=normalized_value,
                evidence_pages=evidence_pages,
                evidence_quotes=evidence_quotes,
                scope=base.scope,
                confidence="medium" if evidence_pages else "low",
                flags=list(base.flags),
                notes="llm_primary",
            )
            field_sources[field_name] = "llm_primary"
            llm_used += 1
            LOGGER.debug(
                "Field decision | field=%s | source=%s | llm_value=%s | normalized_value=%s",
                field_name,
                "llm_primary",
                llm_payload[field_name],
                normalized_value,
            )

        return (
            merged,
            {
                "field_sources": field_sources,
                "llm_fields_used_count": llm_used,
                "heuristic_fields_used_count": heuristic_used,
            },
        )

    def _find_evidence_for_field_value(
        self,
        field_name: str,
        value: Any,
        packets_by_family: dict[str, dict[str, Any]],
        fallback: FieldValue,
    ) -> tuple[list[int], list[str]]:
        family = FIELD_FAMILY.get(field_name, "")
        packet = packets_by_family.get(family, {})
        snippets = packet.get("snippets", [])
        if value in {"not_found", "", None}:
            return fallback.evidence_pages, fallback.evidence_quotes

        value_text = normalize_key(str(value))
        pages: list[int] = []
        quotes: list[str] = []
        for snippet in snippets:
            text = str(snippet.get("text", ""))
            page = snippet.get("page")
            norm = normalize_key(text)
            if not norm:
                continue
            hit = False
            if value_text and value_text in norm:
                hit = True
            elif field_name in INT_FIELDS | MONTH_FIELDS:
                int_val = self._extract_int(value)
                if int_val is not None and re.search(rf"\b{int_val}\b", norm):
                    hit = True
            elif field_name == "Age":
                int_val = self._extract_int(value)
                if int_val is not None and re.search(rf"\b{int_val}\b", norm):
                    hit = True
            elif field_name in YES_NO_FIELDS:
                if str(value) == "Yes":
                    if any(k in norm for k in ["required", "must", "need", "shall", "positive"]):
                        hit = True
                else:
                    if any(k in norm for k in ["optional", "or", "may", "not required"]):
                        hit = True
            if hit:
                if page:
                    pages.append(int(page))
                quote = normalize_space(text)[:260]
                if quote:
                    quotes.append(quote)
                if len(quotes) >= 2:
                    break

        if pages:
            return sorted(set(pages)), quotes
        if snippets:
            fallback_page = snippets[0].get("page")
            fallback_text = normalize_space(str(snippets[0].get("text", "")))[:260]
            if fallback_page:
                return [int(fallback_page)], [fallback_text] if fallback_text else []
        if fallback.evidence_pages:
            return fallback.evidence_pages, fallback.evidence_quotes
        return [], quotes

    def _canonicalize_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {}
        canonical: dict[str, Any] = {}
        canon_by_norm = {normalize_key(field): field for field in TARGET_FIELDS}
        target_norm_keys = list(canon_by_norm.keys())
        for key, value in payload.items():
            norm_key = normalize_key(str(key))
            if norm_key in canon_by_norm:
                canonical[canon_by_norm[norm_key]] = value
                continue
            close = difflib.get_close_matches(norm_key, target_norm_keys, n=1, cutoff=0.72)
            if close:
                canonical[canon_by_norm[close[0]]] = value
        return canonical

    def _normalize_llm_value(self, field_name: str, raw_value: Any) -> tuple[Any, bool]:
        if raw_value is None:
            return "not_found", True
        if isinstance(raw_value, str):
            text = normalize_space(raw_value)
            if normalize_key(text) in NOT_FOUND_MARKERS:
                return "not_found", True
        else:
            text = str(raw_value)

        if field_name in YES_NO_FIELDS:
            norm = normalize_key(text)
            if norm in {"yes", "true", "y"}:
                return "Yes", True
            if norm in {"no", "false", "n"}:
                return "No", True
            if "not required" in norm:
                return "No", True
            if any(k in norm for k in ["required", "must", "shall"]):
                return "Yes", True
            return "not_found", False

        if field_name in INT_FIELDS:
            intval = self._extract_int(text)
            if intval is None or intval < 0:
                return "not_found", False
            return int(intval), True

        if field_name in MONTH_FIELDS:
            intval = self._extract_int(text)
            if intval is None:
                if "one year" in normalize_key(text) or normalize_key(text) == "1 year":
                    return 12, True
                return "not_found", False
            return int(intval), True

        if field_name == "Age":
            intval = self._extract_int(text)
            if intval is None:
                if "adult" in normalize_key(text):
                    return ">=18", True
                return "not_found", False
            return f">={int(intval)}", True

        # Long/text fields
        if isinstance(raw_value, (int, float)):
            return str(raw_value), True
        cleaned = self._clean_llm_text(field_name, str(raw_value))
        if not cleaned:
            return "not_found", True
        return cleaned, True

    @staticmethod
    def _is_semantic_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return normalize_key(value) in NOT_FOUND_MARKERS
        return False

    def _clean_llm_text(self, field_name: str, text: str) -> str:
        if not text:
            return ""
        cleaned = text.strip()
        # Remove common escaped controls seen in fallback parsed JSON-like text.
        cleaned = cleaned.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
        # Remove wrapping quotes or obvious quote imbalance at boundaries.
        cleaned = cleaned.strip().strip('"').strip("'")
        # Keep text ASCII-clean for downstream CSV/report stability.
        cleaned = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", " ", cleaned)
        cleaned = normalize_space(cleaned)

        max_len = TEXT_FIELD_MAXLEN.get(field_name)
        if max_len and len(cleaned) > max_len:
            cut = cleaned[:max_len]
            sentence_cut = cut.rfind(". ")
            if sentence_cut > int(max_len * 0.45):
                cut = cut[: sentence_cut + 1]
            cleaned = cut.strip()
        return cleaned

    @staticmethod
    def _extract_int(value: Any) -> int | None:
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        text = str(value)
        m = re.search(r"\d{1,3}", text)
        if not m:
            return None
        return int(m.group(0))

    @staticmethod
    def _safe_model_dump(obj: Any) -> Any:
        if obj is None:
            return None
        if hasattr(obj, "model_dump"):
            try:
                return obj.model_dump()
            except Exception:  # noqa: BLE001
                pass
        try:
            return json.loads(json.dumps(obj))
        except Exception:  # noqa: BLE001
            return str(obj)

    @staticmethod
    def _parse_json_loose(text: str) -> dict[str, Any] | None:
        text = text.strip()
        if not text:
            return None
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except Exception:  # noqa: BLE001
            pass
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return ExtractionEngine._parse_field_value_pairs(text)
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:  # noqa: BLE001
            return ExtractionEngine._parse_field_value_pairs(m.group(0))

    @staticmethod
    def _parse_field_value_pairs(text: str) -> dict[str, Any] | None:
        key_match = re.finditer(r'"([^"]+)"\s*:\s*', text)
        matches = list(key_match)
        if not matches:
            return None

        out: dict[str, Any] = {}
        for idx, match in enumerate(matches):
            key = match.group(1).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            raw_val = text[start:end].strip().rstrip(",").strip()
            if raw_val.endswith("}"):
                raw_val = raw_val[:-1].rstrip()
            out[key] = ExtractionEngine._coerce_loose_json_value(raw_val)

        return out or None

    @staticmethod
    def _coerce_loose_json_value(raw_val: str) -> Any:
        if not raw_val:
            return ""
        lower = raw_val.lower()
        if lower in {"null", "none"}:
            return None
        if lower == "true":
            return True
        if lower == "false":
            return False
        if re.fullmatch(r"-?\d+", raw_val):
            try:
                return int(raw_val)
            except Exception:  # noqa: BLE001
                return raw_val
        if raw_val.startswith('"') and raw_val.endswith('"') and len(raw_val) >= 2:
            inner = raw_val[1:-1]
            inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")
            return inner
        return raw_val

    @staticmethod
    def _build_prompt(
        filename: str,
        brand: str,
        indication: str,
        target_fields: list[str],
        llm_context: dict[str, Any],
        pass_name: str,
    ) -> str:
        return (
            "You extract Prior Authorization policy fields from provided evidence snippets only.\n"
            f"Pass: {pass_name}\n"
            f"Filename: {filename}\n"
            f"Brand: {brand}\n"
            f"Indication: {indication}\n\n"
            "Rules:\n"
            "1) Use only the snippets in Evidence Context JSON.\n"
            "2) Return one JSON object and nothing else.\n"
            "3) Extract only the target fields for this pass.\n"
            "4) If evidence is absent or ambiguous, return \"not_found\" for that field.\n"
            "5) For boolean-like fields use Yes or No; for count fields return integer.\n"
            "6) Do not use references/background text unless it directly states criteria.\n\n"
            f"Target Fields:\n{json.dumps(target_fields, ensure_ascii=True)}\n\n"
            f"Evidence Context JSON:\n{json.dumps(llm_context, ensure_ascii=True)}"
        )
