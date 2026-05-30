from __future__ import annotations

from typing import Any

from pa_policy_extraction.models import EvidencePacket
from pa_policy_extraction.retrieval.retriever import EvidenceMap
from pa_policy_extraction.utils.text import normalize_space


def build_evidence_packet(
    filename: str,
    brand: str,
    indication_assumption: str,
    parameter_family: str,
    aliases: list[str],
    business_rules: dict[str, Any],
    evidence_map: EvidenceMap,
    validator_concerns: list[str] | None = None,
) -> EvidencePacket:
    snippets: list[dict[str, Any]] = []
    for candidate in evidence_map.candidate_spans:
        snippets.append(
            {
                "canonical_id": candidate.canonical_id,
                "page": candidate.page,
                "section_id": candidate.section_id,
                "section_type": candidate.section_type,
                "scope_hint": candidate.scope_hint,
                "text": normalize_space(candidate.text),
                "entities": candidate.entities,
                "graph_path": candidate.graph_paths[0] if candidate.graph_paths else [],
                "graph_path_score": candidate.route_scores.get("graph", 0.0),
                "retrieval_score": candidate.final_score,
                "route_scores": candidate.route_scores,
                "dense_score": candidate.dense_score,
                "keyword_hits": candidate.keyword_hits,
                "retrieval_reason": ",".join(candidate.retrieval_routes),
                "parser_quality": "unknown",
            }
        )

    return EvidencePacket(
        filename=filename,
        brand=brand,
        indication_assumption=indication_assumption,
        parameter_family=parameter_family,
        aliases=aliases,
        business_rules=business_rules,
        snippets=snippets,
        validator_concerns=validator_concerns or [],
        graph_paths=[
            {
                "candidate_id": c.canonical_id,
                "paths": c.graph_paths,
                "scope_strength": c.scope_hint,
                "parameter_relevance": parameter_family,
                "supporting_edges": c.retrieval_routes,
            }
            for c in evidence_map.candidate_spans
        ],
    )
