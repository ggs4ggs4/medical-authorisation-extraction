from __future__ import annotations

import logging
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from pa_policy_extraction.config import RetrievalConfig
from pa_policy_extraction.models import ChunkRecord, EntityMention, GraphEdge, GraphNode, RetrievalCandidate, SectionRecord
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash

LOGGER = get_logger(__name__)


PARAMETER_QUERIES = {
    "age": "age years older adult pediatric plaque psoriasis indication",
    "step": "step therapy trial failure contraindication intolerance preferred non-preferred biologic generic systemic",
    "quantity": "quantity limit ql dose days supply vial syringe pen loading maintenance",
    "specialist": "specialist dermatologist rheumatologist prescribed consultation",
    "tb": "tb test tuberculosis latent tb screening igra tuberculin",
    "authorization": "initial authorization approved for length of authorization months",
    "reauthorization": "reauthorization renewal continuation positive clinical response recertification duration",
}

PARAMETER_ENTITY_TYPES = {
    "age": {"age_eligibility", "brand_drug", "generic_drug"},
    "step": {"step_requirement_signal", "therapy", "brand_drug", "generic_drug"},
    "quantity": {"quantity_limit", "brand_drug", "generic_drug"},
    "specialist": {"specialist_type"},
    "tb": {"tb_test"},
    "authorization": {"authorization_duration"},
    "reauthorization": {"authorization_duration", "step_requirement_signal"},
}

PARAMETER_SECTION_FILTERS = {
    "age": {"approval_criteria", "coverage_criteria", "formulary_table", "unknown"},
    "step": {"step_therapy", "approval_criteria", "coverage_criteria", "formulary_table", "unknown"},
    "quantity": {"quantity_limit", "formulary_table", "unknown"},
    "specialist": {"approval_criteria", "coverage_criteria", "unknown"},
    "tb": {"approval_criteria", "coverage_criteria", "unknown"},
    "authorization": {"initial_authorization", "approval_criteria", "unknown"},
    "reauthorization": {"reauthorization", "continuation", "approval_criteria", "unknown"},
}


@dataclass
class EvidenceMap:
    target: dict[str, Any]
    scope_anchor: str
    parameter_family: str
    required_slots: list[str]
    candidate_spans: list[RetrievalCandidate]
    coverage_status: str
    continuation_links: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "scope_anchor": self.scope_anchor,
            "parameter_family": self.parameter_family,
            "required_slots": self.required_slots,
            "candidate_spans": [c.to_dict() for c in self.candidate_spans],
            "coverage_status": self.coverage_status,
            "continuation_links": self.continuation_links,
            "conflicts": self.conflicts,
        }


class DocumentRetrievalIndex:
    def __init__(
        self,
        filename: str,
        chunks: list[ChunkRecord],
        sections: list[SectionRecord],
        mentions: list[EntityMention],
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        retrieval_cfg: RetrievalConfig,
        enable_dense: bool = True,
    ) -> None:
        self.filename = filename
        self.chunks = chunks
        self.sections = sections
        self.mentions = mentions
        self.nodes = nodes
        self.edges = edges
        self.cfg = retrieval_cfg
        self.enable_dense = enable_dense

        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.section_by_id = {s.section_id: s for s in sections}
        self.node_by_id = {n.node_id: n for n in nodes}
        self.adj = self._build_adjacency(edges)
        self.rev_adj = self._build_reverse_adjacency(edges)
        self.chunk_mentions = self._chunk_mention_index(mentions)
        self.entity_mentions = self._entity_text_index(mentions)
        self.table_chunks = [c for c in chunks if c.chunk_type == "table_row_chunk"]

        self.chunk_ids = list(self.chunk_by_id.keys())
        self.chunk_texts = [self.chunk_by_id[cid].text for cid in self.chunk_ids]
        self.vectorizer: TfidfVectorizer | None = None
        self.chunk_matrix = None
        if self.enable_dense and self.chunk_texts:
            self.vectorizer = TfidfVectorizer(min_df=1, ngram_range=(1, 2), stop_words="english")
            self.chunk_matrix = self.vectorizer.fit_transform(self.chunk_texts)

    def graph_traverse(
        self,
        start_node: str,
        target_types: set[str] | None = None,
        edge_filters: set[str] | None = None,
        max_depth: int = 4,
        parameter_family: str | None = None,
        top_k: int = 30,
    ) -> list[dict[str, Any]]:
        if start_node not in self.node_by_id:
            return []
        target_types = target_types or {"Chunk", "EvidenceSpan", "Section", "TableRow"}
        queue = deque([(start_node, [start_node], 0, 1.0)])
        seen = {(start_node, 0)}
        results: list[dict[str, Any]] = []
        while queue:
            node_id, path, depth, score = queue.popleft()
            node = self.node_by_id.get(node_id)
            if node is None:
                continue

            if node.node_type in target_types and depth > 0:
                scope_strength = _scope_strength_from_path(path, self.node_by_id)
                param_relevance = self._parameter_relevance(path, parameter_family)
                final = score * scope_strength * param_relevance
                results.append(
                    {
                        "terminal_node": node_id,
                        "terminal_type": node.node_type,
                        "path": path,
                        "depth": depth,
                        "score": round(final, 6),
                        "scope_strength": round(scope_strength, 4),
                        "parameter_relevance": round(param_relevance, 4),
                    }
                )
            if depth >= max_depth:
                continue

            for next_node, edge_type, weight in self.adj.get(node_id, []):
                if edge_filters and edge_type not in edge_filters:
                    continue
                next_state = (next_node, depth + 1)
                if next_state in seen:
                    continue
                seen.add(next_state)
                queue.append((next_node, path + [next_node], depth + 1, score * weight))

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def hybrid_search(
        self,
        query_text: str,
        brand: str,
        parameter_family: str,
        entity_filters: set[str] | None = None,
        section_type_filters: set[str] | None = None,
        top_k: int = 30,
    ) -> list[RetrievalCandidate]:
        entity_filters = entity_filters or set()
        section_type_filters = section_type_filters or set()
        param_hint = PARAMETER_QUERIES.get(parameter_family, "")
        full_query = normalize_space(f"{brand} {query_text} {param_hint}")
        query_terms = {t for t in normalize_key(full_query).split() if len(t) > 2}

        keyword_scores: dict[str, float] = {}
        keyword_hits: dict[str, list[str]] = defaultdict(list)
        for chunk in self.chunks:
            text_norm = normalize_key(chunk.text)
            hits = [term for term in query_terms if term in text_norm]
            if not hits:
                continue
            if section_type_filters and chunk.section_type not in section_type_filters:
                continue
            if entity_filters:
                mention_types = {m.entity_type for m in self.chunk_mentions.get(chunk.chunk_id, [])}
                if not (mention_types & entity_filters):
                    continue
            keyword_scores[chunk.chunk_id] = len(hits) / max(len(query_terms), 1)
            keyword_hits[chunk.chunk_id] = hits

        dense_scores: dict[str, float] = {}
        if self.vectorizer is not None and self.chunk_matrix is not None:
            qv = self.vectorizer.transform([full_query])
            sim = self.chunk_matrix @ qv.T
            sim = np.asarray(sim.todense()).ravel()
            top_idx = np.argsort(sim)[::-1][: max(top_k, self.cfg.top_k_dense)]
            for idx in top_idx:
                if sim[idx] <= 0:
                    continue
                cid = self.chunk_ids[idx]
                dense_scores[cid] = float(sim[idx])

        candidates: dict[str, RetrievalCandidate] = {}
        all_ids = set(keyword_scores) | set(dense_scores)
        for cid in all_ids:
            chunk = self.chunk_by_id[cid]
            ks = keyword_scores.get(cid, 0.0)
            ds = dense_scores.get(cid, 0.0)
            mention_types = {m.entity_type for m in self.chunk_mentions.get(cid, [])}
            entity_boost = 0.12 if (entity_filters and mention_types & entity_filters) else 0.0
            scope_boost = _scope_to_boost(chunk.scope_hint)
            section_penalty = -0.15 if chunk.section_type in {"background", "references"} else 0.0
            final = (0.48 * ks) + (0.40 * ds) + entity_boost + scope_boost + section_penalty
            routes = []
            if ks > 0:
                routes.append("keyword")
            if ds > 0:
                routes.append("dense")
            if entity_boost > 0:
                routes.append("entity")
            candidates[cid] = RetrievalCandidate(
                canonical_id=cid,
                candidate_type="chunk",
                filename=self.filename,
                page=chunk.page_start,
                section_id=chunk.section_id,
                section_type=chunk.section_type,
                text=chunk.text,
                scope_hint=chunk.scope_hint,
                entities=sorted(mention_types),
                retrieval_routes=routes,
                route_scores={"keyword": ks, "dense": ds, "entity_boost": entity_boost},
                graph_paths=[],
                dense_score=ds,
                keyword_hits=keyword_hits.get(cid, []),
                entity_hits=sorted(mention_types & (entity_filters or set())),
                final_score=round(final, 6),
                kept_reason="hybrid",
            )

        ranked = sorted(candidates.values(), key=lambda x: x.final_score, reverse=True)[:top_k]
        return ranked

    def build_evidence_map(
        self,
        brand: str,
        parameter_family: str,
        brand_aliases: list[str],
    ) -> EvidenceMap:
        brand_nodes = self._find_brand_nodes(brand_aliases)
        graph_hits: list[dict[str, Any]] = []
        for node_id in brand_nodes[:6]:
            graph_hits.extend(
                self.graph_traverse(
                    start_node=node_id,
                    target_types={"Chunk", "EvidenceSpan", "Section", "TableRow"},
                    max_depth=5,
                    parameter_family=parameter_family,
                    top_k=25,
                )
            )
        graph_hits = sorted(graph_hits, key=lambda x: x["score"], reverse=True)[: self.cfg.top_k_graph]

        graph_candidates = self._graph_hits_to_candidates(graph_hits)

        entity_filters = PARAMETER_ENTITY_TYPES.get(parameter_family, set())
        hybrid = self.hybrid_search(
            query_text=PARAMETER_QUERIES.get(parameter_family, parameter_family),
            brand=brand,
            parameter_family=parameter_family,
            entity_filters=entity_filters,
            section_type_filters=PARAMETER_SECTION_FILTERS.get(parameter_family, set()),
            top_k=self.cfg.top_k_keyword,
        )

        fused = self._fuse_candidates(graph_candidates, hybrid, parameter_family)
        required_slots = self._required_slots(parameter_family)
        coverage = self._coverage_status(parameter_family, fused)
        continuation = self._continuation_links(fused)
        conflicts = self._find_conflicts(fused, parameter_family)

        scope_anchor = "unknown"
        if fused:
            scope_anchor = fused[0].scope_hint

        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "Retrieval summary | file=%s | brand=%s | family=%s | brand_nodes=%s | graph_candidates=%s | hybrid_candidates=%s | fused=%s | coverage=%s",
                self.filename,
                brand,
                parameter_family,
                len(brand_nodes),
                len(graph_candidates),
                len(hybrid),
                len(fused),
                coverage,
            )
            for rank, candidate in enumerate(fused[:8], start=1):
                preview = normalize_space(candidate.text)[:220]
                LOGGER.debug(
                    "Retrieval top | file=%s | brand=%s | family=%s | rank=%s | page=%s | section=%s | scope=%s | score=%.4f | routes=%s | kw=%s | id=%s | text=%s",
                    self.filename,
                    brand,
                    parameter_family,
                    rank,
                    candidate.page,
                    candidate.section_type,
                    candidate.scope_hint,
                    candidate.final_score,
                    ",".join(candidate.retrieval_routes),
                    ",".join(candidate.keyword_hits[:8]),
                    candidate.canonical_id,
                    preview,
                )

        return EvidenceMap(
            target={"filename": self.filename, "brand": brand, "parameter_family": parameter_family},
            scope_anchor=scope_anchor,
            parameter_family=parameter_family,
            required_slots=required_slots,
            candidate_spans=fused,
            coverage_status=coverage,
            continuation_links=continuation,
            conflicts=conflicts,
        )

    # Tool-like interfaces used by validator/adjudicator layers.
    def get_chunk(self, chunk_id: str) -> dict[str, Any]:
        chunk = self.chunk_by_id.get(chunk_id)
        if not chunk:
            return {}
        mention_types = [m.entity_type for m in self.chunk_mentions.get(chunk_id, [])]
        return {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "section_id": chunk.section_id,
            "heading": chunk.heading,
            "section_type": chunk.section_type,
            "entities": mention_types,
            "scope_hint": chunk.scope_hint,
            "parser_quality": chunk.parser_quality,
        }

    def get_section(self, section_id: str, include_previous: bool = False, include_next: bool = False, max_pages: int = 6) -> dict[str, Any]:
        section = self.section_by_id.get(section_id)
        if not section:
            return {}
        idx = self.sections.index(section)
        selected = [section]
        if include_previous and idx > 0:
            selected.insert(0, self.sections[idx - 1])
        if include_next and idx < len(self.sections) - 1:
            selected.append(self.sections[idx + 1])
        selected = selected[:3]
        text_parts: list[str] = []
        pages: list[int] = []
        for sec in selected:
            chunks = [c for c in self.chunks if c.section_id == sec.section_id and c.chunk_type == "section_chunk"]
            if chunks:
                text_parts.append(chunks[0].text[:6000])
            pages.extend(list(range(sec.start_page, sec.end_page + 1)))
        pages = sorted(set(pages))[:max_pages]
        return {
            "section_id": section_id,
            "heading": section.heading,
            "section_type": section.section_type,
            "pages": pages,
            "text": "\n\n".join(text_parts),
        }

    def get_table_context(self, table_or_row_id: str, brand_or_generic: str | None = None) -> dict[str, Any]:
        text = ""
        target_chunk = None
        if table_or_row_id in self.chunk_by_id:
            target_chunk = self.chunk_by_id[table_or_row_id]
        else:
            for chunk in self.table_chunks:
                if table_or_row_id in chunk.chunk_id:
                    target_chunk = chunk
                    break
        if target_chunk is None:
            return {}
        text = target_chunk.text
        rows = text.splitlines()
        return {
            "id": table_or_row_id,
            "page": target_chunk.page_start,
            "section_id": target_chunk.section_id,
            "header": rows[0] if rows else "",
            "row_text": rows[1] if len(rows) > 1 else "",
            "context": rows[2] if len(rows) > 2 else "",
            "brand_or_generic": brand_or_generic,
        }

    def get_page_window(self, page: int, window_before: int = 1, window_after: int = 1) -> dict[str, Any]:
        chunks = [
            c
            for c in self.chunks
            if c.chunk_type == "page_chunk" and (page - window_before) <= c.page_start <= (page + window_after)
        ]
        chunks.sort(key=lambda x: x.page_start)
        return {
            "filename": self.filename,
            "page": page,
            "window_before": window_before,
            "window_after": window_after,
            "pages": [c.page_start for c in chunks],
            "text": "\n\n".join(c.text[:2000] for c in chunks),
        }

    def find_entity(self, entity_text: str, aliases: list[str] | None = None) -> list[dict[str, Any]]:
        search_terms = [entity_text] + (aliases or [])
        terms = {normalize_key(x) for x in search_terms if x}
        out: list[dict[str, Any]] = []
        for mention in self.mentions:
            surface = normalize_key(mention.surface_text)
            if surface not in terms:
                continue
            out.append(
                {
                    "surface_text": mention.surface_text,
                    "entity_type": mention.entity_type,
                    "chunk_id": mention.chunk_id,
                    "page": mention.page,
                    "canonical_id": mention.canonical_id,
                }
            )
        return out

    def check_quote(self, quote: str, candidate_ids: list[str] | None = None, fuzzy_match_threshold: float = 0.8) -> dict[str, Any]:
        quote_norm = normalize_key(quote)
        ids = candidate_ids or self.chunk_ids
        for cid in ids:
            chunk = self.chunk_by_id.get(cid)
            if chunk is None:
                continue
            text_norm = normalize_key(chunk.text)
            if quote_norm in text_norm:
                return {
                    "match_status": "exact",
                    "chunk_id": cid,
                    "page": chunk.page_start,
                    "section_id": chunk.section_id,
                }
            ratio = _quick_similarity(quote_norm, text_norm[: min(len(text_norm), len(quote_norm) * 5)])
            if ratio >= fuzzy_match_threshold:
                return {
                    "match_status": "fuzzy",
                    "score": ratio,
                    "chunk_id": cid,
                    "page": chunk.page_start,
                    "section_id": chunk.section_id,
                }
        return {"match_status": "not_found", "reason": "quote_not_found_in_candidates"}

    def _fuse_candidates(
        self,
        graph_candidates: list[RetrievalCandidate],
        hybrid_candidates: list[RetrievalCandidate],
        parameter_family: str,
    ) -> list[RetrievalCandidate]:
        merged: dict[str, RetrievalCandidate] = {}
        for candidate in graph_candidates + hybrid_candidates:
            existing = merged.get(candidate.canonical_id)
            if existing is None:
                merged[candidate.canonical_id] = candidate
                continue
            routes = sorted(set(existing.retrieval_routes + candidate.retrieval_routes))
            existing.retrieval_routes = routes
            existing.route_scores.update(candidate.route_scores)
            existing.graph_paths.extend(candidate.graph_paths)
            existing.keyword_hits = sorted(set(existing.keyword_hits + candidate.keyword_hits))
            existing.entity_hits = sorted(set(existing.entity_hits + candidate.entity_hits))
            existing.final_score = max(existing.final_score, candidate.final_score)
            if len(routes) >= 2:
                existing.final_score = round(existing.final_score + 0.08, 6)

        ranked = sorted(merged.values(), key=lambda x: x.final_score, reverse=True)
        top = ranked[: self.cfg.top_k_final]

        non_bg = [c for c in top if c.section_type not in {"background", "references"}]
        if non_bg:
            top = non_bg + [c for c in top if c.section_type in {"background", "references"}][:1]
            top = top[: self.cfg.top_k_final]

        # Ensure at least one table chunk is kept for quantity.
        if parameter_family == "quantity":
            has_table = any(c.candidate_type == "table_row" or "table_row_chunk" in c.canonical_id for c in top)
            if not has_table:
                table_extra = [c for c in ranked if "table_row_chunk" in c.canonical_id][:1]
                top.extend(table_extra)

        return top[: self.cfg.top_k_final]

    def _graph_hits_to_candidates(self, hits: list[dict[str, Any]]) -> list[RetrievalCandidate]:
        out: list[RetrievalCandidate] = []
        for hit in hits:
            terminal = hit["terminal_node"]
            node = self.node_by_id.get(terminal)
            if node is None:
                continue
            if node.node_type == "Chunk":
                cid = node.node_id
                chunk = self.chunk_by_id.get(cid)
                if chunk is None:
                    continue
                out.append(
                    RetrievalCandidate(
                        canonical_id=cid,
                        candidate_type="chunk",
                        filename=self.filename,
                        page=chunk.page_start,
                        section_id=chunk.section_id,
                        section_type=chunk.section_type,
                        text=chunk.text,
                        scope_hint=chunk.scope_hint,
                        entities=sorted({m.entity_type for m in self.chunk_mentions.get(cid, [])}),
                        retrieval_routes=["graph"],
                        route_scores={"graph": hit["score"]},
                        graph_paths=[hit["path"]],
                        dense_score=0.0,
                        keyword_hits=[],
                        entity_hits=[],
                        final_score=float(hit["score"]),
                        kept_reason="graph",
                    )
                )
            elif node.node_type == "EvidenceSpan":
                parent_chunk_id = _chunk_id_from_span(node.node_id)
                chunk = self.chunk_by_id.get(parent_chunk_id)
                if chunk is None:
                    continue
                out.append(
                    RetrievalCandidate(
                        canonical_id=parent_chunk_id,
                        candidate_type="evidence_span",
                        filename=self.filename,
                        page=chunk.page_start,
                        section_id=chunk.section_id,
                        section_type=chunk.section_type,
                        text=chunk.text,
                        scope_hint=chunk.scope_hint,
                        entities=sorted({m.entity_type for m in self.chunk_mentions.get(parent_chunk_id, [])}),
                        retrieval_routes=["graph"],
                        route_scores={"graph": hit["score"]},
                        graph_paths=[hit["path"]],
                        dense_score=0.0,
                        keyword_hits=[],
                        entity_hits=[],
                        final_score=float(hit["score"]),
                        kept_reason="graph_span",
                    )
                )
        return out

    def _find_brand_nodes(self, aliases: list[str]) -> list[str]:
        alias_keys = {normalize_key(a) for a in aliases}
        out: list[str] = []
        for node in self.nodes:
            if node.node_type not in {"Brand", "GenericDrug", "Entity"}:
                continue
            if node.text and normalize_key(node.text) in alias_keys:
                out.append(node.node_id)
            cid = normalize_key(str(node.metadata.get("canonical_id", "")))
            if cid and any(a in cid for a in alias_keys):
                out.append(node.node_id)
        return sorted(set(out))

    @staticmethod
    def _build_adjacency(edges: list[GraphEdge]) -> dict[str, list[tuple[str, str, float]]]:
        adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for e in edges:
            adj[e.source].append((e.target, e.edge_type, e.weight))
        return dict(adj)

    @staticmethod
    def _build_reverse_adjacency(edges: list[GraphEdge]) -> dict[str, list[str]]:
        rev: dict[str, list[str]] = defaultdict(list)
        for e in edges:
            rev[e.target].append(e.source)
        return dict(rev)

    @staticmethod
    def _chunk_mention_index(mentions: list[EntityMention]) -> dict[str, list[EntityMention]]:
        out: dict[str, list[EntityMention]] = defaultdict(list)
        for m in mentions:
            out[m.chunk_id].append(m)
        return dict(out)

    @staticmethod
    def _entity_text_index(mentions: list[EntityMention]) -> dict[str, list[EntityMention]]:
        out: dict[str, list[EntityMention]] = defaultdict(list)
        for m in mentions:
            out[normalize_key(m.surface_text)].append(m)
        return dict(out)

    @staticmethod
    def _required_slots(parameter_family: str) -> list[str]:
        defaults = {
            "age": ["brand_anchor", "eligibility_text"],
            "step": ["brand_anchor", "step_intro", "step_clauses"],
            "quantity": ["brand_anchor", "table_header", "table_row", "quantity_clause"],
            "specialist": ["specialist_clause"],
            "tb": ["tb_clause"],
            "authorization": ["initial_duration", "authorization_heading"],
            "reauthorization": ["continuation_heading", "reauthorization_clause"],
        }
        return defaults.get(parameter_family, ["brand_anchor", "evidence"])

    def _coverage_status(self, parameter_family: str, fused: list[RetrievalCandidate]) -> str:
        if not fused:
            return "missing"
        top_entities = {e for c in fused[:5] for e in c.entities}
        needed = PARAMETER_ENTITY_TYPES.get(parameter_family, set())
        if not needed:
            return "complete"
        overlap = len(top_entities & needed)
        if overlap >= max(1, math.ceil(len(needed) * 0.5)):
            return "complete"
        if overlap > 0:
            return "partial"
        return "missing"

    @staticmethod
    def _continuation_links(candidates: list[RetrievalCandidate]) -> list[dict[str, Any]]:
        links: list[dict[str, Any]] = []
        by_section: dict[str, list[int]] = defaultdict(list)
        for c in candidates:
            by_section[c.section_id].append(c.page)
        for section_id, pages in by_section.items():
            if len(set(pages)) > 1:
                links.append(
                    {
                        "section_id": section_id,
                        "pages": sorted(set(pages)),
                        "reason": "multi_page_section_evidence",
                    }
                )
        return links

    @staticmethod
    def _find_conflicts(candidates: list[RetrievalCandidate], parameter_family: str) -> list[dict[str, Any]]:
        conflicts: list[dict[str, Any]] = []
        if parameter_family in {"authorization", "reauthorization"}:
            month_re = re.compile(r"\b(\d{1,2})\s*months?\b", flags=re.IGNORECASE)
            month_vals = defaultdict(set)
            for c in candidates[:10]:
                for m in month_re.findall(c.text):
                    month_vals[c.section_id].add(int(m))
            for sec, vals in month_vals.items():
                if len(vals) > 1:
                    conflicts.append({"section_id": sec, "field": "duration", "values": sorted(vals)})
        return conflicts

    def _parameter_relevance(self, path: list[str], parameter_family: str | None) -> float:
        if not parameter_family:
            return 1.0
        nodes = [self.node_by_id.get(nid) for nid in path]
        expected = PARAMETER_ENTITY_TYPES.get(parameter_family, set())
        if not expected:
            return 1.0
        for node in nodes:
            if node is None:
                continue
            et = node.metadata.get("entity_type")
            if et in expected:
                return 1.0
        return 0.55


def _scope_strength_from_path(path: list[str], node_by_id: dict[str, GraphNode]) -> float:
    best = 0.35
    for nid in path:
        node = node_by_id.get(nid)
        if node is None:
            continue
        scope_hint = node.metadata.get("scope_hint", "")
        best = max(best, _scope_to_boost(scope_hint) + 0.45)
    return min(1.0, best)


def _scope_to_boost(scope: str) -> float:
    mapping = {
        "brand_specific": 0.25,
        "generic_specific": 0.20,
        "class_wide_includes_brand": 0.12,
        "general_policy": 0.03,
        "unknown": 0.0,
    }
    return mapping.get(scope, 0.0)


def _chunk_id_from_span(span_id: str) -> str:
    marker = "::span::"
    idx = span_id.find(marker)
    return span_id[:idx] if idx > 0 else span_id


def _quick_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    a_set = set(a.split())
    b_set = set(b.split())
    inter = len(a_set & b_set)
    union = len(a_set | b_set)
    if union == 0:
        return 0.0
    return inter / union
