from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pa_policy_extraction.config import RetrievalConfig
from pa_policy_extraction.models import ChunkRecord, EntityMention, GraphEdge, GraphNode, RetrievalCandidate, SectionRecord
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash

LOGGER = get_logger(__name__)

BM25_K1 = 1.5
BM25_B = 0.75
NEURAL_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NEURAL_MAX_CHUNK_CHARS = 1800
NEURAL_BATCH_SIZE = 64
NEURAL_MAX_CHUNKS_PER_DOC = 3200

HYBRID_WEIGHT_BM25 = 0.50
HYBRID_WEIGHT_NEURAL = 0.44
ENTITY_MATCH_BONUS = 0.035
ENTITY_MISS_PENALTY = -0.012
BACKGROUND_SECTION_PENALTY = -0.06
GRAPH_HYBRID_AGREEMENT_BONUS = 0.03
FUSION_LEAD_EXTRA = 4


PARAMETER_QUERIES = {
    "age": "age years older adult pediatric plaque psoriasis indication",
    "step": "step therapy trial failure contraindication intolerance preferred non-preferred biologic generic systemic",
    "quantity": "quantity limit ql dose days supply vial syringe pen loading maintenance",
    "specialist": "specialist dermatologist rheumatologist prescribed consultation",
    "tb": "tb test tuberculosis latent tb screening igra tuberculin",
    "authorization": "initial authorization approved for length of authorization months",
    "reauthorization": "reauthorization renewal continuation positive clinical response recertification duration",
}

PARAMETER_QUERY_VARIANTS = {
    "age": [
        "age eligibility minimum age years of age",
        "adult patients 18 years or older",
        "pediatric adolescent child years of age",
    ],
    "step": [
        "step therapy trial failure intolerance contraindication",
        "preferred product non-preferred biologic systemic therapy",
    ],
    "quantity": [
        "quantity limit ql days supply dose limit",
        "vial syringe pen loading dose maintenance",
    ],
    "specialist": [
        "specialist requirement consultation",
        "dermatologist rheumatologist gastroenterologist",
    ],
    "tb": [
        "tb test tuberculosis latent tb screening",
        "igra tuberculin testing",
    ],
    "authorization": [
        "initial authorization length of authorization",
        "approved for months initial request",
    ],
    "reauthorization": [
        "reauthorization renewal continuation criteria",
        "positive clinical response recertification duration",
    ],
}

PARAMETER_ENTITY_TYPES = {
    "age": {"age_eligibility"},
    "step": {"step_requirement_signal", "therapy"},
    "quantity": {"quantity_limit"},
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
    debug: dict[str, Any] = field(default_factory=dict)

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
            "debug": self.debug,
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
        dense_model: str = NEURAL_DEFAULT_MODEL,
    ) -> None:
        self.filename = filename
        self.chunks = chunks
        self.sections = sections
        self.mentions = mentions
        self.nodes = nodes
        self.edges = edges
        self.cfg = retrieval_cfg
        self.enable_dense = enable_dense
        self.dense_model = dense_model or NEURAL_DEFAULT_MODEL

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
        self.chunk_tokens = [_tokenize_for_bm25(text) for text in self.chunk_texts]
        self.doc_term_freqs: list[Counter[str]] = [Counter(tokens) for tokens in self.chunk_tokens]
        self.doc_lengths = np.asarray([sum(freq.values()) for freq in self.doc_term_freqs], dtype=np.float32)
        self.avg_doc_len = float(np.mean(self.doc_lengths)) if len(self.doc_lengths) else 0.0
        self.doc_freqs = self._build_doc_freqs(self.chunk_tokens)
        self.bm25_idf = self._build_bm25_idf(self.doc_freqs, doc_count=max(1, len(self.chunk_ids)))

        self.neural_embeddings: np.ndarray | None = None
        self.neural_enabled = False
        self.neural_disabled_reason = ""
        if self.enable_dense and self.chunk_texts and self.dense_model.lower() not in {"", "none", "bm25"}:
            self.neural_embeddings = self._build_neural_embeddings(self.chunk_texts)
            self.neural_enabled = self.neural_embeddings is not None
            if not self.neural_enabled and not self.neural_disabled_reason:
                self.neural_disabled_reason = "embedding_unavailable"

    @staticmethod
    def _build_doc_freqs(tokenized_docs: list[list[str]]) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for tokens in tokenized_docs:
            seen = set(tokens)
            for token in seen:
                out[token] += 1
        return dict(out)

    @staticmethod
    def _build_bm25_idf(doc_freqs: dict[str, int], doc_count: int) -> dict[str, float]:
        out: dict[str, float] = {}
        n_docs = max(1, doc_count)
        for term, df in doc_freqs.items():
            numer = n_docs - df + 0.5
            denom = df + 0.5
            out[term] = math.log1p(max(0.0, numer / max(denom, 1e-6)))
        return out

    def _bm25_scores(
        self,
        *,
        query_tokens: list[str],
        section_type_filters: set[str],
        entity_filters: set[str],
        top_k: int,
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        if not query_tokens:
            return {}, {}
        # Entity affinity is applied as a score adjustment in hybrid fusion; BM25 does not hard-filter by entity type.
        _ = entity_filters
        query_tf = Counter(query_tokens)
        scores: dict[str, float] = {}
        hits: dict[str, list[str]] = {}
        n_chunks = len(self.chunk_ids)
        if n_chunks == 0:
            return scores, hits

        for idx, cid in enumerate(self.chunk_ids):
            chunk = self.chunk_by_id[cid]
            if section_type_filters and chunk.section_type not in section_type_filters:
                continue

            tf = self.doc_term_freqs[idx]
            if not tf:
                continue
            doc_len = float(self.doc_lengths[idx]) if idx < len(self.doc_lengths) else 0.0
            length_norm = 1.0 - BM25_B + BM25_B * (doc_len / max(self.avg_doc_len, 1.0))
            total = 0.0
            matched_terms: list[str] = []

            for term, qf in query_tf.items():
                f = float(tf.get(term, 0))
                if f <= 0:
                    continue
                idf = float(self.bm25_idf.get(term, 0.0))
                denom = f + BM25_K1 * length_norm
                term_score = idf * ((f * (BM25_K1 + 1.0)) / max(denom, 1e-6)) * (1.0 + math.log1p(qf))
                total += term_score
                matched_terms.append(term)

            if total > 0:
                scores[cid] = total
                hits[cid] = matched_terms

        if not scores:
            return {}, {}
        ranked_ids = sorted(scores, key=scores.get, reverse=True)[: max(1, top_k)]
        top_scores = {cid: scores[cid] for cid in ranked_ids}
        top_hits = {cid: hits.get(cid, []) for cid in ranked_ids}
        max_score = max(top_scores.values()) if top_scores else 0.0
        if max_score > 0:
            for cid in list(top_scores.keys()):
                top_scores[cid] = float(top_scores[cid] / max_score)
        return top_scores, top_hits

    def _build_neural_embeddings(self, chunk_texts: list[str]) -> np.ndarray | None:
        if len(chunk_texts) > NEURAL_MAX_CHUNKS_PER_DOC:
            self.neural_disabled_reason = f"chunk_count_exceeds_limit_{NEURAL_MAX_CHUNKS_PER_DOC}"
            LOGGER.warning(
                "Neural retrieval disabled for file=%s | chunks=%s exceeds limit=%s",
                self.filename,
                len(chunk_texts),
                NEURAL_MAX_CHUNKS_PER_DOC,
            )
            return None
        texts = [normalize_space(text)[:NEURAL_MAX_CHUNK_CHARS] for text in chunk_texts]
        embedder = _get_sentence_embedder(self.dense_model)
        if embedder is None:
            self.neural_disabled_reason = "sentence_transformer_unavailable"
            return None
        try:
            embs = embedder.encode(
                texts,
                batch_size=NEURAL_BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            matrix = np.asarray(embs, dtype=np.float16)
            if matrix.ndim != 2 or matrix.shape[0] != len(chunk_texts):
                self.neural_disabled_reason = "invalid_embedding_shape"
                return None
            return matrix
        except Exception as exc:  # noqa: BLE001
            self.neural_disabled_reason = f"embedding_error:{exc.__class__.__name__}"
            LOGGER.warning(
                "Neural embedding failed for file=%s | model=%s | error=%s",
                self.filename,
                self.dense_model,
                exc,
            )
            return None

    def _neural_scores(self, query_text: str, top_k: int) -> dict[str, float]:
        if self.neural_embeddings is None or not len(self.chunk_ids):
            return {}
        embedder = _get_sentence_embedder(self.dense_model)
        if embedder is None:
            return {}
        try:
            q = normalize_space(query_text)[:NEURAL_MAX_CHUNK_CHARS]
            qv = embedder.encode(
                [q],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            qvec = np.asarray(qv, dtype=np.float32).reshape(-1)
            doc_matrix = self.neural_embeddings.astype(np.float32, copy=False)
            sims = np.dot(doc_matrix, qvec)
            if sims.size == 0:
                return {}
            max_take = max(1, min(max(top_k, self.cfg.top_k_dense), sims.shape[0]))
            idxs = np.argpartition(sims, -max_take)[-max_take:]
            idxs = idxs[np.argsort(sims[idxs])[::-1]]
            top_raw: dict[str, float] = {}
            for idx in idxs:
                score = float(sims[idx])
                if score <= 0:
                    continue
                cid = self.chunk_ids[int(idx)]
                top_raw[cid] = score
            if not top_raw:
                return {}
            max_score = max(top_raw.values())
            if max_score > 0:
                for cid in list(top_raw.keys()):
                    top_raw[cid] = float(top_raw[cid] / max_score)
            return top_raw
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Neural query embedding failed for file=%s | error=%s", self.filename, exc)
            return {}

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
        debug: dict[str, Any] | None = None,
    ) -> list[RetrievalCandidate]:
        entity_filters = entity_filters or set()
        section_type_filters = section_type_filters or set()
        query_variants = self._resolve_query_variants(
            parameter_family=parameter_family,
            query_text=query_text,
        )
        merged: dict[str, RetrievalCandidate] = {}
        variant_summaries: list[dict[str, Any]] = []
        for variant in query_variants:
            partial = self._hybrid_search_single(
                query_text=variant,
                brand=brand,
                entity_filters=entity_filters,
                section_type_filters=section_type_filters,
                top_k=top_k,
            )
            variant_summaries.append(
                {
                    "query": variant,
                    "candidate_count": len(partial),
                    "top": [self._candidate_snapshot(c) for c in partial[:6]],
                }
            )
            for candidate in partial:
                existing = merged.get(candidate.canonical_id)
                if existing is None:
                    merged[candidate.canonical_id] = candidate
                    continue

                existing.retrieval_routes = sorted(
                    set(existing.retrieval_routes + candidate.retrieval_routes)
                )
                existing.keyword_hits = sorted(
                    set(existing.keyword_hits + candidate.keyword_hits)
                )
                existing.entity_hits = sorted(
                    set(existing.entity_hits + candidate.entity_hits)
                )
                existing.entities = sorted(
                    set(existing.entities + candidate.entities)
                )
                # Multi-query merge policy: dedupe and keep max score signals.
                existing.final_score = max(existing.final_score, candidate.final_score)
                existing.dense_score = max(existing.dense_score, candidate.dense_score)
                for key, value in candidate.route_scores.items():
                    if not isinstance(value, (int, float)):
                        existing.route_scores[key] = value
                        continue
                    prev = existing.route_scores.get(key)
                    if not isinstance(prev, (int, float)) or float(value) > float(prev):
                        existing.route_scores[key] = value

        ranked = sorted(merged.values(), key=lambda x: x.final_score, reverse=True)
        if debug is not None:
            debug.update(
                {
                    "query_variants": query_variants,
                    "entity_filters": sorted(entity_filters),
                    "section_type_filters": sorted(section_type_filters),
                    "variant_results": variant_summaries,
                    "merged_candidate_count": len(ranked),
                    "merged_top": [self._candidate_snapshot(c) for c in ranked[:8]],
                }
            )
        return ranked[:top_k]

    def _hybrid_search_single(
        self,
        query_text: str,
        brand: str,
        entity_filters: set[str],
        section_type_filters: set[str],
        top_k: int,
    ) -> list[RetrievalCandidate]:
        full_query = normalize_space(f"{brand} {query_text}")
        query_terms = [t for t in _tokenize_for_bm25(full_query) if len(t) > 2]

        bm25_scores, keyword_hits = self._bm25_scores(
            query_tokens=query_terms,
            section_type_filters=section_type_filters,
            entity_filters=entity_filters,
            top_k=max(top_k, self.cfg.top_k_keyword),
        )
        neural_scores = self._neural_scores(
            full_query, top_k=max(top_k, self.cfg.top_k_dense)
        )

        candidates: dict[str, RetrievalCandidate] = {}
        all_ids = set(bm25_scores) | set(neural_scores)
        for cid in all_ids:
            chunk = self.chunk_by_id[cid]
            bm25 = bm25_scores.get(cid, 0.0)
            neural = neural_scores.get(cid, 0.0)
            mention_types = {m.entity_type for m in self.chunk_mentions.get(cid, [])}
            entity_overlap = mention_types & entity_filters if entity_filters else set()
            entity_boost = (
                ENTITY_MATCH_BONUS
                if entity_overlap
                else (ENTITY_MISS_PENALTY if entity_filters else 0.0)
            )
            scope_boost = _scope_to_boost(chunk.scope_hint)
            section_penalty = (
                BACKGROUND_SECTION_PENALTY
                if chunk.section_type in {"background", "references"}
                else 0.0
            )
            base = (HYBRID_WEIGHT_BM25 * bm25) + (HYBRID_WEIGHT_NEURAL * neural)
            final = base + entity_boost + scope_boost + section_penalty
            routes = []
            if bm25 > 0:
                routes.append("bm25")
            if neural > 0:
                routes.append("neural")
            if entity_overlap:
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
                route_scores={
                    "bm25": bm25,
                    "neural": neural,
                    "hybrid_base": round(base, 6),
                    "hybrid": round(final, 6),
                    "entity_boost": entity_boost,
                },
                graph_paths=[],
                dense_score=neural,
                keyword_hits=keyword_hits.get(cid, []),
                entity_hits=sorted(mention_types & (entity_filters or set())),
                final_score=round(final, 6),
                kept_reason="hybrid",
            )

        ranked = sorted(candidates.values(), key=lambda x: x.final_score, reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _resolve_query_variants(parameter_family: str, query_text: str) -> list[str]:
        raw = normalize_space(query_text)
        if not raw:
            return []
        default_query = normalize_space(PARAMETER_QUERIES.get(parameter_family, ""))
        use_variants = (
            parameter_family in PARAMETER_QUERY_VARIANTS
            and default_query
            and normalize_key(raw) == normalize_key(default_query)
        )
        source = (
            PARAMETER_QUERY_VARIANTS.get(parameter_family, [raw])
            if use_variants
            else [raw]
        )
        out: list[str] = []
        seen: set[str] = set()
        for query in source:
            q = normalize_space(query)
            if not q:
                continue
            key = normalize_key(q)
            if key in seen:
                continue
            seen.add(key)
            out.append(q)
        return out or [raw]

    def build_evidence_map(
        self,
        brand: str,
        parameter_family: str,
        brand_aliases: list[str],
    ) -> EvidenceMap:
        brand_nodes = self._find_brand_nodes(brand_aliases)
        route_pool_extra = max(4, self.cfg.top_k_final // 2)
        graph_limit = self.cfg.top_k_graph + route_pool_extra
        hybrid_limit = self.cfg.top_k_keyword + route_pool_extra
        graph_hits: list[dict[str, Any]] = []
        for node_id in brand_nodes[:6]:
            graph_hits.extend(
                self.graph_traverse(
                    start_node=node_id,
                    target_types={"Chunk", "EvidenceSpan", "Section", "TableRow"},
                    max_depth=5,
                    parameter_family=parameter_family,
                    top_k=max(25, graph_limit),
                )
            )
        graph_hits = sorted(graph_hits, key=lambda x: x["score"], reverse=True)[:graph_limit]

        graph_candidates = self._graph_hits_to_candidates(graph_hits)

        entity_filters = PARAMETER_ENTITY_TYPES.get(parameter_family, set())
        query_text = PARAMETER_QUERIES.get(parameter_family, parameter_family)
        hybrid_debug: dict[str, Any] = {}
        hybrid = self.hybrid_search(
            query_text=query_text,
            brand=brand,
            parameter_family=parameter_family,
            entity_filters=entity_filters,
            section_type_filters=PARAMETER_SECTION_FILTERS.get(parameter_family, set()),
            top_k=hybrid_limit,
            debug=hybrid_debug,
        )
        fusion_debug: dict[str, Any] = {}
        fused = self._fuse_candidates(graph_candidates, hybrid, parameter_family, debug=fusion_debug)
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
            debug={
                "brand_nodes": brand_nodes,
                "query_text": query_text,
                "query_variants": hybrid_debug.get("query_variants", []),
                "entity_filters": sorted(entity_filters),
                "section_type_filters": sorted(PARAMETER_SECTION_FILTERS.get(parameter_family, set())),
                "limits": {
                    "graph_limit": graph_limit,
                    "hybrid_limit": hybrid_limit,
                    "top_k_final": self.cfg.top_k_final,
                },
                "graph": {
                    "hit_count": len(graph_hits),
                    "candidate_count": len(graph_candidates),
                    "top": [self._candidate_snapshot(c) for c in graph_candidates[:8]],
                },
                "hybrid": hybrid_debug,
                "fusion": fusion_debug,
                "final": {
                    "coverage_status": coverage,
                    "required_slots": required_slots,
                    "continuation_links": continuation,
                    "conflicts": conflicts,
                    "selected_count": len(fused),
                    "selected_top": [self._candidate_snapshot(c) for c in fused[:10]],
                },
            },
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
        debug: dict[str, Any] | None = None,
    ) -> list[RetrievalCandidate]:
        def has_graph_route(candidate: RetrievalCandidate) -> bool:
            return "graph" in candidate.retrieval_routes

        def has_hybrid_route(candidate: RetrievalCandidate) -> bool:
            return any(r in {"bm25", "neural", "entity"} for r in candidate.retrieval_routes)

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
            if has_graph_route(existing) and has_hybrid_route(existing):
                graph_score = float(existing.route_scores.get("graph", 0.0))
                hybrid_score = float(existing.route_scores.get("hybrid", 0.0))
                if hybrid_score <= 0:
                    hybrid_score = max(existing.final_score, candidate.final_score)
                existing.final_score = round(
                    (0.56 * hybrid_score) + (0.44 * graph_score) + GRAPH_HYBRID_AGREEMENT_BONUS,
                    6,
                )
            else:
                existing.final_score = max(existing.final_score, candidate.final_score)

        ranked = sorted(merged.values(), key=lambda x: x.final_score, reverse=True)
        if not ranked:
            return []
        if debug is not None:
            debug["ranked_after_merge_count"] = len(ranked)
            debug["ranked_after_merge_top"] = [self._candidate_snapshot(c) for c in ranked[:12]]

        per_route_min = max(1, self.cfg.top_k_final // 2)
        lead_target = max(self.cfg.top_k_final + FUSION_LEAD_EXTRA, self.cfg.top_k_final)
        selected: list[RetrievalCandidate] = []
        selected_ids: set[str] = set()

        def add_if_new(candidate: RetrievalCandidate) -> bool:
            if candidate.canonical_id in selected_ids:
                return False
            selected.append(candidate)
            selected_ids.add(candidate.canonical_id)
            return True

        def take_by_route(predicate: Any, limit: int) -> None:
            count = 0
            for candidate in ranked:
                if count >= limit:
                    break
                if not predicate(candidate):
                    continue
                if add_if_new(candidate):
                    count += 1

        take_by_route(has_graph_route, per_route_min)
        take_by_route(has_hybrid_route, per_route_min)
        if debug is not None:
            debug["route_minimum"] = per_route_min
            debug["lead_target"] = lead_target
            debug["selected_after_route_balancing_count"] = len(selected)
            debug["selected_after_route_balancing"] = [self._candidate_snapshot(c) for c in selected[:12]]
        for candidate in ranked:
            if len(selected) >= lead_target:
                break
            add_if_new(candidate)

        ordered = selected + [c for c in ranked if c.canonical_id not in selected_ids]
        non_bg = [c for c in ordered if c.section_type not in {"background", "references"}]
        bg = [c for c in ordered if c.section_type in {"background", "references"}]
        ordered = non_bg + bg

        # Ensure at least one table chunk is near the top for quantity extraction.
        if parameter_family == "quantity":
            has_table_early = any(
                c.candidate_type == "table_row" or "table_row_chunk" in c.canonical_id
                for c in ordered[:lead_target]
            )
            if not has_table_early:
                table_candidate = next(
                    (c for c in ordered if c.candidate_type == "table_row" or "table_row_chunk" in c.canonical_id),
                    None,
                )
                if table_candidate is not None:
                    ordered = [table_candidate] + [
                        c for c in ordered if c.canonical_id != table_candidate.canonical_id
                    ]
        if debug is not None:
            debug["ordered_final_count"] = len(ordered)
            debug["ordered_final_top"] = [self._candidate_snapshot(c) for c in ordered[:12]]

        return ordered

    @staticmethod
    def _candidate_snapshot(candidate: RetrievalCandidate) -> dict[str, Any]:
        text_preview = normalize_space(candidate.text)[:180]
        return {
            "canonical_id": candidate.canonical_id,
            "candidate_type": candidate.candidate_type,
            "page": candidate.page,
            "section_id": candidate.section_id,
            "section_type": candidate.section_type,
            "scope_hint": candidate.scope_hint,
            "routes": candidate.retrieval_routes,
            "final_score": candidate.final_score,
            "route_scores": candidate.route_scores,
            "entity_hits": candidate.entity_hits,
            "keyword_hits": candidate.keyword_hits[:10],
            "text_preview": text_preview,
        }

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
        "brand_specific": 0.10,
        "generic_specific": 0.08,
        "class_wide_includes_brand": 0.05,
        "general_policy": 0.015,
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


_EMBEDDER_CACHE: dict[str, Any] = {}
_EMBEDDER_FAILURES: set[str] = set()


def _normalize_dense_model_name(model_name: str) -> str:
    raw = normalize_space(model_name)
    if not raw:
        return NEURAL_DEFAULT_MODEL
    lookup = normalize_key(raw)
    aliases = {
        "minilm": NEURAL_DEFAULT_MODEL,
        "all-minilm-l6-v2": NEURAL_DEFAULT_MODEL,
        "all_minilm_l6_v2": NEURAL_DEFAULT_MODEL,
        "sentence-transformers-all-minilm-l6-v2": NEURAL_DEFAULT_MODEL,
    }
    return aliases.get(lookup, raw)


def _get_sentence_embedder(model_name: str) -> Any | None:
    normalized_name = _normalize_dense_model_name(model_name)
    if normalized_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[normalized_name]
    if normalized_name in _EMBEDDER_FAILURES:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # noqa: BLE001
        _EMBEDDER_FAILURES.add(normalized_name)
        LOGGER.warning("sentence-transformers unavailable for neural retrieval: %s", exc)
        return None
    try:
        model = SentenceTransformer(normalized_name, device="cpu")
        if hasattr(model, "max_seq_length"):
            try:
                model.max_seq_length = min(int(model.max_seq_length), 256)
            except Exception:  # noqa: BLE001
                pass
        _EMBEDDER_CACHE[normalized_name] = model
        return model
    except Exception as exc:  # noqa: BLE001
        _EMBEDDER_FAILURES.add(normalized_name)
        LOGGER.warning("Failed to load neural dense model=%s | error=%s", normalized_name, exc)
        return None


def _tokenize_for_bm25(text: str) -> list[str]:
    norm = normalize_key(text)
    if not norm:
        return []
    tokens = re.findall(r"[a-z0-9]+", norm)
    return [tok for tok in tokens if len(tok) > 1]
