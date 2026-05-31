from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from pa_policy_extraction.models import (
    ChunkRecord,
    DocumentParseResult,
    EntityMention,
    GraphEdge,
    GraphNode,
    SectionRecord,
    TableRecord,
)
from pa_policy_extraction.utils.io import write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, short_hash

LOGGER = get_logger(__name__)


class EvidenceGraphBuilder:
    def build_document_graph(
        self,
        parsed: DocumentParseResult,
        sections: list[SectionRecord],
        chunks: list[ChunkRecord],
        mentions: list[EntityMention],
        alias_registry: dict[str, Any],
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        filename = parsed.filename
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []

        doc_id = f"{filename}::document"
        nodes[doc_id] = GraphNode(
            node_id=doc_id,
            node_type="Document",
            filename=filename,
            page=None,
            section_id=None,
            text=filename,
            confidence=1.0,
            metadata={"page_count": parsed.page_count},
        )

        for page in parsed.pages:
            page_id = f"{filename}::page::{page.page}"
            nodes[page_id] = GraphNode(
                node_id=page_id,
                node_type="Page",
                filename=filename,
                page=page.page,
                section_id=None,
                text=None,
                confidence=1.0,
                metadata={"parser_quality": page.parser_quality},
            )
            edges.append(
                GraphEdge(
                    source=doc_id,
                    target=page_id,
                    edge_type="document_has_page",
                    filename=filename,
                    page=page.page,
                    section_id=None,
                    confidence="deterministic",
                    weight=1.0,
                    provenance={"source": "parser"},
                )
            )

        for section in sections:
            nodes[section.section_id] = GraphNode(
                node_id=section.section_id,
                node_type="Section",
                filename=filename,
                page=section.start_page,
                section_id=section.section_id,
                text=section.heading,
                confidence=section.confidence,
                metadata={"section_type": section.section_type, "end_page": section.end_page},
            )
            for page_num in range(section.start_page, section.end_page + 1):
                page_id = f"{filename}::page::{page_num}"
                edges.append(
                    GraphEdge(
                        source=page_id,
                        target=section.section_id,
                        edge_type="page_has_section",
                        filename=filename,
                        page=page_num,
                        section_id=section.section_id,
                        confidence="layout_inferred",
                        weight=0.9,
                        provenance={"source": "section_detection"},
                    )
                )

        for i in range(1, len(sections)):
            prev = sections[i - 1]
            curr = sections[i]
            if prev.end_page + 1 == curr.start_page:
                edges.append(
                    GraphEdge(
                        source=prev.section_id,
                        target=curr.section_id,
                        edge_type="section_continues_to",
                        filename=filename,
                        page=curr.start_page,
                        section_id=curr.section_id,
                        confidence="layout_inferred",
                        weight=0.7 if prev.section_type == curr.section_type else 0.35,
                        provenance={"source": "adjacency"},
                    )
                )

        for chunk in chunks:
            nodes[chunk.chunk_id] = GraphNode(
                node_id=chunk.chunk_id,
                node_type="Chunk",
                filename=filename,
                page=chunk.page_start,
                section_id=chunk.section_id,
                text=chunk.text[:400],
                confidence=0.85 if chunk.parser_quality == "easy" else 0.6,
                metadata={
                    "chunk_type": chunk.chunk_type,
                    "section_type": chunk.section_type,
                    "scope_hint": chunk.scope_hint,
                    "page_end": chunk.page_end,
                },
            )
            edges.append(
                GraphEdge(
                    source=chunk.section_id,
                    target=chunk.chunk_id,
                    edge_type="section_has_chunk",
                    filename=filename,
                    page=chunk.page_start,
                    section_id=chunk.section_id,
                    confidence="deterministic",
                    weight=0.95,
                    provenance={"source": "chunking"},
                )
            )

        table_row_nodes = self._table_nodes(parsed.tables, filename, nodes, edges, sections)
        entity_nodes = self._entity_nodes(filename, mentions, chunks, nodes, edges)
        self._alias_edges(filename, alias_registry, nodes, edges, entity_nodes)
        self._scope_edges(filename, chunks, edges)

        LOGGER.info(
            "Graph built | file=%s | nodes=%s | edges=%s | table_rows=%s | entities=%s",
            filename,
            len(nodes),
            len(edges),
            table_row_nodes,
            entity_nodes,
        )
        return list(nodes.values()), edges

    def write_document_graph(
        self,
        filename: str,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        out_dir: str | Path,
    ) -> None:
        out_dir = Path(out_dir)
        safe_name = filename.replace(".pdf", "")
        write_jsonl(out_dir / f"evidence_nodes_{safe_name}.jsonl", [n.to_dict() for n in nodes])
        write_jsonl(out_dir / f"evidence_edges_{safe_name}.jsonl", [e.to_dict() for e in edges])

    @staticmethod
    def _table_nodes(
        tables: list[TableRecord],
        filename: str,
        nodes: dict[str, GraphNode],
        edges: list[GraphEdge],
        sections: list[SectionRecord],
    ) -> int:
        section_by_page = {}
        for s in sections:
            for p in range(s.start_page, s.end_page + 1):
                section_by_page[p] = s

        row_nodes = 0
        for table in tables:
            table_id = table.table_id
            section = section_by_page.get(table.page)
            section_id = section.section_id if section else f"{filename}::section::page{table.page}"
            nodes[table_id] = GraphNode(
                node_id=table_id,
                node_type="Table",
                filename=filename,
                page=table.page,
                section_id=section_id,
                text=table.caption,
                confidence=0.8,
                metadata={"headers": table.headers[:8]},
            )
            edges.append(
                GraphEdge(
                    source=section_id,
                    target=table_id,
                    edge_type="section_has_table",
                    filename=filename,
                    page=table.page,
                    section_id=section_id,
                    confidence="layout_inferred",
                    weight=0.8,
                    provenance={"source": "table_extraction"},
                )
            )
            for idx, row in enumerate(table.rows):
                row_text = " | ".join(row)
                row_chunk_id = f"{table_id}::row::{idx}::{short_hash(row_text)}"
                row_id = f"{table_id}::graph_row::{idx}::{short_hash(row_text)}"
                nodes[row_id] = GraphNode(
                    node_id=row_id,
                    node_type="TableRow",
                    filename=filename,
                    page=table.page,
                    section_id=section_id,
                    text=row_text[:300],
                    confidence=0.8,
                    metadata={"row_index": idx, "row_chunk_id": row_chunk_id},
                )
                edges.append(
                    GraphEdge(
                        source=table_id,
                        target=row_id,
                        edge_type="table_has_row",
                        filename=filename,
                        page=table.page,
                        section_id=section_id,
                        confidence="deterministic",
                        weight=0.9,
                        provenance={"source": "table_extraction"},
                    )
                )
                edges.append(
                    GraphEdge(
                        source=row_id,
                        target=section_id,
                        edge_type="table_row_belongs_to_section",
                        filename=filename,
                        page=table.page,
                        section_id=section_id,
                        confidence="layout_inferred",
                        weight=0.75,
                        provenance={"source": "table_context"},
                    )
                )
                edges.append(
                    GraphEdge(
                        source=section_id,
                        target=row_id,
                        edge_type="section_has_table_row",
                        filename=filename,
                        page=table.page,
                        section_id=section_id,
                        confidence="layout_inferred",
                        weight=0.7,
                        provenance={"source": "table_context"},
                    )
                )
                row_nodes += 1
        return row_nodes

    @staticmethod
    def _entity_nodes(
        filename: str,
        mentions: list[EntityMention],
        chunks: list[ChunkRecord],
        nodes: dict[str, GraphNode],
        edges: list[GraphEdge],
    ) -> int:
        chunk_map = {c.chunk_id: c for c in chunks}
        unique_entity_nodes = set()
        for mention in mentions:
            entity_key = mention.canonical_id or f"{mention.entity_type}::{normalize_key(mention.surface_text)}"
            entity_node_id = f"{filename}::entity::{entity_key}"
            if entity_node_id not in nodes:
                nodes[entity_node_id] = GraphNode(
                    node_id=entity_node_id,
                    node_type=_node_type_for_entity(mention.entity_type),
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    text=mention.surface_text,
                    confidence=mention.confidence,
                    metadata={
                        "entity_type": mention.entity_type,
                        "canonical_id": mention.canonical_id,
                    },
                )
            unique_entity_nodes.add(entity_node_id)

            span_id = f"{mention.chunk_id}::span::{mention.start_char}:{mention.end_char}:{short_hash(mention.surface_text)}"
            if span_id not in nodes:
                nodes[span_id] = GraphNode(
                    node_id=span_id,
                    node_type="EvidenceSpan",
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    text=mention.surface_text,
                    confidence=mention.confidence,
                    metadata={"start_char": mention.start_char, "end_char": mention.end_char},
                )
            edges.append(
                GraphEdge(
                    source=mention.chunk_id,
                    target=span_id,
                    edge_type="chunk_has_span",
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    confidence="deterministic",
                    weight=0.8,
                    provenance={"source": "ner"},
                )
            )
            edges.append(
                GraphEdge(
                    source=span_id,
                    target=entity_node_id,
                    edge_type="span_mentions_entity",
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    confidence="deterministic" if mention.source_layer == "deterministic" else "model_suggested",
                    weight=mention.confidence,
                    provenance={"source_layer": mention.source_layer, "pattern": mention.matched_pattern},
                )
            )
            edges.append(
                GraphEdge(
                    source=entity_node_id,
                    target=span_id,
                    edge_type="entity_mentioned_in_span",
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    confidence="deterministic" if mention.source_layer == "deterministic" else "model_suggested",
                    weight=max(0.6, min(1.0, mention.confidence)),
                    provenance={"source_layer": mention.source_layer, "pattern": mention.matched_pattern},
                )
            )
            edges.append(
                GraphEdge(
                    source=entity_node_id,
                    target=mention.chunk_id,
                    edge_type="entity_evidence_in_chunk",
                    filename=filename,
                    page=mention.page,
                    section_id=chunk_map.get(mention.chunk_id).section_id if mention.chunk_id in chunk_map else None,
                    confidence="deterministic" if mention.source_layer == "deterministic" else "model_suggested",
                    weight=max(0.65, min(1.0, mention.confidence + 0.05)),
                    provenance={"source_layer": mention.source_layer, "pattern": mention.matched_pattern},
                )
            )
        return len(unique_entity_nodes)

    @staticmethod
    def _alias_edges(
        filename: str,
        alias_registry: dict[str, Any],
        nodes: dict[str, GraphNode],
        edges: list[GraphEdge],
        entity_count: int,
    ) -> None:
        _ = entity_count
        for brand, generics in alias_registry.get("generic_by_brand", {}).items():
            brand_key = f"{filename}::entity::drug::{normalize_key(brand)}"
            if brand_key not in nodes:
                continue
            for generic in generics:
                generic_key = f"{filename}::entity::generic::{normalize_key(generic)}"
                if generic_key not in nodes:
                    continue
                edges.append(
                    GraphEdge(
                        source=brand_key,
                        target=generic_key,
                        edge_type="brand_has_generic_alias",
                        filename=filename,
                        page=None,
                        section_id=None,
                        confidence="deterministic",
                        weight=1.0,
                        provenance={"source": "alias_registry", "generic": generic},
                    )
                )
                edges.append(
                    GraphEdge(
                        source=generic_key,
                        target=brand_key,
                        edge_type="generic_alias_for_brand",
                        filename=filename,
                        page=None,
                        section_id=None,
                        confidence="deterministic",
                        weight=1.0,
                        provenance={"source": "alias_registry", "generic": generic},
                    )
                )

    @staticmethod
    def _scope_edges(
        filename: str,
        chunks: list[ChunkRecord],
        edges: list[GraphEdge],
    ) -> None:
        for chunk in chunks:
            if chunk.scope_hint in {"unknown", ""}:
                continue
            edges.append(
                GraphEdge(
                    source=chunk.section_id,
                    target=chunk.chunk_id,
                    edge_type="candidate_scope_for_brand",
                    filename=filename,
                    page=chunk.page_start,
                    section_id=chunk.section_id,
                    confidence="weak" if "class_wide" in chunk.scope_hint else "layout_inferred",
                    weight=0.6 if "class_wide" in chunk.scope_hint else 0.8,
                    provenance={"scope_hint": chunk.scope_hint},
                )
            )


def build_adjacency(nodes: list[GraphNode], edges: list[GraphEdge]) -> dict[str, list[tuple[str, str, float]]]:
    adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for edge in edges:
        adj[edge.source].append((edge.target, edge.edge_type, edge.weight))
    return dict(adj)


def _node_type_for_entity(entity_type: str) -> str:
    mapping = {
        "brand_drug": "Brand",
        "generic_drug": "GenericDrug",
        "competitor_brand": "CompetitorBrand",
        "age_eligibility": "AgeExpression",
        "authorization_duration": "DurationExpression",
        "quantity_limit": "QuantityExpression",
        "step_requirement_signal": "RequirementSignal",
        "tb_test": "Test",
        "specialist_type": "Specialist",
        "therapy": "Therapy",
    }
    return mapping.get(entity_type, "Entity")
