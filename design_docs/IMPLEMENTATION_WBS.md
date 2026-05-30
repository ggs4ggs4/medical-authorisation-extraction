# Implementation WBS

Date: 2026-05-30

Purpose:

Turn the system design into a buildable work breakdown structure. Each work package should produce a concrete artifact and have a clear acceptance check.

Main design reference:

- `PA_POLICY_EXTRACTION_SYSTEM_DESIGN.md`

## 0. Project Setup

### 0.1 Repository Structure

Deliverables:

- `src/` package structure.
- `notebooks/` for final/demo notebooks.
- `outputs/` for generated artifacts.
- `config/` for model names, paths, thresholds.
- `design_docs/` kept as documentation.

Acceptance:

- One command/notebook can find input PDFs and workbook.
- Output directories are created consistently.

Dependencies:

- None.

### 0.2 Environment And Dependency Plan

Deliverables:

- Dependency list for PDF parsing, Excel reading, embeddings, NER/rules, Gemini API, and optional Llama.
- Runtime configuration for local vs Colab/Kaggle.

Acceptance:

- Environment can parse workbook and at least one PDF.

Dependencies:

- 0.1.

## 1. Workbook And Schema Ingestion

### 1.1 Read Workbook

Deliverables:

- Parsed `Submissions`, `Business Rules`, and `Reference` sheets.
- Required output column order.
- Target row table keyed by `(filename, brand)`.

Acceptance:

- Row count matches workbook.
- Output columns match workbook order.

Dependencies:

- 0.2.

### 1.2 Build Business Rule Registry

Deliverables:

- `business_rules_registry.json`.
- Compact parameter definitions and normalization rules.
- Reference examples extracted into structured notes.

Acceptance:

- Every output field has a definition/rule entry.
- Reference examples are available for prompts/validators.

Dependencies:

- 1.1.

## 2. Automatic Dictionary Construction

### 2.1 Canonical Target Brand Registry

Deliverables:

- Canonical brand list from `Submissions`.
- Initial concept records for target brands.

Acceptance:

- Every submission brand has a canonical concept id.

Dependencies:

- 1.1.

### 2.2 RxNorm Expansion

Deliverables:

- RxNorm lookup results for target brands and matched generics.
- Alias candidates with RxNorm ids and provenance.

Acceptance:

- Common target brands resolve to expected generic aliases where available.
- Failed lookups are logged, not silently ignored.

Dependencies:

- 2.1.

### 2.3 PDF-Mined Alias Discovery

Deliverables:

- Pattern-mined aliases from PDFs.
- Patterns include `Brand (generic)`, `generic (Brand)`, table drug-name rows, and suffix variants.

Acceptance:

- Mined aliases include page/span provenance.
- No mined alias is auto-promoted without confidence score.

Dependencies:

- 3.1 page text can be rough initially.

### 2.4 Domain Term Mining

Deliverables:

- Auto-mined therapy/test/specialist/authorization terms from Business Rules, Reference, and repeated PDF phrases.
- Surface-form-only terms for uncertain concepts.

Acceptance:

- TB, phototherapy, authorization, reauthorization, specialist, and step therapy phrase families exist.
- Terms include source/provenance.

Dependencies:

- 1.2, 3.1.

### 2.5 Dictionary Merge And Confidence Scoring

Deliverables:

- `dictionary_concepts.jsonl`.
- `alias_registry.json`.
- Duplicate handling and canonical id assignment.

Acceptance:

- Aliases map to canonical ids.
- Surface text is preserved separately.
- Low-confidence aliases do not enter query expansion.

Dependencies:

- 2.1, 2.2, 2.3, 2.4.

### 2.6 LLM Dictionary Adjudication

Deliverables:

- Prompt/schema for uncertain alias adjudication.
- Accepted/rejected/unresolved alias log.

Acceptance:

- Adjudicator outputs structured decisions with evidence.
- It does not create final policy facts.

Dependencies:

- 2.5, Gemini/Llama config.

## 3. PDF Parsing And Structural Extraction

### 3.1 Page Text Extraction

Deliverables:

- Per-PDF page text records.
- Page count and parser report.

Acceptance:

- All PDFs have page records.
- Page counts match parser metadata.

Dependencies:

- 0.2.

### 3.2 Table Extraction

Deliverables:

- Table records with page, table id, headers/rows when available, markdown text, and nearby prose.

Acceptance:

- Table-heavy sample pages produce usable table context or logged failure.

Dependencies:

- 3.1.

### 3.3 Parse Quality Scoring

Deliverables:

- `parser_report.csv`.
- Flags for low-text, garbled, OCR-needed, table-failed pages.

Acceptance:

- Low-quality pages are discoverable by filename/page.

Dependencies:

- 3.1, 3.2.

### 3.4 OCR / Vision Fallback Plan

Deliverables:

- Fallback rules for OCR or Gemini page vision.
- Logged fallback outputs.

Acceptance:

- Low-text pages can be reprocessed or marked unresolved.

Dependencies:

- 3.3.

## 4. Chunking And Section Detection

### 4.1 Chunk Generation

Deliverables:

- Page chunks, heading-bounded chunks, sliding windows, brand windows, table row chunks, criteria-list chunks.

Acceptance:

- Every chunk has canonical ids, page, section id when available, text hash, and source type.

Dependencies:

- 3.1, 3.2.

### 4.2 Semantic Section Classification

Deliverables:

- Section prototypes.
- Section scores: rule, layout, semantic, continuation, entity.
- Section labels and confidence.

Acceptance:

- Standard and non-standard headings are classified.
- Low-confidence labels are flagged.

Dependencies:

- 4.1, embeddings config.

### 4.3 Continuation Linking

Deliverables:

- `section_continues_to` candidate links.
- Multi-page criteria grouping.

Acceptance:

- Criteria spanning pages stay connected.

Dependencies:

- 4.2.

## 5. NER And Entity Linking

### 5.1 Deterministic Entity Tagging

Deliverables:

- Rule/regex matcher for dictionary aliases, ages, durations, quantities, TB, phototherapy, specialists, and requirement signals.

Acceptance:

- Entities store canonical id where available, exact surface text, page/span, source layer, and confidence.

Dependencies:

- 2.5, 4.1.

### 5.2 GLiNER / Flexible Entity Tagging

Deliverables:

- Flexible NER outputs for therapies, tests, specialists, clinical-response language, and requirement phrases.

Acceptance:

- Model-suggested entities are marked separately from deterministic entities.

Dependencies:

- 5.1.

### 5.3 Agentic NER For Ambiguous Chunks

Deliverables:

- Selective prompt/schema for ambiguous chunk labeling.
- Output marked `model_suggested`.

Acceptance:

- Invoked only when rules/GLiNER disagree or section scope is unclear.

Dependencies:

- 5.1, 5.2.

## 6. Evidence Graph Construction

### 6.1 Graph Node Creation

Deliverables:

- Per-document nodes for document, page, section, chunk, table, table row, evidence span, and entity mentions.

Acceptance:

- Every node has id, type, filename, provenance, and confidence when relevant.

Dependencies:

- 3, 4, 5.

### 6.2 Graph Edge Creation

Deliverables:

- Structural edges, NER mention edges, alias edges, proximity edges, table/section links, continuation links.

Acceptance:

- Edges are document-local.
- Edge confidence and provenance are stored.

Dependencies:

- 6.1.

### 6.3 Graph Storage

Deliverables:

- `evidence_nodes_{doc_id}.jsonl`.
- `evidence_edges_{doc_id}.jsonl`.

Acceptance:

- A graph can be loaded for one filename and traversed without touching other PDFs.

Dependencies:

- 6.2.

## 7. Retrieval And Evidence Maps

### 7.1 Graph Traversal Retrieval

Deliverables:

- `graph_traverse` tool.
- Parameter-family traversal patterns.

Acceptance:

- Given `(filename, brand)`, traversal returns connected candidate evidence paths.

Dependencies:

- 6.3.

### 7.2 Hybrid Retrieval

Deliverables:

- Exact, entity-filtered, and dense retrieval with strict filename filtering.
- Optional reranking.

Acceptance:

- No extraction query can retrieve evidence from another filename.

Dependencies:

- 4.1, 5.1, embeddings.

### 7.3 Candidate Dedupe And Fusion

Deliverables:

- Canonical-id based dedupe.
- Near-duplicate and parent-child merge logic.
- Provenance/route merging.

Acceptance:

- Same evidence found by graph and dense retrieval appears once with multiple routes.

Dependencies:

- 7.1, 7.2.

### 7.4 Evidence Map Construction

Deliverables:

- Parameter-family evidence maps with required slots, coverage status, continuation links, and conflicts.

Acceptance:

- Long fields can cite multiple connected evidence spans.

Dependencies:

- 7.3.

### 7.5 Retrieval Coverage Validator

Deliverables:

- Pre-LLM coverage checks for brand anchor, criteria section, table context, continuation pages, and parameter slots.

Acceptance:

- Missing evidence triggers more retrieval before extraction.

Dependencies:

- 7.4.

## 8. Evidence Packet And Tool Interfaces

### 8.1 Evidence Packet Builder

Deliverables:

- Structured packet for target row/parameter family.
- Includes snippets, tables, entities, graph paths, scope hints, rules, and prior warnings.

Acceptance:

- Packet is compact, page-cited, and model-ready.

Dependencies:

- 7.4.

### 8.2 Tool Interface Catalog Implementation

Deliverables:

- `graph_traverse`, `hybrid_search`, `get_chunk`, `get_section`, `get_table_context`, `get_page_window`, `find_entity`, `check_quote`, `get_fact_graph_row`, `list_open_questions`.

Acceptance:

- Tools are read-only.
- Tool calls are logged.

Dependencies:

- 6, 7, 12.

## 9. Structured Extraction

### 9.1 Prompt Templates

Deliverables:

- Eligibility prompt.
- Restrictions prompt.
- Authorization prompt.
- All-fields easy-row prompt.

Acceptance:

- Prompts require evidence-only answers and structured JSON.

Dependencies:

- 1.2, 8.1.

### 9.2 Gemini Flash-Lite Extraction

Deliverables:

- First-pass structured extraction outputs.
- Raw model output log.

Acceptance:

- Valid JSON for representative easy rows.

Dependencies:

- 9.1.

### 9.3 Candidate Atomic Fact Extraction

Deliverables:

- Candidate atomic facts from model output.
- Fact candidates linked to evidence span ids.

Acceptance:

- Facts are smaller than fields and reusable.

Dependencies:

- 9.2.

## 10. Validation And Repair

### 10.1 Deterministic Validators

Deliverables:

- Retrieval coverage, graph path, schema, evidence, scope, logic, normalization, and cross-field validators.

Acceptance:

- Validators return structured pass/fail/warning results.

Dependencies:

- 7.5, 9.3.

### 10.2 Repair Flow

Deliverables:

- JSON repair.
- Retrieve-more flow.
- Affected-field rerun flow.

Acceptance:

- Failures route to a clear next action.

Dependencies:

- 10.1.

### 10.3 LLM Validator / Critic

Deliverables:

- Critic prompt/schema.
- Tool-enabled missing evidence and contradiction checks.
- `llm_validator_report.jsonl`.

Acceptance:

- Critic recommends actions but does not overwrite final values.

Dependencies:

- 8.2, 10.1.

### 10.4 Gemini Flash Adjudication

Deliverables:

- Disputed-field adjudication prompt.
- Adjudication log.

Acceptance:

- Only disputed evidence is sent.
- Output cites decisive evidence.

Dependencies:

- 10.2, 10.3.

## 11. Fact Graph And Field Derivation

### 11.1 Validate Atomic Facts

Deliverables:

- Validated atomic facts with status, confidence, and evidence links.

Acceptance:

- No raw NER fact is promoted.

Dependencies:

- 10.1.

### 11.2 Derive Field Values

Deliverables:

- Field values derived from validated facts.
- Field-to-fact and field-to-evidence links.

Acceptance:

- Every populated field links to supporting facts/evidence.

Dependencies:

- 11.1.

### 11.3 Fact Graph Storage

Deliverables:

- `fact_nodes.jsonl`.
- `fact_edges.jsonl`.

Acceptance:

- Facts are keyed by `(filename, brand, indication, field/fact)`.

Dependencies:

- 11.2.

## 12. Access Score

### 12.1 Score Feature Extraction

Deliverables:

- Score features from derived field values and validated facts.

Acceptance:

- Feature table explains every penalty.

Dependencies:

- 11.2.

### 12.2 Deterministic Score Formula

Deliverables:

- Start-at-100 penalty-based formula.
- `score_breakdown.csv`.

Acceptance:

- Score is clamped 0-100.
- `100` is reachable for no meaningful restrictions.

Dependencies:

- 12.1.

### 12.3 Score Sensitivity Checks

Deliverables:

- Flags for fields that materially affect score tier.

Acceptance:

- Low-confidence score-driving fields trigger validation/adjudication.

Dependencies:

- 12.2.

## 13. Routing And Orchestration

### 13.1 Routing Record

Deliverables:

- Routing records with parse quality, dictionary confidence, section confidence, graph path strength, retrieval coverage, extraction confidence, validator status, conflict count, and score sensitivity.

Acceptance:

- Every escalation has a recorded reason.

Dependencies:

- 3-12.

### 13.2 Per-Row Orchestrator

Deliverables:

- End-to-end row runner from target row to validated facts and fields.

Acceptance:

- One selected row can be processed fully with audit outputs.

Dependencies:

- 13.1.

### 13.3 Full Dataset Runner

Deliverables:

- Batch runner for all submission rows.

Acceptance:

- All 79 rows produce final values or explicit unresolved flags.

Dependencies:

- 13.2.

## 14. Output And Audit

### 14.1 Result CSV Export

Deliverables:

- `result.csv` with exact workbook column order.

Acceptance:

- Row count and columns match `Submissions`.

Dependencies:

- 13.3.

### 14.2 Audit Outputs

Deliverables:

- `audit_rows.jsonl`.
- `retrieval_debug.jsonl`.
- `model_outputs.jsonl`.
- `validation_report.csv`.
- `llm_validator_report.jsonl`.
- `score_breakdown.csv`.

Acceptance:

- Any field in `result.csv` can be traced to facts and evidence.

Dependencies:

- 14.1.

## 15. Evaluation And Ablation

### 15.1 Automated Sanity Suite

Deliverables:

- Checks for row count, missing required values, invalid enums, impossible scores, quote failures, cross-file leakage.

Acceptance:

- Suite passes before submission artifact generation.

Dependencies:

- 14.2.

### 15.2 Ablation Runs

Deliverables:

- Direct Gemini baseline on short sample.
- Hybrid retrieval only.
- Graph-guided retrieval.
- Graph + hybrid + validators.
- LLM critic/adjudication impact.

Acceptance:

- Ablation notes identify which components improve recall/accuracy/confidence.

Dependencies:

- 13.3.

### 15.3 Optional Human Result Review

Deliverables:

- Review list of low-confidence rows after pipeline run.

Acceptance:

- Not required for pipeline construction.
- Used only for final quality checks if time allows.

Dependencies:

- 14.2.

## 16. Final Notebook / Submission Packaging

### 16.1 Reproducible Notebook

Deliverables:

- Notebook showing ingestion, extraction, validation, scoring, and export.

Acceptance:

- Notebook can regenerate `result.csv` from inputs and config.

Dependencies:

- 14.1.

### 16.2 Submission Bundle

Deliverables:

- `result.csv`.
- Notebook/codebase.
- Optional audit summaries.
- Zip archive.

Acceptance:

- Bundle matches hackathon deliverable requirements.

Dependencies:

- 16.1.

## Build Order Summary

Recommended sequence:

1. Project setup.
2. Workbook ingestion.
3. PDF parsing.
4. Automatic dictionary construction.
5. Chunking and semantic section detection.
6. Deterministic NER/rules.
7. Evidence graph.
8. Graph/hybrid retrieval.
9. Evidence packets.
10. Flash-Lite extraction.
11. Deterministic validators.
12. Fact graph and field derivation.
13. Access Score.
14. LLM critic/adjudication.
15. Batch orchestration.
16. Audit/export/submission.

## First Milestone

Goal:

Process one representative row end to end.

Minimum path:

1. Read workbook target row.
2. Parse that PDF.
3. Build basic dictionary aliases.
4. Chunk and section-label pages.
5. Create document-local evidence graph.
6. Retrieve graph/hybrid evidence.
7. Build evidence packet.
8. Extract with Gemini Flash-Lite.
9. Validate.
10. Derive fields and score.
11. Export one-row result and audit.

Acceptance:

- One row has traceable evidence for each populated field.
- Failures are explicit and routed, not silent.

