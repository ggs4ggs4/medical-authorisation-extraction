# PA Policy Extraction System Design

Date: 2026-05-30

## 1. Purpose

Build a reproducible system that reads payer Prior Authorization policy PDFs and produces `result.csv` with one row per `(Filename, Brand)` from the workbook submission template.

The system must extract:

1. `Filename`
2. `Brand`
3. `Age`
4. `Step Therapy Requirements Documented in Policy`
5. `Number of Steps through Brands`
6. `Number of Steps through Generic`
7. `Step through-Phototherapy`
8. `TB Test required`
9. `Quantity Limits`
10. `Specialist Types`
11. `Initial Authorization Duration(in-months)`
12. `Reauthorization Duration(in-months)`
13. `Reauthorization Required`
14. `Reauthorization Requirements Documented in Policy`
15. `Access Score`

The design goal is not to make a small LLM read whole PDFs and guess. The goal is to surround a cheap/small Gemini or Llama model with strong ingestion, NER, retrieval, validation, and scoring so the generative step receives narrow, evidence-rich context.

## 2. System Type

Recommended system type:

Graph-guided, evidence-bound RAG extraction pipeline with NER-assisted ingestion, deterministic validation, selective agentic adjudication, and formula-based scoring.

Core idea:

1. Parse every document into text, tables, pages, sections, and layout-aware chunks.
2. Run NER/rules during ingestion so each page/chunk is tagged with brands, generics, therapies, tests, ages, durations, specialists, and requirement signals.
3. Build a safe evidence graph from parser structure, NER entities, sections, chunks, tables, and evidence spans.
4. Use graph traversal as the main way to assemble candidate evidence for each target `(Filename, Brand)` row.
5. Supplement graph traversal with keyword, entity-filtered, dense, and optional visual retrieval.
6. Use Gemini Flash-Lite or local Llama to interpret those packets into structured JSON.
7. Validate every extracted value against evidence and business rules.
8. Store only validated extracted facts into a separate fact graph.
9. Escalate only hard or conflicting cases.
10. Compute `Access Score` deterministically from extracted fields.

This is the best fit because the dataset contains both short policies and large compendiums. One observed PDF has `441` pages, while the relevant psoriasis biologic section appears much later in the document. Scope control is therefore more important than raw LLM context length.

## 3. Current Dataset Facts

Observed locally:

- `70` PDF policy documents.
- PDF length range: `2` to `441` pages.
- Median PDF length: about `11` pages.
- Largest documents are compendiums, not single-drug policies.
- Workbook: `PA_Business_Rules.xlsx`.
- Workbook sheets: `Business Rules`, `Reference`, `Submissions`.
- `Submissions` has `79` target rows and `15` output columns.
- `Submissions` already provides `Filename` and `Brand`; extraction fields are blank.
- Brands are broader than the original problem statement. The observed submission list includes `15` unique brands, not only TREMFYA and STELARA.

Key implication:

Do not assume only TREMFYA/STELARA. Build aliases dynamically from the submission sheet and enrich them with generic names.

## 4. Model Constraints And Roles

LLM constraint:

- Use only Gemini or Llama for generative reasoning/extraction.
- Supporting NER, classification, parsing, OCR, retrieval, and validation can use open-source/self-hostable models or libraries.

Recommended LLM roles:

- Primary extraction: `gemini-2.5-flash-lite`
- Hard-case adjudication: `gemini-2.5-flash`
- Local fallback/experiment: `Llama-3.1-8B-Instruct`
- Smaller local fallback: `Llama-3.2-3B-Instruct`

Do not rely on Gemini Pro as the main system. The expected gain does not justify the cost/constraint profile when retrieval can narrow context.

Supporting model/library roles:

- PDF text/layout/table parsing: Docling and PyMuPDF.
- OCR fallback: Tesseract.
- Rule-based entity matching: spaCy EntityRuler/SpanRuler.
- Flexible zero-shot NER: GLiNER.
- Drug dictionary normalization: RxNorm as the single external dictionary source.
- Dense retrieval: `sentence-transformers/all-MiniLM-L6-v2`.
- Optional reranking: BGE reranker family or similar small cross-encoder.
- Optional visual retrieval fallback: ColPali/ColQwen-style page retrieval or Gemini page vision for difficult tables/scans.

Reference sources:

- Gemini pricing: https://ai.google.dev/gemini-api/docs/pricing
- Gemini document processing: https://ai.google.dev/gemini-api/docs/document-processing
- Gemini structured output: https://ai.google.dev/gemini-api/docs/structured-output
- Gemini Files API: https://ai.google.dev/gemini-api/docs/files
- Llama 3.2 3B Instruct: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
- Llama 3.1 8B Instruct: https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct
- Docling: https://docling.site/about/
- PyMuPDF: https://pymupdf.readthedocs.io/
- Tesseract: https://tesseract-ocr.github.io/tessdoc/
- GLiNER: https://github.com/urchade/GLiNER
- RxNorm: https://www.nlm.nih.gov/research/umls/rxnorm/
- spaCy rule matching: https://spacy.io/usage/rule-based-matching
- MiniLM embeddings: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

## 5. Design Principles

Use evidence before generation:

- Every final value should be traceable to a page and evidence span.
- The LLM should only see evidence packets, not arbitrary full documents, except in controlled fallbacks.

Use NER during ingestion:

- NER is not the final extractor.
- NER tags chunks so retrieval can find the right evidence and the LLM can understand what each phrase represents.

Prefer deterministic logic where possible:

- Age normalization, duration normalization, yes/no checks, entity aliases, and Access Score should be deterministic.
- LLMs should handle interpretation, especially OR/AND logic and natural-language policy scope.

Treat scope as first-class:

- Brand-specific criteria beat class-wide criteria.
- Generic-name criteria can apply to brand if alias mapping is clear.
- Class-wide criteria apply only when the target brand is included in the class section.
- Other indications should not be borrowed for PsO unless the policy explicitly applies criteria across indications.

Separate evidence from facts:

- The evidence graph can be built during ingestion from parser output, NER, rules, layout, and table structure.
- The fact graph should only contain validated facts after extraction, evidence checks, and business-rule validation.
- NER-created edges are retrieval hints until validated. They are not final policy facts.

Keep outputs auditable:

- Store final values, evidence pages, raw model outputs, validator warnings, and confidence.

Manual labor policy:

- No manual work should be required to build the pipeline.
- The pipeline can use automatic dictionary expansion, LLM-assisted alias adjudication, and validator-driven retries.
- Manual review is allowed only after the pipeline runs, for optional result validation or competition-quality spot checks.
- Any artifact required by the pipeline should be produced from workbook data, PDFs, external dictionaries, or model-assisted evidence review.

## 6. High-Level Architecture

Pipeline stages:

1. Workbook ingestion.
2. PDF parsing and page/table extraction.
3. Chunking and section detection.
4. Dictionary expansion and NER/rule enrichment during ingestion.
5. Evidence graph construction.
6. Graph-guided evidence traversal.
7. Hybrid retrieval supplement and dedupe.
8. Evidence packet construction.
9. Structured extraction with Gemini/Llama.
10. Deterministic validation and repair.
11. LLM validator/critic for missing evidence and unresolved conflicts.
12. Hard-case adjudication.
13. Validated fact graph update.
14. Deterministic Access Score.
15. CSV export and audit outputs.

Recommended mainline:

`PDFs + workbook -> parser -> chunk/section detection -> dictionary + NER/rules -> evidence graph -> graph traversal + hybrid retrieval -> deduped evidence packets -> Gemini Flash-Lite extraction -> deterministic validators -> LLM validator when needed -> selective Flash adjudication -> fact graph -> scoring -> result.csv`

Authoritative dependency order:

Use this as the source of truth for implementation sequencing. Section numbers and WBS numbering are organizational only.

1. `workbook_ingestion` -> required for targets, schema, and rules.
2. `pdf_parsing` -> required for page text, tables, and raw structure.
3. `section_chunk_detection` -> required before chunk-level NER and section-aware retrieval.
4. `dictionary_bootstrap` -> workbook brands + RxNorm can start early.
5. `dictionary_pdf_enrichment` -> depends on parsed text/tables and improves aliases.
6. `ner_rule_tagging` -> depends on chunks/sections + dictionary.
7. `evidence_graph_construction` -> depends on parser structure + entities + sections/chunks.
8. `retrieval_indexing` -> depends on chunks/entities and should enforce filename scoping.
9. `graph_guided_retrieval_and_packeting` -> depends on evidence graph + indexes.
10. `llm_extraction` -> depends on evidence packets.
11. `deterministic_validation` -> depends on extraction + evidence paths.
12. `llm_validator_and_repair` -> only for medium/hard routed failures.
13. `adjudication` -> only for unresolved conflicts after repair.
14. `fact_graph_commit` -> only validated/adjudicated facts.
15. `access_score` -> depends on committed validated fields/facts.
16. `csv_export` -> depends on final validated fields + score.

Dependency guardrail:

- `fact_graph_commit` must never happen before deterministic validation and conflict handling.
- `access_score` must never run on unresolved disputed fields.

## 6A. Routing And Hardness Gates

Every hard-case branch should be triggered by measurable signals, not intuition.

The pipeline should compute a routing record for each `(filename, brand)` row and for each parameter family.

Routing levels:

- `easy`: proceed with normal graph-guided retrieval and Gemini Flash-Lite extraction.
- `medium`: use broader retrieval, parameter-family extraction, or LLM validator after extraction.
- `hard`: use additional graph traversal, LLM validator tools, field-specific re-extraction, or Gemini Flash adjudication.
- `manual_review_candidate`: only after automated repair/adjudication fails.

Routing record shape:

- `filename`
- `brand`
- `parameter_family`
- `parse_quality_score`
- `dictionary_confidence`
- `section_confidence`
- `graph_path_strength`
- `retrieval_coverage`
- `evidence_map_completeness`
- `extraction_confidence`
- `validator_status`
- `conflict_count`
- `score_sensitivity`
- `routing_decision`
- `recommended_next_action`

Parse quality gate:

- Easy when target pages have clean extracted text, readable tables, and no OCR warnings.
- Medium when text is usable but table/heading extraction is weak.
- Hard when relevant pages are low-text, garbled, image-heavy, or table extraction fails.
- Action for hard parse: OCR, page rendering, Gemini page vision fallback, or visual/table retrieval.

Dictionary/NER confidence gate:

- Easy when target brand/generic aliases resolve to high-confidence canonical concepts.
- Medium when brand appears only through a PDF-mined alias or biosimilar-like variant.
- Hard when target brand has no generic alias, conflicting aliases, or only low-confidence LLM-adjudicated aliases.
- Action for hard dictionary: RxNorm lookup, PDF alias mining, LLM dictionary adjudication, then rerun entity tagging.

Section confidence gate:

- Easy when section type has strong heading/rule/layout/semantic agreement.
- Medium when semantic score is high but heading is non-standard.
- Hard when rule, semantic, continuation, and entity signals disagree.
- Action for hard section: LLM section labeler on small context, then rerun graph traversal.

Graph path gate:

- Easy when evidence has a strong path from target brand/generic to section/table/span.
- Medium when the path is class-wide but clearly includes the target brand.
- Hard when the path relies only on weak proximity, missing table-to-criteria link, or ambiguous class membership.
- Action for hard graph path: expand traversal, fetch table context, fetch neighboring sections, or use LLM validator tools.

Retrieval coverage gate:

- Easy when required evidence slots are filled for the parameter family.
- Medium when one non-critical slot is missing but direct evidence exists.
- Hard when a required slot is missing, such as target brand anchor, criteria section, OR/AND context, table header, continuation page, or duration section.
- Action for hard coverage: retrieve more before extraction.

Evidence map completeness gate:

- Easy when each field has enough slot coverage to support extraction.
- Medium when long text is present but numeric derivation evidence is incomplete.
- Hard when the answer is spread across pages and continuation links are missing.
- Action for hard evidence map: build a larger field-specific packet, not a larger global top-K packet.

Extraction confidence gate:

- Easy when Flash-Lite returns valid JSON, cites evidence, and confidence is high.
- Medium when output is valid but confidence is medium or evidence is class-wide.
- Hard when JSON repair is needed, evidence quotes are missing, or the model marks ambiguity.
- Action for hard extraction: rerun affected field family with validator warnings or escalate to Gemini Flash.

Validator gate:

- Easy when retrieval, graph path, schema, evidence, scope, logic, normalization, and cross-field validators pass.
- Medium when only normalization or formatting repair is needed.
- Hard when scope, OR/AND logic, step count, duration assignment, or missing evidence validators fail.
- Action for hard validation: LLM validator/critic, retrieve more, re-extract affected fields, or adjudicate.

Conflict gate:

- Easy when all routes and validators agree.
- Medium when two evidence spans differ but scope priority resolves the conflict.
- Hard when brand-specific, generic-specific, and class-wide evidence conflict or initial/reauth durations are ambiguous.
- Action for hard conflict: Gemini Flash adjudication with only disputed evidence.

Score sensitivity gate:

- Easy when disputed fields do not materially affect Access Score.
- Medium when one low-confidence minor field affects score slightly.
- Hard when uncertain step therapy, phototherapy, coverage status, or authorization duration materially changes score tier.
- Action for hard score sensitivity: validate/re-extract score-driving fields before final score.

Recommended routing order:

1. Parse quality gate.
2. Dictionary/NER confidence gate.
3. Section confidence gate.
4. Graph path and retrieval coverage gates.
5. Evidence map completeness gate.
6. Extraction confidence gate.
7. Deterministic validator gate.
8. LLM validator/critic gate.
9. Conflict/adjudication gate.
10. Score sensitivity gate.

This makes hard-case handling deterministic and auditable. Each escalation should have a recorded reason and a next action.

## 7. Workbook Ingestion

Input:

- `PA_Business_Rules.xlsx`

Sheets:

- `Submissions`: source of required rows and final column order.
- `Business Rules`: parameter definitions and edge-case rules.
- `Reference`: examples and expected interpretation patterns.

Actions:

- Read `Filename` and `Brand` from `Submissions`.
- Treat `(Filename, Brand)` as the required target row key.
- Preserve exact output column order from `Submissions`.
- Convert `Business Rules` into a compact rules guide.
- Convert `Reference` into few-shot examples and validator calibration notes.
- Build a brand alias dictionary from target brands.

Brand alias shape:

- `brand`: canonical submission brand.
- `brand_aliases`: uppercase/lowercase/spaced variants.
- `generic_aliases`: drug ingredient names.
- `class_aliases`: biologic class or payer formulary category if known.
- `competitor_aliases`: other biologics used in step therapy.

Example aliases:

- `TREMFYA`: Tremfya, guselkumab.
- `STELARA`: Stelara, ustekinumab.
- `BIMZELX`: Bimzelx, bimekizumab.
- `SKYRIZI`: Skyrizi, risankizumab.
- `COSENTYX`: Cosentyx, secukinumab.
- `ENBREL`: Enbrel, etanercept.
- `OTEZLA`: Otezla, apremilast.
- `ILUMYA`: Ilumya, tildrakizumab.
- `SILIQ`: Siliq, brodalumab.
- `CIMZIA`: Cimzia, certolizumab.
- `REMICADE`: Remicade, infliximab.

Alias mapping is important because payer PDFs often mention generic names in criteria and brand names in tables.

Dictionary build method:

- Use the submission sheet as the source of canonical target brands.
- Use RxNorm as the single external drug dictionary source for brand/generic normalization and synonym expansion.
- Use automatic RxNorm lookups and PDF pattern mining instead of requiring a manual seed list.
- Use PDF pattern mining to discover local aliases, such as `Brand (generic)`, `generic (Brand)`, biosimilar suffixes, and table variants.
- Store all variants under one canonical concept instead of treating duplicates as separate entities.
- Use LLM-assisted dictionary adjudication only for uncertain aliases, with evidence and no final-field extraction.

Dictionary layers:

1. `submission_brand`: canonical target brands from the workbook.
2. `rxnorm`: external normalized drug names, ingredients, synonyms, and concept ids.
3. `pdf_mined`: aliases discovered inside the provided PDFs.
4. `derived_domain_terms`: high-confidence therapy/test/specialist terms mined from business rules, reference examples, and repeated PDF patterns.
5. `llm_adjudicated`: aliases accepted by an LLM critic after reviewing supporting evidence, still marked with provenance.

Zero-manual pipeline constraint:

- The pipeline should not require manually curated aliases or ontology entries.
- Manual review can be used after the pipeline for result validation, but not as a required build step.
- All dictionary expansion must come from workbook text, RxNorm, PDF-mined patterns, repeated evidence, or LLM-assisted adjudication with citations.

Automatic dictionary expansion process:

1. Start from target brands in `Submissions`.
2. Query RxNorm for each brand to retrieve normalized names, ingredients, related brand/generic names, and concept ids.
3. Parse PDFs and mine alias patterns such as `Brand (generic)`, `generic (Brand)`, `generic - suffix`, and table rows with `Drug Name`.
4. Mine repeated therapy/test/specialist terms from `Business Rules`, `Reference`, and high-frequency policy phrases.
5. Link mined terms to RxNorm concepts when possible.
6. Score alias candidates by source reliability, frequency, co-occurrence with target brand/generic, section type, and RxNorm match.
7. Auto-accept high-confidence aliases.
8. Send only medium/low-confidence candidates to an LLM dictionary adjudicator with evidence snippets.
9. Keep unresolved candidates as surface-form-only entities, not canonical aliases.

Alias confidence scoring:

- RxNorm exact brand/generic match: high.
- Submission brand exact match: high.
- PDF pattern `Brand (generic)` or `generic (Brand)` near target brand: high.
- Repeated co-occurrence in drug tables: medium to high.
- LLM-adjudicated with strong evidence: medium.
- One-off drug-like term with no RxNorm or pattern support: low.

LLM dictionary adjudicator:

- Input: candidate alias, canonical candidate, RxNorm candidates, supporting PDF snippets, source layer, and co-occurrence evidence.
- Output: accept_alias, reject_alias, competitor_or_step_drug, unresolved.
- Constraint: it cannot create final policy facts; it only normalizes dictionary candidates.
- Accepted aliases keep provenance and confidence.

Dictionary concept shape:

- `concept_id`: stable internal id, preferably linked to RxNorm id when available.
- `canonical_name`
- `concept_type`: brand_drug, generic_drug, therapy, biologic, systemic_therapy, topical_therapy.
- `aliases`
- `brand_names`
- `generic_names`
- `rxnorm_ids`
- `source_layers`
- `confidence`
- `notes`

Duplicate handling:

- Duplicates are acceptable as aliases, but not as separate canonical concepts when they refer to the same drug.
- Match by normalized string, RxNorm id, known brand/generic mapping, and PDF co-occurrence patterns.
- Preserve all aliases for recall.
- Use one canonical id for graph nodes and retrieval filters.
- Store source-specific names as aliases with provenance.

Search consistency rule:

- Query expansion uses all aliases.
- Graph nodes use canonical concept ids.
- Evidence spans keep the exact surface text from the PDF.
- Retrieval results report both canonical concept id and matched surface form.

Example:

- Canonical concept: `drug::ustekinumab`.
- Aliases: `ustekinumab`, `STELARA`, `Stelara`, `ustekinumab-aekn` if confirmed as relevant.
- Evidence span keeps exact text: `Stelara (ustekinumab)`.
- Graph node uses canonical id: `drug::ustekinumab`.

## 8. PDF Parsing

Purpose:

Convert each PDF into structured, searchable evidence records.

Recommended parsers:

- Docling for document structure, reading order, tables, and OCR-aware conversion.
- PyMuPDF for fast page text, page metadata, table extraction, and optional page rendering.

Per-document outputs:

- Document metadata: filename, page count, size, parse status.
- Page records: page number, raw text, normalized text, text length, headings, table text, parser confidence.
- Block records: page number, text, bounding region if available, reading order.
- Table records: page number, caption/nearby heading, cell grid when available, markdown-like text rendering.
- Quality records: low-text pages, garbled-text pages, pages needing OCR.

Text normalization:

- Normalize repeated whitespace.
- Preserve bullet/list boundaries where possible.
- Normalize common PDF extraction artifacts.
- Keep original page numbers and extracted page labels separate.
- Preserve symbols relevant to criteria, such as `>=`, dosage, units, and months.

OCR policy:

- Use OCR only when text extraction is weak.
- Trigger OCR for pages with very low text length, image-only pages, or obviously garbled text.
- Use Tesseract first.
- Use Gemini page/PDF vision only as a selective fallback for difficult table/scanned pages.

## 9. Chunking And Section Detection

Chunk types:

- Page chunk: full page text.
- Heading-bounded section chunk: text from a heading until the next heading.
- Sliding window chunk: 400-900 tokens with 80-150 token overlap.
- Brand window chunk: text around brand/generic mentions.
- Table row chunk: table row plus header, caption, and nearby surrounding text.
- Criteria list chunk: numbered/bulleted criteria preserved as a unit.

Chunk dimensions/settings:

- Default text chunk size: 400-900 tokens.
- Default overlap: 80-150 tokens.
- Brand window radius: around 250-500 words before and after direct brand/generic hit.
- Page expansion around direct hits: +/- 1 to 2 pages.
- Max evidence chunks per parameter family: about 8-12 before reranking.
- Max final chunks sent to LLM per parameter family: about 4-8, unless the row is a hard case.

Section detection signals:

- Headings such as `Approval Criteria`, `Coverage Criteria`, `Length of Authorization`, `Continuation`, `Reauthorization`, `Quantity Limits`, `Step Therapy`, `Targeted Immune Modulators`.
- Numbered criteria lists.
- Tables with drug names and indications.
- Page headers/footers that indicate policy title or drug class.
- Brand/generic mentions near indication columns.

Semantic section detection:

- Use keyword/layout rules as high-precision anchors.
- Add embedding-based classification for headings, page snippets, and candidate sections.
- Create prototype descriptions for each section type and embed them.
- Embed candidate heading plus nearby text, then compare to section prototypes.
- Use semantic scores to classify non-standard headings such as `Renewal Criteria`, `Continued Therapy`, `Authorization Period`, `Criteria for Use`, and `Recertification`.
- Combine semantic score with rule/layout score; do not rely on embeddings alone.

Section prototypes:

- `approval_criteria`: approval requirements, coverage criteria, medical necessity, criteria for use, prior authorization criteria.
- `initial_authorization`: initial request, first approval, initial therapy, initial authorization period, approval duration.
- `reauthorization`: continuation, renewal, recertification, continued therapy, positive clinical response.
- `quantity_limit`: quantity limit, QL, dose limit, units per fill, days supply, loading and maintenance dose.
- `step_therapy`: trial and failure, preferred product, non-preferred product, step requirement, prior therapy.
- `background`: disease background, FDA labeling, clinical studies, references, safety information.

Section classification score:

- `rule_score`: exact/fuzzy heading and keyword matches.
- `layout_score`: heading-like position, font/line shape if available, list/table boundary.
- `semantic_score`: embedding similarity to section prototypes.
- `continuation_score`: whether the page/list continues from a previous section.
- `entity_score`: whether entities match expected section type, such as duration entities in authorization sections.

Fallback:

- If scores disagree or confidence is low, use an LLM/agentic section labeler on the small page/heading context.
- LLM section labeling should produce a label plus evidence, not final extracted values.

Compendium handling:

- A brand may appear only in a table, while the actual requirements appear on following pages.
- If a table page includes the target brand in a relevant class or indication, include nearby approval criteria pages even if the brand is not repeated.
- Keep table pages connected to following criteria pages using a section id.

## 10. NER And Rule Enrichment During Ingestion

NER should run during ingestion/indexing, before retrieval and LLM extraction.

Purpose:

- Improve keyword/entity search.
- Add semantic labels to chunks.
- Help the LLM understand whether a phrase is a brand, generic drug, step therapy, test, duration, or specialist.
- Enable validators to check extracted values against tagged evidence.

Recommended NER stack:

- spaCy EntityRuler/SpanRuler for exact aliases and reliable patterns.
- Regex/rules for ages, durations, quantities, and yes/no signals.
- RxNorm-backed dictionary matcher for drug brand/generic aliases.
- Auto-mined domain dictionaries from workbook rules, reference examples, and repeated PDF phrases.
- GLiNER for flexible zero-shot extraction of policy entities.
- Agentic NER only for hard chunks where rules/GLiNER disagree, section scope is unclear, or the text contains dense step-therapy logic.

NER quality tiers:

- Tier 1, deterministic: workbook/RxNorm/PDF-mined drug aliases, auto-mined therapies, age patterns, duration patterns, quantity patterns.
- Tier 2, flexible model: GLiNER spans for therapies, tests, specialists, clinical response language, and section labels.
- Tier 3, agentic NER: Gemini/Llama labels entities and relationships only inside a small ambiguous chunk, with evidence quotes required.

Agentic NER role:

- It can add candidate labels and relationship hints.
- It should not create final facts.
- It is useful when a page has a complex table, multiple indications, or criteria that continue across pages.
- It should be invoked selectively because it costs calls and can hallucinate relationships.

Entity types:

- `brand_drug`
- `generic_drug`
- `competitor_brand`
- `biologic_therapy`
- `non_biologic_therapy`
- `generic_or_systemic_step`
- `topical_therapy`
- `phototherapy`
- `tb_test`
- `specialist_type`
- `age_eligibility`
- `authorization_duration`
- `quantity_limit`
- `step_requirement_signal`
- `failure_or_contraindication_signal`
- `reauthorization_signal`
- `clinical_response_requirement`
- `indication`
- `policy_section_heading`

Requirement signals:

- `must try`
- `trial and failure`
- `failed`
- `inadequate response`
- `contraindication`
- `intolerance`
- `preferred product`
- `non-preferred`
- `step therapy`
- `documentation`
- `positive clinical response`
- `renewal`
- `continuation`
- `reauthorization`

Per-chunk metadata shape:

- `filename`
- `page`
- `section_id`
- `heading`
- `chunk_type`
- `chunk_text`
- `brand_mentions`
- `generic_mentions`
- `competitor_mentions`
- `indication_mentions`
- `therapy_entities`
- `test_entities`
- `age_entities`
- `duration_entities`
- `quantity_entities`
- `specialist_entities`
- `requirement_signals`
- `section_type`
- `scope_hint`
- `parser_quality`
- `table_context`
- `graph_node_ids`
- `graph_edge_hints`

Section type values:

- `approval_criteria`
- `coverage_criteria`
- `step_therapy`
- `quantity_limit`
- `initial_authorization`
- `reauthorization`
- `continuation`
- `background`
- `references`
- `formulary_table`
- `unknown`

Scope hint values:

- `brand_specific`
- `generic_specific`
- `class_wide_includes_brand`
- `class_wide_unknown_brand`
- `general_policy`
- `other_brand`
- `other_indication`
- `unknown`

Why NER helps:

- Retrieval can search for "target brand + age entity + approval criteria" instead of plain text keywords.
- The LLM receives evidence with labels already attached.
- Validators can reject outputs when the required entity type is absent from evidence.
- Step-count logic can separate biologic/brand steps from generic/systemic steps.

NER limitation:

NER identifies candidates; it does not decide mandatory vs optional, OR/AND grouping, or final step counts by itself.

Graph implication:

- NER creates evidence graph nodes such as `Brand`, `GenericDrug`, `Therapy`, `Duration`, `Test`, `Specialist`, `Indication`, and `EvidenceSpan`.
- Drug and therapy entity nodes should use canonical dictionary concept ids when available.
- Exact surface forms from PDFs should remain attached to evidence spans.
- NER also creates weak edges such as `mentioned_in`, `near`, `same_section_as`, and `candidate_requirement_signal`.
- Strong edges such as `requires_step`, `has_authorization_duration`, and `supports_field` should be added only after extraction and validation.

NER and graph quality controls:

- Use canonical concept ids for known dictionary entities.
- Keep exact PDF surface text separately from canonical labels.
- Keep unknown terms as surface-form-only entities until linked with enough evidence.
- Never overwrite a surface form with a guessed canonical label.
- Every entity node stores `source_layer`, `confidence`, `matched_pattern`, and `evidence_span_id`.
- Every graph edge stores provenance and confidence.
- Use a constrained entity type set; do not let models invent arbitrary new labels.
- LLM/agentic NER can propose labels, but proposed labels remain `model_suggested` until validated.
- Low-confidence aliases do not become query-expansion aliases automatically.
- Query expansion should use high/medium confidence aliases only.
- Low-confidence entities can still be searched as exact surface text inside the same document.
- Entity matching should be case-normalized but surface-preserving.
- Drug aliases should be linked through RxNorm or strong PDF pattern evidence when possible.
- Therapy/test/specialist terms should be linked by repeated evidence, business-rule/reference text, or stable rule patterns.

Bad graph prevention:

- Do not create separate canonical nodes for simple casing/plural variants.
- Do not merge two entities only because their embeddings are similar.
- Do not create final fact edges from NER proximity alone.
- Do not treat a competitor drug mention as a target-brand criterion.
- Do not let global alias expansion cross filename boundaries during extraction.
- Do not use one-off unknown terms for broad query expansion.

Entity resolution order:

1. Exact canonical id match.
2. Exact alias match from workbook/RxNorm/high-confidence PDF pattern.
3. Normalized string match with compatible entity type.
4. Strong co-occurrence pattern such as `Brand (generic)`.
5. LLM dictionary adjudication with evidence.
6. Surface-form-only fallback.

Supplemental information policy:

- No extra external medical dictionary is required beyond RxNorm for the first build.
- Business Rules, Reference examples, and the PDFs themselves supply the domain vocabulary for requirements, steps, tests, specialists, and authorization terms.
- If recall is weak after evaluation, the next supplement should be automated term mining from the PDF corpus, not manual ontology expansion.
- UMLS/MeSH can be considered later only if RxNorm plus corpus mining fails on disease/therapy normalization, but they should not be required for the pipeline.

## 11. Retrieval Design

Use graph-guided retrieval as the backbone, then supplement it with hybrid retrieval.

Why graph first:

- The extraction problem depends on relationships: brand to generic, generic to table row, table row to class section, class section to criteria pages, criteria page to requirement.
- Ranked search alone can find similar text but may not know whether a page applies to the target brand and indication.
- Graph traversal can build evidence packets from connected policy structure instead of isolated chunks.

Evidence graph retrieval layers:

1. Start from target `Brand` node.
2. Traverse to `GenericDrug` aliases.
3. Traverse to pages, sections, chunks, and table rows that mention the brand or generic.
4. Traverse from table rows to parent sections and neighboring criteria sections.
5. Traverse from target sections to entities relevant to the requested parameter family.
6. Traverse to evidence spans and page records.
7. Score paths by scope strength, section type, entity match, and proximity.

Graph path examples:

- Age: `Brand -> GenericDrug -> TableRow -> Indication(PsO) -> AgeEligibility -> EvidenceSpan`.
- Step therapy: `Brand -> Section(class_wide_includes_brand) -> RequirementSignal -> Therapy -> EvidenceSpan`.
- Reauthorization: `Brand -> Section -> ReauthorizationSignal -> Duration/ClinicalResponseRequirement -> EvidenceSpan`.
- Quantity: `Brand -> TableRow -> QuantityLimit -> EvidenceSpan`.

Path scoring dimensions:

- Scope strength: brand-specific > generic-specific > class-wide-includes-brand > general policy > unclear.
- Section type: approval/coverage/authorization sections score higher than background/references.
- Parameter match: age entities for age, duration entities for authorization, therapy entities for step therapy.
- Proximity: same row/sentence/list item > same section > neighboring page.
- Parser quality: cleaner extracted text scores higher.
- Table linkage: table row with matching headers/caption scores higher than loose page text.

Hybrid retrieval supplement:

- Use exact keyword search when graph traversal is too narrow.
- Use entity-filtered retrieval when the graph has entities but missing edges.
- Use dense retrieval for paraphrases and clinical-response language.
- Use visual/page fallback for table-heavy, low-text, or OCR-problem pages.
- Merge all candidates into one deduped evidence set before the LLM call.

Retrieval layers:

1. Graph traversal over evidence graph.
2. Exact alias search.
3. Keyword/BM25-style search.
4. Entity-filtered search using NER metadata.
5. Dense retrieval using MiniLM embeddings.
6. Optional cross-encoder reranking.
7. Optional visual/page fallback for tables or scans.

Embedding settings:

- Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embedding dimension: 384.
- Index size is small enough for in-memory search.
- FAISS/Qdrant is optional, not required for 70 PDFs.
- Use one global vector index with strict `filename` metadata filters, or per-document vector shards.
- Never run unfiltered global vector retrieval for field extraction.
- If global search is used for debugging or alias discovery, retrieved evidence must be re-filtered to the target filename before extraction.

Vector index scoping options:

- Option A: one vector index with metadata filters: `filename`, `page`, `section_id`, `chunk_id`, `brand_mentions`, `entity_types`.
- Option B: per-document vector shards loaded/queryable by filename.
- Option C: hybrid: global index for management, per-document candidate filtering before reranking.

Recommended:

- Use one index if tooling is easier, but enforce filename filter at query time.
- For simplicity and safety, per-document in-memory shards are also acceptable because the dataset is small.

Candidate retrieval settings:

- Start with graph paths that reach target brand/generic and requested parameter family.
- Add top 20-40 supplemental chunks per parameter family from keyword/entity/dense search.
- Rerank to top 8-12 combined candidates.
- Send top 4-8 to the extraction LLM.
- Always include direct brand/generic hit pages and nearby pages.
- Always include table headers/captions when table rows are used.

Dedupe and merge rules:

- Deduplicate by `(filename, page, section_id, normalized_text_hash)`.
- Merge metadata when the same chunk is found by multiple routes.
- Keep all retrieval reasons: graph path, keyword hit, entity match, dense match, table link.
- Prefer higher-scope evidence when text overlaps.
- Keep at least one table representation and one nearby prose representation when both exist.
- Do not discard low-ranked chunks that contain direct target brand/generic mentions.

Cross-referencing rules:

- Every page, section, chunk, table, table row, entity, and evidence span needs a stable canonical id.
- All retrieval systems must return canonical ids, not only raw text.
- Graph traversal, keyword search, entity-filtered search, dense retrieval, and visual/table retrieval should all point back to the same canonical objects.
- If a retrieval route creates a new snippet, map it back to the nearest canonical chunk/span before it enters the evidence packet.
- Store retrieval provenance as a list, not a single label. One chunk may be found by graph path, keyword hit, entity match, and dense similarity at the same time.

Canonical id shapes:

- `doc_id`: normalized filename.
- `page_id`: `doc_id + page_number`.
- `section_id`: `doc_id + start_page + heading_hash + section_index`.
- `chunk_id`: `section_id + chunk_index + normalized_text_hash`.
- `table_id`: `page_id + table_index`.
- `table_row_id`: `table_id + row_index + row_hash`.
- `entity_id`: canonical entity key when known, otherwise text/type/context hash.
- `span_id`: `chunk_id + character_start + character_end + span_hash`.

Candidate fusion shape:

- `canonical_id`
- `candidate_type`: page, section, chunk, table_row, evidence_span.
- `text`
- `page`
- `section_id`
- `scope_hint`
- `entities`
- `retrieval_routes`: graph, keyword, entity, dense, table, visual.
- `route_scores`
- `graph_paths`
- `dense_score`
- `keyword_hits`
- `entity_hits`
- `final_score`
- `kept_reason`

Dedupe levels:

- Exact duplicate: same canonical id. Merge provenance and scores.
- Near duplicate: high text overlap on same page/section. Keep one canonical representative and attach alternate ids.
- Parent-child duplicate: page/section/chunk/table row all contain same evidence. Prefer the smallest complete unit, but keep parent context as metadata.
- Table/prose duplicate: table row and prose say the same thing. Keep both only if the table gives structured values and prose gives interpretation.
- Cross-page continuation: do not dedupe away continuation pages. Link them as a sequence.

Final score should combine:

- graph path score
- scope strength
- parameter relevance
- keyword/entity hits
- dense score
- parser quality
- source granularity
- route agreement

Route agreement is valuable: a candidate found by graph traversal, exact alias search, and dense retrieval is usually more trustworthy than a candidate found by only one weak route.

## 11A. Long And Multi-Place Evidence Handling

Some answers are not located in one clean chunk. Step therapy, quantity limits, and reauthorization requirements can be spread across a table, a class-wide criteria section, a continuation section, and a notes page.

Use evidence maps, not only ranked chunks.

Evidence map per target row:

- `target`: filename, brand, generic aliases, indication.
- `scope_anchor`: strongest brand/generic/table/class section connection.
- `parameter_family`: eligibility, restrictions, authorization.
- `required_slots`: field-specific evidence slots.
- `candidate_spans`: deduped spans/chunks/pages.
- `coverage_status`: complete, partial, missing, conflicting.
- `continuation_links`: pages/sections that should be read together.
- `conflicts`: competing values or scopes.

Slot examples:

- Age: eligibility table row, approval criteria age sentence.
- Step therapy: requirement intro, prior therapy list, failure/intolerance clause, duration clause, preferred product clause.
- Brand step count: biologic/preferred product requirement, OR/AND grouping evidence.
- Generic step count: generic/systemic therapy list, OR/AND grouping evidence.
- Phototherapy: phototherapy mention plus mandatory/optional context.
- Quantity limits: drug-specific table row, strength/form header, loading/maintenance distinction.
- Initial authorization: duration sentence and section heading.
- Reauthorization: continuation heading, duration sentence, clinical response criteria.

Long-result assembly:

1. Retrieve broadly into an evidence map.
2. Cluster candidates by section, page sequence, table, and parameter slot.
3. Deduplicate within each cluster.
4. Preserve ordered context for criteria lists that continue across pages.
5. Select a compact packet per parameter family, not a single global top K.
6. Ask the model to extract from the packet and cite which slots support each field.

Packet budgeting:

- For simple fields, send the smallest complete evidence unit.
- For step therapy, send the requirement intro, the full relevant criteria list, and the target brand/class scope anchor.
- For quantity, send table header, target row, footnotes, and nearby prose.
- For reauthorization, send continuation heading plus all continuation criteria until the next unrelated heading.
- Keep page order inside each section cluster so the model can understand continuation.

Handling spread-out answers:

- If evidence is split across multiple places, the final field may cite multiple spans.
- Long text fields should concatenate only the relevant policy language, not every retrieved snippet.
- Numeric/count fields should cite the spans used for counting and the OR/AND evidence.
- If one field needs evidence from table plus prose, both should be cited.

Conflict handling:

- If two candidate sections give different values, prefer brand-specific over generic-specific over class-wide over general policy.
- Prefer approval criteria over background/reference sections.
- Prefer newer/effective policy section if the document contains history.
- If initial and reauthorization durations conflict, use section heading and surrounding terms to assign them.
- If conflict remains, escalate only the conflicting field with both evidence sets.

This avoids the common failure where ranked retrieval returns the "best" single snippet, while the true answer requires three connected snippets.

Parameter-specific retrieval:

- Age: age entities, `adult`, `years`, `older`, pediatric terms, indication table rows.
- Step therapy: requirement signals, `step therapy`, `trial`, `failed`, `inadequate response`, `contraindication`, `preferred`, `non-preferred`.
- Brand steps: competitor brand entities, biologic therapy entities, preferred product language.
- Generic steps: methotrexate, cyclosporine, acitretin, topical corticosteroids, DMARDs, systemic therapy.
- Phototherapy: phototherapy, UVB, PUVA, light therapy.
- TB: tuberculosis, TB, latent TB, tuberculin, IGRA, screening, negative test.
- Quantity: quantity limit, QL, dose, vial, syringe, pen, per month, per days supply.
- Specialist: dermatologist, rheumatologist, gastroenterologist, allergist, immunologist, specialist.
- Initial authorization: initial, approved for, length of authorization, duration, months.
- Reauthorization: continuation, renewal, reauthorization, recertification, positive clinical response.

Candidate page expansion:

- Direct brand/generic hit page.
- Plus 1-2 surrounding pages.
- Section continuation pages until the next unrelated heading.
- Linked table page plus following criteria pages.

Retrieval success target:

- For each silver-labeled row, candidate evidence should include the true evidence page for each field.
- For graph traversal, at least one path should connect the target brand/generic to the evidence section or table.
- If evidence recall is poor, improve parsing/chunking/retrieval before changing prompts.

## 12. Evidence Packet Shape

Each LLM call receives an evidence packet, not the whole PDF.

Packet fields:

- Target filename.
- Target brand.
- Target indication assumption: Plaque Psoriasis/PsO unless evidence says otherwise.
- Brand and generic aliases.
- Relevant business rules for requested fields.
- Graph paths that explain why each snippet was selected.
- Retrieved snippets with page numbers.
- Table snippets with headers.
- NER entities per snippet.
- Scope hints per snippet.
- Deterministic candidate values, if available.
- Validator concerns from previous attempts, if retrying.

Snippet shape:

- `page`
- `heading`
- `section_type`
- `scope_hint`
- `text`
- `entities`
- `graph_path`
- `graph_path_score`
- `retrieval_reason`
- `parser_quality`

Graph path shape:

- `start_node`: target brand or generic.
- `path`: ordered node/edge sequence from target to evidence span.
- `scope_strength`: brand-specific, generic-specific, class-wide-includes-brand, general, unclear.
- `parameter_relevance`: age, step, quantity, specialist, TB, authorization, reauthorization.
- `supporting_edges`: graph traversal, keyword hit, entity match, dense match, table link.

Design rule:

The evidence packet should be small enough that a cheap LLM can reason carefully, but rich enough that it does not need outside knowledge.

## 13. Extraction Model Strategy

Primary model:

- `gemini-2.5-flash-lite`

Use for:

- First-pass structured extraction.
- Most rows after retrieval.
- JSON output with evidence citations.

Escalation model:

- `gemini-2.5-flash`

Use for:

- Rows with validator failure.
- Conflicting outputs.
- Long OR/AND step therapy logic.
- Ambiguous compendium sections.

Local fallback:

- `Llama-3.1-8B-Instruct`, preferably quantized if needed.

Use for:

- Offline reproduction.
- Additional self-consistency pass.
- Quota fallback.
- Experiments against Gemini output.

Avoid:

- Asking any model to fill final fields without evidence.
- Asking the model to compute the final Access Score freely.
- Sending entire 400+ page PDFs except as a controlled fallback experiment.

## 14. Prompt Strategy

Prompt type:

Constrained structured extraction prompt.

Core instruction:

- Use only supplied evidence.
- Do not use outside clinical knowledge.
- Return `not_found` when evidence is absent.
- Preserve exact policy language for long text fields.
- Cite page numbers and short evidence quotes.
- Mark whether criteria are mandatory or optional.
- Resolve brand/indication scope explicitly.

Prompt sections:

1. Task.
2. Target row.
3. Relevant business rules.
4. Brand/generic aliases.
5. Output schema.
6. Evidence snippets.
7. Extraction cautions.

Extraction granularity:

- Easy row: one call for all fields.
- Hard row: split into parameter families.

Parameter families:

- Eligibility: age, TB test, specialist types.
- Restrictions: step therapy text, brand steps, generic steps, phototherapy, quantity limits.
- Authorization: initial duration, reauthorization duration, reauthorization required, reauthorization requirements.

Few-shot examples:

- Use short examples from the workbook `Reference` sheet.
- Include only examples relevant to the parameter family.
- Include tricky examples for phototherapy under OR conditions and step count logic.

## 15. Internal Extraction Output Shape

Do not ask the LLM for a flat CSV row first. Ask for an internal structured record with evidence.

Per-field shape:

- `value`
- `evidence_page`
- `evidence_quote`
- `scope`
- `confidence`
- `flags`
- `notes`

Allowed confidence:

- `high`
- `medium`
- `low`

Allowed scope:

- `brand_specific`
- `generic_specific`
- `class_wide_includes_brand`
- `general_policy`
- `unclear`

Useful flags:

- `or_condition`
- `and_condition`
- `table_value`
- `ambiguous_scope`
- `other_indication_risk`
- `background_text_risk`
- `conflict`
- `not_found`

Final CSV flattening:

- Use only final normalized `value` fields.
- Keep evidence, confidence, and flags in audit files.

## 16. Field Extraction Rules

### Age

Look for:

- `18 years of age or older`
- `>=18`
- `adult`
- `6 years and older`
- indication-specific age tables

Normalize:

- `18 years of age or older` -> `>=18`
- `6 years and older` -> `>=6`
- `adult patients` -> `>=18` only when policy context clearly means adult eligibility.

Use PsO/Plaque Psoriasis age when the table has multiple indications.

### Step Therapy Requirements Documented In Policy

Extract the relevant full policy language.

Include:

- Required prior therapies.
- Failure, inadequate response, contraindication, or intolerance language.
- Required duration of previous therapy.
- Preferred product step clauses.
- Brand-specific or class-wide clauses that apply to the target brand.

Exclude:

- Other indication criteria unless explicitly applicable.
- Background clinical discussion.
- Non-mandatory alternatives that do not apply.

### Number Of Steps Through Brands

Count mandatory branded/biologic/preferred product steps before the target drug.

Rules:

- One required preferred biologic counts as `1`.
- Trial of one from a list of preferred biologics counts as `1`, not the list length.
- Sequential required branded steps count separately.
- Do not count the target drug itself as a step.
- Do not count generic/systemic therapies here.

### Number Of Steps Through Generic

Count mandatory non-biologic, generic, topical, or systemic steps.

Examples:

- Methotrexate required -> `1`.
- Methotrexate and cyclosporine both required -> `2`.
- Trial of one of methotrexate, cyclosporine, or acitretin -> `1`.
- Topical corticosteroid plus another topical agent -> likely `2`, pending calibration with business rules.

### Step through-Phototherapy

Output `Yes` only if phototherapy is mandatory.

Output `No` if:

- Phototherapy is one option in an OR group.
- Phototherapy appears in background but not approval criteria.
- Phototherapy appears as history but not a required step.

This field needs strong OR/AND validation.

### TB Test Required

Look for:

- TB test required before initiation.
- Negative TB test.
- Latent TB screening.
- Tuberculin skin test.
- IGRA.

Prefer approval criteria over background safety warnings.

### Quantity Limits

Extract the relevant quantity limit language.

Include:

- Dose-specific limits.
- Loading and maintenance limits.
- Strength/form-specific rows.
- Units per days supply or month.

Preserve table rows when tables are the evidence source.

### Specialist Types

Look for:

- Dermatologist.
- Rheumatologist.
- Gastroenterologist.
- Allergist/immunologist.
- Specialist in condition.
- Prescribed by or in consultation with language.

Normalize to concise specialist names separated by semicolons.

### Initial Authorization Duration

Look for:

- Initial approval duration.
- Length of authorization.
- Approved for X months.
- Up to X months.

Normalize:

- `6 months` -> `6`
- `12 months` -> `12`
- `1 year` -> `12`

### Reauthorization Duration

Look for:

- Continuation authorization.
- Renewal duration.
- Reauthorization duration.
- Recertification length.

Do not copy initial duration into reauthorization unless wording supports it.

### Reauthorization Required

Usually `Yes` when:

- Continuation criteria exist.
- Reauthorization duration exists.
- Renewal/reauthorization/recertification language appears.

Usually `No` when:

- Policy explicitly says no reauthorization is required.

### Reauthorization Requirements Documented In Policy

Extract continuation criteria such as:

- Positive clinical response.
- Improvement in signs/symptoms.
- Reduced body surface area.
- Improved PASI.
- Continued diagnosis.
- No unacceptable toxicity.
- Adherence or compliance.

Preserve meaningful wording because this field is likely evaluated with fuzzy comparison.

## 17. Validation System

Validation is mandatory. Structured JSON alone does not guarantee semantic correctness.

Validator groups:

- Retrieval coverage validation.
- Graph path validation.
- Schema validation.
- Evidence validation.
- Scope validation.
- Logic validation.
- Normalization validation.
- Cross-field validation.
- LLM validator/critic.

Retrieval coverage validation:

- Runs before the LLM call.
- Evidence packet has a target brand or generic anchor.
- Evidence packet has at least one approval/coverage/criteria section when extracting policy requirements.
- Evidence packet has parameter-specific evidence for the requested family.
- Table evidence includes table header, target row, and relevant footnotes or nearby prose.
- Multi-page criteria include continuation pages until the next unrelated heading.
- If coverage is partial or missing, trigger more retrieval before extraction.

Graph path validation:

- Runs before and after extraction.
- Each evidence snippet has a valid path from target brand/generic to page, section, chunk, table row, or span.
- The path must stay inside the target filename's document-local evidence graph.
- Path scope is not based only on weak proximity when a stronger table/section/alias path is required.
- Class-wide paths must prove that the target brand is included in that class section.
- Table-to-criteria paths must link the target table row to the continuing approval criteria section.
- NER-created weak edges cannot be treated as final facts without validation.
- If graph path is weak but hybrid search found strong text evidence, keep the snippet but mark `weak_graph_path`.

Schema validation:

- All required fields present.
- Yes/no fields use allowed values.
- Step counts are non-negative integers.
- Month fields are integer months, blank, or `not_found`.
- Age uses normalized format such as `>=18`, `>=6`, or `not_found`.

Evidence validation:

- Every non-empty extracted value has a page reference.
- Evidence quote appears in retrieved text or is a close substring.
- Evidence is from the correct filename.
- Evidence contains a relevant entity or requirement signal.
- Long text fields cite all major supporting spans, not only one convenient sentence.
- Numeric/count fields cite the spans used for counting and the OR/AND context.

Scope validation:

- Reject other-brand evidence unless it appears as a required competitor step.
- Reject other-indication evidence unless wording says it applies across indications.
- Reject background/FDA-label text when approval criteria are required.
- Accept class-wide criteria only when target brand is included in the class section.

Logic validation:

- Phototherapy `Yes` requires mandatory evidence.
- Brand step count must not count all alternatives in an OR list.
- Generic step count must not include biologic brands.
- Reauthorization requirement should align with reauthorization duration/criteria.
- Initial and reauthorization durations should not be swapped.

Normalization validation:

- `1 year` and `one year` normalize to `12`.
- `six months` normalizes to `6`.
- `18 years of age or older` normalizes to `>=18`.
- Specialist names use canonical labels such as `Dermatologist` and `Rheumatologist`.
- Quantity limits preserve dose form, units, and days/month supply.

Cross-field validation:

- If step therapy text contains a mandatory generic/systemic therapy, generic step count should not be `0`.
- If step therapy text contains a mandatory branded/biologic step, brand step count should not be `0`.
- If reauthorization requirements are populated, `Reauthorization Required` should usually be `Yes`.
- If reauthorization duration exists, `Reauthorization Required` should usually be `Yes`.
- If Access Score is high despite multiple restrictions, flag the score.
- If a field is populated from weak scope evidence, final confidence cannot be `high`.

LLM validator/critic:

- Runs after deterministic validators, not before.
- Reviews the proposed extracted row, evidence packet, graph paths, and validator warnings.
- Checks whether any required field appears under-supported, contradicted, or likely missing evidence.
- Can call read-only retrieval tools against the evidence graph, fact graph, keyword index, dense index, and stored chunks.
- Must return structured validation findings, not directly overwrite final values.
- Can request additional evidence or recommend field-level re-extraction.
- Should be used for hard rows, low-confidence rows, or rows where the Access Score is sensitive to a disputed field.

LLM validator tool access:

- `graph_traverse`: start from brand, generic, section, or entity and return connected nodes/paths.
- `hybrid_search`: keyword, entity, and dense retrieval over chunks.
- `get_chunk`: fetch canonical chunk text by `chunk_id`.
- `get_section`: fetch full section text and neighboring sections.
- `get_table_context`: fetch table header, target row, footnotes, and nearby prose.
- `get_page_window`: fetch page plus surrounding pages.
- `find_entity`: find entity mentions and aliases in a document.
- `check_quote`: verify whether a proposed evidence quote exists in retrieved text.
- `get_fact_graph_row`: fetch already validated facts for the target row, if any.

LLM validator input:

- Target filename, brand, indication assumption, and aliases.
- Proposed extracted values.
- Evidence packet with snippets, graph paths, and scope hints.
- Deterministic validator results.
- Business-rule summary.
- Allowed tool list and strict instruction to use only retrieved evidence.

LLM validator output:

- `status`: pass, needs_more_evidence, contradiction_found, reextract_field, manual_review.
- `field_findings`: one finding per questionable field.
- `missing_evidence`: fields or slots that need more retrieval.
- `contradictions`: conflicting evidence with page, section, or span ids.
- `tool_calls_made`: retrieval actions taken.
- `recommended_actions`: retrieve_more, rerun_extractor, adjudicate, accept, manual_review.
- `final_notes`: concise explanation.

Example LLM validator prompt shape:

```text
You are validating a proposed extraction for one PA policy row.
Do not create final values. Your job is to find missing evidence, weak scope, contradictions, or fields that should be re-extracted.

Target:
Filename: 66156-4274314.pdf
Brand: STELARA
Indication: Plaque Psoriasis / PsO
Aliases: STELARA, ustekinumab

Proposed extraction:
- Age: >=18, evidence page 376
- Step Therapy Requirements: topical corticosteroid AND one other topical agent..., evidence page 379
- Number of Steps through Generic: 2, evidence page 379
- Step through-Phototherapy: No, evidence page 379
- Initial Authorization Duration: 12, evidence page 374
- Reauthorization Required: not_found

Validator warnings:
- Reauthorization duration missing.
- Target brand appears in a table; criteria continue on later pages.
- Step therapy evidence is class-wide.

Available tools:
- graph_traverse
- hybrid_search
- get_section
- get_table_context
- check_quote

Question:
Is the proposed row sufficiently supported? If not, identify missing evidence and call tools to locate it.
Return structured findings only.
```

Example LLM validator finding:

```json
{
  "status": "needs_more_evidence",
  "field_findings": [
    {
      "field": "Reauthorization Required",
      "issue": "missing_evidence",
      "reason": "Initial authorization duration was found, but no continuation or reauthorization section was included in the packet.",
      "recommended_action": "retrieve_more",
      "suggested_tool_query": "graph_traverse from STELARA/ustekinumab to continuation or reauthorization sections in same class-wide section"
    }
  ],
  "tool_calls_made": [
    {
      "tool": "graph_traverse",
      "query": "Brand STELARA -> class section -> continuation/reauthorization signals",
      "result_summary": "Found continuation criteria on page 380 connected to Targeted Immune Modulators section."
    }
  ],
  "recommended_actions": ["rerun_extractor_for_reauthorization_fields"]
}
```

LLM validator guardrails:

- It can ask for more evidence, but cannot finalize unsupported values.
- It must cite retrieved page, section, or span ids for every concern.
- It should not downgrade a deterministic validator failure to pass unless it finds stronger evidence.
- It should not use clinical knowledge outside the retrieved evidence.
- It should be capped to a small number of tool calls per row to control cost.

Repair flow:

1. If JSON is invalid, request format repair only.
2. If evidence is missing, retrieve more evidence before retrying.
3. If logic fails, retry with validator error and same evidence.
4. If deterministic validators pass but confidence is low, run the LLM validator/critic.
5. If the LLM validator finds missing evidence, retrieve more evidence and rerun only affected fields.
6. If two extractors disagree, send only disputed evidence to adjudication.
7. If still unresolved, mark low confidence for manual spot check.

## 18. Hard-Case Agentic Layer

Do not run a full agentic process for every row. Use it only when confidence is low.

Hard-case triggers:

- Large compendium document.
- Brand appears only in a table.
- Multiple indications on same pages.
- Step therapy OR/AND ambiguity.
- LLM output conflicts with rules/NER.
- Missing evidence for a non-empty value.
- Conflicting durations.

Agent roles:

- Locator: find likely pages/sections.
- Scope checker: decide whether evidence applies to target brand/indication.
- Parameter extractor: extract values from evidence.
- Step logic interpreter: resolve mandatory vs optional and count steps.
- Validator: check evidence and business rules.
- Adjudicator: choose final value when outputs disagree.

Guardrail:

Agents should exchange structured evidence and field candidates, not broad summaries.

## 19. Graph Backbone Design

Use two related graphs:

1. Evidence graph: built during ingestion from parser output, NER, rules, layout, tables, chunks, and evidence spans.
2. Fact graph: built only after extraction and validation from approved final facts.

This separation is important. NER is good at finding entities and candidate relationships, but it is not reliable enough to decide final policy facts such as mandatory steps, OR/AND logic, or authorization type.

Graph scoping:

- Evidence graphs should be document-local.
- A graph traversal for `(filename, brand)` should not leave that filename's evidence graph.
- This prevents evidence from one payer policy from leaking into another payer policy.
- Brand aliases and business rules can be global registries, but alias mentions inside a PDF become local evidence nodes.
- Drug nodes should reference global canonical dictionary concept ids while remaining document-local evidence nodes.
- The fact graph can be global because every fact is keyed by `(filename, brand, indication, field)`.

Recommended storage shape:

- Per-document evidence graph: nodes and edges scoped to one PDF.
- Global alias registry: canonical brand, generic, class, and competitor mappings.
- Global business-rule registry: parameter definitions, normalization rules, scoring rules.
- Global fact graph: validated facts across all documents, always keyed by filename and brand.

Example:

- Global alias: `STELARA -> ustekinumab`.
- Local evidence node: `66156-4274314.pdf::entity::ustekinumab::page376`.
- Validated fact: `(66156-4274314.pdf, STELARA, PsO, Age) -> >=18`, supported by local evidence span ids.
- Canonical concept link: local evidence node references `drug::ustekinumab` or RxNorm id when available.

### Evidence Graph

Purpose:

- Drive factual retrieval through traversal.
- Preserve document structure.
- Connect brands/generics to sections, pages, tables, chunks, and evidence spans.
- Make scope visible before the LLM sees evidence.
- Keep NER outputs useful without trusting them as final facts.

Evidence graph node types:

- `Document`
- `Page`
- `Section`
- `Chunk`
- `Table`
- `TableRow`
- `EvidenceSpan`
- `Brand`
- `GenericDrug`
- `CompetitorBrand`
- `Indication`
- `Therapy`
- `Test`
- `Specialist`
- `AgeExpression`
- `DurationExpression`
- `QuantityExpression`
- `RequirementSignal`
- `PolicyHeading`

Evidence graph edge types:

- `document_has_page`
- `page_has_section`
- `section_has_chunk`
- `section_has_table`
- `table_has_row`
- `chunk_has_span`
- `span_mentions_entity`
- `brand_has_generic_alias`
- `brand_same_class_as`
- `entity_near_entity`
- `entity_in_same_sentence`
- `entity_in_same_list_item`
- `entity_in_same_table_row`
- `section_continues_to`
- `table_row_belongs_to_section`
- `candidate_scope_for_brand`
- `candidate_scope_for_indication`
- `candidate_requirement_signal`

Evidence graph edge confidence:

- `deterministic`: alias/rule/parser-derived edge.
- `model_suggested`: GLiNER or agentic NER edge.
- `layout_inferred`: section/table/page adjacency edge.
- `weak`: proximity-only edge.

Evidence graph storage:

- A graph database is optional.
- For this dataset size, adjacency lists or JSONL edge tables are enough.
- Suggested files: per-document `evidence_nodes_{doc_id}.jsonl`, `evidence_edges_{doc_id}.jsonl`, and optional global rollups for audit.
- Each edge should store source, target, edge type, confidence, page, section id, and provenance.

### Fact Graph

Purpose:

- Store only validated extracted facts.
- Support final audit, explanation, and score computation.
- Avoid poisoning retrieval with unvalidated NER relationships.

Fact graph node types:

- `Brand`
- `GenericDrug`
- `Indication`
- `PolicyField`
- `Requirement`
- `StepRequirement`
- `Therapy`
- `TestRequirement`
- `SpecialistRequirement`
- `AgeRequirement`
- `AuthorizationDuration`
- `ReauthorizationRequirement`
- `QuantityLimit`
- `AccessScore`
- `EvidenceSpan`

Fact graph edge types:

- `brand_has_generic`
- `brand_has_policy_field`
- `field_supported_by_evidence`
- `requirement_applies_to_brand`
- `requirement_applies_to_indication`
- `requires_step`
- `step_is_brand_or_biologic`
- `step_is_generic_or_systemic`
- `step_is_phototherapy`
- `requirement_is_mandatory`
- `requirement_is_optional_alternative`
- `has_initial_authorization_duration`
- `has_reauthorization_duration`
- `has_quantity_limit`
- `has_specialist_requirement`
- `has_tb_requirement`
- `score_uses_feature`

Fact graph creation rule:

- Only validators or adjudicators can create fact graph edges.
- Raw NER does not create fact graph edges directly.
- Every fact graph field must link back to at least one evidence span.

### Fact Graph Build Process

Build the fact graph as a ledger, not as one large LLM-generated graph.

Per target row process:

1. Collect candidate evidence from graph traversal and hybrid retrieval.
2. Extract candidate atomic facts from the evidence packet.
3. Validate atomic facts against evidence, scope, section type, and business rules.
4. Derive field values from validated atomic facts.
5. Validate derived field values with cross-field checks.
6. Commit validated atomic facts, field values, and evidence links to the fact graph.

Atomic facts are intermediate objects. They are smaller than final CSV fields and can support multiple fields.

Atomic fact types:

- `age_requirement`
- `step_requirement`
- `tb_requirement`
- `quantity_limit`
- `specialist_requirement`
- `initial_authorization_duration`
- `reauthorization_duration`
- `reauthorization_requirement`
- `coverage_status`

Atomic fact shape:

- `fact_id`
- `filename`
- `brand`
- `indication`
- `fact_type`
- `value`
- `normalized_value`
- `scope`
- `requirement_mode`: mandatory, optional_alternative, unclear, not_applicable.
- `entity_refs`
- `evidence_span_ids`
- `validator_status`
- `confidence`

Field value shape:

- `field_id`
- `filename`
- `brand`
- `indication`
- `field_name`
- `value`
- `derived_from_fact_ids`
- `supporting_evidence_span_ids`
- `validator_status`
- `confidence`

Derivation examples:

- `Number of Steps through Generic` counts validated `step_requirement` facts where `therapy_type = generic_or_systemic` and `requirement_mode = mandatory`.
- `Number of Steps through Brands` counts validated `step_requirement` facts where `therapy_type = brand_or_biologic` and `requirement_mode = mandatory`.
- `Step through-Phototherapy` is `Yes` only if a validated `step_requirement` fact has `therapy = phototherapy` and `requirement_mode = mandatory`.
- `Reauthorization Required` is usually `Yes` if a validated `reauthorization_duration` or `reauthorization_requirement` fact exists.
- `Step Therapy Requirements Documented in Policy` is assembled from the evidence-backed step requirement facts in policy order.
- `Access Score` is derived from the final field values and score features.

Reusable facts:

- A single atomic fact can support multiple fields.
- Example: a mandatory methotrexate step can support the step therapy text, generic step count, and Access Score.
- Example: phototherapy appearing as an optional alternative can support the step therapy text, `Step through-Phototherapy = No`, and Access Score.

Edge confidence:

- Confidence should be stored on edges as well as nodes.
- A fact may strongly support the long step therapy text but only moderately support a step count if OR/AND grouping is unclear.
- Use `supports_field(confidence=...)` edges between atomic facts and derived fields.

### Traversal Patterns

Use graph traversal to assemble candidate evidence packets.

Brand-to-section traversal:

- `Brand -> GenericDrug -> EvidenceSpan -> Chunk -> Section -> Page`

Table-to-criteria traversal:

- `Brand -> TableRow -> Table -> Section -> section_continues_to -> ApprovalCriteriaSection`

Class-wide criteria traversal:

- `Brand -> brand_same_class_as -> Section(class_wide) -> RequirementSignal -> EvidenceSpan`

Step therapy traversal:

- `Brand -> Section -> RequirementSignal -> Therapy -> EvidenceSpan`

Authorization traversal:

- `Brand -> Section -> DurationExpression -> EvidenceSpan`

Reauthorization traversal:

- `Brand -> Section -> ReauthorizationSignal -> DurationExpression/ClinicalResponseRequirement -> EvidenceSpan`

### Why This Helps

Graph traversal can answer retrieval questions that ranked search handles poorly:

- Which pages are connected to the target brand?
- Does this class-wide section include the target brand?
- Which criteria pages continue from the brand table?
- Is this therapy mention near a mandatory requirement signal?
- Is a duration located in an initial authorization section or a continuation section?

### Pushback And Guardrails

This can make the solution worse if overbuilt.

Guardrails:

- Keep the evidence graph lightweight.
- Do not require a graph database unless JSON/adjacency lists become painful.
- Do not trust NER edges as final facts.
- Do not replace keyword/dense search entirely.
- Measure graph traversal recall on the silver set.
- If graph traversal misses evidence, hybrid retrieval must still be able to rescue it.

## 19A. Tool Interface Catalog

These are read-only tools for agentic retrieval, LLM validation, and adjudication. They should return evidence and metadata, not final answers.

Tool design rules:

- Every tool returns canonical ids where possible.
- Every tool returns provenance: filename, page, section, chunk/span ids, retrieval route, and confidence.
- Tools should be read-only during validation and retrieval.
- Only validators/adjudicators can promote extracted values into the fact graph.
- Tool outputs should be compact enough to fit into evidence packets.
- Tool calls should be logged in `llm_validator_report.jsonl` or `retrieval_debug.jsonl`.

### `graph_traverse`

Purpose:

- Traverse the evidence graph from a starting node to connected evidence.

Inputs:

- `start_node`: brand, generic, section, entity, page, table row, or chunk id.
- `target_types`: desired node types such as EvidenceSpan, Section, TableRow, DurationExpression.
- `edge_filters`: allowed edge types.
- `max_depth`: default 3-5.
- `parameter_family`: age, step, quantity, specialist, TB, authorization, reauthorization.

Outputs:

- Ranked graph paths.
- Nodes and edges on each path.
- Scope strength.
- Edge confidence.
- Evidence snippets linked to terminal nodes.

Use for:

- Brand-to-section linking.
- Table-to-criteria continuation.
- Class-wide criteria verification.
- Missing evidence search.

### `hybrid_search`

Purpose:

- Search chunks using exact keywords, entity filters, and dense embeddings.

Inputs:

- `query_text`
- `filename`
- `brand`
- `parameter_family`
- `entity_filters`
- `section_type_filters`
- `top_k`

Outputs:

- Candidate chunks/spans with canonical ids.
- Keyword hits.
- Entity hits.
- Dense scores.
- Final fused score.

Use for:

- Recall backup when graph traversal is incomplete.
- Paraphrased criteria such as positive clinical response.
- Finding evidence not connected by current graph edges.

### `get_chunk`

Purpose:

- Fetch exact canonical chunk text.

Inputs:

- `chunk_id`

Outputs:

- Chunk text.
- Page, section, heading, entities, graph paths, parser quality.

Use for:

- Quote verification.
- Expanding a compact retrieval result.

### `get_section`

Purpose:

- Fetch full section text and optional neighboring sections.

Inputs:

- `section_id`
- `include_previous`
- `include_next`
- `max_pages`

Outputs:

- Ordered section text.
- Section heading.
- Pages covered.
- Chunks and entities.
- Continuation links.

Use for:

- Multi-page criteria.
- Authorization/reauthorization sections.
- Step therapy criteria lists.

### `get_table_context`

Purpose:

- Fetch table header, target row, footnotes, and nearby prose.

Inputs:

- `table_id` or `table_row_id`
- `brand_or_generic`
- `include_footnotes`
- `include_surrounding_text`

Outputs:

- Table title/caption.
- Header row.
- Matching target row(s).
- Footnotes.
- Nearby section text.

Use for:

- Quantity limits.
- Age/indication tables.
- Brand inclusion in class-wide policy sections.

### `get_page_window`

Purpose:

- Fetch a page plus surrounding pages.

Inputs:

- `filename`
- `page`
- `window_before`
- `window_after`

Outputs:

- Ordered page text.
- Headings.
- Tables.
- Entities.
- Continuation hints.

Use for:

- Compendium continuation.
- Criteria spanning page boundaries.
- Cases where section detection is weak.

### `find_entity`

Purpose:

- Find all mentions of an entity or alias in a document.

Inputs:

- `filename`
- `entity_text`
- `entity_type`
- `aliases`

Outputs:

- Mention spans.
- Pages.
- Sections.
- Nearby entities.
- Scope hints.

Use for:

- Brand/generic localization.
- Competitor step detection.
- Specialist/test/duration lookup.

### `check_quote`

Purpose:

- Verify whether a proposed quote or normalized evidence appears in source text.

Inputs:

- `quote`
- `filename`
- `candidate_ids`
- `fuzzy_match_threshold`

Outputs:

- Exact or fuzzy match status.
- Matching canonical span ids.
- Page/section ids.
- Mismatch reason if not found.

Use for:

- Evidence validation.
- Preventing hallucinated citations.

### `get_fact_graph_row`

Purpose:

- Fetch already validated facts for a target row.

Inputs:

- `filename`
- `brand`
- `indication`

Outputs:

- Validated fact graph nodes/edges.
- Supporting evidence spans.
- Current field values.
- Validator status.

Use for:

- Cross-field validation.
- Access Score explanation.
- Adjudication after partial re-extraction.

### `list_open_questions`

Purpose:

- Report unresolved low-confidence fields for a target row.

Inputs:

- `filename`
- `brand`

Outputs:

- Missing fields.
- Conflicting fields.
- Weak graph paths.
- Recommended next retrieval action.

Use for:

- LLM validator planning.
- Manual review queue.

Tool-call budget:

- Easy row: no LLM validator tools needed.
- Low-confidence row: 2-5 tool calls.
- Hard compendium row: up to 8-12 tool calls, then stop and mark manual review if unresolved.

## 20. Access Score Design

The submitted Access Score should be deterministic.

Reason:

- It must be reproducible.
- It should be explainable.
- LLM score generation is too unstable for final evaluation.

Score interpretation:

- `0`: no access or effectively impossible/uncovered.
- `25`: highly restricted access.
- `50`: parity with ordinary PA/FDA-label-like access.
- `75`: favorable/lightly restricted access.
- `100`: best access/no meaningful restrictions.

Starting formula:

- Start at `100`.
- Subtract restriction penalties.
- No coverage or drug excluded: set to `0`.
- Age more restrictive than expected PsO label/business baseline: subtract `10` to `25`.
- Mandatory branded/biologic step: subtract `10` for first, `5` for each additional.
- Mandatory generic/systemic step: subtract `6` for first, `3` for each additional.
- Mandatory phototherapy: subtract `8`.
- TB test required as a PA criterion: subtract `4`.
- Quantity limit present: subtract `4` to `10` depending severity.
- Specialist restriction: subtract `4`.
- Initial authorization under 6 months: subtract `8`.
- Initial authorization exactly 6 months: subtract `4`.
- Initial authorization 12 months or more: subtract `0`.
- Reauthorization under 6 months: subtract `6`.
- Reauthorization exactly 6 months: subtract `3`.
- Reauthorization 12 months or more: subtract `0`.
- Strict reauthorization requirements: subtract `4` to `10`.
- Routine reauthorization requiring only continued response: subtract `1` to `3`.
- No meaningful restrictions: keep `100`.

This makes `100` reachable when the validated facts show covered access with no meaningful restrictions.

Clamp:

- Minimum `0`.
- Maximum `100`.

Calibration:

- Use `Reference` examples.
- Use automated/silver rows and optional post-pipeline review to sanity-check tiers.
- Tune weights by simple grid search or deterministic scenario tests.
- Freeze scoring once extraction is stable.

Optional:

- Ask Gemini/Llama to explain the deterministic score for debugging only.
- Do not use LLM-generated score as the final submitted score.

## 21. Outputs

Final required output:

- `result.csv`

Internal audit outputs:

- `audit_rows.jsonl`: final values, evidence pages, confidence, flags, validator status.
- `retrieval_debug.jsonl`: retrieved chunks, retrieval reasons, scores, entity matches.
- `evidence_nodes_{doc_id}.jsonl`: per-document evidence graph nodes created during ingestion.
- `evidence_edges_{doc_id}.jsonl`: per-document evidence graph edges with provenance and confidence.
- `evidence_paths.jsonl`: graph traversal paths used to build evidence packets, keyed by filename and brand.
- `fact_nodes.jsonl`: validated fact graph nodes.
- `fact_edges.jsonl`: validated fact graph edges linked to evidence.
- `alias_registry.json`: global brand/generic/class/competitor mappings.
- `dictionary_concepts.jsonl`: canonical dictionary concepts, aliases, RxNorm ids, and provenance.
- `business_rules_registry.json`: global normalized business rules and scoring settings.
- `parser_report.csv`: page counts, parse quality, OCR usage.
- `model_outputs.jsonl`: raw Gemini/Llama structured responses.
- `validation_report.csv`: warnings, failures, repairs, escalation status.
- `llm_validator_report.jsonl`: LLM critic findings, tool calls, missing evidence, and recommended actions.
- `score_breakdown.csv`: Access Score feature penalties and final score.

These audit files are not necessarily submitted, but they make the notebook defensible and debugging much faster.

## 22. Validation And Evaluation Plan

Create a silver validation set before full production.

Suggested silver set:

- 3 short single-brand PDFs.
- 3 medium PDFs.
- 2 large compendiums.
- 2 multi-brand policies.
- 2 table-heavy or quantity-limit examples.
- 2 rows with phototherapy in OR conditions.

Manual labels:

- Label all 12 extracted fields.
- Include evidence page numbers.
- Assign rough Access Score tier.
- Keep labels practical, not perfect.

Metrics:

- Retrieval recall: true evidence page included in candidate set.
- Graph path recall: true evidence section reachable from target brand/generic.
- Graph path precision: top paths actually apply to the target brand and indication.
- Exact match: age, counts, yes/no, durations.
- Fuzzy match: step therapy text, quantity limits, reauthorization requirements.
- Evidence correctness: value supported by cited evidence.
- Scope correctness: evidence applies to target brand and indication.
- Access Score absolute error and tier accuracy.
- Operational: calls per row, tokens per row, rows escalated, parser failures.

Error taxonomy:

- `retrieval_miss`
- `wrong_brand_scope`
- `wrong_indication_scope`
- `background_not_criteria`
- `or_and_error`
- `counting_error`
- `duration_swap`
- `normalization_error`
- `format_error`
- `score_weight_error`

Use this taxonomy to decide what to improve. If retrieval misses evidence, prompts will not fix it.

## 23. Ablation Plan

Run on the silver set:

1. Direct Gemini PDF baseline for a few short PDFs.
2. PyMuPDF-only parsing plus Gemini extraction.
3. Docling/PyMuPDF hybrid parsing plus Gemini extraction.
4. Hybrid retrieval plus Gemini extraction.
5. Evidence graph traversal plus Gemini extraction.
6. Evidence graph traversal plus hybrid retrieval supplement.
7. Graph-guided retrieval plus validators.
8. Graph-guided retrieval plus NER/rule enrichment.
9. Local Llama extraction on the same evidence packets.
10. Gemini Flash-Lite first pass plus Gemini Flash adjudication.

Expected outcomes:

- Direct full-PDF Gemini may work on short PDFs but should drift on compendiums.
- Retrieval-narrowed Gemini should improve cost and scope accuracy.
- Graph-guided retrieval should improve brand/indication scope and table-to-criteria linking.
- NER/rules should improve retrieval recall and validator reliability.
- Validators should catch wrong-section, OR/AND, and duration-swap errors.
- Local Llama should work for simple fields and weaker for nuanced step therapy unless evidence is very tight.

## 24. Cost And Rate Strategy

Target usage:

- Easy rows: 1 Gemini Flash-Lite call.
- Hard rows: 2-4 calls across parameter families and adjudication.
- Full dataset target: fewer than 300-400 Gemini calls for 79 rows.

Cost controls:

- Do not send full PDFs by default.
- Reuse parsed/indexed evidence.
- Split hard rows by parameter family.
- Escalate only low-confidence fields, not entire rows.
- Cache evidence packets and model outputs.

## 25. Reproducibility Settings

Pin:

- Parser versions.
- NER/rule version.
- Embedding model.
- LLM model names.
- Prompt versions.
- Retrieval settings.
- Scoring weights.
- Business rules workbook version.

Store:

- Evidence packets sent to model.
- Raw model responses.
- Validator results.
- Repairs and adjudication decisions.
- Final flattened row.

This is essential because evaluation may question individual fields. The system should be able to show exactly which evidence produced each value.

## 26. Build Phases

### Phase 0: Baseline And Silver Set

Purpose:

Create a small truth set and understand failure modes.

Tasks:

- Select representative rows.
- Manually label fields and evidence pages.
- Run direct Gemini baseline on a few short PDFs.
- Record common failures.

Exit:

- Silver set exists.
- Failure taxonomy has real examples.

### Phase 1: Parser And Index

Purpose:

Build local evidence records and the first evidence graph.

Tasks:

- Parse all PDFs.
- Extract page text and tables.
- Generate parser quality report.
- Create chunks and section ids.
- Build alias dictionary and canonical dictionary concepts using workbook brands, RxNorm, PDF-mined aliases, auto-mined domain terms, and LLM dictionary adjudication for uncertain aliases.
- Create evidence graph nodes for documents, pages, sections, chunks, tables, rows, and initial entities.
- Create deterministic edges for document/page/section/chunk/table structure.
- Store evidence graph nodes and edges per document.
- Build vector embeddings with strict filename metadata or per-document shards.

Exit:

- Candidate graph paths and snippets can be printed for every target row.

### Phase 2: NER-Enriched Evidence Graph

Purpose:

Make the evidence graph entity-aware.

Tasks:

- Add spaCy rules and regex patterns.
- Add GLiNER for flexible entities.
- Tag chunks with metadata.
- Add NER-derived nodes and weak edges.
- Add agentic NER only for hard chunks.
- Add exact, entity-filtered, dense, and graph traversal retrieval.

Exit:

- Silver-set true evidence pages are reachable through graph paths or rescued by hybrid retrieval.

### Phase 3: Graph-Guided Evidence Retrieval And Structured Extraction

Purpose:

Build graph-guided evidence packets and extract evidence-bound JSON using Gemini Flash-Lite.

Tasks:

- Create parameter-family prompts.
- Use internal evidence schema.
- Include graph paths in evidence packets.
- Deduplicate graph, keyword, entity, and dense retrieval candidates.
- Save raw outputs.
- Flatten values only after validation.

Exit:

- Most simple fields are correct on the silver set.

### Phase 4: Validators And Adjudication

Purpose:

Prevent plausible but wrong answers.

Tasks:

- Add schema/evidence/scope/logic validators.
- Add retry flow.
- Add LLM validator/critic for low-confidence and missing-evidence cases.
- Add Gemini Flash adjudication for unresolved conflicts.
- Add post-adjudication fact graph commit rules.
- Add low-confidence manual review list.

Exit:

- Silent wrong answers are reduced.

### Phase 5: Full Run And Score Calibration

Purpose:

Generate final deliverables.

Tasks:

- Run all 79 rows.
- Run LLM validator/adjudication only where routed as medium or hard.
- Commit validated facts after adjudication.
- Compute deterministic Access Score.
- Produce audit files.
- Calibrate score weights.
- Export `result.csv`.

Exit:

- Complete CSV.
- Audit trail.
- Notebook narrative ready.

## 27. MVP, Strong Version, Stretch Version

MVP:

- PyMuPDF/Docling page extraction.
- Brand/generic aliases.
- Automatic dictionary construction from workbook brands, RxNorm, and PDF-mined aliases.
- Lightweight evidence graph for document/page/section/chunk/entity links.
- Basic graph traversal plus exact keyword retrieval.
- Gemini Flash-Lite structured extraction.
- Basic validators.
- Deterministic Access Score.

Strong version:

- NER-enriched ingestion.
- Evidence graph as retrieval backbone.
- Hybrid exact + entity + dense retrieval supplement.
- Candidate dedupe and graph path scoring.
- Table-aware evidence packets.
- Parameter-family prompts.
- Scope and logic validators.
- Validated fact graph.
- Flash adjudication for hard cases.
- Full audit outputs.

Stretch version:

- Visual page retrieval for table/scanned failures.
- Lightweight supervised page/parameter classifiers.
- Knowledge graph visualization.
- Evidence review dashboard.
- Local Llama fallback benchmark.

## 28. Final Recommended System

Use the strong version as the target:

- Docling + PyMuPDF for parsing.
- Tesseract for OCR fallback.
- spaCy/rules + GLiNER during ingestion.
- RxNorm-backed canonical drug dictionary plus workbook/PDF-mined/LLM-adjudicated aliases.
- Selective agentic NER for ambiguous chunks.
- Lightweight evidence graph as the retrieval backbone.
- Document-local evidence graphs to prevent cross-policy leakage.
- Graph traversal for brand/generic/section/table/evidence paths.
- Exact/entity/dense hybrid retrieval as supplemental recall with strict filename filtering.
- Dedupe and graph path scoring before LLM calls.
- Read-only retrieval/graph tool catalog for agentic retrieval and LLM validation.
- Gemini 2.5 Flash-Lite for first-pass extraction.
- Gemini 2.5 Flash for disputed hard cases.
- Llama 3.1 8B as local fallback/experiment.
- Deterministic validators for schema, evidence, scope, logic, and normalization.
- LLM validator/critic with read-only graph and retrieval tools for low-confidence rows.
- Validated fact graph for final facts and audit.
- Deterministic Access Score formula.
- Audit-first outputs.

The final narrative should be:

This system compensates for cheap/small LLM limitations by making document understanding evidence-first and graph-guided. NER and rules create a safe evidence graph, graph traversal narrows the policy to the right brand and indication, hybrid retrieval rescues missing evidence, Gemini/Llama interpret only the relevant packet, deterministic validators reject unsupported answers, an LLM critic searches for missing evidence in hard cases, validated facts are stored separately, and scoring is transparent and reproducible.
