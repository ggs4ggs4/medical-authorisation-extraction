from __future__ import annotations

import re
from typing import Any

from pa_policy_extraction.models import ExtractionResult, FieldValue
from pa_policy_extraction.utils.text import normalize_key, normalize_space

AGE_PAT = re.compile(r"(?:>=?\s*)?(\d{1,2})\s*(?:years?|yrs?)(?:\s*of age)?(?:\s*or older)?", re.IGNORECASE)
DURATION_PAT = re.compile(r"(\d{1,2})\s*(months?|mos?)|(?:one)\s+year", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;])\s+")

MANDATORY_SIGNALS = [
    "must",
    "required",
    "requirement",
    "shall",
    "trial and failure",
    "failed",
    "inadequate response",
    "contraindication",
    "intolerance",
]

OPTIONAL_SIGNALS = ["or", "may", "can", "either", "one of"]

GENERIC_STEP_HINTS = [
    "methotrexate",
    "cyclosporine",
    "acitretin",
    "topical",
    "systemic therapy",
    "dmard",
]

SPECIALIST_TYPES = [
    "dermatologist",
    "rheumatologist",
    "gastroenterologist",
    "allergist",
    "immunologist",
]

NOISE_MARKERS = [
    "references",
    "cpt code",
    "dosage and administration",
    "experimental, investigational, or unproven",
    "table: brands of targeted immune modulators",
    "source:",
    "aetna",
]


class HeuristicExtractor:
    def __init__(self, alias_registry: dict[str, Any]) -> None:
        self.alias_registry = alias_registry
        self.brand_aliases = alias_registry.get("brands", {})
        self.generic_by_brand = alias_registry.get("generic_by_brand", {})

    def extract_all_fields(
        self,
        filename: str,
        brand: str,
        indication: str,
        packets_by_family: dict[str, dict[str, Any]],
    ) -> ExtractionResult:
        text_by_family: dict[str, str] = {}
        snippets_by_family: dict[str, list[dict[str, Any]]] = {}
        for family, packet in packets_by_family.items():
            snippets = packet.get("snippets", [])
            snippets_by_family[family] = snippets
            text_by_family[family] = "\n".join([s.get("text", "") for s in snippets])

        fields: dict[str, FieldValue] = {}
        fields["Age"] = self._extract_age(snippets_by_family.get("age", []), text_by_family.get("age", ""))
        step_fields = self._extract_step_fields(
            brand=brand,
            snippets=snippets_by_family.get("step", []),
            text=text_by_family.get("step", ""),
        )
        fields.update(step_fields)
        fields["TB Test required"] = self._extract_tb(text_by_family.get("tb", ""), snippets_by_family.get("tb", []))
        fields["Quantity Limits"] = self._extract_quantity(
            text_by_family.get("quantity", ""),
            snippets_by_family.get("quantity", []),
        )
        fields["Specialist Types"] = self._extract_specialists(
            text_by_family.get("specialist", ""),
            snippets_by_family.get("specialist", []),
        )
        auth_fields = self._extract_authorization_fields(
            text_by_family.get("authorization", ""),
            snippets_by_family.get("authorization", []),
            text_by_family.get("reauthorization", ""),
            snippets_by_family.get("reauthorization", []),
        )
        fields.update(auth_fields)

        return ExtractionResult(
            filename=filename,
            brand=brand,
            indication=indication,
            fields=fields,
            model_name="heuristic_extractor_v1",
            raw_output={"packets_used": list(packets_by_family.keys())},
        )

    def _extract_age(self, snippets: list[dict[str, Any]], text: str) -> FieldValue:
        sentences = _clean_candidate_sentences(
            snippets=snippets,
            prefer_section_types={"approval_criteria", "coverage_criteria", "formulary_table", "unknown"},
            required_terms=["year", "older", "adult"],
            max_len=220,
        )
        ages: list[tuple[int, str, int]] = []
        for sentence, page in sentences:
            low = sentence.lower()
            if "weeks" in low or "weight" in low:
                continue
            for m in AGE_PAT.finditer(sentence):
                if not m.group(1):
                    continue
                age = int(m.group(1))
                ages.append((age, sentence, page))
        if ages:
            # Pick the most conservative explicit age found in criteria text.
            age, quote, page = sorted(ages, key=lambda x: x[0])[0]
            return FieldValue(
                field_name="Age",
                value=f">={age}",
                evidence_pages=[page],
                evidence_quotes=[quote[:250]],
                scope="brand_specific",
                confidence="high" if age in {6, 12, 18} else "medium",
            )
        if "adult" in text.lower():
            return FieldValue(
                field_name="Age",
                value=">=18",
                evidence_pages=_pages(snippets),
                evidence_quotes=["adult"],
                scope="brand_specific",
                confidence="medium",
            )
        return _not_found("Age")

    def _extract_step_fields(self, brand: str, snippets: list[dict[str, Any]], text: str) -> dict[str, FieldValue]:
        filtered = _clean_candidate_sentences(
            snippets=snippets,
            prefer_section_types={"step_therapy", "approval_criteria", "coverage_criteria", "formulary_table", "unknown"},
            required_terms=[
                "step therapy",
                "member has",
                "for treatment",
                "contraindication",
                "intolerance",
                "ineffective response",
                "preferred",
                "non-preferred",
                "one-month trial",
            ],
            max_len=420,
        )
        relevant = []
        evidence_pages = []
        for sentence, page in filtered:
            low = sentence.lower()
            if any(sig in low for sig in MANDATORY_SIGNALS + ["step therapy", "preferred", "non-preferred", "trial"]):
                relevant.append(sentence)
                evidence_pages.append(page)
        if not relevant:
            fallback = _clean_candidate_sentences(snippets=snippets, prefer_section_types={"step_therapy", "approval_criteria", "unknown"}, required_terms=["psoriasis", "for treatment"], max_len=240)
            relevant = [s for s, _ in fallback[:3]]
            evidence_pages = [p for _, p in fallback[:3]]

        relevant = _dedupe_sentences(relevant)[:6]
        step_text = "; ".join(relevant) if relevant else "not_found"
        if len(step_text) > 1800:
            step_text = step_text[:1800].rstrip() + "..."
        brand_count, generic_count = self._count_steps(brand, relevant)
        phototherapy_yes = self._phototherapy_required(relevant)
        flags = []
        if " and " in step_text.lower():
            flags.append("and_condition")
        if " or " in step_text.lower():
            flags.append("or_condition")

        return {
            "Step Therapy Requirements Documented in Policy": FieldValue(
                field_name="Step Therapy Requirements Documented in Policy",
                value=step_text if step_text else "not_found",
                evidence_pages=sorted(set(evidence_pages))[:8],
                evidence_quotes=relevant[:3],
                scope="class_wide_includes_brand" if relevant else "unclear",
                confidence="medium" if relevant else "low",
                flags=flags,
            ),
            "Number of Steps through Brands": FieldValue(
                field_name="Number of Steps through Brands",
                value=brand_count,
                evidence_pages=sorted(set(evidence_pages))[:8],
                evidence_quotes=relevant[:2],
                scope="class_wide_includes_brand",
                confidence="medium",
            ),
            "Number of Steps through Generic": FieldValue(
                field_name="Number of Steps through Generic",
                value=generic_count,
                evidence_pages=sorted(set(evidence_pages))[:8],
                evidence_quotes=relevant[:2],
                scope="class_wide_includes_brand",
                confidence="medium",
            ),
            "Step through-Phototherapy": FieldValue(
                field_name="Step through-Phototherapy",
                value="Yes" if phototherapy_yes else "No",
                evidence_pages=sorted(set(evidence_pages))[:8],
                evidence_quotes=[s for s in relevant if "phototherapy" in s.lower()][:2],
                scope="class_wide_includes_brand",
                confidence="medium",
            ),
        }

    def _extract_tb(self, text: str, snippets: list[dict[str, Any]]) -> FieldValue:
        pages = _pages(snippets)
        low = text.lower()
        if any(x in low for x in ["tb test", "tuberculosis", "latent tb", "igra", "tuberculin"]):
            mandatory = any(sig in low for sig in MANDATORY_SIGNALS)
            return FieldValue(
                field_name="TB Test required",
                value="Yes" if mandatory else "No",
                evidence_pages=pages,
                evidence_quotes=_best_quote(text, ["tb test", "tuberculosis", "latent tb"]),
                scope="class_wide_includes_brand",
                confidence="medium",
            )
        return FieldValue(
            field_name="TB Test required",
            value="No",
            evidence_pages=pages,
            evidence_quotes=[],
            scope="unclear",
            confidence="low",
            flags=["not_found"],
        )

    def _extract_quantity(self, text: str, snippets: list[dict[str, Any]]) -> FieldValue:
        lines = []
        page_map = {}
        for snippet in snippets:
            st = str(snippet.get("section_type", "unknown"))
            if st in {"background", "references"}:
                continue
            page = int(snippet.get("page", 0))
            for line in snippet.get("text", "").splitlines():
                l = normalize_space(line)
                if l:
                    if "TABLE ROW:" in l:
                        l = l.split("TABLE ROW:", 1)[-1]
                        if "CONTEXT:" in l:
                            l = l.split("CONTEXT:", 1)[0]
                    if len(l) > 420 and "table row" not in l.lower():
                        continue
                    lines.append(l)
                    page_map[l] = page
        selected = []
        for line in lines:
            low = line.lower()
            if _is_noise_sentence(low):
                continue
            if any(k in low for k in ["quantity", "ql", "days supply", "mg", "vial", "syringe", "pen", "month", "every 8 weeks", "every 12 weeks"]):
                selected.append(line[:260])
        if not selected:
            return _not_found("Quantity Limits")
        selected = _dedupe_sentences(selected)[:4]
        value = "; ".join(selected)
        pages = sorted({page_map.get(x, 0) for x in selected if page_map.get(x, 0) > 0})
        return FieldValue(
            field_name="Quantity Limits",
            value=value,
            evidence_pages=pages,
            evidence_quotes=selected[:3],
            scope="brand_specific",
            confidence="medium",
        )

    def _extract_specialists(self, text: str, snippets: list[dict[str, Any]]) -> FieldValue:
        pages = _pages(snippets)
        low = text.lower()
        found = []
        for specialist in SPECIALIST_TYPES:
            if specialist in low:
                found.append(specialist.title())
        if not found:
            if "specialist" in low:
                found.append("Specialist")
            else:
                return _not_found("Specialist Types")
        found = sorted(set(found))
        return FieldValue(
            field_name="Specialist Types",
            value="; ".join(found),
            evidence_pages=pages,
            evidence_quotes=_best_quote(text, [x.lower() for x in found]),
            scope="class_wide_includes_brand",
            confidence="medium",
        )

    def _extract_authorization_fields(
        self,
        auth_text: str,
        auth_snippets: list[dict[str, Any]],
        reauth_text: str,
        reauth_snippets: list[dict[str, Any]],
    ) -> dict[str, FieldValue]:
        auth_focus = _select_authorization_sentences(auth_snippets, require_reauth=False)
        reauth_focus = _select_authorization_sentences(reauth_snippets, require_reauth=True)

        init_months = _extract_months(" ".join(auth_focus))
        reauth_months = _extract_months(" ".join(reauth_focus))

        init_pages = _pages([s for s in auth_snippets if s.get("section_type") != "background"])
        reauth_pages = _pages([s for s in reauth_snippets if s.get("section_type") != "background"])
        reauth_required = "Yes" if reauth_months is not None or _has_reauth_signals(" ".join(reauth_focus)) else "No"
        reauth_req_text = self._extract_reauth_requirement_text(" ".join(reauth_focus))

        return {
            "Initial Authorization Duration(in-months)": FieldValue(
                field_name="Initial Authorization Duration(in-months)",
                value=init_months if init_months is not None else "not_found",
                evidence_pages=init_pages,
                evidence_quotes=_best_quote(" ".join(auth_focus), ["authorization", "months", "approved for"]),
                scope="brand_specific",
                confidence="medium" if init_months is not None else "low",
            ),
            "Reauthorization Duration(in-months)": FieldValue(
                field_name="Reauthorization Duration(in-months)",
                value=reauth_months if reauth_months is not None else "not_found",
                evidence_pages=reauth_pages,
                evidence_quotes=_best_quote(" ".join(reauth_focus), ["reauthorization", "renewal", "months"]),
                scope="brand_specific",
                confidence="medium" if reauth_months is not None else "low",
            ),
            "Reauthorization Required": FieldValue(
                field_name="Reauthorization Required",
                value=reauth_required,
                evidence_pages=reauth_pages,
                evidence_quotes=_best_quote(" ".join(reauth_focus), ["reauthorization", "renewal", "continuation"]),
                scope="brand_specific",
                confidence="medium",
            ),
            "Reauthorization Requirements Documented in Policy": FieldValue(
                field_name="Reauthorization Requirements Documented in Policy",
                value=reauth_req_text if reauth_req_text else "not_found",
                evidence_pages=reauth_pages,
                evidence_quotes=_best_quote(" ".join(reauth_focus), ["positive clinical response", "continued", "improvement"]),
                scope="brand_specific",
                confidence="medium" if reauth_req_text else "low",
            ),
        }

    def _count_steps(self, brand: str, sentences: list[str]) -> tuple[int, int]:
        brand_aliases = [normalize_key(x) for x in self.brand_aliases.get(brand, [])]
        generic_aliases = [normalize_key(x) for x in self.generic_by_brand.get(brand, [])]
        brand_steps = 0
        generic_steps = 0
        for sentence in sentences:
            low = normalize_key(sentence)
            if len(low) > 450:
                continue
            if _is_noise_sentence(low):
                continue
            if not any(sig in low for sig in MANDATORY_SIGNALS):
                continue
            # Count one step for OR list language.
            is_or_group = any(sig in low for sig in OPTIONAL_SIGNALS)
            brands_in_sent = set()
            generics_in_sent = set()

            for alias in brand_aliases:
                if alias and alias in low:
                    brands_in_sent.add(alias)
            for alias in generic_aliases:
                if alias and alias in low:
                    generics_in_sent.add(alias)
            for generic_hint in GENERIC_STEP_HINTS:
                if generic_hint in low:
                    generics_in_sent.add(generic_hint)

            if brands_in_sent:
                brand_steps += 1 if is_or_group else len(brands_in_sent)
            if generics_in_sent:
                generic_steps += 1 if is_or_group else len(generics_in_sent)

        # Heuristic floor if sentence says step therapy but no specific drug.
        low_all = " ".join(normalize_key(s) for s in sentences)
        if "step therapy" in low_all and brand_steps == 0 and generic_steps == 0:
            generic_steps = 1

        return min(brand_steps, 5), min(generic_steps, 5)

    @staticmethod
    def _phototherapy_required(sentences: list[str]) -> bool:
        for sentence in sentences:
            low = sentence.lower()
            if "phototherapy" not in low:
                continue
            mandatory = any(sig in low for sig in MANDATORY_SIGNALS)
            optional = any(sig in low for sig in OPTIONAL_SIGNALS)
            if mandatory and not optional:
                return True
        return False

    @staticmethod
    def _extract_reauth_requirement_text(text: str) -> str:
        sentences = [normalize_space(s) for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
        keep = []
        for s in sentences:
            low = s.lower()
            if any(
                k in low
                for k in [
                    "positive clinical response",
                    "improvement",
                    "continued",
                    "adherence",
                    "no unacceptable toxicity",
                    "signs and symptoms",
                ]
            ):
                keep.append(s)
        return "; ".join(keep[:4])


def _pages(snippets: list[dict[str, Any]]) -> list[int]:
    pages = sorted({int(s.get("page", 0)) for s in snippets if s.get("page")})
    return pages


def _extract_months(text: str) -> int | None:
    low = text.lower()
    for m in DURATION_PAT.finditer(low):
        digits = m.group(1)
        if digits:
            return int(digits)
        if "one year" in m.group(0):
            return 12
    return None


def _has_reauth_signals(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ["reauthorization", "renewal", "continuation", "recertification"])


def _best_quote(text: str, terms: list[str], max_quotes: int = 2) -> list[str]:
    sentences = [normalize_space(s) for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    out: list[str] = []
    for sentence in sentences:
        low = sentence.lower()
        if any(term.lower() in low for term in terms):
            out.append(sentence[:250])
        if len(out) >= max_quotes:
            break
    return out


def _clean_candidate_sentences(
    snippets: list[dict[str, Any]],
    prefer_section_types: set[str],
    required_terms: list[str],
    max_len: int = 320,
) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for snippet in snippets:
        section_type = str(snippet.get("section_type", "unknown"))
        if prefer_section_types and section_type not in prefer_section_types:
            continue
        page = int(snippet.get("page", 0))
        raw_text = str(snippet.get("text", ""))
        pieces = re.split(r"[\n;]+", raw_text)
        for piece in pieces:
            s = normalize_space(piece)
            if not s:
                continue
            low = s.lower()
            if _is_noise_sentence(low):
                continue
            if len(s) < 25 or len(s) > max_len:
                continue
            if required_terms and not any(term in low for term in required_terms):
                continue
            out.append((s, page))
    return out


def _dedupe_sentences(sentences: list[str]) -> list[str]:
    out: list[str] = []
    seen = set()
    for sentence in sentences:
        key = normalize_key(sentence)
        if key in seen:
            continue
        seen.add(key)
        out.append(sentence)
    return out


def _is_noise_sentence(text_lower: str) -> bool:
    if any(marker in text_lower for marker in NOISE_MARKERS):
        return True
    if "cpb " in text_lower:
        return True
    if "et al" in text_lower:
        return True
    if re.search(r"\b\d{4}\b", text_lower) and any(j in text_lower for j in ["lancet", "curr med", "j ", "journal", "trial."]):
        return True
    if re.match(r"^\d+\.\s", text_lower):
        return True
    if text_lower.count("|") >= 6 and "table header" in text_lower and "table row" not in text_lower:
        return True
    return False


def _select_authorization_sentences(snippets: list[dict[str, Any]], require_reauth: bool) -> list[str]:
    required = ["months", "authorization", "approved for"] if not require_reauth else ["reauthorization", "renewal", "continuation", "months"]
    preferred_sections = {"initial_authorization", "approval_criteria", "unknown"} if not require_reauth else {"reauthorization", "continuation", "approval_criteria", "unknown"}
    selected = _clean_candidate_sentences(
        snippets=snippets,
        prefer_section_types=preferred_sections,
        required_terms=required,
        max_len=260,
    )
    if not selected:
        selected = _clean_candidate_sentences(
            snippets=snippets,
            prefer_section_types=preferred_sections,
            required_terms=["months"],
            max_len=260,
        )
    return [s for s, _ in selected[:8]]


def _not_found(field_name: str) -> FieldValue:
    return FieldValue(
        field_name=field_name,
        value="not_found",
        evidence_pages=[],
        evidence_quotes=[],
        scope="unclear",
        confidence="low",
        flags=["not_found"],
    )
