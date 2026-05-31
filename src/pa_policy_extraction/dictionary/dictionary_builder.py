from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests

from pa_policy_extraction.models import DocumentParseResult, WorkbookContext
from pa_policy_extraction.utils.io import write_json, write_jsonl
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space, short_hash

LOGGER = get_logger(__name__)


KNOWN_GENERIC_MAP = {
    "STELARA": ["ustekinumab"],
    "TREMFYA": ["guselkumab"],
    "BIMZELX": ["bimekizumab"],
    "SKYRIZI": ["risankizumab"],
    "COSENTYX": ["secukinumab"],
    "ENBREL": ["etanercept"],
    "OTEZLA": ["apremilast"],
    "ILUMYA": ["tildrakizumab"],
    "SILIQ": ["brodalumab"],
    "CIMZIA": ["certolizumab"],
    "REMICADE": ["infliximab"],
    "TALTZ": ["ixekizumab"],
    "HUMIRA": ["adalimumab"],
    "XELJANZ": ["tofacitinib"],
}

DOMAIN_TERM_SEEDS = {
    "tb_test": ["tb test", "tuberculosis", "igra", "latent tb", "tuberculin", "screening"],
    "phototherapy": ["phototherapy", "uvb", "puva", "light therapy"],
    "step_therapy": ["step therapy", "trial and failure", "preferred product", "non-preferred", "inadequate response"],
    "specialist_type": ["dermatologist", "rheumatologist", "gastroenterologist", "allergist", "immunologist"],
    "authorization": ["length of authorization", "approved for", "reauthorization", "renewal", "continuation"],
}


@dataclass
class Concept:
    concept_id: str
    canonical_name: str
    concept_type: str
    aliases: list[str] = field(default_factory=list)
    brand_names: list[str] = field(default_factory=list)
    generic_names: list[str] = field(default_factory=list)
    rxnorm_ids: list[str] = field(default_factory=list)
    source_layers: list[str] = field(default_factory=list)
    confidence: str = "medium"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RxNormClient:
    BASE = "https://rxnav.nlm.nih.gov/REST"

    def lookup(self, name: str, timeout: int = 8) -> tuple[list[str], list[str]]:
        name = normalize_space(name)
        if not name:
            return [], []
        try:
            resp = requests.get(f"{self.BASE}/rxcui.json", params={"name": name}, timeout=timeout)
            resp.raise_for_status()
            ids = resp.json().get("idGroup", {}).get("rxnormId", []) or []
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("RxNorm lookup failed for %s: %s", name, exc)
            return [], []
        aliases: set[str] = set()
        for rxcui in ids[:3]:
            try:
                rel = requests.get(
                    f"{self.BASE}/rxcui/{rxcui}/related.json",
                    params={"tty": "IN+BN+PIN+SCD+SBD"},
                    timeout=timeout,
                )
                rel.raise_for_status()
                groups = rel.json().get("relatedGroup", {}).get("conceptGroup", []) or []
                for group in groups:
                    for c in group.get("conceptProperties", []) or []:
                        nm = normalize_space(str(c.get("name", "")))
                        if nm:
                            aliases.add(nm)
            except Exception:  # noqa: BLE001
                continue
        return sorted(aliases), [str(x) for x in ids]


class DictionaryBuilder:
    def __init__(self, enable_rxnorm: bool = True) -> None:
        self.enable_rxnorm = enable_rxnorm
        self.rx_client = RxNormClient() if enable_rxnorm else None

    def build(
        self,
        workbook_ctx: WorkbookContext,
        parsed_docs: list[DocumentParseResult],
    ) -> tuple[list[Concept], dict[str, Any]]:
        target_brands = sorted({row.brand for row in workbook_ctx.submissions})
        concepts: dict[str, Concept] = {}
        alias_registry: dict[str, Any] = {
            "brands": {},
            "generic_by_brand": {},
            "class_aliases": {},
            "competitor_aliases": {},
            "domain_terms": {},
        }

        pdf_alias_pairs = self._mine_pdf_alias_pairs(parsed_docs)
        domain_terms = self._mine_domain_terms(workbook_ctx, parsed_docs)
        alias_registry["domain_terms"] = domain_terms

        for brand in target_brands:
            canonical_brand = brand.strip().upper()
            concept_id = f"drug::{normalize_key(canonical_brand)}"
            concept = Concept(
                concept_id=concept_id,
                canonical_name=canonical_brand,
                concept_type="brand_drug",
                aliases=[canonical_brand, canonical_brand.title()],
                brand_names=[canonical_brand],
                source_layers=["submission_brand"],
                confidence="high",
            )

            generic_aliases: set[str] = set()
            rxnorm_ids: list[str] = []
            if canonical_brand in KNOWN_GENERIC_MAP:
                for generic in KNOWN_GENERIC_MAP[canonical_brand]:
                    if _is_reasonable_alias(generic) and not _is_noise_alias(generic):
                        generic_aliases.add(generic)

            if self.rx_client is not None:
                aliases, rx_ids = self.rx_client.lookup(canonical_brand)
                rxnorm_ids.extend(rx_ids)
                for alias in aliases:
                    if alias.lower() == canonical_brand.lower():
                        continue
                    if not _is_reasonable_alias(alias) or _is_noise_alias(alias):
                        continue
                    if _looks_generic(alias):
                        generic_aliases.add(alias)
                    else:
                        concept.aliases.append(alias)
                if aliases:
                    concept.source_layers.append("rxnorm")

            # PDF mined pattern: Brand (generic), generic (Brand)
            for left, right in pdf_alias_pairs:
                left_n = normalize_key(left)
                right_n = normalize_key(right)
                if left_n == normalize_key(canonical_brand):
                    if _is_reasonable_alias(right) and _looks_generic(right):
                        generic_aliases.add(right)
                        concept.source_layers.append("pdf_mined")
                elif right_n == normalize_key(canonical_brand):
                    if _is_reasonable_alias(left) and _looks_generic(left):
                        generic_aliases.add(left)
                        concept.source_layers.append("pdf_mined")

            concept.generic_names = sorted({normalize_space(x) for x in generic_aliases if x})
            concept.aliases = sorted(
                {
                    normalize_space(x)
                    for x in concept.aliases + concept.generic_names
                    if x and not _is_noise_alias(x)
                }
            )
            concept.rxnorm_ids = sorted(set(rxnorm_ids))

            concepts[concept_id] = concept
            alias_registry["brands"][canonical_brand] = sorted(set(concept.aliases))
            alias_registry["generic_by_brand"][canonical_brand] = concept.generic_names

        # Therapy/test terms as concepts
        for category, terms in domain_terms.items():
            for term in terms:
                cid = f"{category}::{normalize_key(term)}"
                concepts[cid] = Concept(
                    concept_id=cid,
                    canonical_name=term,
                    concept_type=category,
                    aliases=[term],
                    source_layers=["derived_domain_terms"],
                    confidence="medium",
                )

        LOGGER.info(
            "Dictionary build complete | brands=%s | concepts=%s | pdf_alias_pairs=%s",
            len(target_brands),
            len(concepts),
            len(pdf_alias_pairs),
        )
        return list(concepts.values()), alias_registry

    def write_artifacts(
        self,
        concepts: list[Concept],
        alias_registry: dict[str, Any],
        output_dir: str | Path,
    ) -> None:
        output_dir = Path(output_dir)
        write_jsonl(output_dir / "dictionary_concepts.jsonl", [c.to_dict() for c in concepts])
        write_json(output_dir / "alias_registry.json", alias_registry)

    @staticmethod
    def _mine_pdf_alias_pairs(parsed_docs: list[DocumentParseResult]) -> list[tuple[str, str]]:
        pair_re = re.compile(r"\b([A-Za-z][A-Za-z0-9\-]{2,})\s*\(([^)]+)\)")
        pairs: list[tuple[str, str]] = []
        seen = set()
        for doc in parsed_docs:
            for page in doc.pages:
                for left, inside in pair_re.findall(page.text):
                    for right in re.split(r"[,;/]", inside):
                        right = normalize_space(right)
                        left_c = normalize_space(left)
                        if not right or len(right) < 3:
                            continue
                        key = (normalize_key(left_c), normalize_key(right))
                        if key in seen:
                            continue
                        seen.add(key)
                        pairs.append((left_c, right))
        return pairs

    @staticmethod
    def _mine_domain_terms(
        workbook_ctx: WorkbookContext,
        parsed_docs: list[DocumentParseResult],
    ) -> dict[str, list[str]]:
        text_corpus: list[str] = []
        for value in workbook_ctx.business_rules_registry["field_rules"].values():
            if value:
                text_corpus.append(value.lower())
        for row in workbook_ctx.reference_examples:
            text_corpus.extend([str(v).lower() for v in row.get("values", []) if v])
        for doc in parsed_docs[:20]:
            for page in doc.pages[:8]:
                text_corpus.append(page.normalized_text.lower())
        corpus = "\n".join(text_corpus)

        out: dict[str, list[str]] = defaultdict(list)
        for category, seeds in DOMAIN_TERM_SEEDS.items():
            found = set()
            for seed in seeds:
                if seed in corpus:
                    found.add(seed)
            if not found:
                found.update(seeds[:2])
            out[category] = sorted(found)
        return dict(out)


def _looks_generic(alias: str) -> bool:
    alias = normalize_space(alias)
    if _is_noise_alias(alias):
        return False
    # Most generics in this domain end in mab / tinib / retin.
    generic_suffixes = ("mab", "nib", "mumab", "zumab", "retin", "tinib", "mide", "xate", "porine")
    low = alias.lower()
    if any(low.endswith(s) for s in generic_suffixes):
        return True
    if low in {"pegol", "leflunomide", "sulfasalazine", "methotrexate", "cyclosporine", "acitretin"}:
        return True
    if " " not in alias and low.isalpha() and low == low.lower() and len(low) >= 8:
        return True
    return False


def _is_reasonable_alias(text: str) -> bool:
    text = normalize_space(text)
    if not text or len(text) < 3:
        return False
    low = text.lower()
    bad = (
        "inc",
        "ltd",
        "llc",
        "corp",
        "policy",
        "criteria",
        "disease",
        "class",
        "patients",
        "drug",
        "dmard",
        "biologic",
        "drug class",
    )
    if any(b == low or low.startswith(f"{b} ") or low.endswith(f" {b}") for b in bad):
        return False
    if _is_noise_alias(text):
        return False
    if len(text.split()) > 4:
        return False
    return True


def _is_noise_alias(text: str) -> bool:
    low = normalize_key(text)
    if not low:
        return True
    noisy_tokens = {
        "drug",
        "drugs",
        "dmard",
        "dmards",
        "line",
        "line-",
        "yes",
        "no",
        "adult",
        "pediatric",
        "member",
        "members",
        "approval",
        "criteria",
    }
    if low in noisy_tokens:
        return True
    if low.startswith("line-"):
        return True
    if low.endswith("policy"):
        return True
    return False


def flatten_alias_registry(alias_registry: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for brand, aliases in alias_registry.get("brands", {}).items():
        out[brand] = sorted(set(aliases + alias_registry.get("generic_by_brand", {}).get(brand, [])))
    return out
