from __future__ import annotations

from dataclasses import asdict
import difflib
from pathlib import Path
from typing import Any

import pandas as pd

from pa_policy_extraction.models import OUTPUT_COLUMNS, SubmissionRow, WorkbookContext
from pa_policy_extraction.utils.io import write_json
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_key, normalize_space

LOGGER = get_logger(__name__)


class WorkbookIngestor:
    def __init__(self, workbook_path: str | Path) -> None:
        self.workbook_path = Path(workbook_path)

    def read(self) -> WorkbookContext:
        if not self.workbook_path.exists():
            raise FileNotFoundError(f"Workbook not found: {self.workbook_path}")

        submissions = pd.read_excel(self.workbook_path, sheet_name="Submissions")
        business_rules = pd.read_excel(self.workbook_path, sheet_name="Business Rules")
        reference = pd.read_excel(self.workbook_path, sheet_name="Reference")

        self._validate_submissions_columns(submissions.columns.tolist())

        submission_rows: list[SubmissionRow] = []
        for idx, row in submissions.iterrows():
            filename = normalize_space(str(row["Filename"]))
            brand = normalize_space(str(row["Brand"]))
            if not filename or filename.lower() == "nan":
                continue
            submission_rows.append(SubmissionRow(row_index=int(idx), filename=filename, brand=brand))

        rules_registry = self._build_business_rules_registry(business_rules)
        references = self._build_reference_examples(reference)

        LOGGER.info(
            "Workbook read complete | rows=%s | business_rules=%s | references=%s | missing_rule_fields=%s | unknown_rule_fields=%s",
            len(submission_rows),
            len(rules_registry["field_rules"]),
            len(references),
            len(rules_registry.get("consistency", {}).get("missing_rules_for_output_fields", [])),
            len(rules_registry.get("consistency", {}).get("unknown_rule_fields", [])),
        )

        return WorkbookContext(
            submissions=submission_rows,
            output_columns=OUTPUT_COLUMNS.copy(),
            business_rules_registry=rules_registry,
            reference_examples=references,
        )

    def write_artifacts(self, context: WorkbookContext, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        payload = {
            "output_columns": context.output_columns,
            "field_rules": context.business_rules_registry["field_rules"],
            "raw_field_rules": context.business_rules_registry.get("raw_field_rules", {}),
            "normalization_rules": context.business_rules_registry["normalization_rules"],
            "notes": context.business_rules_registry["notes"],
            "consistency": context.business_rules_registry.get("consistency", {}),
        }
        write_json(output_dir / "business_rules_registry.json", payload)
        write_json(output_dir / "reference_examples.json", context.reference_examples)
        write_json(
            output_dir / "submission_targets.json",
            [asdict(row) for row in context.submissions],
        )

    @staticmethod
    def _validate_submissions_columns(cols: list[str]) -> None:
        missing = [field for field in OUTPUT_COLUMNS if field not in cols]
        if missing:
            raise ValueError(f"Submissions sheet missing required columns: {missing}")

    @staticmethod
    def _build_business_rules_registry(df: pd.DataFrame) -> dict[str, Any]:
        canonical_fields = [
            col
            for col in OUTPUT_COLUMNS
            if col not in {"Filename", "Brand", "Access Score"}
        ]
        canonical_by_norm = {normalize_key(name): name for name in canonical_fields}
        alias_to_canonical = {
            normalize_key("Step Through Phototherapy"): "Step through-Phototherapy",
            normalize_key("Step Through - Phototherapy"): "Step through-Phototherapy",
            normalize_key("Step Through-Phototherapy"): "Step through-Phototherapy",
        }

        raw_field_rules: dict[str, str] = {}
        field_rules: dict[str, str] = {}
        unknown_rule_fields: list[str] = []
        notes: list[str] = []
        for _, row in df.iterrows():
            param = normalize_space(str(row.get("Param Name", "")))
            definition = normalize_space(str(row.get("Definitions + Sample Output", "")))
            if not param or param.lower() == "nan":
                continue
            value = definition if definition and definition.lower() != "nan" else ""
            raw_field_rules[param] = value
            norm_param = normalize_key(param)
            canonical_name = alias_to_canonical.get(norm_param) or canonical_by_norm.get(norm_param)
            if canonical_name is None:
                close = difflib.get_close_matches(norm_param, list(canonical_by_norm.keys()), n=1, cutoff=0.82)
                if close:
                    canonical_name = canonical_by_norm[close[0]]
            if canonical_name is None:
                unknown_rule_fields.append(param)
                continue
            existing = field_rules.get(canonical_name, "")
            field_rules[canonical_name] = value if len(value) >= len(existing) else existing

        missing_rule_fields = [field for field in canonical_fields if field not in field_rules]
        notes.extend(
            [
                "Apply strict evidence-first extraction.",
                "Use deterministic normalization for ages/durations/yes-no/count fields.",
                "Preserve policy language for long text fields.",
            ]
        )
        normalization_rules = {
            "age": {"adult": ">=18", "years and older_pattern": ">=N"},
            "duration_months": {"1 year": 12, "one year": 12, "six months": 6},
            "yes_no_fields": ["Step through-Phototherapy", "TB Test required", "Reauthorization Required"],
        }
        return {
            "raw_field_rules": raw_field_rules,
            "field_rules": field_rules,
            "normalization_rules": normalization_rules,
            "notes": notes,
            "consistency": {
                "code_output_fields": canonical_fields,
                "workbook_rule_field_count": len(raw_field_rules),
                "mapped_rule_field_count": len(field_rules),
                "missing_rules_for_output_fields": missing_rule_fields,
                "unknown_rule_fields": sorted(set(unknown_rule_fields)),
            },
        }

    @staticmethod
    def _build_reference_examples(df: pd.DataFrame) -> list[dict[str, Any]]:
        cleaned = df.copy()
        cleaned.columns = [f"col_{i}" for i in range(cleaned.shape[1])]
        cleaned = cleaned.fillna("")
        examples: list[dict[str, Any]] = []
        for idx, row in cleaned.iterrows():
            values = [normalize_space(str(v)) for v in row.tolist()]
            if not any(values):
                continue
            examples.append({"row_index": int(idx), "values": values})
        return examples
