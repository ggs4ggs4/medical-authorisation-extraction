from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from pa_policy_extraction.models import OUTPUT_COLUMNS, SubmissionRow, WorkbookContext
from pa_policy_extraction.utils.io import write_json
from pa_policy_extraction.utils.logging import get_logger
from pa_policy_extraction.utils.text import normalize_space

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
            "Workbook read complete | rows=%s | business_rules=%s | references=%s",
            len(submission_rows),
            len(rules_registry["field_rules"]),
            len(references),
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
            "normalization_rules": context.business_rules_registry["normalization_rules"],
            "notes": context.business_rules_registry["notes"],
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
        field_rules: dict[str, str] = {}
        notes: list[str] = []
        for _, row in df.iterrows():
            param = normalize_space(str(row.get("Param Name", "")))
            definition = normalize_space(str(row.get("Definitions + Sample Output", "")))
            if not param or param.lower() == "nan":
                continue
            if definition and definition.lower() != "nan":
                field_rules[param] = definition
            else:
                field_rules[param] = ""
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
            "field_rules": field_rules,
            "normalization_rules": normalization_rules,
            "notes": notes,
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

