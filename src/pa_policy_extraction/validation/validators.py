from __future__ import annotations

import re
from typing import Any

from pa_policy_extraction.models import ExtractionResult, ValidationIssue, ValidationReport
from pa_policy_extraction.utils.text import normalize_key

YES_NO_FIELDS = {"Step through-Phototherapy", "TB Test required", "Reauthorization Required"}
MONTH_FIELDS = {"Initial Authorization Duration(in-months)", "Reauthorization Duration(in-months)"}
INT_FIELDS = {"Number of Steps through Brands", "Number of Steps through Generic"}


class DeterministicValidator:
    def validate(
        self,
        extraction: ExtractionResult,
        evidence_maps: dict[str, dict[str, Any]],
    ) -> ValidationReport:
        issues: list[ValidationIssue] = []
        fields = extraction.fields

        # Schema presence checks
        required = [
            "Age",
            "Step Therapy Requirements Documented in Policy",
            "Number of Steps through Brands",
            "Number of Steps through Generic",
            "Step through-Phototherapy",
            "TB Test required",
            "Quantity Limits",
            "Specialist Types",
            "Initial Authorization Duration(in-months)",
            "Reauthorization Duration(in-months)",
            "Reauthorization Required",
            "Reauthorization Requirements Documented in Policy",
        ]
        for req in required:
            if req not in fields:
                issues.append(_issue(req, "schema", "error", "missing_field", "Field missing from extraction output"))

        # Field-level validations
        for name, fv in fields.items():
            value = fv.value
            if name in YES_NO_FIELDS and value not in {"Yes", "No", "not_found"}:
                issues.append(_issue(name, "schema", "error", "invalid_yes_no", f"Invalid yes/no value: {value}"))
            if name in INT_FIELDS:
                normalized = normalize_key(str(value))
                if normalized in {"not_found", "na", "n/a", "none", ""}:
                    pass
                elif not isinstance(value, int):
                    issues.append(_issue(name, "schema", "error", "invalid_integer", f"Expected integer, got {value}"))
                elif value < 0:
                    issues.append(_issue(name, "schema", "error", "negative_integer", f"Integer must be non-negative, got {value}"))
                elif value > 6:
                    issues.append(_issue(name, "logic", "warning", "suspicious_high_step_count", f"Step count unusually high: {value}"))
            if name == "Age" and value not in {"not_found"}:
                if not re.match(r"^>=\d{1,2}$", str(value)):
                    issues.append(_issue(name, "normalization", "warning", "age_format", f"Age format should be >=N, got {value}"))
            if name in MONTH_FIELDS and value not in {"not_found", "", None}:
                if isinstance(value, str) and value.isdigit():
                    pass
                elif isinstance(value, int):
                    pass
                else:
                    issues.append(_issue(name, "normalization", "warning", "month_format", f"Month field should be int or numeric string, got {value}"))

            if value not in {"not_found", "", None, 0, "No"} and len(fv.evidence_pages) == 0:
                issues.append(
                    _issue(
                        name,
                        "evidence",
                        "error",
                        "missing_evidence_page",
                        "Non-empty value lacks evidence page references",
                    )
                )

            if name == "Step Therapy Requirements Documented in Policy":
                if isinstance(value, str) and len(value) > 2000:
                    issues.append(_issue(name, "logic", "warning", "overlong_step_text", "Step therapy text is likely over-inclusive"))
                if isinstance(value, str):
                    low = value.lower()
                    if "et al" in low or "lancet" in low:
                        issues.append(_issue(name, "scope", "warning", "background_text_risk", "Step therapy text appears to be background/reference content"))
            if name == "Quantity Limits":
                if isinstance(value, str) and len(value) > 1200:
                    issues.append(_issue(name, "logic", "warning", "overlong_quantity_text", "Quantity text is likely over-inclusive"))

        # Cross-field logic
        step_text = str(fields.get("Step Therapy Requirements Documented in Policy", _empty_field()).value).lower()
        generic_steps = fields.get("Number of Steps through Generic", _empty_field()).value
        brand_steps = fields.get("Number of Steps through Brands", _empty_field()).value

        if isinstance(generic_steps, int) and generic_steps == 0:
            if any(k in step_text for k in ["methotrexate", "cyclosporine", "acitretin", "topical", "systemic"]):
                issues.append(_issue("Number of Steps through Generic", "logic", "warning", "generic_count_mismatch", "Step text implies generic/systemic step but generic count is 0"))
        if isinstance(brand_steps, int) and brand_steps == 0:
            if any(k in step_text for k in ["preferred", "non-preferred", "biologic"]):
                issues.append(_issue("Number of Steps through Brands", "logic", "warning", "brand_count_mismatch", "Step text implies brand/biologic step but brand count is 0"))

        reauth_req = str(fields.get("Reauthorization Requirements Documented in Policy", _empty_field()).value)
        reauth_flag = str(fields.get("Reauthorization Required", _empty_field()).value)
        reauth_month = fields.get("Reauthorization Duration(in-months)", _empty_field()).value
        if reauth_req not in {"", "not_found"} and reauth_flag == "No":
            issues.append(_issue("Reauthorization Required", "cross_field", "warning", "reauth_flag_conflict", "Reauthorization requirements populated but flag is No"))
        if reauth_month not in {"", "not_found", None} and reauth_flag == "No":
            issues.append(_issue("Reauthorization Required", "cross_field", "warning", "reauth_duration_conflict", "Reauthorization duration exists but flag is No"))

        # Coverage checks from evidence maps.
        for family, emap in evidence_maps.items():
            status = emap.get("coverage_status", "unknown")
            if status == "missing":
                issues.append(
                    _issue(
                        family,
                        "retrieval_coverage",
                        "error",
                        "missing_coverage",
                        f"Evidence coverage is missing for parameter family: {family}",
                    )
                )
            elif status == "partial":
                issues.append(
                    _issue(
                        family,
                        "retrieval_coverage",
                        "warning",
                        "partial_coverage",
                        f"Evidence coverage is partial for parameter family: {family}",
                    )
                )

        status = "pass"
        if any(i.severity == "error" for i in issues):
            status = "fail"
        elif issues:
            status = "warn"

        return ValidationReport(
            filename=extraction.filename,
            brand=extraction.brand,
            issues=issues,
            status=status,
        )


def _issue(field: str, validator: str, severity: str, code: str, message: str) -> ValidationIssue:
    return ValidationIssue(
        field_name=field,
        validator=validator,
        severity=severity,
        code=code,
        message=message,
    )


def _empty_field():
    class _V:
        value = "not_found"

    return _V()
