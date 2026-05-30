from __future__ import annotations

from typing import Any

import pandas as pd


def run_sanity_suite(result_df: pd.DataFrame, expected_rows: int) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []

    if len(result_df) != expected_rows:
        issues.append(
            {
                "check": "row_count",
                "severity": "error",
                "message": f"Row count mismatch. expected={expected_rows}, got={len(result_df)}",
            }
        )

    yn_fields = ["Step through-Phototherapy", "TB Test required", "Reauthorization Required"]
    for field in yn_fields:
        bad = result_df[~result_df[field].isin(["Yes", "No", "", "not_found"])]
        if not bad.empty:
            issues.append(
                {
                    "check": "enum_values",
                    "severity": "error",
                    "message": f"Invalid yes/no values in {field}",
                    "count": int(len(bad)),
                }
            )

    for field in ["Number of Steps through Brands", "Number of Steps through Generic", "Access Score"]:
        coerced = pd.to_numeric(result_df[field], errors="coerce")
        invalid = coerced[(~coerced.isna()) & (coerced < 0)]
        if not invalid.empty:
            issues.append(
                {
                    "check": "negative_numeric",
                    "severity": "error",
                    "message": f"Negative values found in {field}",
                    "count": int(len(invalid)),
                }
            )

    access = pd.to_numeric(result_df["Access Score"], errors="coerce")
    out_of_bounds = access[(~access.isna()) & ((access < 0) | (access > 100))]
    if not out_of_bounds.empty:
        issues.append(
            {
                "check": "access_score_bounds",
                "severity": "error",
                "message": "Access Score out of [0, 100] bounds",
                "count": int(len(out_of_bounds)),
            }
        )

    suspicious_step = result_df[
        (pd.to_numeric(result_df["Number of Steps through Brands"], errors="coerce").fillna(0) > 6)
        | (pd.to_numeric(result_df["Number of Steps through Generic"], errors="coerce").fillna(0) > 6)
    ]
    if not suspicious_step.empty:
        issues.append(
            {
                "check": "step_count_suspicious",
                "severity": "warning",
                "message": "Suspiciously high step counts (>6) present",
                "count": int(len(suspicious_step)),
            }
        )

    status = "pass"
    if any(i["severity"] == "error" for i in issues):
        status = "fail"
    elif issues:
        status = "warn"

    return {"status": status, "issues": issues, "row_count": int(len(result_df))}

