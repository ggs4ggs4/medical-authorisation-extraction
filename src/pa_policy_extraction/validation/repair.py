from __future__ import annotations

from typing import Any

from pa_policy_extraction.models import ValidationReport


def propose_repair_actions(validation: ValidationReport) -> dict[str, Any]:
    actions: list[dict[str, str]] = []
    if validation.status == "pass":
        return {"status": "accept", "actions": actions}

    for issue in validation.issues:
        if issue.validator == "schema" and issue.code in {"missing_field", "invalid_integer", "invalid_yes_no"}:
            actions.append(
                {
                    "action": "rerun_extraction",
                    "target": issue.field_name,
                    "reason": issue.message,
                }
            )
        elif issue.validator == "retrieval_coverage" and issue.code in {"missing_coverage", "partial_coverage"}:
            actions.append(
                {
                    "action": "retrieve_more",
                    "target": issue.field_name,
                    "reason": issue.message,
                }
            )
        elif issue.validator in {"logic", "cross_field"}:
            actions.append(
                {
                    "action": "field_reextract_with_constraints",
                    "target": issue.field_name,
                    "reason": issue.message,
                }
            )
        elif issue.validator == "evidence":
            actions.append(
                {
                    "action": "quote_verification",
                    "target": issue.field_name,
                    "reason": issue.message,
                }
            )

    if not actions:
        actions.append({"action": "manual_review_candidate", "target": "row", "reason": "No deterministic repair mapped"})

    unique = []
    seen = set()
    for action in actions:
        key = (action["action"], action["target"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(action)

    status = "repair_needed" if any(a["action"] != "manual_review_candidate" for a in unique) else "manual_review_candidate"
    return {"status": status, "actions": unique}

