from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pa_policy_extraction.config import ScoringConfig


@dataclass
class ScoreResult:
    score: int
    penalties: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "penalties": self.penalties}


class AccessScorer:
    def __init__(self, cfg: ScoringConfig) -> None:
        self.cfg = cfg

    def score_row(self, fields: dict[str, Any]) -> ScoreResult:
        score = 100
        penalties: list[dict[str, Any]] = []

        step_text = str(fields.get("Step Therapy Requirements Documented in Policy", "")).lower()
        if any(x in step_text for x in ["not covered", "excluded", "coverage denied"]):
            return ScoreResult(score=0, penalties=[{"feature": "coverage_status", "penalty": 100, "reason": "policy indicates no coverage"}])

        age_value = str(fields.get("Age", "not_found"))
        age_pen = self._age_penalty(age_value)
        if age_pen > 0:
            _add_penalty(penalties, "age_restriction", age_pen, f"Age value={age_value}")
            score -= age_pen

        brand_steps = _safe_int(fields.get("Number of Steps through Brands"))
        if brand_steps > 0:
            pen = self.cfg.penalty_brand_step_first + max(0, brand_steps - 1) * self.cfg.penalty_brand_step_additional
            _add_penalty(penalties, "brand_steps", pen, f"brand_steps={brand_steps}")
            score -= pen

        generic_steps = _safe_int(fields.get("Number of Steps through Generic"))
        if generic_steps > 0:
            pen = self.cfg.penalty_generic_step_first + max(0, generic_steps - 1) * self.cfg.penalty_generic_step_additional
            _add_penalty(penalties, "generic_steps", pen, f"generic_steps={generic_steps}")
            score -= pen

        if str(fields.get("Step through-Phototherapy", "No")) == "Yes":
            pen = self.cfg.penalty_phototherapy_mandatory
            _add_penalty(penalties, "phototherapy_mandatory", pen, "Phototherapy mandatory")
            score -= pen

        if str(fields.get("TB Test required", "No")) == "Yes":
            pen = self.cfg.penalty_tb_required
            _add_penalty(penalties, "tb_required", pen, "TB test requirement")
            score -= pen

        quantity = str(fields.get("Quantity Limits", "not_found")).lower()
        if quantity not in {"not_found", "", "nan"}:
            pen = 8 if any(k in quantity for k in ["loading", "maintenance", "days supply"]) else 4
            _add_penalty(penalties, "quantity_limits", pen, "Quantity limits present")
            score -= pen

        specialists = str(fields.get("Specialist Types", "not_found")).lower()
        if specialists not in {"not_found", "", "nan"}:
            pen = self.cfg.penalty_specialist
            _add_penalty(penalties, "specialist_requirement", pen, specialists)
            score -= pen

        init_months = _month_int(fields.get("Initial Authorization Duration(in-months)"))
        if init_months is not None:
            if init_months < 6:
                pen = self.cfg.penalty_initial_lt_6
                _add_penalty(penalties, "initial_duration_lt_6", pen, f"initial={init_months}")
                score -= pen
            elif init_months == 6:
                pen = self.cfg.penalty_initial_eq_6
                _add_penalty(penalties, "initial_duration_eq_6", pen, f"initial={init_months}")
                score -= pen

        reauth_months = _month_int(fields.get("Reauthorization Duration(in-months)"))
        if reauth_months is not None:
            if reauth_months < 6:
                pen = self.cfg.penalty_reauth_lt_6
                _add_penalty(penalties, "reauth_duration_lt_6", pen, f"reauth={reauth_months}")
                score -= pen
            elif reauth_months == 6:
                pen = self.cfg.penalty_reauth_eq_6
                _add_penalty(penalties, "reauth_duration_eq_6", pen, f"reauth={reauth_months}")
                score -= pen

        reauth_req = str(fields.get("Reauthorization Requirements Documented in Policy", "")).lower()
        if reauth_req not in {"", "not_found", "nan"}:
            strict_markers = ["must", "required", "pasi", "body surface area", "toxicity", "adherence"]
            routine_markers = ["continued response", "positive clinical response", "continued therapy"]
            if any(k in reauth_req for k in strict_markers):
                pen = 8
            elif any(k in reauth_req for k in routine_markers):
                pen = 2
            else:
                pen = 4
            _add_penalty(penalties, "reauth_requirements", pen, "Reauthorization requirements present")
            score -= pen

        score = max(0, min(100, int(round(score))))
        return ScoreResult(score=score, penalties=penalties)

    @staticmethod
    def _age_penalty(age_value: str) -> int:
        m = re.match(r"^>=(\d{1,2})$", age_value.strip())
        if not m:
            return 0
        age = int(m.group(1))
        if age <= 18:
            return 0
        if age <= 20:
            return 10
        if age <= 23:
            return 15
        return 25


def _safe_int(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0


def _month_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        if value.isdigit():
            return int(value)
        if value.lower() in {"not_found", "nan", ""}:
            return None
    return None


def _add_penalty(penalties: list[dict[str, Any]], feature: str, penalty: int, reason: str) -> None:
    penalties.append({"feature": feature, "penalty": int(penalty), "reason": reason})

