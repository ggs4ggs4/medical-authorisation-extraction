from __future__ import annotations

from pa_policy_extraction.config import PipelineConfig
from pa_policy_extraction.scoring.access_score import AccessScorer


def test_access_score_bounds():
    cfg = PipelineConfig.from_yaml("config/default.yaml")
    scorer = AccessScorer(cfg.scoring)
    row = {
        "Age": ">=24",
        "Number of Steps through Brands": 3,
        "Number of Steps through Generic": 3,
        "Step through-Phototherapy": "Yes",
        "TB Test required": "Yes",
        "Quantity Limits": "QL 1 vial per month",
        "Specialist Types": "Dermatologist",
        "Initial Authorization Duration(in-months)": 3,
        "Reauthorization Duration(in-months)": 3,
        "Reauthorization Requirements Documented in Policy": "must show adherence and PASI improvement",
    }
    result = scorer.score_row(row)
    assert 0 <= result.score <= 100
    assert len(result.penalties) > 0

