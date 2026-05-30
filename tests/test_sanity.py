from __future__ import annotations

import pandas as pd

from pa_policy_extraction.orchestration.sanity import run_sanity_suite


def test_sanity_pass_basic():
    df = pd.DataFrame(
        [
            {
                "Filename": "a.pdf",
                "Brand": "STELARA",
                "Age": ">=18",
                "Step Therapy Requirements Documented in Policy": "",
                "Number of Steps through Brands": 1,
                "Number of Steps through Generic": 1,
                "Step through-Phototherapy": "No",
                "TB Test required": "Yes",
                "Quantity Limits": "",
                "Specialist Types": "Dermatologist",
                "Initial Authorization Duration(in-months)": 12,
                "Reauthorization Duration(in-months)": 12,
                "Reauthorization Required": "Yes",
                "Reauthorization Requirements Documented in Policy": "positive clinical response",
                "Access Score": 75,
            }
        ]
    )
    report = run_sanity_suite(df, expected_rows=1)
    assert report["status"] == "pass"
    assert report["issues"] == []

