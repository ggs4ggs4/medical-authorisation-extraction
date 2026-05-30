from __future__ import annotations

from pa_policy_extraction.utils.text import preprocess_extracted_text


def test_preprocess_extracted_text_basic_cleanup():
    raw = "  Age\\n>=18\\tyears\u00a0old \x00 "
    got = preprocess_extracted_text(raw)
    assert got == "Age >=18 years old"


def test_preprocess_extracted_text_preserve_linebreaks():
    raw = "  HEADER \n\n Criteria\\n Line 2\t"
    got = preprocess_extracted_text(raw, preserve_linebreaks=True)
    assert got == "HEADER\nCriteria Line 2"
