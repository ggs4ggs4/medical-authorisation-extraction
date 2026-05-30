from __future__ import annotations

from pa_policy_extraction.ingestion.workbook_ingestor import WorkbookIngestor


def test_workbook_ingestion_counts():
    ctx = WorkbookIngestor("PA_Business_Rules.xlsx").read()
    assert len(ctx.submissions) == 79
    assert len(ctx.output_columns) == 15
    assert "Age" in ctx.output_columns
    assert len(ctx.business_rules_registry["field_rules"]) >= 10

