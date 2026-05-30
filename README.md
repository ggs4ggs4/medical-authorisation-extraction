# PA Policy Extraction Pipeline

This repository implements the full PA policy extraction workflow described in:

- `design_docs/PA_POLICY_EXTRACTION_SYSTEM_DESIGN.md`
- `design_docs/IMPLEMENTATION_WBS.md`

## Quick Start

1. Install:

```bash
pip install -e .
```

2. Run workbook + parser smoke build:

```bash
pa-extract run-one --row-index 0
```

3. Run full dataset:

```bash
pa-extract run-all
```

## Input Paths

- Workbook: `PA_Business_Rules.xlsx`
- PDFs: `Data_PsO_ADS_Track/Sample_PsO_ADS_Track`

## Main Outputs

- `outputs/result.csv`
- `outputs/reports/parser_report.csv`
- `outputs/reports/validation_report.csv`
- `outputs/reports/score_breakdown.csv`
- `outputs/audit/*.jsonl`

