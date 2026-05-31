from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pa_policy_extraction.config import PipelineConfig
from pa_policy_extraction.orchestration.pipeline import PipelineRunner
from pa_policy_extraction.utils.logging import get_logger

LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="PA Policy Extraction Pipeline")
    parser.add_argument("--config", default="config/default.yaml", help="Path to config YAML")
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("run-one", help="Run one row end-to-end")
    one.add_argument("--row-index", type=int, default=0, help="Row index from Submissions sheet")

    all_cmd = sub.add_parser("run-all", help="Run all rows end-to-end")
    all_cmd.add_argument("--limit-rows", type=int, default=None, help="Optional row limit for debugging")
    all_cmd.add_argument("--start-row", type=int, default=None, help="Start row index (0-based, inclusive)")
    all_cmd.add_argument("--end-row", type=int, default=None, help="End row index (0-based, inclusive)")

    args = parser.parse_args()
    cfg = PipelineConfig.from_yaml(args.config)
    runner = PipelineRunner(cfg)

    if args.command == "run-one":
        summary = runner.run(mode="one", row_index=args.row_index)
    elif args.command == "run-all":
        summary = runner.run(
            mode="all",
            limit_rows=args.limit_rows,
            start_row=args.start_row,
            end_row=args.end_row,
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")

    LOGGER.info("Run summary: %s", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
