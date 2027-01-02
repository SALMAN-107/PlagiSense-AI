"""CLI to curate validated hard-negative examples from real materialized datasets.

Usage:
    python scripts/prepare_hard_negatives.py --output-dir datasets/hard_negatives
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hard_negative_pipeline import (
    HardNegativeConfig,
    build_hard_negatives_from_real_datasets,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build validated hard-negative splits.")
    parser.add_argument("--datasets-dir", default="datasets")
    parser.add_argument("--output-dir", default="datasets/hard_negatives")
    parser.add_argument("--skip-mrpc", action="store_true")
    parser.add_argument("--skip-pan-mining", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = HardNegativeConfig(random_state=args.seed)
    try:
        res = build_hard_negatives_from_real_datasets(
            datasets_dir=args.datasets_dir,
            output_dir=args.output_dir,
            include_mrpc_negatives=not args.skip_mrpc,
            mine_from_pan=not args.skip_pan_mining,
            config=cfg,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    s = res["summary"]
    print(f"Accepted hard negatives : {s['accepted_count']}")
    print(f"Rejected (contaminated) : {s['rejected_count']}")
    print(f"Subtype counts          : {s['subtype_counts']}")
    print(f"Leakage violations      : {s['leakage_checks']['total_leakage_violations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
