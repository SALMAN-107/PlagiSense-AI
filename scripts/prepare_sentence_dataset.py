"""CLI script to inspect existing datasets and build the sentence-level dataset.

Usage:
    # Inspect existing datasets (safe even if LFS pointers are not yet pulled):
    python scripts/prepare_sentence_dataset.py --inspect-only

    # Build sentence-level train/val/test sets into datasets/sentence_level/:
    python scripts/prepare_sentence_dataset.py --output-dir datasets/sentence_level
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sentence_dataset_pipeline import (
    SentenceDatasetConfig,
    build_sentence_level_dataset,
    inspect_existing_datasets,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PlagiSense AI datasets and build sentence-level splits."
    )
    parser.add_argument("--datasets-dir", default="datasets")
    parser.add_argument("--output-dir", default="datasets/sentence_level")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--include-paraphrase-corpora", action="store_true")
    parser.add_argument("--include-webis-accepted", action="store_true")
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--min-words", type=int, default=4)
    parser.add_argument("--max-sentences-per-passage", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    inspection = inspect_existing_datasets(args.datasets_dir)
    if args.inspect_only:
        print(json.dumps(inspection, indent=2))
        return 0

    cfg = SentenceDatasetConfig(
        datasets_dir=args.datasets_dir,
        output_dir=args.output_dir,
        include_paraphrase_corpora=args.include_paraphrase_corpora,
        include_webis_accepted=args.include_webis_accepted,
        min_chars=args.min_chars,
        min_words=args.min_words,
        max_sentences_per_passage=args.max_sentences_per_passage,
        random_state=args.seed,
    )
    try:
        result = build_sentence_level_dataset(cfg, write_outputs=True)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    stats = result["stats"]
    print("=== Sentence-Level Dataset Built ===")
    print(f"Output directory : {args.output_dir}")
    print(f"Total rows       : {stats['final_row_count']}")
    print(f"Splits           : {stats['split_counts']}")
    print(f"Unique groups    : {stats['unique_groups_total']}")
    print(f"Leakage total    : {stats['leakage_checks']['total_leakage_violations']}")
    print("\nClass distribution:")
    print(result["class_distribution"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
