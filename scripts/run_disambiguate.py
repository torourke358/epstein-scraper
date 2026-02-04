#!/usr/bin/env python3
"""Run entity disambiguation via Claude API.

Finds ambiguous entity mentions (last-name-only matches, spaCy fuzzy
matches) and uses Claude to resolve them.  Also runs an entity
merge/dedup pass to consolidate duplicate records.

Usage:
    python scripts/run_disambiguate.py                  # default: up to 100 API calls
    python scripts/run_disambiguate.py --dry-run        # identify ambiguities, no API calls
    python scripts/run_disambiguate.py --max-calls 50   # cap at 50 API calls
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Disambiguate entities via Claude API",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Identify ambiguous mentions without calling Claude",
    )
    parser.add_argument(
        "--max-calls", type=int, default=100,
        help="Maximum Claude API calls per run (default 100)",
    )
    args = parser.parse_args()

    setup_logging()

    from src.disambiguator import run_disambiguation
    summary = run_disambiguation(
        max_calls=args.max_calls,
        dry_run=args.dry_run,
    )

    # ── Summary ────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  DISAMBIGUATION SUMMARY")
    print("=" * 60)
    print(f"  Ambiguous mentions found : {summary['ambiguous_found']}")
    print(f"  API calls made           : {summary['calls_made']}")
    print(f"  Successfully resolved    : {summary['resolved']}")
    print(f"  Failed / uncertain       : {summary['failed']}")
    print(f"  Entity merges            : {summary['merges']}")
    print(f"  Input tokens             : {summary['total_input_tokens']:,}")
    print(f"  Output tokens            : {summary['total_output_tokens']:,}")

    # Estimate cost (Sonnet pricing: $3/1M input, $15/1M output)
    in_cost = summary["total_input_tokens"] / 1_000_000 * 3.0
    out_cost = summary["total_output_tokens"] / 1_000_000 * 15.0
    total_cost = in_cost + out_cost
    print(f"  Estimated API cost       : ${total_cost:.4f}")
    print("=" * 60)
    print()
    print("Done.")


if __name__ == "__main__":
    main()
