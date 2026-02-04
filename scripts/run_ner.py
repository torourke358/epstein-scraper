#!/usr/bin/env python3
"""Run the NER pipeline.

1. Ensures spaCy model is available (downloads if missing).
2. Runs regex pass + spaCy pass on all extracted documents.
3. Prints summary stats and top-20 entities by mention count.
4. Refreshes the mention_counts materialized view.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import setup_logging


def _ensure_spacy_model(model: str = "en_core_web_lg") -> None:
    """Download the spaCy model if it isn't already installed."""
    try:
        import spacy
        spacy.load(model)
        print(f"spaCy model '{model}' is already installed.")
    except OSError:
        print(f"Downloading spaCy model '{model}' ...")
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "spacy", "download", model],
        )
        print(f"spaCy model '{model}' installed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NER on extracted documents")
    parser.add_argument(
        "--no-spacy", action="store_true",
        help="Skip the spaCy NER pass (regex only)",
    )
    parser.add_argument(
        "--limit", type=int, default=5000,
        help="Max documents to process (default 5000)",
    )
    args = parser.parse_args()

    setup_logging()

    run_spacy = not args.no_spacy
    if run_spacy:
        _ensure_spacy_model()

    # ── Run NER ───────────────────────────────────────────────────
    from src.ner import run_ner_all
    summary = run_ner_all(limit=args.limit, run_spacy=run_spacy)

    # ── Summary ───────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  NER SUMMARY")
    print("=" * 60)
    print(f"  Documents processed : {summary['docs_processed']}")
    print(f"  Total mentions      : {summary['total_mentions']}")
    print(f"    Regex mentions    : {summary['total_regex']}")
    print(f"    spaCy mentions    : {summary['total_spacy']}")
    print(f"  Unique entities     : {summary['unique_entities']}")
    print("=" * 60)
    print()

    # ── Refresh materialized view ─────────────────────────────────
    from src import db
    db.refresh_mention_counts()

    # ── Top 20 entities ───────────────────────────────────────────
    top = db.get_mention_counts_top(limit=20)
    if top:
        print("  TOP 20 ENTITIES BY MENTION COUNT")
        print("  " + "-" * 50)
        for i, row in enumerate(top, 1):
            name = row.get("canonical_name", row.get("entity_name", "?"))
            count = row.get("mention_count", 0)
            print(f"  {i:>3}.  {name:<35s}  {count:>5d}")
        print()
    else:
        # Fallback: aggregate from mentions table directly
        print("  (mention_counts view not available, querying manually)")
        client = db.get_client()
        # Fetch all mentions joined with entities
        resp = (
            client.table("mentions")
            .select("entity_id, entities(canonical_name)")
            .execute()
        )
        if resp.data:
            from collections import Counter
            counts: Counter[str] = Counter()
            for row in resp.data:
                ent = row.get("entities")
                if ent:
                    name = ent.get("canonical_name", "?")
                    counts[name] += 1
            print("  TOP 20 ENTITIES BY MENTION COUNT")
            print("  " + "-" * 50)
            for i, (name, count) in enumerate(counts.most_common(20), 1):
                print(f"  {i:>3}.  {name:<35s}  {count:>5d}")
            print()

    print("Done.")


if __name__ == "__main__":
    main()
