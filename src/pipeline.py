"""Master pipeline orchestrator.

Provides a click CLI for running the full pipeline or individual steps,
checking status, exporting results, and retrying failed documents.

Usage::

    python -m src.pipeline run --all
    python -m src.pipeline run --step crawl
    python -m src.pipeline run --step disambiguate --max-calls 200
    python -m src.pipeline status
    python -m src.pipeline export --format csv --output results.csv
    python -m src.pipeline retry --step extract
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import click

from src.config import settings

logger = logging.getLogger(__name__)

STEPS = ("crawl", "download", "extract", "ner", "disambiguate")

# Previous status that a failed document should be reset to for retry.
_RETRY_RESET_STATUS = {
    "download": "discovered",
    "extract": "downloaded",
    "ner": "extracted",
}

# =====================================================================
# Logging
# =====================================================================


def setup_logging() -> None:
    """Configure logging to console + date-stamped file.

    Safe to call multiple times — skips reconfiguration if handlers
    are already attached to the root logger.
    """
    root = logging.getLogger()
    if root.handlers:
        return

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"pipeline_{date.today().isoformat()}.log"

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


# =====================================================================
# Individual step runners
# =====================================================================


def _run_crawl(**_kw: Any) -> dict[str, Any]:
    from src.crawler import crawl_all

    docs = crawl_all()
    return {"step": "crawl", "new_documents": len(docs)}


def _run_download(limit: int = 5000, **_kw: Any) -> dict[str, Any]:
    from src.downloader import download_all

    count = download_all(limit=limit)
    return {"step": "download", "downloaded": count}


def _run_extract(limit: int = 5000, **_kw: Any) -> dict[str, Any]:
    from src.extractor import extract_all

    count = extract_all(limit=limit)
    return {"step": "extract", "extracted": count}


def _run_ner(
    limit: int = 5000, no_spacy: bool = False, **_kw: Any,
) -> dict[str, Any]:
    from src.ner import run_ner_all

    summary = run_ner_all(limit=limit, run_spacy=not no_spacy)
    summary["step"] = "ner"
    return summary


def _run_disambiguate(
    max_calls: int = 100, dry_run: bool = False, **_kw: Any,
) -> dict[str, Any]:
    from src.disambiguator import run_disambiguation

    summary = run_disambiguation(max_calls=max_calls, dry_run=dry_run)
    summary["step"] = "disambiguate"
    return summary


_STEP_RUNNERS = {
    "crawl": _run_crawl,
    "download": _run_download,
    "extract": _run_extract,
    "ner": _run_ner,
    "disambiguate": _run_disambiguate,
}


# =====================================================================
# Summary printing
# =====================================================================


def _print_step_summary(result: dict[str, Any]) -> None:
    step = result.get("step", "?")
    click.echo()
    click.echo("=" * 60)
    click.echo(f"  {step.upper()} COMPLETE")
    click.echo("=" * 60)
    for key, val in result.items():
        if key == "step":
            continue
        label = key.replace("_", " ").title()
        if isinstance(val, int):
            click.echo(f"  {label:<30s}: {val:>8,}")
        elif isinstance(val, float):
            click.echo(f"  {label:<30s}: {val:>8.2f}")
        else:
            click.echo(f"  {label:<30s}: {val}")
    click.echo("=" * 60)
    click.echo()


# =====================================================================
# Stale-document check
# =====================================================================


def _check_stale_documents() -> int:
    """Requeue documents stuck for >24 h and return count requeued."""
    from src import db

    requeued = 0
    for status, prev_status in [("downloaded", "discovered"),
                                ("extracted", "downloaded")]:
        stale = db.get_stale_documents(status, hours=24)
        for doc in stale:
            db.update_document(doc["id"], {"status": prev_status})
            logger.warning(
                "Requeued stale doc %s (%s -> %s)",
                doc.get("filename", doc["id"]), status, prev_status,
            )
            requeued += 1
    if requeued:
        click.echo(f"  Requeued {requeued} stale document(s)")
    return requeued


# =====================================================================
# Public helpers (kept for backward-compat with scripts/)
# =====================================================================


def run_full_pipeline() -> None:
    """Run all pipeline stages in sequence (legacy helper)."""
    setup_logging()
    _check_stale_documents()
    for step_name in STEPS:
        logger.info("====== STAGE: %s ======", step_name.upper())
        result = _STEP_RUNNERS[step_name]()
        _print_step_summary(result)
    logger.info("Full pipeline complete.")


# =====================================================================
# Click CLI
# =====================================================================


@click.group()
def cli() -> None:
    """Epstein Scraper Pipeline — crawl, download, extract, NER, disambiguate."""
    setup_logging()


# ── run ──────────────────────────────────────────────────────────────


@cli.command()
@click.option("--all", "run_all", is_flag=True, help="Run every pipeline step in order.")
@click.option(
    "--step", type=click.Choice(STEPS, case_sensitive=False),
    help="Run a single pipeline step.",
)
@click.option("--limit", type=int, default=5000, show_default=True,
              help="Max documents to process (download/extract/ner).")
@click.option("--max-calls", type=int, default=100, show_default=True,
              help="Max Claude API calls (disambiguate only).")
@click.option("--no-spacy", is_flag=True, help="Skip spaCy NER pass (ner only).")
@click.option("--dry-run", is_flag=True,
              help="Identify ambiguities without calling Claude (disambiguate only).")
def run(
    run_all: bool,
    step: str | None,
    limit: int,
    max_calls: int,
    no_spacy: bool,
    dry_run: bool,
) -> None:
    """Run the pipeline (all steps or a single step)."""
    if not run_all and step is None:
        raise click.UsageError("Provide either --all or --step <name>.")

    kwargs = dict(limit=limit, max_calls=max_calls, no_spacy=no_spacy, dry_run=dry_run)

    _check_stale_documents()

    steps_to_run = list(STEPS) if run_all else [step]
    for name in steps_to_run:
        logger.info("====== STAGE: %s ======", name.upper())
        result = _STEP_RUNNERS[name](**kwargs)
        _print_step_summary(result)

    logger.info("Pipeline run finished.")


# ── status ───────────────────────────────────────────────────────────


@cli.command()
def status() -> None:
    """Show pipeline status and top entities."""
    from src import db

    # Try RPC first, fall back to manual counts
    rpc_data = db.get_pipeline_status_rpc()

    if rpc_data:
        _print_status_from_rpc(rpc_data)
        _print_top_entities(db)
        click.echo()
        return

    # ── Manual status ─────────────────────────────────────────────
    counts = db.get_document_status_counts()
    discovered = counts.get("discovered", 0)
    downloaded = counts.get("downloaded", 0)
    extracted = counts.get("extracted", 0)
    processed = counts.get("processed", 0)
    failed = counts.get("failed", 0)
    total = discovered + downloaded + extracted + processed + failed

    entity_count = db.count_rows("entities")
    mention_count = db.count_rows("mentions")
    spacy_pending = db.count_rows("mentions", extraction_method="spacy")

    click.echo()
    click.echo("=== Epstein Scraper Pipeline Status ===")
    click.echo()
    click.echo(f"  Documents discovered: {total:>7,}")

    def _pct(part: int, whole: int) -> str:
        return f"({part / whole * 100:.1f}%)" if whole else ""

    dl_total = downloaded + extracted + processed
    click.echo(f"  Documents downloaded: {dl_total:>7,}  {_pct(dl_total, total)}")

    ex_total = extracted + processed
    click.echo(
        f"  Documents extracted:  {ex_total:>7,}  "
        f"{_pct(ex_total, dl_total) if dl_total else ''}"
    )
    click.echo(
        f"  Documents processed:  {processed:>7,}  "
        f"{_pct(processed, ex_total) if ex_total else ''}"
    )
    click.echo(f"  Documents failed:     {failed:>7,}  {_pct(failed, total)}")
    click.echo()
    click.echo(f"  Unique entities found: {entity_count:>6,}")
    click.echo(f"  Total mentions:        {mention_count:>6,}")
    click.echo(f"  Disambiguation pending:{spacy_pending:>6,}")

    _print_top_entities(db)
    click.echo()


def _print_top_entities(db_mod: Any) -> None:
    """Print top 10 entities by mention count."""
    db_mod.refresh_mention_counts()
    top = db_mod.get_mention_counts_top(limit=10)
    if top:
        click.echo()
        click.echo("  Top 10 Most Mentioned:")
        for i, row in enumerate(top, 1):
            name = row.get("canonical_name", row.get("entity_name", "?"))
            mc = row.get("mention_count", 0)
            dc = row.get("document_count", "")
            doc_str = f" across {dc:,} docs" if isinstance(dc, int) else ""
            click.echo(f"  {i:>3}. {name:<28s} -- {mc:>6,} mentions{doc_str}")
    else:
        _print_top_from_mentions(db_mod, limit=10)


def _print_status_from_rpc(data: dict) -> None:
    """Pretty-print status returned by the get_pipeline_status RPC."""
    click.echo()
    click.echo("=== Epstein Scraper Pipeline Status ===")
    click.echo()
    for key, val in data.items():
        label = key.replace("_", " ").title()
        if isinstance(val, (int, float)):
            click.echo(f"  {label:<30s}: {val:>8,}")
        else:
            click.echo(f"  {label:<30s}: {val}")
    click.echo()


def _print_top_from_mentions(db_mod: Any, limit: int = 10) -> None:
    """Aggregate top entities directly from the mentions table."""
    from collections import Counter

    client = db_mod.get_client()
    resp = (
        client.table("mentions")
        .select("entity_id, entities(canonical_name)")
        .execute()
    )
    if not resp.data:
        return
    counts: Counter[str] = Counter()
    for row in resp.data:
        ent = row.get("entities")
        if ent:
            counts[ent.get("canonical_name", "?")] += 1

    click.echo()
    click.echo("  Top 10 Most Mentioned:")
    for i, (name, count) in enumerate(counts.most_common(limit), 1):
        click.echo(f"  {i:>3}. {name:<28s} -- {count:>6,} mentions")


# ── export ───────────────────────────────────────────────────────────


@cli.command()
@click.option("--format", "fmt", type=click.Choice(["csv", "json"]),
              default="csv", show_default=True)
@click.option("--output", "-o", required=True, type=click.Path(),
              help="Output file path.")
def export(fmt: str, output: str) -> None:
    """Export entity mention data to CSV or JSON."""
    from src import db

    click.echo("Fetching mention data ...")
    mentions = db.get_all_mentions_with_entities()
    doc_lookup = db.get_documents_lookup()
    click.echo(f"  {len(mentions):,} mentions, {len(doc_lookup):,} documents")

    # ── Aggregate by entity ───────────────────────────────────────
    entities: dict[str, dict[str, Any]] = {}
    for m in mentions:
        ent = m.get("entities") or {}
        name = ent.get("canonical_name", "unknown")
        etype = ent.get("entity_type", "")

        if name not in entities:
            entities[name] = {
                "entity_name": name,
                "entity_type": etype,
                "total_mentions": 0,
                "document_ids": set(),
                "sections": set(),
                "doc_types": set(),
                "mentions": [],
            }

        rec = entities[name]
        rec["total_mentions"] += 1

        doc_id = m.get("document_id", "")
        rec["document_ids"].add(doc_id)

        doc = doc_lookup.get(doc_id, {})
        if doc.get("section"):
            rec["sections"].add(doc["section"])
        if doc.get("doc_type"):
            rec["doc_types"].add(doc["doc_type"])

        rec["mentions"].append({
            "document": doc.get("filename", doc_id),
            "raw_text": m.get("raw_text", ""),
            "context_snippet": m.get("context_snippet", ""),
            "page_number": m.get("page_number"),
            "char_offset": m.get("char_offset"),
            "extraction_method": m.get("extraction_method", ""),
            "confidence": m.get("confidence"),
        })

    # Sort by mention count descending
    sorted_entities = sorted(
        entities.values(), key=lambda e: e["total_mentions"], reverse=True,
    )

    out_path = Path(output)
    if fmt == "csv":
        _export_csv(sorted_entities, out_path)
    else:
        _export_json(sorted_entities, out_path)

    click.echo(f"Exported {len(sorted_entities)} entities to {out_path}")


def _export_csv(entities: list[dict], path: Path) -> None:
    fieldnames = [
        "entity_name", "entity_type", "total_mentions",
        "unique_documents", "sections", "doc_types",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ent in entities:
            writer.writerow({
                "entity_name": ent["entity_name"],
                "entity_type": ent["entity_type"],
                "total_mentions": ent["total_mentions"],
                "unique_documents": len(ent["document_ids"]),
                "sections": "; ".join(sorted(ent["sections"])),
                "doc_types": "; ".join(sorted(ent["doc_types"])),
            })


def _export_json(entities: list[dict], path: Path) -> None:
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_entities": len(entities),
        "total_mentions": sum(e["total_mentions"] for e in entities),
        "entities": [],
    }
    for ent in entities:
        output["entities"].append({
            "entity_name": ent["entity_name"],
            "entity_type": ent["entity_type"],
            "total_mentions": ent["total_mentions"],
            "unique_documents": len(ent["document_ids"]),
            "sections": sorted(ent["sections"]),
            "doc_types": sorted(ent["doc_types"]),
            "mentions": ent["mentions"],
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)


# ── retry ────────────────────────────────────────────────────────────


@cli.command()
@click.option(
    "--step", required=True,
    type=click.Choice(["download", "extract", "ner"], case_sensitive=False),
    help="Which step's failures to retry.",
)
def retry(step: str) -> None:
    """Reset failed documents so they are retried on the next run."""
    from src import db

    new_status = _RETRY_RESET_STATUS[step]
    failed_docs = db.get_failed_documents()

    # Determine which failed docs belong to this step based on timestamps.
    #   download failures: have discovered_at, no downloaded_at
    #   extract failures:  have downloaded_at, no extracted_at
    #   ner failures:      have extracted_at, no processed_at
    ts_checks = {
        "download": ("discovered_at", "downloaded_at"),
        "extract": ("downloaded_at", "extracted_at"),
        "ner": ("extracted_at", "processed_at"),
    }
    need_field, lack_field = ts_checks[step]

    requeued = 0
    for doc in failed_docs:
        if doc.get(need_field) and not doc.get(lack_field):
            db.update_document(doc["id"], {
                "status": new_status,
                "error_message": None,
            })
            requeued += 1
            logger.info(
                "Reset %s -> %s for retry", doc.get("filename", doc["id"]), new_status,
            )

    click.echo(f"Reset {requeued} failed document(s) to '{new_status}' for {step} retry.")
    if requeued == 0 and failed_docs:
        click.echo(
            f"  ({len(failed_docs)} failed docs exist but none match the '{step}' step.)"
        )


# =====================================================================
# Entry point
# =====================================================================

if __name__ == "__main__":
    cli()
