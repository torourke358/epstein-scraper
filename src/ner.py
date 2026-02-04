"""Named-entity recognition pipeline.

Follows the RLM pattern: regex first, then spaCy NER, then targeted LLM
calls only when needed.

Phase 1 — Regex pass (fast, free):
    Dictionary/alias matching against known_associates.json with careful
    word-boundary handling and short-name guards.

Phase 2 — spaCy NER pass (catches unknown PERSON entities):
    Runs en_core_web_lg over each document, keeps PERSON entities that
    were NOT already found by regex, and promotes any name appearing 3+
    times across the corpus to a new entity record.

Both phases write to the ``mentions`` and ``entities`` Supabase tables
and flip each document's status to ``processed``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import settings
from src import db

logger = logging.getLogger(__name__)

# =====================================================================
# Known-associates data
# =====================================================================

_KNOWN_ASSOCIATES: list[dict] | None = None


def _load_known_associates() -> list[dict]:
    global _KNOWN_ASSOCIATES
    if _KNOWN_ASSOCIATES is not None:
        return _KNOWN_ASSOCIATES
    path = Path(__file__).resolve().parent.parent / "data" / "known_associates.json"
    with open(path, encoding="utf-8") as f:
        _KNOWN_ASSOCIATES = json.load(f)
    logger.info("Loaded %d known associates from seed file", len(_KNOWN_ASSOCIATES))
    return _KNOWN_ASSOCIATES


# Aliases that are too short / ambiguous to match as bare last names.
# For these we require the full canonical form, a title prefix, or a
# first-initial prefix to fire.
_SHORT_AMBIGUOUS: set[str] = {
    "black", "allen", "ross", "lewis", "perry", "beck", "band", "lloyd",
    "wild", "bloom", "rose", "bass", "gee", "sweet", "barr",
}


def _build_alias_entries() -> list[tuple[str, str, bool]]:
    """Return a list of (alias_lower, canonical, needs_guard) tuples.

    ``needs_guard`` is True for short / ambiguous single-word aliases
    that should only match in specific contexts (title prefix, etc.).
    Sorted longest-first so we prefer longer matches.
    """
    associates = _load_known_associates()
    entries: list[tuple[str, str, bool]] = []
    for entry in associates:
        canonical = entry["canonical"]
        all_names = [canonical] + entry.get("aliases", [])
        for name in all_names:
            low = name.lower().strip()
            if not low:
                continue
            needs_guard = low in _SHORT_AMBIGUOUS
            entries.append((low, canonical, needs_guard))
    # Longest first → prefer "Bill Clinton" over "Clinton"
    entries.sort(key=lambda t: len(t[0]), reverse=True)
    return entries


# Pre-compiled title prefixes for the short-name guard.
_TITLE_PREFIX = re.compile(
    r"(?:Mr|Mrs|Ms|Dr|Prof|Sen|Gov|Judge|Chief|Det|Rep|Attorney General|AG|Secretary|Lord|Sir|Prince|HRH)"
    r"\.?\s+$",
    re.IGNORECASE,
)


# =====================================================================
# Phase 1 — Regex pass
# =====================================================================


def _regex_pass(text: str) -> list[dict[str, Any]]:
    """Run regex / dictionary matching over *text*.

    Returns a list of mention dicts (canonical, raw_text, char_offset,
    context_snippet, page_number, extraction_method, confidence).
    """
    alias_entries = _build_alias_entries()
    mentions: list[dict[str, Any]] = []
    found_spans: list[tuple[int, int]] = []

    # Rough page estimation: split on form-feed or double-newline
    page_breaks = [m.start() for m in re.finditer(r"\f", text)]
    if not page_breaks:
        page_breaks = [m.start() for m in re.finditer(r"\n\n\n+", text)]
    # Prepend 0 so we can bisect
    page_starts = [0] + page_breaks

    def _estimate_page(offset: int) -> int:
        """1-based page number from char offset."""
        # Binary search through page_starts
        lo, hi = 0, len(page_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if page_starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1  # 1-based

    text_lower = text.lower()

    for alias_lower, canonical, needs_guard in alias_entries:
        pattern = r"\b" + re.escape(alias_lower) + r"\b"
        for m in re.finditer(pattern, text_lower):
            start, end = m.start(), m.end()

            # Skip overlaps with already-found (longer) matches
            if any(s <= start < e or s < end <= e for s, e in found_spans):
                continue

            # ── Short-name guard ──────────────────────────────────
            if needs_guard:
                # Accept if preceded by a title ("Mr. Black") …
                prefix_window = text[max(0, start - 25):start]
                if not _TITLE_PREFIX.search(prefix_window):
                    # … or if the original text is capitalized (proper noun)
                    raw = text[start:end]
                    if raw[0].islower():
                        continue
                    # … or skip entirely if it's a single very common word
                    # appearing in an all-lowercase context
                    ctx = text[max(0, start - 5):min(len(text), end + 5)]
                    if ctx == ctx.lower():
                        continue

            found_spans.append((start, end))

            ctx_start = max(0, start - 200)
            ctx_end = min(len(text), end + 200)
            snippet = text[ctx_start:ctx_end].replace("\n", " ").strip()

            mentions.append({
                "canonical": canonical,
                "raw_text": text[start:end],
                "char_offset": start,
                "context_snippet": snippet[:500],
                "page_number": _estimate_page(start),
                "extraction_method": "regex",
                "confidence": 0.95,
            })

    return mentions


# =====================================================================
# Phase 2 — spaCy NER pass
# =====================================================================

_NLP = None  # lazy-loaded spaCy model


def _get_nlp():
    """Load spaCy model once."""
    global _NLP
    if _NLP is not None:
        return _NLP

    import spacy

    for model in ("en_core_web_lg", "en_core_web_sm"):
        try:
            _NLP = spacy.load(model, disable=["tagger", "lemmatizer", "textcat"])
            logger.info("Loaded spaCy model: %s", model)
            return _NLP
        except OSError:
            continue

    raise RuntimeError(
        "No spaCy model found.  Install one with:  "
        "python -m spacy download en_core_web_lg"
    )


def _spacy_pass(
    text: str,
    regex_canonicals_in_doc: set[str],
) -> list[dict[str, Any]]:
    """Run spaCy NER and return PERSON mentions not already found by regex.

    Only returns entities whose text does NOT match a canonical name that
    was already captured in the regex pass *for this document*.
    """
    nlp = _get_nlp()

    # spaCy has a max length; chunk if necessary
    max_len = nlp.max_length
    chunks: list[str] = []
    offsets: list[int] = []
    for i in range(0, len(text), max_len):
        chunks.append(text[i : i + max_len])
        offsets.append(i)

    mentions: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    for chunk, base_offset in zip(chunks, offsets):
        doc = nlp(chunk)
        for ent in doc.ents:
            if ent.label_ != "PERSON":
                continue

            raw = ent.text.strip()
            if len(raw) < 3:
                continue

            abs_start = base_offset + ent.start_char
            abs_end = base_offset + ent.end_char

            # De-dup within this document
            span_key = (abs_start, abs_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            # Skip if regex already captured this exact canonical
            if raw in regex_canonicals_in_doc:
                continue

            ctx_start = max(0, abs_start - 200)
            ctx_end = min(len(text), abs_end + 200)
            snippet = text[ctx_start:ctx_end].replace("\n", " ").strip()

            mentions.append({
                "canonical": raw,  # tentative — may be merged later
                "raw_text": raw,
                "char_offset": abs_start,
                "context_snippet": snippet[:500],
                "page_number": None,
                "extraction_method": "spacy",
                "confidence": 0.80,
            })

    return mentions


# =====================================================================
# Entity seeding / lookup helpers
# =====================================================================


def seed_entities_from_known_associates() -> dict[str, str]:
    """Upsert every known associate into the entities table.

    Returns mapping canonical_name -> entity_id.
    """
    associates = _load_known_associates()
    lookup: dict[str, str] = {}

    for entry in associates:
        result = db.upsert_entity(
            canonical_name=entry["canonical"],
            aliases=entry.get("aliases", []),
            entity_type="PERSON",
        )
        if result and "id" in result:
            lookup[entry["canonical"]] = result["id"]

    # Reload everything (catches any already-existing rows)
    for ent in db.get_all_entities():
        lookup[ent["canonical_name"]] = ent["id"]

    logger.info("Entity lookup seeded with %d entries", len(lookup))
    return lookup


def _ensure_entity(canonical: str, lookup: dict[str, str]) -> str | None:
    """Return entity_id for *canonical*, creating the entity if needed."""
    if canonical in lookup:
        return lookup[canonical]
    result = db.upsert_entity(
        canonical_name=canonical,
        aliases=[],
        entity_type="PERSON",
    )
    if result and "id" in result:
        lookup[canonical] = result["id"]
        return result["id"]
    return None


# =====================================================================
# Document-level processing
# =====================================================================


def _process_document(
    doc: dict,
    text: str,
    entity_lookup: dict[str, str],
    spacy_corpus_counter: Counter,
    run_spacy: bool,
) -> tuple[int, int, set[str]]:
    """Run NER on one document.

    Returns (regex_mention_count, spacy_mention_count, canonical_names_found).
    """
    # ── Phase 1: Regex ────────────────────────────────────────────
    regex_mentions = _regex_pass(text)

    regex_canonicals = {m["canonical"] for m in regex_mentions}

    db_rows: list[dict[str, Any]] = []
    for m in regex_mentions:
        eid = _ensure_entity(m["canonical"], entity_lookup)
        if eid is None:
            continue
        db_rows.append({
            "document_id": doc["id"],
            "entity_id": eid,
            "raw_text": m["raw_text"],
            "context_snippet": m["context_snippet"],
            "page_number": m["page_number"],
            "char_offset": m["char_offset"],
            "extraction_method": m["extraction_method"],
            "confidence": m["confidence"],
        })

    regex_count = len(db_rows)

    # ── Phase 2: spaCy ────────────────────────────────────────────
    spacy_count = 0
    spacy_canonicals: set[str] = set()
    if run_spacy:
        try:
            spacy_mentions = _spacy_pass(text, regex_canonicals)
        except Exception as exc:
            logger.warning("spaCy pass failed for %s: %s", doc["filename"], exc)
            spacy_mentions = []

        # Only keep names seen 3+ times across the corpus
        for m in spacy_mentions:
            spacy_corpus_counter[m["canonical"]] += 1

        for m in spacy_mentions:
            if spacy_corpus_counter[m["canonical"]] < 3:
                continue
            eid = _ensure_entity(m["canonical"], entity_lookup)
            if eid is None:
                continue
            db_rows.append({
                "document_id": doc["id"],
                "entity_id": eid,
                "raw_text": m["raw_text"],
                "context_snippet": m["context_snippet"],
                "page_number": m["page_number"],
                "char_offset": m["char_offset"],
                "extraction_method": m["extraction_method"],
                "confidence": m["confidence"],
            })
            spacy_canonicals.add(m["canonical"])
            spacy_count += 1

    # ── Persist ───────────────────────────────────────────────────
    if db_rows:
        db.insert_mentions_batch(db_rows)

    all_canonicals = regex_canonicals | spacy_canonicals
    return regex_count, spacy_count, all_canonicals


# =====================================================================
# Batch orchestration
# =====================================================================

BATCH_SIZE = 50


def _fetch_doc_text(doc_id: str) -> str | None:
    """Fetch full_text for a document from document_texts."""
    client = db.get_client()
    resp = (
        client.table("document_texts")
        .select("full_text")
        .eq("document_id", doc_id)
        .limit(1)
        .execute()
    )
    if resp.data and resp.data[0].get("full_text"):
        return resp.data[0]["full_text"]
    return None


def run_ner_all(limit: int = 5000, run_spacy: bool = True) -> dict[str, int]:
    """Run the full NER pipeline on all extracted documents.

    Returns a summary dict with keys:
        total_regex, total_spacy, total_mentions, docs_processed,
        unique_entities.
    """
    # ── Seed entities ─────────────────────────────────────────────
    entity_lookup = seed_entities_from_known_associates()

    # ── Gather documents ──────────────────────────────────────────
    docs = db.get_documents_by_status("extracted", limit=limit)
    total_docs = len(docs)
    logger.info("Found %d extracted documents for NER", total_docs)
    if total_docs == 0:
        return {"total_regex": 0, "total_spacy": 0, "total_mentions": 0,
                "docs_processed": 0, "unique_entities": 0}

    # ── Process in batches ────────────────────────────────────────
    total_regex = 0
    total_spacy = 0
    docs_processed = 0
    docs_failed = 0
    spacy_corpus_counter: Counter = Counter()  # cross-doc name frequency
    mentioned_entities: set[str] = set()
    batch_start_time = time.monotonic()

    for idx, doc in enumerate(docs, 1):
        text = _fetch_doc_text(doc["id"])
        if text is None:
            logger.warning("No text for doc %s (%s)", doc["id"], doc["filename"])
            continue

        try:
            rc, sc, found_names = _process_document(
                doc, text, entity_lookup, spacy_corpus_counter, run_spacy,
            )
            total_regex += rc
            total_spacy += sc
            docs_processed += 1
            mentioned_entities.update(found_names)

            db.update_document(doc["id"], {
                "status": "processed",
                "processed_at": datetime.now(timezone.utc).isoformat(),
            })

        except Exception as exc:
            logger.error("NER failed for %s: %s", doc["filename"], exc)
            db.update_document(doc["id"], {
                "status": "failed",
                "error_message": f"NER error: {str(exc)[:400]}",
            })
            docs_failed += 1

        # ── Batch progress log ────────────────────────────────────
        if idx % BATCH_SIZE == 0 or idx == total_docs:
            elapsed = time.monotonic() - batch_start_time
            rate = idx / elapsed if elapsed > 0 else 0
            remaining = (total_docs - idx) / rate if rate > 0 else 0
            logger.info(
                "Processed %d/%d documents  "
                "(regex=%d, spacy=%d, failed=%d)  "
                "| %.1f docs/s  ~%.0fs remaining",
                idx, total_docs,
                total_regex, total_spacy, docs_failed,
                rate, remaining,
            )

    summary = {
        "total_regex": total_regex,
        "total_spacy": total_spacy,
        "total_mentions": total_regex + total_spacy,
        "docs_processed": docs_processed,
        "unique_entities": len(mentioned_entities),
    }

    logger.info(
        "NER complete -- %d mentions (%d regex + %d spacy) "
        "across %d docs, %d unique entities",
        summary["total_mentions"],
        total_regex, total_spacy,
        docs_processed,
        summary["unique_entities"],
    )
    return summary
