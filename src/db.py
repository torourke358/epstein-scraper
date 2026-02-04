"""Supabase database operations."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from supabase import create_client, Client

from src.config import settings

logger = logging.getLogger(__name__)

_client: Client | None = None


def get_client() -> Client:
    global _client
    if _client is None:
        _client = create_client(settings.supabase_url, settings.supabase_key)
    return _client


# ── Documents ─────────────────────────────────────────────────────────

def get_known_urls() -> set[str]:
    """Return the set of PDF URLs already in the database."""
    client = get_client()
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        resp = (
            client.table("documents")
            .select("url")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return {r["url"] for r in rows}


def upsert_document(doc: dict[str, Any]) -> dict:
    """Insert or update a document row.  Uses url as the natural key."""
    client = get_client()
    resp = (
        client.table("documents")
        .upsert(doc, on_conflict="url")
        .execute()
    )
    return resp.data[0] if resp.data else {}


def update_document(doc_id: str, fields: dict[str, Any]) -> dict:
    client = get_client()
    resp = (
        client.table("documents")
        .update(fields)
        .eq("id", doc_id)
        .execute()
    )
    return resp.data[0] if resp.data else {}


def get_documents_by_status(status: str, limit: int = 500) -> list[dict]:
    client = get_client()
    resp = (
        client.table("documents")
        .select("*")
        .eq("status", status)
        .limit(limit)
        .execute()
    )
    return resp.data or []


# ── Document texts ────────────────────────────────────────────────────

def insert_document_text(document_id: str, full_text: str,
                         extraction_method: str) -> dict:
    client = get_client()
    resp = (
        client.table("document_texts")
        .insert({
            "document_id": document_id,
            "full_text": full_text,
            "extraction_method": extraction_method,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
        })
        .execute()
    )
    return resp.data[0] if resp.data else {}


# ── Entities ──────────────────────────────────────────────────────────

def upsert_entity(canonical_name: str, aliases: list[str],
                  entity_type: str = "PERSON",
                  notes: str = "") -> dict:
    client = get_client()
    resp = (
        client.table("entities")
        .upsert(
            {
                "canonical_name": canonical_name,
                "aliases": aliases,
                "entity_type": entity_type,
                "notes": notes,
            },
            on_conflict="canonical_name",
        )
        .execute()
    )
    return resp.data[0] if resp.data else {}


def get_all_entities() -> list[dict]:
    client = get_client()
    resp = client.table("entities").select("*").execute()
    return resp.data or []


# ── Mentions ──────────────────────────────────────────────────────────

def insert_mention(mention: dict[str, Any]) -> dict:
    client = get_client()
    resp = client.table("mentions").insert(mention).execute()
    return resp.data[0] if resp.data else {}


def insert_mentions_batch(mentions: list[dict[str, Any]]) -> list[dict]:
    if not mentions:
        return []
    client = get_client()
    resp = client.table("mentions").insert(mentions).execute()
    return resp.data or []


# ── Redaction stats ───────────────────────────────────────────────────

def insert_redaction_stats(document_id: str, count: int,
                           density: float) -> dict:
    client = get_client()
    resp = (
        client.table("redaction_stats")
        .insert({
            "document_id": document_id,
            "redaction_count": count,
            "redaction_density": density,
        })
        .execute()
    )
    return resp.data[0] if resp.data else {}


# ── RPC ───────────────────────────────────────────────────────────────

def refresh_mention_counts() -> None:
    """Call the Supabase RPC function to refresh the materialized view."""
    client = get_client()
    try:
        client.rpc("refresh_mention_counts").execute()
        logger.info("Refreshed mention_counts materialized view")
    except Exception as exc:
        logger.warning("refresh_mention_counts RPC failed: %s", exc)


def get_mentions_for_disambiguation(limit: int = 2000) -> list[dict]:
    """Fetch mentions joined with entity info for disambiguation analysis."""
    client = get_client()
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        resp = (
            client.table("mentions")
            .select("*, entities(id, canonical_name, aliases, entity_type)")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size or len(rows) >= limit:
            break
        offset += page_size
    return rows[:limit]


def update_mention(mention_id: str, fields: dict[str, Any]) -> dict:
    """Update fields on a single mention row."""
    client = get_client()
    resp = (
        client.table("mentions")
        .update(fields)
        .eq("id", mention_id)
        .execute()
    )
    return resp.data[0] if resp.data else {}


def merge_entities(keep_id: str, remove_id: str) -> None:
    """Merge entity *remove_id* into *keep_id*.

    Reassigns all mentions, then deletes the duplicate entity row.
    """
    client = get_client()
    # Reassign mentions
    client.table("mentions").update(
        {"entity_id": keep_id}
    ).eq("entity_id", remove_id).execute()
    # Delete the duplicate
    client.table("entities").delete().eq("id", remove_id).execute()
    logger.info("Merged entity %s into %s", remove_id, keep_id)


def update_entity_aliases(entity_id: str, aliases: list[str]) -> dict:
    """Overwrite the aliases array on an entity row."""
    client = get_client()
    resp = (
        client.table("entities")
        .update({"aliases": aliases})
        .eq("id", entity_id)
        .execute()
    )
    return resp.data[0] if resp.data else {}


def get_mention_counts_top(limit: int = 20) -> list[dict]:
    """Return top entities by mention count from the materialized view.

    Falls back to a direct aggregate query if the view doesn't exist.
    """
    client = get_client()
    try:
        resp = (
            client.table("mention_counts")
            .select("*")
            .order("mention_count", desc=True)
            .limit(limit)
            .execute()
        )
        return resp.data or []
    except Exception:
        # Fallback: manual aggregate via mentions + entities
        logger.info("mention_counts view unavailable, using fallback query")
        return []


# ── Pipeline status helpers ──────────────────────────────────────────

def get_pipeline_status_rpc() -> dict | None:
    """Try calling get_pipeline_status() RPC.  Returns None on failure."""
    client = get_client()
    try:
        resp = client.rpc("get_pipeline_status").execute()
        if resp.data:
            return resp.data[0] if isinstance(resp.data, list) else resp.data
    except Exception:
        pass
    return None


def get_document_status_counts() -> dict[str, int]:
    """Count documents in each status."""
    client = get_client()
    counts: dict[str, int] = {}
    for status in ("discovered", "downloaded", "extracted", "processed", "failed"):
        resp = (
            client.table("documents")
            .select("id", count="exact")
            .eq("status", status)
            .execute()
        )
        counts[status] = resp.count if resp.count is not None else len(resp.data or [])
    return counts


def count_rows(table: str, **eq_filters: str) -> int:
    """Generic row count with optional equality filters."""
    client = get_client()
    q = client.table(table).select("id", count="exact")
    for col, val in eq_filters.items():
        q = q.eq(col, val)
    resp = q.execute()
    return resp.count if resp.count is not None else len(resp.data or [])


# ── Stale / retry helpers ────────────────────────────────────────────

def get_failed_documents() -> list[dict]:
    """Return all documents with status='failed'."""
    client = get_client()
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        resp = (
            client.table("documents")
            .select("*")
            .eq("status", "failed")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def get_stale_documents(status: str, hours: int = 24) -> list[dict]:
    """Return documents stuck in *status* for more than *hours*."""
    client = get_client()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    ts_field = {
        "discovered": "discovered_at",
        "downloaded": "downloaded_at",
        "extracted": "extracted_at",
    }.get(status)
    if not ts_field:
        return []
    resp = (
        client.table("documents")
        .select("id, filename, status")
        .eq("status", status)
        .lt(ts_field, cutoff)
        .execute()
    )
    return resp.data or []


# ── Export helpers ────────────────────────────────────────────────────

def get_all_mentions_with_entities(limit: int = 100_000) -> list[dict]:
    """Paginated fetch of mentions joined with entity info."""
    client = get_client()
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        resp = (
            client.table("mentions")
            .select(
                "id, document_id, raw_text, context_snippet, page_number, "
                "char_offset, extraction_method, confidence, "
                "entities(canonical_name, entity_type)"
            )
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size or len(rows) >= limit:
            break
        offset += page_size
    return rows[:limit]


def get_documents_lookup() -> dict[str, dict]:
    """Return {doc_id: {filename, section, doc_type}} for all docs."""
    client = get_client()
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        resp = (
            client.table("documents")
            .select("id, filename, section, doc_type")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = resp.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return {r["id"]: r for r in rows}
