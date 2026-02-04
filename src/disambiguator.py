"""Claude API-powered entity disambiguation.

Follows the RLM pattern: only call the LLM with small, targeted context
windows when programmatic methods can't resolve ambiguity.

Ambiguity detection:
  1. Last-name-only mentions that could map to multiple known people.
  2. spaCy-discovered PERSON entities that fuzzy-match multiple canonical
     names in the known-associates list.
  3. Single-word mentions matching a surname shared by 2+ associates.

Workflow:
  1. Build alias collision map and last-name index from known_associates.json.
  2. Query all mentions and identify ambiguous ones programmatically.
  3. For each ambiguous mention, send context_snippet + candidates list
     to Claude (claude-sonnet-4-20250514) for resolution.
  4. Update mention entity_id, extraction_method -> "claude",
     confidence -> API-returned value.
  5. Merge & dedup: consolidate entity records that represent the same
     person under different name forms.
  6. Refresh the mention_counts materialized view.

Cost control:
  - Only the context_snippet (~400 chars) is sent -- never full documents.
  - Max 256 output tokens per call.
  - Configurable --max-calls cap (default 100).
  - Token usage logged after each call and totalled at the end.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import settings
from src import db

logger = logging.getLogger(__name__)

# =====================================================================
# Anthropic client (lazy singleton)
# =====================================================================

_ANTHROPIC_CLIENT = None

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 256


def _get_client():
    global _ANTHROPIC_CLIENT
    if _ANTHROPIC_CLIENT is not None:
        return _ANTHROPIC_CLIENT
    import anthropic
    _ANTHROPIC_CLIENT = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return _ANTHROPIC_CLIENT


DISAMBIGUATION_PROMPT = """\
You are analyzing legal documents from the Epstein case. Given the text \
snippet below, determine which specific person the highlighted name refers to.

Highlighted name: "{raw_text}"
Context: "{context_snippet}"

Candidates (the name could refer to any of these people):
{candidates}

Respond with ONLY a JSON object -- no markdown, no explanation outside the JSON:
{{"canonical_name": "Full Name", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}

If you cannot determine which person, respond:
{{"canonical_name": null, "confidence": 0.0, "reasoning": "explanation"}}
"""


# =====================================================================
# Known-associates indices
# =====================================================================

def _load_known_associates() -> list[dict]:
    path = Path(__file__).resolve().parent.parent / "data" / "known_associates.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_collision_map() -> dict[str, list[str]]:
    """Return alias_lower -> [canonical, ...] for aliases mapping to 2+ people."""
    associates = _load_known_associates()
    alias_to_canonicals: dict[str, set[str]] = defaultdict(set)
    for entry in associates:
        canonical = entry["canonical"]
        for name in [canonical] + entry.get("aliases", []):
            low = name.lower().strip()
            if low:
                alias_to_canonicals[low].add(canonical)
    return {
        alias: sorted(canonicals)
        for alias, canonicals in alias_to_canonicals.items()
        if len(canonicals) >= 2
    }


def _build_last_name_index() -> dict[str, list[str]]:
    """Return last_name_lower -> [canonical, ...] grouped by surname.

    Only returns surnames shared by 2+ known associates.
    """
    associates = _load_known_associates()
    index: dict[str, list[str]] = defaultdict(list)
    for entry in associates:
        canonical = entry["canonical"]
        parts = canonical.split()
        if parts:
            last = parts[-1].lower().rstrip(".")
            if len(last) >= 3:
                index[last].append(canonical)
    return {k: v for k, v in index.items() if len(v) >= 2}


# =====================================================================
# Ambiguity detection
# =====================================================================


def find_ambiguous_mentions(
    limit: int = 2000,
) -> list[tuple[dict, list[str]]]:
    """Identify mentions that need Claude disambiguation.

    Returns list of (mention_dict, candidate_canonical_names) tuples.
    """
    collision_map = _build_collision_map()
    last_name_index = _build_last_name_index()

    mentions = db.get_mentions_for_disambiguation(limit=limit)
    logger.info("Fetched %d mentions for disambiguation analysis", len(mentions))

    ambiguous: list[tuple[dict, list[str]]] = []

    for mention in mentions:
        raw_lower = mention.get("raw_text", "").lower().strip()
        method = mention.get("extraction_method", "")

        # Skip already-disambiguated mentions
        if method == "claude":
            continue

        candidates: list[str] = []

        # ── Check 1: direct alias collision ─────────────────────────
        if raw_lower in collision_map:
            candidates = collision_map[raw_lower]

        # ── Check 2: spaCy mention whose surname matches 2+ people ──
        if not candidates and method == "spacy":
            parts = mention.get("raw_text", "").split()
            if parts:
                last = parts[-1].lower().rstrip(".")
                if last in last_name_index:
                    candidates = last_name_index[last]

        # ── Check 3: single-word mention matching a shared surname ──
        if not candidates and " " not in raw_lower:
            if raw_lower in last_name_index:
                candidates = last_name_index[raw_lower]

        if len(candidates) >= 2:
            ambiguous.append((mention, candidates))

    logger.info(
        "Found %d ambiguous mentions requiring disambiguation", len(ambiguous)
    )
    return ambiguous


# =====================================================================
# Claude API disambiguation call
# =====================================================================


def disambiguate_mention(
    raw_text: str,
    context_snippet: str,
    candidates: list[str],
) -> tuple[dict[str, Any], int, int]:
    """Call Claude to resolve an ambiguous mention.

    Returns (result_dict, input_tokens, output_tokens).
    result_dict keys: canonical_name, confidence, reasoning.
    """
    if not settings.anthropic_api_key:
        logger.warning("No Anthropic API key; skipping disambiguation")
        return (
            {"canonical_name": None, "confidence": 0.0, "reasoning": "no API key"},
            0, 0,
        )

    client = _get_client()
    candidates_str = "\n".join(f"- {c}" for c in candidates)

    prompt = DISAMBIGUATION_PROMPT.format(
        raw_text=raw_text,
        context_snippet=context_snippet[:500],
        candidates=candidates_str,
    )

    input_tokens = 0
    output_tokens = 0
    response_text = ""

    try:
        message = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        response_text = message.content[0].text.strip()

        # Strip markdown code fences if present
        cleaned = response_text
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        result = json.loads(cleaned)
        return result, input_tokens, output_tokens

    except json.JSONDecodeError as exc:
        logger.error(
            "Bad JSON from Claude: %s | raw: %.200s", exc, response_text
        )
        return (
            {"canonical_name": None, "confidence": 0.0,
             "reasoning": f"JSON parse error: {exc}"},
            input_tokens, output_tokens,
        )
    except Exception as exc:
        logger.error("Disambiguation API call failed: %s", exc)
        return (
            {"canonical_name": None, "confidence": 0.0,
             "reasoning": f"API error: {exc}"},
            input_tokens, output_tokens,
        )


# =====================================================================
# Post-disambiguation: merge & dedup
# =====================================================================


def _merge_duplicate_entities() -> int:
    """Find and merge entity records that represent the same person.

    Checks whether any alias of a known associate exists as a separate
    entity row.  If so, reassigns all its mentions to the canonical
    entity and deletes the duplicate.

    Returns number of merges performed.
    """
    associates = _load_known_associates()
    all_entities = db.get_all_entities()

    # canonical_name_lower -> entity record
    name_to_entity: dict[str, dict] = {}
    for ent in all_entities:
        name_to_entity[ent["canonical_name"].lower()] = ent

    # Build merge plan to avoid mutating while iterating
    # Each entry: (keep_entity, remove_entity)
    merge_plan: list[tuple[dict, dict]] = []
    merged_ids: set[str] = set()

    for entry in associates:
        canonical_lower = entry["canonical"].lower()
        keep_ent = name_to_entity.get(canonical_lower)
        if not keep_ent:
            continue

        for alias in entry.get("aliases", []):
            alias_lower = alias.lower().strip()
            if not alias_lower:
                continue
            remove_ent = name_to_entity.get(alias_lower)
            if (
                remove_ent
                and remove_ent["id"] != keep_ent["id"]
                and remove_ent["id"] not in merged_ids
            ):
                merge_plan.append((keep_ent, remove_ent))
                merged_ids.add(remove_ent["id"])

    # Execute merges
    merges = 0
    for keep_ent, remove_ent in merge_plan:
        logger.info(
            "Merging entity '%s' into '%s'",
            remove_ent["canonical_name"],
            keep_ent["canonical_name"],
        )
        db.merge_entities(keep_id=keep_ent["id"], remove_id=remove_ent["id"])

        # Add the merged entity's canonical name as an alias
        existing_aliases: list[str] = keep_ent.get("aliases") or []
        merged_name = remove_ent["canonical_name"]
        if merged_name not in existing_aliases:
            existing_aliases.append(merged_name)
            db.update_entity_aliases(keep_ent["id"], existing_aliases)
            keep_ent["aliases"] = existing_aliases  # keep local copy current

        merges += 1

    return merges


# =====================================================================
# Main entry point
# =====================================================================


def run_disambiguation(
    max_calls: int = 100,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the full disambiguation pipeline.

    Args:
        max_calls: Maximum number of Claude API calls to make.
        dry_run: If True, identify ambiguous mentions but don't call Claude.

    Returns summary dict with keys:
        ambiguous_found, calls_made, resolved, failed,
        total_input_tokens, total_output_tokens, merges.
    """
    logger.info(
        "Starting disambiguation (max_calls=%d, dry_run=%s)",
        max_calls, dry_run,
    )

    # ── Step 1: Find ambiguous mentions ────────────────────────────
    ambiguous = find_ambiguous_mentions()

    if dry_run:
        logger.info("DRY RUN: found %d ambiguous mentions", len(ambiguous))
        for mention, candidates in ambiguous[:20]:
            logger.info(
                "  '%s' (method=%s) -> candidates: %s",
                mention.get("raw_text"),
                mention.get("extraction_method"),
                candidates,
            )
        if len(ambiguous) > 20:
            logger.info("  ... and %d more", len(ambiguous) - 20)
        return {
            "ambiguous_found": len(ambiguous),
            "calls_made": 0,
            "resolved": 0,
            "failed": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "merges": 0,
        }

    # ── Step 2: Disambiguate via Claude API ────────────────────────
    calls_made = 0
    resolved = 0
    failed = 0
    total_input_tokens = 0
    total_output_tokens = 0

    # Build entity name -> id lookup for resolving results
    all_entities = db.get_all_entities()
    entity_by_name: dict[str, str] = {}
    for ent in all_entities:
        entity_by_name[ent["canonical_name"]] = ent["id"]

    for mention, candidates in ambiguous:
        if calls_made >= max_calls:
            logger.info("Reached max_calls=%d, stopping", max_calls)
            break

        raw_text = mention.get("raw_text", "")
        context = mention.get("context_snippet", "")

        result, in_tok, out_tok = disambiguate_mention(
            raw_text=raw_text,
            context_snippet=context,
            candidates=candidates,
        )
        calls_made += 1
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        canonical = result.get("canonical_name")
        confidence = result.get("confidence", 0.0)

        if canonical and confidence >= 0.5 and canonical in entity_by_name:
            new_entity_id = entity_by_name[canonical]
            db.update_mention(mention["id"], {
                "entity_id": new_entity_id,
                "extraction_method": "claude",
                "confidence": confidence,
            })
            resolved += 1
            logger.debug(
                "Resolved '%s' -> '%s' (conf=%.2f)",
                raw_text, canonical, confidence,
            )
        else:
            failed += 1
            logger.debug(
                "Could not resolve '%s': %s",
                raw_text, result.get("reasoning", "unknown"),
            )

        # Progress log every 10 calls
        if calls_made % 10 == 0:
            logger.info(
                "Disambiguation progress: %d/%d calls, %d resolved, %d failed "
                "| tokens: %d in / %d out",
                calls_made, min(len(ambiguous), max_calls),
                resolved, failed,
                total_input_tokens, total_output_tokens,
            )

    # ── Step 3: Merge & dedup ──────────────────────────────────────
    logger.info("Running entity merge/dedup pass ...")
    merges = _merge_duplicate_entities()

    # ── Step 4: Refresh materialized view ──────────────────────────
    db.refresh_mention_counts()

    summary = {
        "ambiguous_found": len(ambiguous),
        "calls_made": calls_made,
        "resolved": resolved,
        "failed": failed,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "merges": merges,
    }

    logger.info(
        "Disambiguation complete -- %d calls, %d resolved, %d failed, "
        "%d merges | tokens: %d in / %d out",
        calls_made, resolved, failed, merges,
        total_input_tokens, total_output_tokens,
    )
    return summary
