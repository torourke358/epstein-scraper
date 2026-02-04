"""Batch PDF downloader with resume capability.

Queries Supabase for documents with status="discovered", downloads them
to DOWNLOAD_DIR/{section}/{filename}, and updates status on success or
failure.  Respects a configurable max file size and 2-second inter-file
delay.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import settings
from src import db

logger = logging.getLogger(__name__)

# ── Helpers ───────────────────────────────────────────────────────────


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": settings.user_agent})
    return s


def _download_one(
    session: requests.Session,
    url: str,
    dest: Path,
) -> Path | None:
    """Download a single PDF with retry + exponential backoff.

    Returns the destination Path on success, None on failure.
    """
    for attempt in range(1, settings.max_retries + 1):
        try:
            resp = session.get(url, timeout=120, stream=True)
            resp.raise_for_status()

            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    f.write(chunk)

            size = dest.stat().st_size
            logger.debug("Saved %s (%d bytes)", dest.name, size)
            return dest

        except Exception as exc:
            wait = 2 ** attempt
            logger.warning(
                "Download %s attempt %d/%d failed: %s  -- retry in %ds",
                url, attempt, settings.max_retries, exc, wait,
            )
            # Clean up partial file
            if dest.exists():
                dest.unlink(missing_ok=True)
            time.sleep(wait)

    logger.error("Download failed after %d retries: %s", settings.max_retries, url)
    return None


# ── Public API ────────────────────────────────────────────────────────


def download_all(limit: int = 5000) -> int:
    """Download every PDF whose status is 'discovered'.

    * Skips files already on disk (resume support).
    * Skips files larger than settings.max_download_size.
    * 2-second delay between files.
    * Prints a running progress counter.

    Returns the number of files successfully downloaded.
    """
    session = _session()
    download_dir = Path(settings.download_dir).resolve()
    download_dir.mkdir(parents=True, exist_ok=True)

    docs = db.get_documents_by_status("discovered", limit=limit)
    total = len(docs)
    logger.info("Found %d documents to download", total)
    if total == 0:
        return 0

    succeeded = 0
    failed = 0

    for idx, doc in enumerate(docs, 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        section = doc.get("section", "other")
        dest = download_dir / section / filename
        dest.parent.mkdir(parents=True, exist_ok=True)

        # ── progress counter ──────────────────────────────────────
        logger.info(
            "Downloaded %d/%d files  (failed %d)  |  now: %s",
            succeeded, total, failed, filename,
        )

        # ── resume: already on disk ──────────────────────────────
        if dest.exists() and dest.stat().st_size > 0:
            logger.info("  Already on disk, marking downloaded: %s", filename)
            db.update_document(doc_id, {
                "status": "downloaded",
                "file_size_bytes": dest.stat().st_size,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            })
            succeeded += 1
            continue

        # ── size gate ─────────────────────────────────────────────
        reported_size = doc.get("file_size_bytes")
        if reported_size and reported_size > settings.max_download_size:
            logger.warning(
                "  Skipping %s — reported size %d bytes exceeds limit (%d)",
                filename, reported_size, settings.max_download_size,
            )
            db.update_document(doc_id, {
                "status": "failed",
                "error_message": (
                    f"file too large: {reported_size} bytes "
                    f"(limit {settings.max_download_size})"
                ),
            })
            failed += 1
            continue

        # ── download ──────────────────────────────────────────────
        path = _download_one(session, doc["url"], dest)

        if path is not None:
            actual_size = path.stat().st_size

            # Post-download size check (HEAD wasn't always accurate)
            if actual_size > settings.max_download_size:
                logger.warning(
                    "  Downloaded %s but actual size %d exceeds limit — removing",
                    filename, actual_size,
                )
                path.unlink(missing_ok=True)
                db.update_document(doc_id, {
                    "status": "failed",
                    "error_message": (
                        f"file too large after download: {actual_size} bytes"
                    ),
                })
                failed += 1
            else:
                db.update_document(doc_id, {
                    "status": "downloaded",
                    "file_size_bytes": actual_size,
                    "downloaded_at": datetime.now(timezone.utc).isoformat(),
                })
                succeeded += 1
        else:
            db.update_document(doc_id, {
                "status": "failed",
                "error_message": "download failed after retries",
            })
            failed += 1

        time.sleep(settings.crawl_delay)

    logger.info(
        "Download batch complete -- %d/%d succeeded, %d failed",
        succeeded, total, failed,
    )
    return succeeded
