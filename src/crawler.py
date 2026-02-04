"""DOJ Epstein Library crawler.

Discovers every downloadable PDF link across the configured DOJ sections,
following pagination and sub-page links within each section.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Iterator
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from src.config import settings
from src import db

logger = logging.getLogger(__name__)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/pdf,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    })
    return s


def _get(session: requests.Session, url: str) -> requests.Response | None:
    """GET with retry + exponential backoff."""
    for attempt in range(1, settings.max_retries + 1):
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            wait = 2 ** attempt
            logger.warning("GET %s attempt %d failed: %s — retrying in %ds",
                           url, attempt, exc, wait)
            time.sleep(wait)
    logger.error("GET %s failed after %d attempts", url, settings.max_retries)
    return None


def _head_size(session: requests.Session, url: str) -> int | None:
    """Return Content-Length from a HEAD request, or None."""
    try:
        resp = session.head(url, timeout=15, allow_redirects=True)
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl else None
    except Exception:
        return None


def _is_pdf_link(href: str) -> bool:
    """Heuristic: link points to a PDF."""
    parsed = urlparse(href)
    path_lower = parsed.path.lower()
    return path_lower.endswith(".pdf")


def _extract_pdf_links(soup: BeautifulSoup, page_url: str) -> list[str]:
    """Return absolute URLs for every PDF link on the page."""
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href: str = a["href"]
        absolute = urljoin(page_url, href)
        if _is_pdf_link(absolute):
            links.append(absolute)
    return list(dict.fromkeys(links))  # dedupe preserving order


def _extract_subpage_links(soup: BeautifulSoup, page_url: str,
                           section_path: str) -> list[str]:
    """Return links to sub-pages or paginated pages within this section."""
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href: str = a["href"]
        absolute = urljoin(page_url, href)
        parsed = urlparse(absolute)
        # Stay within justice.gov and within the section path
        if parsed.netloc and "justice.gov" not in parsed.netloc:
            continue
        if _is_pdf_link(absolute):
            continue
        # Pagination links (e.g. ?page=1) or deeper paths within section
        if section_path in parsed.path:
            if absolute != page_url and absolute not in links:
                links.append(absolute)
    return links


def _section_from_url(url: str) -> str:
    path = urlparse(url).path
    if "court-records" in path:
        return "court-records"
    if "doj-disclosures" in path:
        return "doj-disclosures"
    if "foia" in path:
        return "foia"
    if "house-oversight" in path:
        return "house-oversight"
    return "other"


def crawl_section(session: requests.Session, section_path: str,
                  known_urls: set[str]) -> Iterator[dict]:
    """Crawl a single DOJ section, yielding document metadata dicts."""
    start_url = settings.doj_base + section_path
    visited: set[str] = set()
    queue: list[str] = [start_url]

    while queue:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)

        logger.info("Crawling page: %s", page_url)
        resp = _get(session, page_url)
        if resp is None:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")

        # Discover PDFs
        pdf_links = _extract_pdf_links(soup, page_url)
        logger.info("  Found %d PDF links on %s", len(pdf_links), page_url)

        for pdf_url in pdf_links:
            if pdf_url in known_urls:
                logger.debug("  Skipping known URL: %s", pdf_url)
                continue

            filename = urlparse(pdf_url).path.split("/")[-1]
            file_size = _head_size(session, pdf_url)

            doc = {
                "url": pdf_url,
                "filename": filename,
                "section": _section_from_url(page_url),
                "file_size_bytes": file_size,
                "status": "discovered",
                "discovered_at": datetime.now(timezone.utc).isoformat(),
            }
            known_urls.add(pdf_url)
            yield doc

            time.sleep(settings.crawl_delay)

        # Discover sub-pages / pagination
        subpages = _extract_subpage_links(soup, page_url, section_path)
        for sp in subpages:
            if sp not in visited:
                queue.append(sp)

        time.sleep(settings.crawl_delay)


def crawl_all() -> list[dict]:
    """Crawl every configured section and persist results to Supabase.

    Returns the list of newly discovered document metadata dicts.
    """
    session = _session()
    known_urls = db.get_known_urls()
    logger.info("Database already contains %d document URLs", len(known_urls))

    discovered: list[dict] = []

    for section_path in settings.crawl_sections:
        logger.info("=== Starting section: %s ===", section_path)
        for doc in crawl_section(session, section_path, known_urls):
            try:
                saved = db.upsert_document(doc)
                logger.info("  Cataloged: %s  (%s bytes)",
                            doc["filename"],
                            doc.get("file_size_bytes", "?"))
                discovered.append(saved if saved else doc)
            except Exception as exc:
                logger.error("  DB error for %s: %s", doc["url"], exc)

    logger.info("Crawl complete — %d new PDFs discovered", len(discovered))
    return discovered
