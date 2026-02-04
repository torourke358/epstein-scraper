#!/usr/bin/env python3
"""Run the crawler stage only."""

import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import setup_logging
from src.crawler import crawl_all


def main() -> None:
    setup_logging()
    discovered = crawl_all()
    print(f"\nCrawl complete — {len(discovered)} new PDFs discovered.")


if __name__ == "__main__":
    main()
