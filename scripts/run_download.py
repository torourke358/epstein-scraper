#!/usr/bin/env python3
"""Run the download stage only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import setup_logging
from src.downloader import download_all


def main() -> None:
    setup_logging()
    count = download_all()
    print(f"\nDownload complete — {count} PDFs downloaded.")


if __name__ == "__main__":
    main()
