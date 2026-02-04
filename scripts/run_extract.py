#!/usr/bin/env python3
"""Run the text extraction stage only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import setup_logging
from src.extractor import extract_all


def main() -> None:
    setup_logging()
    count = extract_all()
    print(f"\nExtraction complete — {count} PDFs processed.")


if __name__ == "__main__":
    main()
