#!/usr/bin/env python3
"""Run the full pipeline: crawl -> download -> extract -> NER."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_full_pipeline


def main() -> None:
    run_full_pipeline()


if __name__ == "__main__":
    main()
