#!/usr/bin/env python3
"""Detect and crop figure, table, and formula regions from local arXiv PDFs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.visual_regions import main

if __name__ == "__main__":
    main()
