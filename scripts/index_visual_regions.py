#!/usr/bin/env python3
"""Encode visual-region crops with the configured ColQwen3 model and index them in Qdrant."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.visual_search import index_visual_regions, visual_model_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=visual_model_name())
    parser.add_argument("--device", default=os.getenv("VISUAL_DEVICE"), help="cuda, cpu, or omit for auto")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    index_visual_regions(model_name=args.model, device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
