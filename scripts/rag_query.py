#!/usr/bin/env python3
"""Run text, visual, or combined retrieval followed by local answer generation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.multimodal_rag import run_rag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=("both", "text", "visual"), default="both")
    parser.add_argument("--text-mode", choices=("dense", "bm25", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--answer-model", help="Defaults to GENERATION_MODEL or Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--no-generate", action="store_true", help="Return fused evidence without loading the answer VLM")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    result = run_rag(
        args.query,
        top_k=args.top_k,
        mode=args.mode,
        text_mode=args.text_mode,
        generate=not args.no_generate,
        answer_model=args.answer_model,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
