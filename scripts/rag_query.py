#!/usr/bin/env python3
"""Run text, visual, or combined retrieval followed by local answer generation."""
from __future__ import annotations

import argparse
import json
import httpx
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=("both", "text", "visual"), default="both")
    parser.add_argument("--text-mode", choices=("dense", "bm25", "hybrid", "colbert"), default="hybrid")
    parser.add_argument("--top-k", type=int, help="Compatibility override for all retrieval K values.")
    parser.add_argument("--text-top-k", type=int, default=10, help="Text RAG result count (default: 10).")
    parser.add_argument("--visual-top-k", type=int, default=5, help="ColPali result count (default: 5).")
    parser.add_argument("--fused-top-k", type=int, default=10, help="Combined RRF evidence count (default: 10).")
    parser.add_argument("--dense-candidates", type=int, default=5, help="Hybrid dense prefetch count (default: 5).")
    parser.add_argument("--bm25-candidates", type=int, default=5, help="Hybrid BM25 prefetch count (default: 5).")
    parser.add_argument("--answer-model", help="Defaults to GENERATION_MODEL or Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--answer-provider", choices=("auto", "nvidia", "gemini", "local"),
                        help="Defaults to GENERATION_PROVIDER or auto (Gemini first for visual crops, otherwise NVIDIA first).")
    parser.add_argument("--server", help="Send this query to a running persistent server, e.g. http://127.0.0.1:8765.")
    parser.add_argument("--no-generate", action="store_true", help="Return fused evidence without loading the answer VLM")
    args = parser.parse_args()
    limits = [args.text_top_k, args.visual_top_k, args.fused_top_k, args.dense_candidates, args.bm25_candidates]
    if args.top_k is not None:
        limits.append(args.top_k)
    if min(limits) < 1:
        parser.error("all K and candidate values must be positive")
    request = {
        "query": args.query,
        "top_k": args.top_k,
        "text_top_k": args.text_top_k if args.top_k is None else None,
        "visual_top_k": args.visual_top_k if args.top_k is None else None,
        "fused_top_k": args.fused_top_k if args.top_k is None else None,
        "dense_candidate_limit": args.dense_candidates,
        "bm25_candidate_limit": args.bm25_candidates,
        "mode": args.mode,
        "text_mode": args.text_mode,
        "generate": not args.no_generate,
        "answer_model": args.answer_model,
        "answer_provider": args.answer_provider,
    }
    if args.server:
        endpoint = args.server.rstrip("/") + "/query"
        print(f"Sending query to persistent RAG server at {endpoint}...", flush=True)
        response = httpx.post(endpoint, json=request, timeout=900.0)
        if response.is_error:
            try:
                error_payload = response.json()
                detail = error_payload.get("error", error_payload) if isinstance(error_payload, dict) else error_payload
            except ValueError:
                detail = response.text.strip()[:1000]
            parser.exit(
                1,
                f"RAG server returned HTTP {response.status_code}: {detail}\n",
            )
        result = response.json()
    else:
        print("Running RAG pipeline locally; the first query may load model weights.", flush=True)
        from retrieval.multimodal_rag import run_rag
        result = run_rag(**request)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
