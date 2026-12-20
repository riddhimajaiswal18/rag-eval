#!/usr/bin/env python3
"""Acquire, prepare, embed, and index the arXiv corpus with one command."""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(description: str, command: list[str], extra_env: dict[str, str] | None = None) -> None:
    print(f"\n{description}", flush=True)
    env = {**os.environ, **extra_env} if extra_env else None
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, help="Embedding batch size; defaults to the existing pipeline setting.")
    parser.add_argument("--arxiv-source", choices=("grobid", "extracted-text"), default="grobid")
    parser.add_argument(
        "--chunk-strategy",
        choices=("baseline", "recursive_grobid"),
        default="baseline",
        help="Chunking strategy: 'baseline' (1900/100 flat sections) or 'recursive_grobid' (633/75 tag-aware GROBID).",
    )
    parser.add_argument("--chunks-dir", type=Path, help="Optional custom chunk output/input directory.")
    parser.add_argument("--embedding-dir", type=Path, help="Optional custom embedding cache directory.")
    parser.add_argument("--collection", help="Optional Qdrant collection name override.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip PDF download/extraction when local corpus artifacts are already present.",
    )
    parser.add_argument(
        "--with-visual",
        action="store_true",
        help="Also detect/crop visual regions with GROBID/optional Docling and index ColPali-family vectors.",
    )
    parser.add_argument(
        "--with-colbert",
        action="store_true",
        help="Also create/update a separate ColBERT MAX_SIM multi-vector Qdrant index (requires the colbert extra).",
    )
    args = parser.parse_args()

    if args.chunk_strategy == "recursive_grobid" and args.arxiv_source != "grobid":
        parser.error("--chunk-strategy recursive_grobid requires --arxiv-source grobid.")

    if args.chunk_strategy == "recursive_grobid":
        chunks_dir = args.chunks_dir or (ROOT / "preprocessing" / "data" / "chunks_grobid_633_recursive")
        embedding_dir = args.embedding_dir or (
            ROOT / "preprocessing" / "data" / "embeddings" / chunks_dir.name
        )
        collection = args.collection or "qwen3_grobid_633_recursive"
    else:
        chunks_dir = args.chunks_dir or (ROOT / "preprocessing" / "data" / "chunks")
        embedding_dir = args.embedding_dir or (
            ROOT / "preprocessing" / "data" / "embeddings" / (
                "qwen3-8B-4bit" if args.chunks_dir is None else chunks_dir.name
            )
        )
        collection = args.collection or os.getenv("QDRANT_COLLECTION", "qwen3_embeddings")

    stage_env = {
        "RAG_CHUNKS_DIR": str(chunks_dir),
        "RAG_EMBEDDING_DIR": str(embedding_dir),
        "QDRANT_COLLECTION": collection,
    }

    if not args.skip_download:
        run_step("Downloading and extracting the arXiv corpus", [
            sys.executable, "-u", "download_corpus/download_pdfs.py"
        ], extra_env=stage_env)

    chunk_command = [
        sys.executable, "-u", "preprocessing/chunking.py",
        "--source", args.arxiv_source,
        "--strategy", args.chunk_strategy,
        "--output-dir", str(chunks_dir),
    ]
    run_step(f"Chunking the arXiv corpus (strategy={args.chunk_strategy})", chunk_command, extra_env=stage_env)

    embedding_command = [
        sys.executable, "-u", "preprocessing/embeddings.py",
        "--chunks-dir", str(chunks_dir),
        "--cache-dir", str(embedding_dir),
    ]
    if args.batch_size is not None:
        embedding_command.extend(("--batch-size", str(args.batch_size)))
    run_step("Generating or resuming arXiv embeddings", embedding_command, extra_env=stage_env)

    run_step(f"Indexing arXiv into Qdrant collection {collection!r}", [
        sys.executable, "-u", "retrieval/qdrant_setup.py",
        "--chunks-dir", str(chunks_dir),
        "--embedding-dir", str(embedding_dir),
        "--collection", collection,
    ], extra_env=stage_env)

    if args.with_colbert:
        run_step("Embedding and indexing ColBERT text vectors", [
            sys.executable, "-u", "scripts/index_colbert.py"
        ], extra_env=stage_env)
    if args.with_visual:
        run_step("Detecting and cropping tables, figures, and equations", [
            sys.executable, "-u", "scripts/extract_visual_regions.py"
        ], extra_env=stage_env)
        run_step("Embedding and indexing visual regions", [
            sys.executable, "-u", "scripts/index_visual_regions.py"
        ], extra_env=stage_env)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    raise SystemExit(main())
