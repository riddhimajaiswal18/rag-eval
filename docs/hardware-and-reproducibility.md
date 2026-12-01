# Hardware and reproducibility

## Hardware and runtime

The default embedding path uses Qwen3-Embedding-8B loaded in 4-bit mode with CUDA. Local answer generation uses Qwen3-VL-2B in 4-bit mode when selected. Actual feasibility and speed depend on GPU VRAM, system RAM, free disk, CUDA/runtime compatibility, model downloads, and concurrent use. This repository does not establish general CPU or Apple MPS support for the default embedding path.

The persistent RAG server can cache model instances and move compatible models between GPU and system memory to manage limited VRAM. The first query still has model startup cost; the current server processes one request at a time. Consult `pyproject.toml` and optional extras for dependencies. Optional ColBERT and visual fallback paths require their extras and their own model resources.

## Reproducible runs

Record the dataset hashes, corpus/index version, chunk configuration and IDs, embedding model and loading configuration, retrieval mode, candidate depths, final K, filters, reranker, visual model/pixel limit if used, software versions, hardware, cache state, and output path. Keep input datasets and source PDFs unchanged.

The default report location is `evals/reports/`. Preserve JSON reports and their metadata; a report is historical unless its configuration matches the current experiment. Evaluator checkpoints can resume only when dataset contents and settings match.

## Setup and credentials

Install dependencies with `uv sync`. Optional functionality uses extras such as `uv sync --extra colbert` or `uv sync --extra visual-fallback`. Set `QDRANT_URL` and `QDRANT_API_KEY` in the launching process. Some optional answer providers use `NVIDIA_API_KEY` or `GEMINI_API_KEY`/`GOOGLE_API_KEY`. The current application uses process environment variables; it does not automatically load `.env` files.

## Precomputed artifacts

Historical embedding outputs live under `evals/embeddings/` and reports under `evals/reports/`; the datasets are under `evals/datasets/`. There is no single verified download bundle documented here. Prefer the checked-in report/dataset artifacts available in the repository and verify their metadata before using them. Do not treat cached embeddings or reports as current without checking their corpus and configuration signatures.
