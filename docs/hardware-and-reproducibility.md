# Hardware and reproducibility

## Hardware and runtime

The default embedding path uses Qwen3-Embedding-8B loaded in 4-bit mode with CUDA. Local answer generation uses Qwen3-VL-2B in 4-bit mode when selected. Actual feasibility and speed depend on GPU VRAM, system RAM, free disk, CUDA/runtime compatibility, model downloads, and concurrent use. This repository does not establish general CPU or Apple MPS support for the default embedding path.

### Why models move between GPU and CPU

GPU VRAM is a limited, shared resource. A query can use the Qwen3-Embedding-8B text query encoder, the BGE cross-encoder reranker, the optional ColQwen visual retriever, and the Qwen3-VL answer model. Their weights and intermediate activations compete for VRAM; keeping every model resident can exceed the available memory and cause allocation failures. Four-bit loading reduces weight memory, but does not remove activation memory or make concurrent model residency free. The configured Qwen text embedding, local decomposition, and local answer paths require CUDA. Offloading weights to CPU RAM between stages frees VRAM, but requires sufficient system RAM and adds transfer time.

The live query pipeline stages models in this order:

1. **Optional local decomposition:** `LocalDecomposer` lazily loads its model with Transformers `device_map="auto"`, float16 compute and 4-bit NF4 weights. It ensures the model is on CUDA with `.to("cuda")` before generation. In a `finally` block it tries `.to("cpu")`, runs Python garbage collection, and calls `torch.cuda.empty_cache()`.
2. **Text retrieval:** `Retriever.encode_query` loads Qwen3-Embedding-8B on CUDA and moves a cached CPU encoder back with `.to("cuda")` when needed. After all subqueries finish, `_release_text_models` moves the encoder to CPU and moves the cross-encoder reranker to CPU when it is on CUDA. It then collects Python garbage and empties the CUDA allocator cache.
3. **Optional visual retrieval:** `VisualRetriever` loads its `MultiVectorEncoder` on its configured device (`VISUAL_DEVICE`); when unset, device selection is delegated to the encoder library. After search, `_release_visual_model` tries to move its encoder to CPU, collects garbage, and empties the CUDA cache.
4. **Optional local answer generation:** the answer model is loaded with Transformers `device_map="auto"`, float16 compute and 4-bit NF4 weights. If a cached model is on CPU, `_load_local` tries to move it to CUDA. After successful generation, `_offload_local` tries to move it to CPU and empties the CUDA cache. The model object may remain cached on CPU for reuse and is moved back when needed.

`.to("cuda")` and `.to("cpu")` request movement of the model weights between devices; CPU here is an offload location, not a claim that these Qwen inference paths run on CPU. `torch.cuda.empty_cache()` releases unused blocks held by PyTorch's CUDA memory allocator back to the CUDA driver. It does not move or free memory for live tensors or models. Python garbage collection helps remove unreferenced objects before the cache is cleared. Some quantized models may not support device movement after loading; the local answer loader discards and reloads such an instance if moving it back to CUDA fails. Cleanup is best-effort: local answer offloading happens after successful generation, so the current call path does not guarantee offload if generation raises an exception.

This scheduling adds latency from model loading, device transfers, and cache/model setup. First use can be slower because weights may need to load from disk or the model cache. Decomposition and answer generation each incur their own model work when both are local. The local answer timing includes its successful offload; text retrieval timing excludes the subsequent explicit offload, while total query time includes it. The persistent RAG server can cache model instances and move compatible models between GPU and system memory; it processes one request at a time. Consult `pyproject.toml` and optional extras for dependencies. Optional ColBERT and visual fallback paths require their extras and their own model resources.

## Reproducible runs

Record the dataset hashes, corpus/index version, chunk configuration and IDs, embedding model and loading configuration, retrieval mode, candidate depths, final K, filters, reranker, visual model/pixel limit if used, software versions, hardware, cache state, and output path. Keep input datasets and source PDFs unchanged.

### Content-addressed caching & provenance (SHA-256)

> In ML pipelines, filenames and timestamps lie; content hashes (SHA-256) make caching and checkpoint resumption reproducible by tying every cached artifact to the exact bytes that produced it.

| Pipeline Stage | What Gets Hashed | What Failure It Prevents |
|---|---|---|
| **1. Embedding Cache & Qdrant** ([`embeddings.py`](../preprocessing/embeddings.py), [`qdrant_setup.py`](../retrieval/qdrant_setup.py)) | Each chunk's `text` + full corpus → `corpus_version` (`3d64f850…`) | Lets unchanged chunks skip GPU re-encoding with Qwen3-8B, and prevents Qdrant from mixing old and new chunk versions in the same search. |
| **2. Resumable Evaluators** ([`evaluate_golden_retrieval.py`](../evals/evaluate_golden_retrieval.py)) | Every golden `.jsonl` dataset file | If an evaluation stops partway through (e.g., query 200/398) and the dataset is edited before resuming, it prevents silently combining old and new scores in one report. |
| **3. Candidate Cache** ([`rrf_heatmap_qc44.py`](../evals/experiments/rrf_heatmap_qc44.py)) | Verified Dev-44 (`single_paper_qc44.jsonl` + `cross_paper_qc44.jsonl`, or any passed `--datasets`) | Guarantees Phase 1 never re-queries Qdrant while inputs are unchanged, and immediately flags a mismatch if any query file changes. |

The default report location is `evals/reports/`. Preserve JSON reports and their metadata; a report is historical unless its configuration matches the current experiment. Evaluator checkpoints can resume only when dataset contents and settings match.

## Setup and credentials

Install dependencies with `uv sync`. Optional functionality uses extras such as `uv sync --extra colbert` or `uv sync --extra visual-fallback`. Set `QDRANT_URL` and `QDRANT_API_KEY` in the launching process, and also set `QDRANT_COLLECTION` (for example `qwen3_embeddings`) when running `scripts/ingest_corpus.py` or `retrieval/qdrant_setup.py` directly (`start.ps1` sets `QDRANT_COLLECTION=qwen3_embeddings` automatically when unset). Optional answer and decomposition providers use `NVIDIA_API_KEY` or `GEMINI_API_KEY`/`GOOGLE_API_KEY` (note that interactive `retrieval/multimodal_rag.py` reads `LOCAL_DECOMPOSITION_MODEL` while batch `evals/experiments/decomposed_retrieval_pipeline.py` reads `QUERY_DECOMPOSITION_LOCAL_MODEL`). Core CLI, ingestion, server, and main evaluation scripts read process environment variables only and do **not** automatically load `.env` files; however, eight batch experiment scripts under `evals/experiments/` call `load_dotenv(ROOT / ".env")` via `python-dotenv` (currently present transitively in `uv.lock` via `deepeval`, not declared directly in `pyproject.toml`).

## Precomputed artifacts

Historical embedding outputs live under `evals/embeddings/` and reports under `evals/reports/`; the datasets are under `evals/datasets/`. There is no single verified download bundle documented here. Prefer the checked-in report/dataset artifacts available in the repository and verify their metadata before using them. Do not treat cached embeddings or reports as current without checking their corpus and configuration signatures.
