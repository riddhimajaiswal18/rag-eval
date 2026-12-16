# rag-eval

A controlled research and evaluation codebase for benchmarking RAG retrieval architectures on a fixed **64-paper arXiv corpus** (398 labeled single-paper and cross-paper queries). It measures chunk-, paper-, and visual-region retrieval quality alongside latency, VRAM constraints, and operational trade-offs.

```mermaid
flowchart LR
  PDF[64 arXiv PDFs] --> TEI[GROBID TEI / Fallback]
  TEI --> CH[Section-Aware Chunks<br/>1900-tok multi-tokenizer cap]
  CH --> EM[Qwen3-Embedding-8B 4-bit<br/>Resumable Cache]
  EM --> Q[Qdrant Float32 + BM25]
  QX[Optional Query Decomposition] -. opt-in .-> RET
  Q --> RET[Dense / BM25 / Hybrid RRF]
  RET --> RR[BGE-Reranker-v2-M3<br/>2048-tok fp16]
  PDF --> VR[ColQwen3 Visual Regions] --> VQ[Separate Qdrant Visual Index]
  RR --> EV[Retrieval Evaluation]
  VQ --> EV
  RR --> GEN[Streamed Cited Answer<br/>NVIDIA / Gemini / Local VLM]
```

## Current status

- **Implemented:** arXiv acquisition, GROBID TEI section/table/figure chunking, resumable 4-bit `Qwen3-Embedding-8B` cache, Qdrant dense + native BM25 + hybrid RRF retrieval, `BAAI/bge-reranker-v2-m3` cross-encoder reranking (2,048-token pair budget, fp16, batch size 1 — memory-conscious config), optional `ColBERT` and `ColQwen3` visual-region retrieval, opt-in query decomposition, persistent HTTP SSE server, and streamed cited answer generation (`scripts/rag_query.py`).
- **Evaluation boundary:** Implemented evaluators measure **retrieval evidence relevance** (paper, chunk, and visual-region metrics) on verified v3 labels (398 total queries: 122 single-paper, 276 cross-paper; 394 with reviewed nonempty chunk labels). **Answer-quality and answer-faithfulness evaluation is not yet validated.**
- **Storage baseline:** Qdrant stores dense vectors as unquantized `float32`; Qdrant quantization is a planned comparison, not an implemented feature.
- **Run-specific artifacts:** Saved benchmark reports are tied to exact dataset hashes, corpus versions, and settings; treat them as run artifacts rather than universal model rankings.

## Headline measured results

### 1. Original query vs. runtime query decomposition (full v3 set, `n = 394`)

Macro averages over the 394 v3 queries with reviewed, nonempty chunk labels (corpus version `3d64f850b4d79f430ca2fd66766f5060a01d133a7b58e890622d31328747097c`, BM25@5, dense@20 per query/subquery, rank-only RRF `k=15`, top-30 metrics; reranking and generation disabled).

| Metric | Original query (1× retrieval) | Decomposed queries (2–3 subqueries) |
|---|---:|---:|
| BM25@5 union Recall | 31.5% | **40.7%** |
| Dense@20 union Recall | 61.6% | **70.1%** |
| Candidate Recall | 64.8% | **73.3%** |
| Chunk Recall@30 | 64.8% | **67.3%** |
| Chunk Precision@30* | **13.4%** | 10.2% |
| MRR@30 | **0.594** | 0.582 |
| DCG@30 | 1.358 | **1.363** |
| F1@30* | **0.217** | 0.174 |

\* *Methodological notes:* BM25@5 and Dense@20 union recall combine unique results across generated subqueries (more retrieval calls than the single-query baseline). Precision is measured against verified golden labels with unlabeled chunks counted as non-matches; denominator is distinct returned chunks (original BM25@5 + dense@20 returns at most 25 chunks, whereas decomposed queries fill up to 30, and semantically similar chunks across overlapping papers may also be unlabeled). Full per-query details: [original-query baseline](evals/reports/original_query_retrieval/summary.md) · [decomposed-query report](evals/reports/decomposed_retrieval_pipeline/summary.md).

### 2. Multimodal & reranking snapshots (current v3 / diagnostic subsets)

| Experiment / Scope | Best Measured Configuration | Key Metrics | Artifact |
|---|---|---|---|
| **Hybrid Text vs. ColPali** (`n = 398` v3; 394 chunk-labeled) | `RAG_hybrid` (`dense@20`, `bm25@5`, K=15) | **87.4%** Paper R@15 · **77.1%** Req-Doc-Set Cov · **59.0%** Chunk R@15 | [multimodal v3 report](evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json) |
| **Figure-only chart diagnostic** (`n = 3`, FlashAttention charts) | `ColPali` (`ColQwen3`, K=10) | **100%** Visual Region R@10 (3/3); text chunk recall N/A | [visual-required v1](evals/reports/golden_visual_required_v1.json) |
| **Cross-encoder reranking** (`n = 44` QC-complete dev subset, K=25) | `BAAI/bge-reranker-v2-m3` vs. saved RRF | **0.416** MRR / **0.426** nDCG / **65.2%** R@25 vs. 0.325 / 0.356 / 63.9% | [QC44 rerank summary](evals/reports/decomposed_retrieval_qc44_reranked/summary.md) |

*(Historical note: the 3-model embedding comparison in [experiment 01](docs/experiments/01-embedding-model-comparison.md) predates section-qualified chunk IDs and is retained as a historical run pending aligned reproduction.)*

## Key engineering findings

1. **Query decomposition boosts candidate coverage (+8.5% candidate recall) at the cost of extra retrieval calls and rank dilution:** without a second-stage reranker, raw RRF keeps only +2.5% Recall@30 and slightly lowers MRR@30.
2. **Cross-encoder token limits silently break long-chunk RAG:** the former `ms-marco-MiniLM-L-6-v2` reranker truncated 1,900-token chunks at 512 tokens; switching to `BAAI/bge-reranker-v2-m3` (2,048-token budget) improved MRR and nDCG on the 44-query QC cohort ([experiment 03](docs/experiments/03-reranking.md), [rerank log](debugging/chunk_retrieval/README.md)).
3. **Keyword-only modality routing fails on implicit visual queries:** checking for words like "chart" or "table" misses questions that depend on plotted values without naming a figure, so modality selection is explicit (`text`, `visual`, `both`) pending a corpus-aware router ([design decisions](docs/design-decisions.md)).
4. **Dataset wording can inflate recall:** synthetic questions that explicitly reference tables/figures make retrieval artificially easy, which motivated auditing and verifying v3 labels ([learnings](docs/learnings.md), [evaluation methodology](docs/evaluation-methodology.md)).

## Quickstart

Requires Python 3.10+, `uv`, CUDA (for default 4-bit Qwen embeddings/local VLM), and a reachable Qdrant instance (`QDRANT_URL`, `QDRANT_API_KEY` set in the shell; `.env` is not auto-loaded).

```powershell
uv sync
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"

# 1. Ingest, chunk, embed, and index the corpus (or run .\start.ps1)
uv run python scripts/ingest_corpus.py

# 2. Query with streamed, cited answer generation (add --decompose for query decomposition)
uv run python scripts/rag_query.py "Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?" --mode text --text-mode hybrid --text-top-k 30

# 3. Run golden retrieval evaluation
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 30 --output evals/reports/golden_hybrid_v3.json
```

For full CLI flags (`--decompose`, `--retrieval-report`, local vs. NVIDIA/Gemini providers), `start.ps1` automation options (`-Serve`, `-WithVisual`, `-EvaluateOnly`), example questions (including recorded local latency), and focused visual evaluation commands, see **[CLI usage and workflows](docs/cli-and-workflows.md)**.

## Hardware note

Default embedding (`Qwen3-Embedding-8B`, 4-bit NF4) and local generation (`Qwen3-VL-2B-Instruct`) target CUDA. To fit within a 6 GB GPU, the live pipeline stages models sequentially and offloads weights to CPU RAM between retrieval, visual search, and generation—reducing peak VRAM at the cost of reload/transfer latency. See [hardware and reproducibility](docs/hardware-and-reproducibility.md).

## Planned roadmap

- **Controlled reranker & chunking ablations:** compare `BAAI/bge-reranker-v2-m3` vs. no-reranker on the full 394-query set, then evaluate chunking strategies/sizes against the 1,900-token section-aware baseline under fixed settings.
- **Qdrant quantization comparison:** benchmark quantized Qdrant collections against the float32 baseline with server-reported storage and steady-state latency ([experiment 04](docs/experiments/04-qdrant-quantization.md)).
- **Answer faithfulness & corpus-aware routing:** add validated claim-grounding/correctness evaluation and corpus-aware text/visual routing ([roadmap and limitations](docs/roadmap-and-limitations.md)).

## Documentation

- **Guides:** [CLI usage & workflows](docs/cli-and-workflows.md) · [Architecture](docs/architecture.md) · [Repository layout](docs/repository-layout.md) · [Hardware & reproducibility](docs/hardware-and-reproducibility.md)
- **Research & Methodology:** [Design decisions](docs/design-decisions.md) · [Evaluation methodology](docs/evaluation-methodology.md) · [Learnings](docs/learnings.md) · [Roadmap & limitations](docs/roadmap-and-limitations.md)
- **Experiments:** [01 Embedding comparison (historical)](docs/experiments/01-embedding-model-comparison.md) · [02 Hybrid vs. dense](docs/experiments/02-hybrid-vs-dense.md) · [03 Reranking](docs/experiments/03-reranking.md) · [04 Qdrant quantization (planned)](docs/experiments/04-qdrant-quantization.md) · [Chunk-retrieval log](docs/experiments/chunk-retrieval-investigations.md)
