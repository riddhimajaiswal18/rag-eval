# rag-eval

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20%2B%20MAX__SIM-DC244C)
![Models](https://img.shields.io/badge/Models-Qwen3%20%C2%B7%20BGE--M3%20%C2%B7%20ColQwen3-4B5563)

Most RAG projects stop at vector search and vibe checks. `rag-eval` is a controlled benchmarking and inference system built to measure when hybrid search, query decomposition, long-context reranking, and multimodal visual retrieval (`ColQwen3`) actually improve evidence retrieval on hard cross-paper questions—engineered to run within a 6 GB consumer GPU.

## At a glance

- **Benchmark Scale:** 64 arXiv ML/IR papers · 398 verified single- & cross-paper queries (394 chunk-labeled + 3 figure-only visual queries + 1 unanswerable query)
- **Retrieval & Multimodal Stack:** 4-bit `Qwen3-Embedding-8B` · Qdrant Hybrid (`Dense + Native BM25 + RRF`) · `BAAI/bge-reranker-v2-m3` · `ColQwen3` visual-region retrieval (`MAX_SIM`) · optional `ColBERT`
- **Systems Engineering:** GROBID TEI XML structured parsing (`1900/100` flat baseline + selectable `633/75` tag-aware recursive GROBID) · SHA-256 crash-resumable embedding cache · staged CUDA↔CPU VRAM offloading (6 GB RTX 3050) · JSON-schema repair loop with graceful fallback · persistent HTTP SSE server with exact-quote claim filtering & citation-ID validation
- **Headline Measured Gains:** **+8.5 pp** candidate recall via query decomposition (`n=394`) · **+28% relative MRR lift** (`0.325 → 0.416`) via long-context BGE-M3 reranking (`n=44`) · **87.4%–87.9%** paper Recall@15 (`n=397` answerable) · **100% (3/3)** visual recall on chart-only questions

```mermaid
flowchart LR
  PDF[64 arXiv PDFs] --> TEI[GROBID TEI XML]
  PDF -. fallback .-> TXT[pypdf Extracted Text]
  TEI --> CH[Baseline 1900/100 or<br/>Recursive GROBID 633/75 Chunks]
  TXT -. opt-in .-> CH
  CH --> EM[Qwen3-Embedding-8B 4-bit<br/>Resumable Cache]
  EM --> Q[Qdrant Float32 + BM25]
  QX[Batch Query Decomposition] -. opt-in .-> RET
  Q --> RET[Dense / BM25 / Hybrid RRF]
  RET --> RR[BGE-Reranker-v2-M3<br/>2048-tok fp16]
  PDF --> VR[ColQwen3 Visual Regions] --> VQ[Separate Qdrant Visual Index]
  RR --> EV[Retrieval Evaluation]
  VQ --> EV
  RR --> GEN[Quote-Verified Cited Answer<br/>OpenAI / NVIDIA / Gemini / Local VLM]
  VQ -. visual crops .-> GEN
```

## Headline measured results

### 1. Original query vs. runtime query decomposition (full v3 set, `n = 394`)

Macro averages over the 394 v3 queries with reviewed, nonempty chunk labels (corpus `3d64f850…` — full hash in linked reports; BM25@5, dense@20 per query/subquery, rank-only RRF `k=15`, top-30 metrics; reranking and generation disabled).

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

\* *Trade-off & metric note:* Decomposition boosts candidate recall by **+8.5 pp** using more retrieval calls, while raw RRF without reranking keeps **+2.5 pp** Recall@30 and slightly lowers MRR@30 due to rank dilution. Precision uses distinct returned chunks as the denominator against verified golden labels (unlabeled chunks count as non-matches; single-query BM25@5 + dense@20 returns at most 25 chunks whereas decomposed queries fill up to 30, and overlapping papers may share unlabeled relevant chunks). Full per-query details: [original-query baseline](evals/reports/original_query_retrieval/summary.md) · [decomposed-query report](evals/reports/decomposed_retrieval_pipeline/summary.md).

### 2. Multimodal & reranking snapshots (current v3 / diagnostic subsets)

| Experiment / Scope | Best Measured Configuration | Key Metrics | Artifact |
|---|---|---|---|
| **Hybrid Text vs. ColPali** (`n = 398` v3: 397 answerable, 394 chunk-labeled) | `RAG_hybrid` (`dense@20`, `bm25@5`, K=15; best Chunk R@15)* | **87.4%** Paper R@15 · **77.1%** Req-Doc-Set Cov · **59.0%** Chunk R@15 | [multimodal v3 report](evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json) |
| **Figure-only chart diagnostic** (`n = 3`, FlashAttention charts) | `ColPali` (`ColQwen3`, K=10) | **100%** Visual Region R@10 (3/3); text chunk recall N/A | [visual-required v1](evals/reports/golden_visual_required_v1.json) |
| **Cross-encoder reranking** (**Verified Dev-44**, `n = 44` strictly audited dev subset, K=25) | `BAAI/bge-reranker-v2-m3` vs. saved RRF | **0.416** MRR / **0.426** nDCG / **65.2%** R@25 vs. 0.325 / 0.356 / 63.9% | [Verified Dev-44 rerank summary](evals/reports/decomposed_retrieval_qc44_reranked/summary.md) |
| **Verified Dev-44 full-text chunk annotation comparison** (`n = 44`, K=25/30) | Previous Verified Dev-44 saved RRF vs. full-text 633/75 run, exact remapped chunk IDs | New run: **69.7% R@25** / **72.9% R@30**, **0.397** MRR@25; descriptive only because corpus versions and label sets differ | [comparison and caveats](docs/experiments/chunk-retrieval-investigations.md#verified-dev-44-comparison--previous-chunking-versus-full-text-63375-annotations) |

*(Note: in the multimodal v3 sweep above, `bm25@20, dense@5` achieved slightly higher Paper R@15 at **87.9%** and Req-Doc-Set Coverage at **77.3%** over the 397 answerable queries, while `dense@20, bm25@5` achieved the best Chunk R@15 at **59.0%** over the 394 chunk-labeled queries. Historical note: the 3-model embedding comparison in [experiment 01](docs/experiments/01-embedding-model-comparison.md) predates section-qualified chunk IDs and is retained as a historical run pending aligned reproduction.)*

## Real engineering bugs & trade-offs solved

- **Silent Reranker Truncation:** Caught `ms-marco-MiniLM-L-6-v2` silently truncating 1,900-token chunks at 512 tokens → migrated to `BAAI/bge-reranker-v2-m3` (2,048-token budget, fp16, batch size 1) → boosted MRR from **0.325 → 0.416** and nDCG **0.356 → 0.426** on Verified Dev-44 (`n = 44` strictly audited dev subset; [experiment 03](docs/experiments/03-reranking.md), [rerank log](debugging/chunk_retrieval/README.md)).
- **6 GB VRAM Bottleneck Across 4 Models:** Engineered sequential CUDA↔CPU offloading + atomic crash-resumable caches so 8B embeddings, BGE-M3, ColQwen3, and a 2B VLM run reliably on a single laptop RTX 3050 without OOMs ([hardware & reproducibility](docs/hardware-and-reproducibility.md)).
- **Synthetic Benchmark Bias:** Spotted that synthetic queries explicitly naming tables/figures inflated recall → built an LLM-assisted quote-verifying dataset auditor ([`audit_golden_evidence.py`](evals/audit_golden_evidence.py)) and verified all 398 v3 labels ([learnings](docs/learnings.md), [evaluation methodology](docs/evaluation-methodology.md)).
- **Why Naive Modality Routing Failed:** Removed a keyword-based visual router after observing it miss implicit visual queries → pivoted to explicit `text`/`visual`/`both` modes and scoped corpus-aware routing ([design decisions](docs/design-decisions.md)).
- **Resilient Structured Output for Query Decomposition:** LLMs occasionally violate JSON schemas during 398-query batch runs → built strict JSON-schema validation (`2–3` distinct subqueries, conditional `expanded_query` nullability) with up to 3 error-guided repair retries (`format_feedback`), partial-subquery salvaging, and an original-query fallback so a single malformed response never aborts an evaluation batch ([`decomposed_retrieval_pipeline.py`](evals/experiments/decomposed_retrieval_pipeline.py)).

## Quickstart

Requires Python 3.10+, `uv`, CUDA (for default 4-bit Qwen embeddings/local VLM), and a reachable Qdrant instance (`QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION` set in the shell for `scripts/ingest_corpus.py`; `.\start.ps1` defaults `QDRANT_COLLECTION` to `qwen3_embeddings`. Core CLI/server scripts do not auto-load `.env`, whereas batch runners under `evals/experiments/` call `load_dotenv`).

```powershell
uv sync
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
$env:QDRANT_COLLECTION = "qwen3_embeddings"

# 1. Ingest, chunk, embed, and index the corpus (or run .\start.ps1)
uv run python scripts/ingest_corpus.py

# 2. One-shot query with quote-verified, cited answer generation
uv run python scripts/rag_query.py "Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?" --mode text --text-mode hybrid --text-top-k 30

# 3. Persistent server + SSE answer delivery (keeps model weights warm across queries)
.\start.ps1 -Serve
# In another terminal:
uv run python scripts/rag_query.py "Compare how Self-RAG and Corrective RAG address retrieval failures." --mode text --server http://127.0.0.1:8765

# 4. Run golden retrieval evaluation
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 30 --output evals/reports/golden_hybrid_v3.json
```

For full CLI flags (`--decompose`, `--retrieval-report`, OpenAI/NVIDIA/Gemini/local providers), `start.ps1` automation options (`-WithVisual`, `-EvaluateOnly`), example questions (including recorded local latency), and focused visual evaluation commands, see **[CLI usage and workflows](docs/cli-and-workflows.md)**.

## Hardware note

Default embedding (`Qwen3-Embedding-8B`, 4-bit NF4) and local generation (`Qwen3-VL-2B-Instruct`) target CUDA. To fit within a 6 GB GPU, the live pipeline stages models sequentially and offloads weights to CPU RAM between retrieval, visual search, and generation—reducing peak VRAM at the cost of reload/transfer latency. See [hardware and reproducibility](docs/hardware-and-reproducibility.md).

## Scope, limitations & planned roadmap

- **Evaluation boundary:** Implemented evaluators measure retrieval evidence relevance (paper, chunk, and visual-region metrics) on verified v3 labels. Answer generation (`generation/local_answer.py`) requests structured JSON claims with exact evidence quotes, drops claims whose quotes do not match retrieved text after whitespace normalization, rebuilds the final answer by joining verified `claim [source_id]` items (discarding the LLM's free-form synthesis field), and strips unknown bracketed citation IDs. Because verification requires the full JSON response, `on_token` / SSE emits the complete checked answer in a single chunk after generation finishes rather than token-by-token. **End-to-end answer-quality and faithfulness evaluation is not yet validated**.
- **Configuration & artifact scope:** `BAAI/bge-reranker-v2-m3` (2,048 tokens, fp16, batch size 1) is a memory-conscious default pending full-corpus reranker ablations; Qdrant currently stores unquantized `float32` vectors. Planned quantization sweeps will measure storage savings against candidate retrieval and post-cross-encoder ranking quality; reranking cannot recover candidates missed by quantized retrieval ([experiment 04](docs/experiments/04-qdrant-quantization.md)). Saved benchmark reports are run-specific artifacts tied to their dataset hashes and settings.
- **Chunking strategies & roadmap:** Baseline chunks (`preprocessing/data/chunks/`, `1900`/`100`) are flat and section-aware. Selectable tag-aware recursive GROBID chunking (`preprocessing/chunking.py --strategy recursive_grobid`, `633`/`75`, parent `<head>` breadcrumbs, `MIN_CHUNK_TOKENS = 120` same-major-section merging, `<p>` → `<s>` / `<table>` → `<row>` recursive splitting, intra-`<div>`-only `<s>` overlap with `0` cross-section overlap, and `<back><div type="annex">` appendix recovery in `preprocessing/data/chunks_grobid_633_recursive/`, 2,519 chunks) is embedded, indexed (`qwen3_grobid_633_recursive`), and benchmarked on Verified Dev-44 (`n = 44`) for decomposed retrieval, Weighted RRF (`0.845` R@30 / `0.459` nDCG@10 at `40/20`), and blind decomposer-LLM quality ablations ([experiment 02](docs/experiments/02-hybrid-vs-dense.md), [design decisions](docs/design-decisions.md#chunk-size-paradox-and-tag-aware-recursive-grobid-rationale)), with **Held-Out Test-30** (`evals/datasets/heldout_test30_*_grobid633.jsonl`) prepared for locked out-of-sample validation. Two-stage hierarchical parent-child indexing with coarse-to-fine retrieval remains planned ([roadmap](docs/roadmap-and-limitations.md)).
- **Planned next steps:**
  1. Controlled full-corpus reranker (`BAAI/bge-reranker-v2-m3` vs. no-reranker), locked **Held-Out Test-30** validation, and search-space reduction from flat 100%-collection exact `k-NN` scans to tuned **Approximate Nearest Neighbor (`ANN` / HNSW)** graph traversal and **two-stage coarse-to-fine hierarchical parent → child search** ([roadmap and limitations](docs/roadmap-and-limitations.md)).
  2. Qdrant quantization comparison against the `float32` baseline with server-reported storage and steady-state latency ([experiment 04](docs/experiments/04-qdrant-quantization.md)).
  3. Validated answer-faithfulness / claim-grounding evaluation and corpus-aware text/visual routing ([roadmap and limitations](docs/roadmap-and-limitations.md)).

## Documentation

- **Guides:** [CLI usage & workflows](docs/cli-and-workflows.md) · [Architecture](docs/architecture.md) · [Repository layout](docs/repository-layout.md) · [Hardware & reproducibility](docs/hardware-and-reproducibility.md)
- **Research & Methodology:** [Design decisions](docs/design-decisions.md) · [Evaluation methodology](docs/evaluation-methodology.md) · [Learnings](docs/learnings.md) · [Roadmap & limitations](docs/roadmap-and-limitations.md)
- **Experiments:** [01 Embedding comparison (historical)](docs/experiments/01-embedding-model-comparison.md) · [02 Hybrid vs. dense](docs/experiments/02-hybrid-vs-dense.md) · [03 Reranking](docs/experiments/03-reranking.md) · [04 Qdrant quantization (planned)](docs/experiments/04-qdrant-quantization.md) · [Chunk-retrieval log (Tests 1–11)](docs/experiments/chunk-retrieval-investigations.md) · [Recent rerank & RRF log](debugging/chunk_retrieval/README.md)
