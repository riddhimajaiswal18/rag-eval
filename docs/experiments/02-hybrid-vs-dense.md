# 02 — Hybrid vs dense retrieval

## Question

Does combining dense and BM25 candidates improve evidence retrieval over dense retrieval alone, and what latency does it add?

## Setup

The pipeline implements dense retrieval, Qdrant text/BM25, and hybrid reciprocal-rank fusion. The golden evaluator supports controlled runs, but a valid comparison must use identical dataset contents, corpus version, final K, filters, and cross-encoder reranking. Record dense and BM25 prefetch depths as well as the final candidate limit.

## Result

- **Unreranked candidate-stage comparison (full v3 chunk-labeled set, `n = 394`, corpus `3d64f850…`):** In [`evals/reports/original_query_retrieval/summary.md`](../../evals/reports/original_query_retrieval/summary.md), single-query `BM25@5` achieved **31.5%** recall, `Dense@20` achieved **61.6%** recall, and their union (`BM25@5 ∪ Dense@20`, rank-only RRF `k=15`) achieved **64.8%** candidate recall / Recall@30 (**+3.2 pp** over `Dense@20` alone, using 25 total candidate slots vs. 20). Under runtime query decomposition (`2–3` subqueries per question in [`evals/reports/decomposed_retrieval_pipeline/summary.md`](../../evals/reports/decomposed_retrieval_pipeline/summary.md)), `BM25@5` union recall rose to **40.7%**, `Dense@20` union recall to **70.1%**, and combined candidate recall to **73.3%**.
- **Cross-encoder-reranked equal-budget comparison (pending):** Earlier saved single-mode runs (`golden_cross_dense_c20_unique_k5.json`, `golden_cross_bm25_c20_unique_k5.json`) used `v2` datasets and `unique_documents=true`, so an equal-candidate-budget (`e.g., dense@25 vs. dense@20 + bm25@5`) post-reranker comparison on the active 398-query `v3` benchmark has not yet been run under identical settings. Run outputs under `evals/reports/` are configuration-specific; inspect run metadata and scored-query counts before quoting metrics.

## Takeaway

Adding `BM25@5` to `Dense@20` measurably expands unreranked candidate recall on `v3` (`61.6% → 64.8%` single-query; `70.1% → 73.3%` decomposed), while an equal-candidate-budget post-reranker dense-versus-hybrid ablation (and Weighted RRF `(k, α)` sweep via `evals/experiments/rrf_heatmap_qc44.py`) remains needed to isolate fusion vs. candidate-budget effects and latency cost.
