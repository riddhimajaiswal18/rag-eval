# 02 — Hybrid vs dense retrieval

## Question

Does combining dense and BM25 candidates improve evidence retrieval over dense retrieval alone, and what latency does it add?

## Setup

The pipeline implements dense retrieval, Qdrant text/BM25, and hybrid reciprocal-rank fusion. The golden evaluator supports controlled runs, but a valid comparison must use identical dataset contents, corpus version, final K, filters, and cross-encoder reranking. Record dense and BM25 prefetch depths as well as the final candidate limit.

## Result

No concise, verified apples-to-apples dense-versus-hybrid result is asserted here. Run outputs under `evals/reports/` are configuration-specific; inspect the run metadata and scored-query counts before quoting metrics.

## Takeaway

Hybrid retrieval is implemented, but no universal gain is established by this document. Run both modes on the same fixed labels and settings, and report retrieval quality with latency and candidate budgets.
