# Chunk retrieval and decomposition experiment log

Chronological notes for query decomposition, candidate recall, chunk retrieval, and reranking experiments. Each result is tied to its source questions, evidence labels, corpus version, retrieval settings, and full per-query artifacts.

## 2026-12-15 — Cross-encoder rerank of decomposed QC44 candidates

**Question and motivation.** Does cross-encoder reranking improve the precision/recall trade-off at K=20, K=25, and K=30 after the earlier decomposed run had low precision at K=15? The saved per-subquery candidate lists were reused, so this pass measures ranking over that fixed candidate pool; it does not measure a new retrieval or decomposition run.

**Queries and provenance.** The 44 questions are the `complete` entries from the QC report: 23 single-paper and 21 cross-paper questions. Original query text comes from the v3 golden JSONL files. Existing local-model decompositions were reused unchanged; they were generated from the original question alone, without gold labels or retrieved documents. Exact original/decomposed query text and provider metadata are in each per-query reranking report. Earlier decomposition results were already known, so this is not a blind evaluation.

**Dataset, corpus, and labels.** Input question sources: [single-paper v3](../../evals/datasets/golden_single_paper_v3.jsonl) and [cross-paper v3](../../evals/datasets/golden_cross_paper_v3.jsonl). Gold chunk IDs are the corrected recommendations for the 44 complete questions in the [QC audit](../../evals/reports/golden_chunk_mapping_audit_v3_qc_50.json); six questions marked for human review were excluded. The existing retrieval reports record corpus version `3d64f850b4d79f430ca2fd66766f5060a01d133a7b58e890622d31328747097c`. Chunk text was hydrated from the local chunk cache by ID.

**Candidate and reranking setup.** Reused unique union: each saved subquery's BM25@5 and dense@20 lists, deduplicated across subqueries; 1,707 candidate occurrences across questions, averaging 38.8 unique candidates per question (range 22–66). Candidate retrieval used no additional filtering. Each candidate was scored against the original question with BAAI/bge-reranker-v2-m3, maximum pair length 2,048, float16, batch size 1. The cross-encoder score alone defines its candidate order. A separate RRF reference uses the saved RRF top-30 ranking from those same candidate pools; no RRF score was applied after cross-encoder scoring. Final K values: 20, 25, and 30. No answer generation was run. For `cross_007`, the local decomposer exhausted three format-repair retries and contributed one usable subquery; its candidate pool and metrics therefore reflect that single subquery.

**Measured results.** These are macro averages over 44 questions. Candidate recall before reranking was 0.703 (mean candidate precision 0.044); candidate coverage was 74/108 gold chunks micro-averaged, with 1,707 distinct candidate results across per-query pools (the same chunk may occur in more than one query pool).

| K | Chunk P | Chunk R | Chunk F1 | Chunk hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required-paper-set coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.072 | 0.631 | 0.126 | 0.841 | 0.413 | 0.698 | 0.419 | 0.187 | 0.898 | 0.841 |
| 25 | 0.060 | 0.652 | 0.109 | 0.886 | 0.416 | 0.713 | 0.426 | 0.151 | 0.898 | 0.841 |
| 30 | 0.051 | 0.652 | 0.094 | 0.886 | 0.416 | 0.713 | 0.426 | 0.130 | 0.898 | 0.841 |

**Matched saved-RRF reference.** The RRF ranking was saved from the same candidate pool, so the K prefixes can be compared without another retrieval run.

| K | Chunk P | Chunk R | Chunk F1 | Chunk hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required-paper-set coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.072 | 0.625 | 0.126 | 0.864 | 0.325 | 0.614 | 0.351 | 0.168 | 0.886 | 0.818 |
| 25 | 0.059 | 0.639 | 0.107 | 0.864 | 0.325 | 0.625 | 0.356 | 0.137 | 0.898 | 0.841 |
| 30 | 0.053 | 0.663 | 0.096 | 0.886 | 0.326 | 0.639 | 0.363 | 0.122 | 0.898 | 0.841 |

Chunk and paper precision/recall, F1, MRR, DCG, and nDCG are macro-averaged per query. Chunk relevance is binary against corrected gold chunk IDs; DCG uses gain 1/log2(rank+1). Paper metrics use unique papers represented by top-K chunks and dataset `gold_paper_ids`. Required-paper-set coverage is the fraction of questions for which a complete `required_doc_sets` alternative is represented. “Accuracy” is not defined as a ranking metric here; required-paper-set coverage is reported explicitly. Micro chunk counts: K=20 has 63 gold hits / 880 returned chunks and 63 / 108 gold chunks; K=25 has 66 / 1,096 returned chunks and 66 / 108 gold chunks. Some queries have fewer than 25 candidates, so precision uses the actual distinct returned count.

**Interpretation and limits.** From K=25 to K=30, cross-encoder chunk recall is unchanged (0.652) while chunk precision falls (0.060 to 0.051); the additional ranks contain no new labeled gold chunks on average. At K=30, saved RRF has higher macro chunk recall (0.663 vs 0.652) and slightly higher chunk precision (0.053 vs 0.051); cross-encoder has higher MRR (0.416 vs 0.326) and DCG (0.713 vs 0.639). Reranking cannot recover gold chunks that were absent from candidate pools; about 30% of gold chunks were not in the pooled candidates. The `cross_007` fallback also used fewer generated subqueries than requested. Results score only the 44 QC-complete mappings, and “complete” does not establish that every potentially relevant chunk was labeled; precision is therefore against the available gold mappings, not a claim that every unlabelled result is irrelevant.

**Artifacts.** Runner: [rerank_decomposed_candidates.py](../../evals/experiments/rerank_decomposed_candidates.py). K=30 extension and metric comparison generator: [extend_rerank_k30.py](../../evals/experiments/extend_rerank_k30.py). Full results: [summary](../../evals/reports/decomposed_retrieval_qc44_reranked/summary.md), [aggregate JSON](../../evals/reports/decomposed_retrieval_qc44_reranked/summary.json), and per-query JSONs in that same directory. Source candidate/decomposition reports are in [decomposed_retrieval_qc44](../../evals/reports/decomposed_retrieval_qc44).

## 2026-12-20 — Weighted RRF 2D Grid Tuning on QC44 (implemented; live run pending)

**Question and motivation.** Holding retrieval candidates fixed on the 44 QC-verified questions, how do the RRF smoothing constant $k$ and Dense-vs-BM25 weight $\alpha$ trade off nDCG@10, MRR@10, and Recall@30—and does Weighted Hybrid outperform unweighted RRF ($\alpha=0.5$) and pure Dense ($\alpha=1.0$)? Motivated by prior v3 results where Dense recall (~61.6%) roughly doubled BM25 recall (~31.5%).

**Queries and provenance.** Original unmodified queries from [single_paper_qc44.jsonl](../../evals/reports/decomposed_retrieval_qc44_input/single_paper_qc44.jsonl) (23 rows) and [cross_paper_qc44.jsonl](../../evals/reports/decomposed_retrieval_qc44_input/cross_paper_qc44.jsonl) (21 rows; 44 total QC-complete rows). No query decomposition is used. Because QC44 was previously inspected during earlier experiments, treat this as a **development tuning cohort**, not a blind final test; confirm any selected $(k, \alpha)$ on the remaining held-out v3 queries.

**Dataset, corpus, and protocol.** Phase 1 runs **once** to batch-encode the 44 queries with `Qwen3-Embedding-8B`, fetch raw `dense@40` and `bm25@20` candidates from the active Qdrant corpus version (no reranker, no server-side RRF), and save compact `[chunk_id, score]` lists to `evals/reports/rrf_tuning_qc44/raw_candidates_qc44.json`. Subsequent runs automatically detect and reuse the compatible cache without touching GPU or Qdrant. Phase 2 slices `dense@20` + `bm25@5` (or any depth $\le$ cached depth) offline and evaluates $k \in \{5, 15, 30, 60, 100\} \times \alpha \in \{0.0, 0.5, 0.65, 0.8, 0.9, 1.0\}$ plus Min-Max Convex Combination via stratified 5-fold CV (`seed=42`) with nested held-out fold selection. No reranking or answer generation is run.

**Status.** Script and pure-CPU unit tests are implemented and passing; **no live Qdrant fetch or measurement has been executed yet.**

**Artifacts.** Runner: [rrf_heatmap_qc44.py](../../evals/experiments/rrf_heatmap_qc44.py). Unit tests: [test_rrf_heatmap.py](../../tests/test_rrf_heatmap.py). Planned outputs (created on live run): `evals/reports/rrf_tuning_qc44/{raw_candidates_qc44.json,rrf_heatmap_ndcg10.png,rrf_heatmap_recall30.png,summary.json,summary.md}`.
