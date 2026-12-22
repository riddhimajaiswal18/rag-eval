# Candidate pool size and retrieval cost

The [four-query comparison](../../evals/reports/custom_4query_decomposition_comparison/summary.md) covers four selected cross-paper development failures, 12 gold assignments, and 2,519 recursive GROBID 633/75 chunks. The [runner](../../evals/experiments/compare_custom_decompositions_qc44.py) counts unique pooled candidates before the ranking cutoff. This was an unreranked diagnostic comparison. It did not measure latency or cost.

| Strategy | Mean unique pool | Share of corpus | Final cutoff |
| --- | ---: | ---: | ---: |
| Single B2 (40/20, wRRF) | 50.8 | 2.02% | 30 |
| Single B1 (40/20, unweighted) | 50.8 | 2.02% | 30 |
| New LLM decomposition (20/5) | 58.5 | 2.32% | 30 |
| New LLM decomposition (40/20) | 126.0 | 5.00% | 30 |
| New LLM + Original (40/20) | 138.8 | 5.51% | 30 |
| Full-corpus weighted ranking | 2,519 | 100.00% | 30 |

Percentages divide the mean pool by 2,519. They do **not** measure the fraction of vectors examined inside Qdrant. Top 30 is 1.19% of the corpus. Dense@40 and BM25@20 yield up to 60 hits before deduplication per query. Three subqueries plus the original yield up to 240 hits and eight logical retrieval lists.

## Reported development metrics

Pool Gold and Gold@30 are micro counts of 12 assignments. Ranking metrics are macro averages, so R@30 can differ from the micro gold fraction. wRRF uses alpha 0.65 and k 30 unless specified. See the linked report for exact queries, gold IDs and ranks.

| Strategy | Pool Gold | R@10 | P@10 | F1@10 | MRR@10 | nDCG@10 | R@15 | P@15 | F1@15 | nDCG@15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 2B (20/5, RRF15) | 9/12 | .208 | .075 | .110 | .167 | .138 | .208 | .050 | .080 | .138 |
| B1 single | 12/12 | .396 | .125 | .190 | .438 | .317 | .458 | .100 | .164 | .343 |
| B2 single | 12/12 | .458 | .150 | .225 | .312 | .295 | .583 | .117 | .193 | .334 |
| New LLM (20/5, RRF15) | 11/12 | .562 | .150 | .234 | .404 | .332 | .708 | .133 | .223 | .389 |
| New LLM (20/5, wRRF) | 11/12 | .479 | .125 | .196 | .553 | .379 | .708 | .133 | .223 | .468 |
| New LLM (40/20, RRF15) | 12/12 | .688 | .200 | .306 | .408 | .398 | .688 | .133 | .221 | .398 |
| New LLM (40/20, wRRF) | 12/12 | .625 | .175 | .270 | .463 | .388 | .688 | .133 | .221 | .413 |
| New LLM + Original | 12/12 | .417 | .125 | .190 | .333 | .291 | .771 | .150 | .249 | .420 |
| Full corpus, wRRF | 12/12 | .625 | .175 | .270 | .317 | .359 | .688 | .133 | .221 | .386 |

| Strategy | Gold@30 | R@30 | P@30 | F1@30 | MRR@30 | DCG@30 | nDCG@30 | R@50 | R@All | nDCG@All |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 2B | 5/12 | .375 | .042 | .075 | .179 | .432 | .190 | .688 | .750 | .280 |
| B1 single | 9/12 | .729 | .075 | .136 | .451 | .921 | .423 | 1 | 1 | .492 |
| B2 single | 12/12 | 1 | .100 | .181 | .329 | .989 | .458 | 1 | 1 | .458 |
| New LLM (20/5, RRF15) | 10/12 | .854 | .083 | .151 | .404 | .944 | .439 | .854 | .917 | .456 |
| New LLM (20/5, wRRF) | 8/12 | .708 | .067 | .121 | .553 | .944 | .468 | .771 | .917 | .523 |
| New LLM (40/20, RRF15) | 10/12 | .854 | .083 | .151 | .408 | .976 | .451 | .938 | 1 | .488 |
| New LLM (40/20, wRRF) | 10/12 | .854 | .083 | .151 | .463 | .983 | .464 | .938 | 1 | .502 |
| New LLM + Original | 11/12 | .938 | .092 | .166 | .356 | .989 | .473 | 1 | 1 | .492 |
| Full corpus, wRRF | 12/12 | 1 | .100 | .181 | .317 | 1.015 | .479 | 1 | 1 | .479 |

## Work and latency

### Retrieval and reranking components

| Component | Type |
| --- | --- |
| Dense retrieval | Embedding model + Qdrant |
| BM25 | Statistical ranking algorithm |
| wRRF | Python rank-fusion algorithm |
| BGE reranker | Separate neural model |

Qdrant returns chunk IDs and retrieval scores. Client-side wRRF combines the ranked lists. When enabled, the BGE cross-encoder scores the original query paired with each selected chunk's text and reorders the candidates. The earlier QC44 comparisons without `--rerank-candidates` used wRRF alone for final ordering.

### Current retrieval objective

Our current priority is to maximize recall of relevant evidence so the answer generator has the information needed to produce a correct answer. Dense and BM25 retrieval identify promising chunks, and weighted RRF combines their rankings before any cross-encoder reranking.

We aim to give the expensive cross-encoder a focused candidate set. Each query–chunk pair it scores adds compute and latency. A wider retrieval pool can improve evidence coverage, while the fused cutoff controls how many pairs reach the reranker. Measure both recall and reranker cost when choosing that cutoff.

For the current QC44 comparison, use macro Recall@30 as the primary selection metric. Track smaller cutoffs and candidate counts as well. Correct answers are the research goal. Retrieval recall measures evidence coverage and cannot establish answer correctness or faithfulness. The repository does not yet have a validated end-to-end answer-quality evaluation.

The bounded LLM follow-up requests dense@30 and BM25@10 per subquery. Its quality and latency need measurement. The earlier full-corpus comparison used wRRF without a cross-encoder.

B2 is a proposed default to validate. It retained all 12 gold assignments at rank 30 on this small selected cohort. If the runtime reranks the fused top 30 once, it scores up to 30 query–chunk pairs per query. A larger pool increases reranker work only if more candidates are passed to it. Reranking may improve ordering, but its quality and latency were not measured here. New LLM + Original had higher R@15 on these cases.

## Future efficiency experiments

Qdrant supports approximate nearest-neighbor (ANN) dense search using HNSW, a multilayer **graph**. k-nearest neighbors (kNN) describes the retrieval task. HNSW can visit a subset of vectors to approximate the nearest neighbors. The planner can also choose a full scan for small eligible segments or exact search. Check collection indexing status and configuration before assuming graph traversal. BM25 uses a text index and has separate costs. Neither pool size nor top-K establishes internal comparisons. See [Qdrant indexing](https://qdrant.tech/documentation/manage-data/indexing/) and [search parameters](https://qdrant.tech/documentation/search/).

1. Measure B2 with the current index, exact dense search as a reference, and several hnsw_ef settings. Compare gold recall, nearest-neighbor recall against exact search, p50/p95 database and end-to-end latency, and available server resource metrics. Lower hnsw_ef can reduce search work and can miss neighbors.
2. Separately test hierarchical document routing. Retrieve paper or section summaries, then search chunks within selected branches. This proposed tree over corpus structure differs from HNSW. Measure routing time, extra storage and missed gold evidence from excluded branches. Include an unrestricted fallback and compare against unrestricted B2. Parent-child retrieval is not currently implemented.
3. Sweep fused reranker input K and measure actual pairs, token lengths, reranker time and post-reranking quality. Keep corpus, queries, model, hardware and final context budget fixed. Evaluate decomposition separately.
4. Tune on development data, lock settings, then run Held-Out Test-30 once. Record request counts, concurrency and warm/cold conditions. No held-out run was performed for this documentation update.

The QC44 runner supports `--retrieval-cache` with `--bounded-llm` to reuse a matching `raw_bounded_rankings.json` file. Reranking then uses cached chunk IDs and matching local chunk text. The cache signature checks query wording, corpus version and retrieval depths before reuse.
