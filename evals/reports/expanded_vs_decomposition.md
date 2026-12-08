# Expanded Queries vs. Query Decomposition

This comparison uses the completed expanded-query retrieval reports and earlier decomposition reports. Candidate Recall is computed from the raw BM25@5 and dense@20 unique union. Recall@15 is computed after rank-only RRF. Each denominator is the full set of golden chunk IDs associated with that query.

| Query | Gold | Original candidate Recall | Decomposed candidate Recall | Expanded candidate Recall | Original Recall@15 | Best decomposed Recall@15 | Expanded Recall@15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cross_013` — Corrective RAG diagnostics | 5 | 0.000 | 1.000 | 0.000 | 0.000 | 0.400 | 0.000 |
| Unsupervised vs. supervised retriever | 7 | 0.000 | 0.571 | 0.000 | 0.000 | 0.286 | 0.000 |
| `single_022` — Passage count | 3 | 0.333 | 0.667 | 1.000 | 0.000 | 0.667 | 1.000 |
| `single_033` — Contrastive pre-training | 3 | 0.667 | 1.000 | 0.667 | 0.333 | 0.333 | 0.667 |
| `single_061` — Graph index | 5 | 0.200 | 1.000 | 0.600 | 0.200 | 0.400 | 0.600 |
| `cross_001` — Generative readers | 6 | 0.500 | 0.833 | 0.333 | 0.333 | 0.333 | 0.333 |
| `cross_009` — Training vs. black-box LM | 5 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 | 0.400 |

## What changed

- The expanded single query produced higher Recall@15 than the earlier decomposition for `single_022` (1.000 vs. 0.667), `single_033` (0.667 vs. 0.333), and `single_061` (0.600 vs. 0.400).
- The decomposed queries produced higher Recall@15 than the expanded single query for `cross_013` (0.400 vs. 0.000) and the unsupervised-vs-supervised retriever query (0.286 vs. 0.000).
- `cross_001` tied at 0.333 Recall@15.
- For `cross_009`, candidate Recall was 0.600 in both runs, but expanded-query RRF retained only 2/5 gold chunks at rank 15; the decomposed result retained 3/5.
- The expanded candidate union was smaller than the decomposed union by construction: one expanded query contributes at most 25 raw result occurrences, while decomposition unions results from multiple independently run queries.

## Comparison limits

This is a diagnostic comparison, not a controlled test of query expansion versus decomposition. Both wording and number of retrieval lists differ. RRF `k` was 15 in the recent four-query decomposition and passage-count runs, but 60 in the earlier `cross_013` and unsupervised-vs-supervised runs. The expansions were user-supplied, and only the `cross_013` expansion is explicitly marked gold-informed. For the other expansions, whether wording was prepared before inspecting the labels is unknown.

The standalone retriever-training query has no exact v3 dataset record. Its seven labels were supplied after the earlier retrieval run and recorded in `debugging/chunk_retrieval/README.md`; the same labels were reused here. Other queries use all labels from their exact v3 records.

Recall@30 for expanded queries equals their candidate Recall because BM25@5 plus dense@20 produces at most 25 result occurrences. Precision is unavailable in this report. The active v3 gold questions and evidence mappings have been verified; retrieved chunks outside the gold IDs are not positive matches. No answer generation or answer-quality evaluation was performed.

## Sources

- [Expanded-query report](expanded_query_retrieval.md)
- [Earlier decomposition comparison](query_decomposition_rrf.md)
- [Passage-count decomposition report](reader_passage_decomposition.md)
- [Corrective RAG decomposition results](cross_013_decomposition_live.json)
- [Unsupervised vs. supervised retriever results](unsup_vs_sup_retrieval.json)
- [Chunk retrieval experiment log](../../debugging/chunk_retrieval/README.md)
