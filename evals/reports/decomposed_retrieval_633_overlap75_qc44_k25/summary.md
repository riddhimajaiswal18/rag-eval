# Runtime query decomposition and retrieval

Corpus version: `0f24360ecbbeb06d65c024f7aa2f39f05edfdf93f4e30efe59ef77ed95ed7c11`. Provider selection was made once for the run; a mid-run NVIDIA failure switches all remaining decompositions to the local fallback.

Each original query alone was sent to the decomposition model. Gold IDs were loaded from the exact input row after decomposition and used only for retrieval scoring. Empty gold lists (for example, unanswerable or visual-only questions) remain in the reports; chunk Recall is N/A because its denominator is zero.

| Dataset | Query ID | Gold | BM25@5 union Recall | Dense@20 union Recall | Candidate Recall | Chunk P@30 | Chunk R@30 | MRR@30 | DCG@30 | F1@30 | Provider |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `single_paper_qc44.jsonl` | `single_001` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_002` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_003` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_004` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_005` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_007` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_008` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_009` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_010` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_012` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_014` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_015` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_016` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_018` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_020` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_022` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_023` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_024` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_027` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_028` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_029` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_030` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_032` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_002` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_003` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_004` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_005` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_006` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_007` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_008` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_009` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_010` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_011` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_012` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_013` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_014` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_015` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_016` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_017` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_018` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_021` | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_022` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_023` | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_025` | 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |

BM25 and dense union recall combine unique chunks from each decomposed subquery's BM25@5 or dense@20 list. Chunk P@30 uses distinct returned chunks as the denominator; the verified gold evidence IDs define positive relevance, and chunks outside that set count as non-matches for these metrics. MRR@30 uses the first golden chunk's reciprocal rank; DCG@30 uses binary relevance and gain 1/log2(rank+1). Rows with zero golden chunks show N/A for label-dependent metrics. Reranking and answer generation are disabled.
