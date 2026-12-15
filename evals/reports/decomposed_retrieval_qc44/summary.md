# Runtime query decomposition and retrieval

Corpus version: `3d64f850b4d79f430ca2fd66766f5060a01d133a7b58e890622d31328747097c`. Provider selection was made once for the run; a mid-run NVIDIA failure switches all remaining decompositions to the local fallback.

Each original query alone was sent to the decomposition model. Gold IDs were loaded from the exact input row after decomposition and used only for retrieval scoring. Empty gold lists (for example, unanswerable or visual-only questions) remain in the reports; chunk Recall is N/A because its denominator is zero.

| Dataset | Query ID | Gold | BM25@5 union Recall | Dense@20 union Recall | Candidate Recall | Chunk P@30 | Chunk R@30 | MRR@30 | DCG@30 | F1@30 | Provider |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `single_paper_qc44.jsonl` | `single_001` | 2 | 0.000 | 0.500 | 0.500 | 0.033 | 0.500 | 0.056 | 0.235 | 0.062 | local |
| `single_paper_qc44.jsonl` | `single_002` | 2 | 1.000 | 0.500 | 1.000 | 0.067 | 1.000 | 0.500 | 0.964 | 0.125 | local |
| `single_paper_qc44.jsonl` | `single_003` | 1 | 1.000 | 1.000 | 1.000 | 0.042 | 1.000 | 0.200 | 0.387 | 0.080 | local |
| `single_paper_qc44.jsonl` | `single_004` | 2 | 1.000 | 0.000 | 1.000 | 0.067 | 1.000 | 0.062 | 0.472 | 0.125 | local |
| `single_paper_qc44.jsonl` | `single_005` | 3 | 0.333 | 1.000 | 1.000 | 0.100 | 1.000 | 0.333 | 1.088 | 0.182 | local |
| `single_paper_qc44.jsonl` | `single_007` | 1 | 1.000 | 1.000 | 1.000 | 0.038 | 1.000 | 0.500 | 0.631 | 0.074 | local |
| `single_paper_qc44.jsonl` | `single_008` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.500 | 0.631 | 0.065 | local |
| `single_paper_qc44.jsonl` | `single_009` | 2 | 0.000 | 0.500 | 0.500 | 0.033 | 0.500 | 0.250 | 0.431 | 0.062 | local |
| `single_paper_qc44.jsonl` | `single_010` | 2 | 0.500 | 0.500 | 0.500 | 0.034 | 0.500 | 0.500 | 0.631 | 0.065 | local |
| `single_paper_qc44.jsonl` | `single_012` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.333 | 0.500 | 0.065 | local |
| `single_paper_qc44.jsonl` | `single_014` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_015` | 1 | 1.000 | 1.000 | 1.000 | 0.036 | 1.000 | 0.500 | 0.631 | 0.069 | local |
| `single_paper_qc44.jsonl` | `single_016` | 2 | 1.000 | 1.000 | 1.000 | 0.069 | 1.000 | 0.333 | 0.931 | 0.129 | local |
| `single_paper_qc44.jsonl` | `single_018` | 1 | 1.000 | 1.000 | 1.000 | 0.040 | 1.000 | 0.500 | 0.631 | 0.077 | local |
| `single_paper_qc44.jsonl` | `single_020` | 2 | 0.000 | 0.500 | 0.500 | 0.033 | 0.500 | 0.050 | 0.228 | 0.062 | local |
| `single_paper_qc44.jsonl` | `single_022` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `single_paper_qc44.jsonl` | `single_023` | 2 | 0.500 | 1.000 | 1.000 | 0.067 | 1.000 | 0.500 | 0.841 | 0.125 | local |
| `single_paper_qc44.jsonl` | `single_024` | 3 | 0.333 | 0.667 | 0.667 | 0.067 | 0.667 | 0.111 | 0.571 | 0.121 | local |
| `single_paper_qc44.jsonl` | `single_027` | 2 | 0.500 | 0.500 | 0.500 | 0.033 | 0.500 | 0.500 | 0.631 | 0.062 | local |
| `single_paper_qc44.jsonl` | `single_028` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.500 | 0.631 | 0.065 | local |
| `single_paper_qc44.jsonl` | `single_029` | 2 | 0.500 | 0.000 | 0.500 | 0.033 | 0.500 | 0.111 | 0.301 | 0.062 | local |
| `single_paper_qc44.jsonl` | `single_030` | 2 | 0.500 | 1.000 | 1.000 | 0.067 | 1.000 | 0.200 | 0.688 | 0.125 | local |
| `single_paper_qc44.jsonl` | `single_032` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_002` | 4 | 0.000 | 0.250 | 0.250 | 0.033 | 0.250 | 0.033 | 0.202 | 0.059 | local |
| `cross_paper_qc44.jsonl` | `cross_003` | 4 | 0.250 | 0.500 | 0.500 | 0.071 | 0.500 | 1.000 | 1.235 | 0.125 | local |
| `cross_paper_qc44.jsonl` | `cross_004` | 3 | 0.000 | 0.667 | 0.667 | 0.033 | 0.333 | 0.500 | 0.631 | 0.061 | local |
| `cross_paper_qc44.jsonl` | `cross_005` | 4 | 0.250 | 1.000 | 1.000 | 0.100 | 0.750 | 1.000 | 1.463 | 0.176 | local |
| `cross_paper_qc44.jsonl` | `cross_006` | 4 | 0.500 | 0.500 | 0.750 | 0.100 | 0.750 | 0.111 | 0.778 | 0.176 | local |
| `cross_paper_qc44.jsonl` | `cross_007` | 2 | 0.500 | 0.500 | 0.500 | 0.045 | 0.500 | 1.000 | 1.000 | 0.083 | local |
| `cross_paper_qc44.jsonl` | `cross_008` | 2 | 0.500 | 1.000 | 1.000 | 0.067 | 1.000 | 0.200 | 0.627 | 0.125 | local |
| `cross_paper_qc44.jsonl` | `cross_009` | 4 | 0.250 | 0.500 | 0.500 | 0.033 | 0.250 | 0.250 | 0.431 | 0.059 | local |
| `cross_paper_qc44.jsonl` | `cross_010` | 3 | 0.333 | 0.333 | 0.667 | 0.067 | 0.667 | 0.050 | 0.452 | 0.121 | local |
| `cross_paper_qc44.jsonl` | `cross_011` | 3 | 0.667 | 0.333 | 0.667 | 0.067 | 0.667 | 0.100 | 0.524 | 0.121 | local |
| `cross_paper_qc44.jsonl` | `cross_012` | 3 | 0.000 | 0.667 | 0.667 | 0.067 | 0.667 | 0.100 | 0.545 | 0.121 | local |
| `cross_paper_qc44.jsonl` | `cross_013` | 4 | 0.000 | 0.250 | 0.250 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_014` | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44.jsonl` | `cross_015` | 3 | 0.000 | 1.000 | 1.000 | 0.033 | 0.333 | 0.050 | 0.228 | 0.061 | local |
| `cross_paper_qc44.jsonl` | `cross_016` | 3 | 0.333 | 1.000 | 1.000 | 0.100 | 1.000 | 0.200 | 0.876 | 0.182 | local |
| `cross_paper_qc44.jsonl` | `cross_017` | 3 | 0.667 | 0.667 | 1.000 | 0.100 | 1.000 | 1.000 | 1.672 | 0.182 | local |
| `cross_paper_qc44.jsonl` | `cross_018` | 4 | 1.000 | 1.000 | 1.000 | 0.133 | 1.000 | 0.500 | 1.780 | 0.235 | local |
| `cross_paper_qc44.jsonl` | `cross_021` | 5 | 0.000 | 0.600 | 0.600 | 0.111 | 0.600 | 0.200 | 0.872 | 0.188 | local |
| `cross_paper_qc44.jsonl` | `cross_022` | 2 | 0.500 | 1.000 | 1.000 | 0.067 | 1.000 | 0.167 | 0.645 | 0.125 | local |
| `cross_paper_qc44.jsonl` | `cross_023` | 4 | 0.250 | 0.250 | 0.250 | 0.033 | 0.250 | 0.333 | 0.500 | 0.059 | local |
| `cross_paper_qc44.jsonl` | `cross_025` | 3 | 0.333 | 1.000 | 1.000 | 0.100 | 1.000 | 1.000 | 1.590 | 0.182 | local |

BM25 and dense union recall combine unique chunks from each decomposed subquery's BM25@5 or dense@20 list. Chunk P@30 uses distinct returned chunks as the denominator; the verified gold evidence IDs define positive relevance, and chunks outside that set count as non-matches for these metrics. MRR@30 uses the first golden chunk's reciprocal rank; DCG@30 uses binary relevance and gain 1/log2(rank+1). Rows with zero golden chunks show N/A for label-dependent metrics. Reranking and answer generation are disabled.
