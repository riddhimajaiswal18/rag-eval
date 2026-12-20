# Runtime query decomposition and retrieval

Corpus version: `ec81753db9890821291aef55a70914deeecd2e3317020c76a6a6462252db143a`. Provider selection was made once for the run; a mid-run NVIDIA failure switches all remaining decompositions to the local fallback.

Each original query alone was sent to the decomposition model. Gold IDs were loaded from the exact input row after decomposition and used only for retrieval scoring. Empty gold lists (for example, unanswerable or visual-only questions) remain in the reports; chunk Recall is N/A because its denominator is zero.

| Dataset | Query ID | Gold | BM25@5 union Recall | Dense@20 union Recall | Candidate Recall | Chunk P@30 | Chunk R@30 | MRR@30 | DCG@30 | F1@30 | Provider |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `single_paper_qc44_grobid633.jsonl` | `single_001` | 1 | 0.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.111 | 0.301 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_002` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.143 | 0.333 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_003` | 1 | 0.000 | 1.000 | 1.000 | 0.048 | 1.000 | 0.100 | 0.289 | 0.091 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_004` | 1 | 1.000 | 0.000 | 1.000 | 0.033 | 1.000 | 0.077 | 0.263 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_005` | 1 | 1.000 | 1.000 | 1.000 | 0.036 | 1.000 | 0.250 | 0.431 | 0.069 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_007` | 1 | 1.000 | 1.000 | 1.000 | 0.040 | 1.000 | 1.000 | 1.000 | 0.077 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_008` | 2 | 0.000 | 1.000 | 1.000 | 0.069 | 1.000 | 0.091 | 0.535 | 0.129 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_009` | 1 | 0.000 | 1.000 | 1.000 | 0.036 | 1.000 | 0.200 | 0.387 | 0.069 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_010` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 1.000 | 1.000 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_012` | 1 | 0.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.250 | 0.431 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_014` | 1 | 0.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.083 | 0.270 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_015` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.333 | 0.500 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_016` | 2 | 0.500 | 1.000 | 1.000 | 0.067 | 1.000 | 0.125 | 0.616 | 0.125 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_018` | 2 | 1.000 | 1.000 | 1.000 | 0.087 | 1.000 | 0.500 | 1.131 | 0.160 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_020` | 1 | 0.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.167 | 0.356 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_022` | 2 | 0.000 | 0.500 | 0.500 | 0.033 | 0.500 | 0.250 | 0.431 | 0.062 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_023` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.500 | 0.631 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_024` | 2 | 0.000 | 1.000 | 1.000 | 0.067 | 1.000 | 0.200 | 0.702 | 0.125 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_027` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.500 | 0.631 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_028` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 1.000 | 1.000 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_029` | 1 | 1.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.200 | 0.387 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_030` | 1 | 0.000 | 1.000 | 1.000 | 0.033 | 1.000 | 0.067 | 0.250 | 0.065 | local |
| `single_paper_qc44_grobid633.jsonl` | `single_032` | 2 | 0.500 | 0.500 | 0.500 | 0.033 | 0.500 | 0.333 | 0.500 | 0.062 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_002` | 3 | 0.667 | 0.667 | 1.000 | 0.067 | 0.667 | 1.000 | 1.356 | 0.121 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_003` | 2 | 0.000 | 1.000 | 1.000 | 0.067 | 1.000 | 0.077 | 0.475 | 0.125 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_004` | 3 | 0.000 | 0.333 | 0.333 | 0.033 | 0.333 | 0.071 | 0.256 | 0.061 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_005` | 4 | 0.250 | 0.750 | 0.750 | 0.100 | 0.750 | 0.250 | 0.911 | 0.176 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_006` | 2 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_007` | 3 | 0.667 | 0.333 | 0.667 | 0.087 | 0.667 | 1.000 | 1.500 | 0.154 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_008` | 4 | 0.250 | 1.000 | 1.000 | 0.067 | 0.500 | 0.167 | 0.657 | 0.118 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_009` | 3 | 0.333 | 0.333 | 0.333 | 0.033 | 0.333 | 1.000 | 1.000 | 0.061 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_010` | 3 | 0.333 | 0.333 | 0.667 | 0.067 | 0.667 | 0.056 | 0.454 | 0.121 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_011` | 3 | 0.000 | 0.667 | 0.667 | 0.067 | 0.667 | 0.048 | 0.440 | 0.121 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_012` | 2 | 0.000 | 0.500 | 0.500 | 0.033 | 0.500 | 0.059 | 0.240 | 0.062 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_013` | 4 | 0.250 | 0.250 | 0.250 | 0.033 | 0.250 | 0.333 | 0.500 | 0.059 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_014` | 3 | 0.000 | 0.333 | 0.333 | 0.033 | 0.333 | 0.059 | 0.240 | 0.061 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_015` | 3 | 0.000 | 0.667 | 0.667 | 0.067 | 0.667 | 0.143 | 0.589 | 0.121 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_016` | 3 | 1.000 | 1.000 | 1.000 | 0.100 | 1.000 | 1.000 | 2.062 | 0.182 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_017` | 3 | 0.667 | 1.000 | 1.000 | 0.100 | 1.000 | 1.000 | 1.693 | 0.182 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_018` | 2 | 0.500 | 0.500 | 0.500 | 0.033 | 0.500 | 0.333 | 0.500 | 0.062 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_021` | 4 | 0.000 | 0.500 | 0.500 | 0.071 | 0.500 | 0.200 | 0.643 | 0.125 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_022` | 3 | 0.000 | 1.000 | 1.000 | 0.100 | 1.000 | 0.125 | 0.813 | 0.182 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_023` | 2 | 0.500 | 0.500 | 0.500 | 0.033 | 0.500 | 0.250 | 0.431 | 0.062 | local |
| `cross_paper_qc44_grobid633.jsonl` | `cross_025` | 3 | 0.333 | 0.333 | 0.333 | 0.033 | 0.333 | 0.500 | 0.631 | 0.061 | local |

BM25 and dense union recall combine unique chunks from each decomposed subquery's BM25@5 or dense@20 list. Chunk P@30 uses distinct returned chunks as the denominator; the verified gold evidence IDs define positive relevance, and chunks outside that set count as non-matches for these metrics. MRR@30 uses the first golden chunk's reciprocal rank; DCG@30 uses binary relevance and gain 1/log2(rank+1). Rows with zero golden chunks show N/A for label-dependent metrics. Reranking and answer generation are disabled.
