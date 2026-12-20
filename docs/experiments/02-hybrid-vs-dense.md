# 02 — Hybrid vs dense retrieval

## Question

Does combining dense and BM25 candidates improve evidence retrieval over dense retrieval alone, and what latency does it add?

## Setup

The pipeline implements dense retrieval, Qdrant text/BM25, and hybrid reciprocal-rank fusion. The golden evaluator supports controlled runs, but a valid comparison must use identical dataset contents, corpus version, final K, filters, and cross-encoder reranking. Record dense and BM25 prefetch depths as well as the final candidate limit.

## Result

- **Unreranked candidate-stage comparison (full v3 chunk-labeled set, `n = 394`, GROBID `1900`/`100`, corpus `3d64f850…`):** In [`evals/reports/original_query_retrieval/summary.md`](../../evals/reports/original_query_retrieval/summary.md), single-query `BM25@5` achieved **31.5%** recall, `Dense@20` achieved **61.6%** recall, and their union (`BM25@5 ∪ Dense@20`, rank-only RRF `k=15`) achieved **64.8%** candidate recall / Recall@30 (**+3.2 pp** over `Dense@20` alone, using 25 total candidate slots vs. 20). Under runtime query decomposition (`2–3` subqueries per question in [`evals/reports/decomposed_retrieval_pipeline/summary.md`](../../evals/reports/decomposed_retrieval_pipeline/summary.md)), `BM25@5` union recall rose to **40.7%**, `Dense@20` union recall to **70.1%**, and combined candidate recall to **73.3%**.
- **Weighted RRF 2D Grid Tuning (`k × α`, Verified Dev-44 `n = 44`, Recursive GROBID `633`/`75`, corpus `ec81753d…`, collection `qwen3_grobid_633_recursive`):** Using [`rrf_heatmap_qc44.py`](../../evals/experiments/rrf_heatmap_qc44.py), raw `dense@40` and `bm25@20` candidates were fetched once for the 44 unmodified Verified Dev-44 questions (`23` single-paper, `21` cross-paper; blind `qc44-grobid-633-recursive-v1` labels, `91` gold chunks; no decomposition, no reranker) and evaluated via stratified 5-fold CV (`seed=42`) over $k \in \{5, 15, 30, 60, 100\} \times \alpha \in \{0.0, 0.5, 0.65, 0.8, 0.9, 1.0\}$ at two prefetch budgets (`dense@20 + bm25@5` and `dense@40 + bm25@20`):

### Prefetch Slice A — `dense@20 + bm25@5` (max 25 unique candidates)

| Fusion method (`dense@20 + bm25@5`) | nDCG@10 (5-fold CV) | MRR@10 | Recall@15 | Recall@30 |
|---|---:|---:|---:|---:|
| Pure BM25 (`α = 0.00`) | 0.285 ± 0.051 | 0.282 | 0.396 | 0.396 |
| Pure Dense (`α = 1.00`) | 0.425 ± 0.065 | 0.419 | 0.679 | 0.736 |
| Unweighted RRF (`α = 0.50`, `k = 15..60`) | 0.432 ± 0.050 | 0.424 | **0.713** | **0.774** |
| Weighted RRF (`α = 0.65`, `k = 15`) | 0.444 ± 0.054 | 0.454 | 0.682 | **0.774** |
| Weighted RRF (`α = 0.80`, `k = 60`) | 0.443 ± 0.059 | 0.449 | 0.694 | **0.774** |
| **Best Grid Cell: Weighted RRF (`α = 0.90`, `k = 60`)** | **0.449 ± 0.056** | **0.475** | 0.694 | **0.774** |
| Best Min-Max Score Fusion (`α = 0.80`) | 0.434 ± 0.071 | 0.443 | 0.705 | **0.774** |

- **Nested 5-fold CV (`20/5`):** Unbiased held-out `nDCG@10 = 0.417 ± 0.056` (`4/5` folds picked `α = 0.90, k = 60`; Fold 1 picked `α = 0.90, k = 5`); held-out `Recall@30 = 0.774 ± 0.074`.
- **Why Graph 2 (`Recall@30`) is flat at `0.774` across all hybrid cells at `20/5`:** Because `20 + 5 = 25 <= 30`, every hybrid `(α, k)` retains 100% of both lists inside Top-30 (`+3.8 pp` over pure Dense `0.736`, `+37.8 pp` over pure BM25 `0.396`).

![Weighted RRF nDCG@10 Heatmap (dense@20 + bm25@5)](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive/rrf_heatmap_ndcg10.png)

![Weighted RRF Recall@30 Heatmap (dense@20 + bm25@5)](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive/rrf_heatmap_recall30.png)

**Single-paper vs. cross-paper asymmetry (`dense@20 + bm25@5`, single unmodified query):**

| Subset (`20/5`, no decomposition) | Pure BM25 (`0.00`) | Unweighted (`0.50, k=15`) | Weighted (`0.65, k=15`) | Weighted (`0.90, k=60`) | Pure Dense (`1.00`) |
|---|---:|---:|---:|---:|---:|
| **Single-paper (`n = 23`)** `nDCG@10` / `MRR@10` / `R@30` | 0.390 / 0.347 / 0.565 | 0.584 / 0.517 / **0.957** | 0.593 / 0.532 / **0.957** | 0.618 / 0.580 / **0.957** | **0.632** / **0.584** / 0.913 |
| **Cross-paper (`n = 21`)** `nDCG@10` / `MRR@10` / `R@30` | 0.172 / 0.214 / 0.210 | 0.266 / 0.325 / **0.579** | **0.280** / **0.368** / **0.579** | 0.264 / 0.361 / **0.579** | 0.197 / 0.236 / 0.548 |

### Prefetch Slice B — `dense@40 + bm25@20` (max 60 unique candidates; active Top-30 competition)

Re-analyzing the exact same cached candidate file offline at `dense@40 + bm25@20` (`--analyze-only`, zero extra Qdrant/GPU calls) exposes true Top-30 slot competition:

| Fusion method (`dense@40 + bm25@20`) | nDCG@10 (5-fold CV) | MRR@10 | Recall@15 | Recall@30 |
|---|---:|---:|---:|---:|
| Pure BM25 (`α = 0.00`) | 0.325 ± 0.052 | 0.299 | 0.594 | 0.611 ± 0.063 |
| Unweighted RRF (`α = 0.50`, `k = 15`) | 0.434 ± 0.042 | 0.432 | 0.678 | 0.778 ± 0.062 |
| Unweighted RRF (`α = 0.50`, `k = 60`) | 0.428 ± 0.047 | 0.421 | 0.678 | 0.778 ± 0.062 |
| Pure Dense (`α = 1.00`) | 0.425 ± 0.065 | 0.419 | 0.679 | 0.807 ± 0.068 |
| **Best Joint / Recall@30 Cell: Weighted RRF (`α = 0.65`, `k = 30`)** | 0.452 ± 0.059 | — | — | **0.845 ± 0.067** |
| Weighted RRF (`α = 0.80`, `k = 5`) | 0.451 ± 0.063 | — | — | **0.845 ± 0.067** |
| **Best nDCG@10 Cell: Weighted RRF (`α = 0.90`, `k = 60`)** | **0.459 ± 0.074** | **0.459** | 0.682 | 0.816 ± 0.062 |
| Best Min-Max Score Fusion (`α = 0.80`) | 0.452 ± 0.066 | **0.460** | 0.694 | 0.840 |

- **Nested 5-fold CV (`40/20`):** Unbiased held-out `nDCG@10 = 0.436 ± 0.062` (`+1.9 pp` over `20/5`); held-out `Recall@30 = 0.845 ± 0.067` (`+7.1 pp` over `20/5`).
- **Key plot observation:** In the `40/20` Recall@30 heatmap below, **unweighted RRF (`α = 0.50`, `0.778`) actually falls `-2.9 pp` below pure Dense (`0.807`)** because equal-weight `BM25@20` floods Top-30 with noisy lexical matches and crowds out dense hits ranked 15–30. Raising the dense weight to **`α = 0.65, k = 30`** (or `α = 0.80, k = 5`) fixes that crowding and lifts `Recall@30` to **`0.845`** (`+6.7 pp` over unweighted RRF, `+3.8 pp` over pure Dense)—while also beating the `2–3×` slower local-decomposed run on the exact same corpus (`0.777` R@30, `0.344` MRR@30) using a single unmodified query.

![Weighted RRF nDCG@10 Heatmap (dense@40 + bm25@20)](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive_40_20/rrf_heatmap_ndcg10.png)

![Weighted RRF Recall@30 Heatmap (dense@40 + bm25@20)](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive_40_20/rrf_heatmap_recall30.png)

### Precision, Recall, and F1 (`dense@40 + bm25@20`, overall macro averages, `n = 44`)

Because Verified Dev-44 (`qc44-grobid-633-recursive-v1`) averages **`2.07` gold chunks/query**, even a perfect oracle retriever is upper-bounded at `P@10 = 0.207`, `P@15 = 0.138`, and `P@30 = 0.069`:

| Method (`dense@40 + bm25@20`) | P@10 / R@10 / F1@10 | P@15 / R@15 / F1@15 | P@30 / R@30 / F1@30 |
|---|---|---|---|
| Pure BM25 (`α = 0.00`) *(≤20 hits)* | 0.0841 / 0.5038 / 0.1395 | 0.0682 / 0.5947 / 0.1192 | 0.0534 / 0.6117 / 0.0962 |
| Pure Dense (`α = 1.00`) | 0.1023 / 0.5985 / 0.1686 | 0.0818 / 0.6799 / 0.1424 | 0.0523 / 0.8087 / 0.0967 |
| Unweighted RRF (`α = 0.50, k = 15/60`) | 0.1045 / 0.6155 / 0.1724 | 0.0803 / 0.6780 / 0.1399 | 0.0477 / 0.7803 / 0.0887 |
| Weighted RRF (`α = 0.65, k = 30`) | 0.1091 / 0.6212 / 0.1791 | 0.0788 / 0.6591 / 0.1372 | **0.0545 / 0.8466 / 0.1010** |
| **Weighted RRF (`α = 0.80, k = 5`)** | **0.1159 / 0.6477 / 0.1899** | **0.0848** / 0.6951 / 0.1474 | **0.0545 / 0.8466 / 0.1010** |
| Weighted RRF (`α = 0.90, k = 60`) | 0.1091 / 0.6212 / 0.1791 | 0.0833 / 0.6837 / 0.1448 | 0.0530 / 0.8163 / 0.0981 |
| Min-Max Fusion (`α = 0.65`) | 0.1091 / 0.6383 / 0.1800 | **0.0848 / 0.7027 / 0.1475** | 0.0523 / 0.8258 / 0.0969 |
| Min-Max Fusion (`α = 0.80`) | 0.1068 / 0.6174 / 0.1759 | **0.0848** / 0.6951 / 0.1474 | 0.0538 / 0.8409 / 0.0996 |

*(At `40/20`, `α = 0.65, k = 30` reaches single-paper `R@10 = 0.848 / R@15 = 0.870 / R@30 = 0.978` and cross-paper `R@10 = 0.373 / R@15 = 0.429 / R@30 = 0.702`.)*

### Paired Statistical Significance Analysis (`n = 44`, `dense@40 + bm25@20`)

On `n = 44` queries (where a single chunk flipping rank shifts recall by `~1–2 pp`), small aggregate gaps (`0.6–2.0 pp`) can fall inside sampling noise. Paired two-sided sign-flip permutation tests and 95% paired bootstrap confidence intervals (`10,000` resamples, `seed = 42`) separate real gains from ties:

| Paired Comparison (`40/20`, `n = 44`) | Metric | Mean Diff | 95% Bootstrap CI | Paired `p` | Wins / Ties / Losses | Verdict |
|---|---|---:|---|---:|---:|---|
| `WRRF(0.65, k=30)` vs `Unweighted(0.50, k=15)` | **Recall@30** | **+0.0663** | `[+0.030, +0.110]` | **`0.0042`** | **9 / 35 / 0** | **Significant (`p < 0.05`)** |
| `WRRF(0.90, k=60)` vs `Pure Dense(1.00)` | **nDCG@10** | **+0.0341** | `[+0.005, +0.067]` | **`0.0403`** | **16 / 20 / 8** | **Significant (`p < 0.05`)** |
| `WRRF(0.65, k=30)` vs `MinMax(0.80)` | nDCG@10 | -0.0003 | `[-0.044, +0.040]` | `0.9895` | 15 / 19 / 10 | Statistical tie (noise) |
| `WRRF(0.65, k=30)` vs `MinMax(0.80)` | Recall@15 | -0.0360 | `[-0.089, +0.015]` | `0.2456` | 2 / 36 / 6 | Statistical tie (noise) |
| `WRRF(0.65, k=30)` vs `MinMax(0.80)` | Recall@30 | +0.0057 | `[+0.000, +0.017]` | `1.0000` | 1 / 43 / 0 | Statistical tie (noise) |
| `WRRF(0.90, k=60)` vs `MinMax(0.80)` | nDCG@10 | +0.0068 | `[-0.010, +0.025]` | `0.4758` | 12 / 21 / 11 | Statistical tie (noise) |
| `WRRF(0.65, k=30)` vs `MinMax(0.65)` | Recall@15 | -0.0436 | `[-0.106, +0.010]` | `0.1914` | 1 / 38 / 5 | Statistical tie (noise) |

**Decision rule applied:** (1) Weighted RRF's gains over Unweighted RRF (`p = 0.0042`, zero regressions) and over Pure Dense (`p = 0.0403`) are statistically significant; (2) Weighted RRF vs. Min-Max (`p = 0.19–1.00`) is a statistical tie on `n = 44`; (3) break statistical ties by primary downstream metric (`Recall@30` before cross-encoder reranking; `nDCG@10` if unreranked) and outlier robustness—rank-only Weighted RRF is immune to BM25 score-scale shifts and single-query extreme score outliers that compress Min-Max scores. Confirm small (`1–2 pp`) differences only on a larger held-out set (`N >= 150–350`).

- **Cross-encoder-reranked equal-budget comparison (pending):** Earlier saved single-mode runs (`golden_cross_dense_c20_unique_k5.json`, `golden_cross_bm25_c20_unique_k5.json`) used `v2` datasets and `unique_documents=true`, so an equal-candidate-budget post-reranker comparison on the active 398-query `v3` benchmark—and held-out validation of `(k, α)` beyond the 44-query dev tuning cohort—remain pending.

**Artifacts:** `20/5` summary & cache: [`rrf_tuning_qc44_grobid_633_recursive/summary.md`](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive/summary.md), [`summary.json`](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive/summary.json), [`raw_candidates_qc44.json`](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive/raw_candidates_qc44.json). `40/20` summary: [`rrf_tuning_qc44_grobid_633_recursive_40_20/summary.md`](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive_40_20/summary.md), [`summary.json`](../../evals/reports/rrf_tuning_qc44_grobid_633_recursive_40_20/summary.json).

## Takeaway

1. **Hybrid beats pure Dense, especially on cross-paper queries:** On Verified Dev-44 (`qwen3_grobid_633_recursive`), pure Dense leads slightly at top-10 on single-paper queries (`0.632` vs. `0.618` at `α = 0.90`), but collapses on cross-paper queries (`0.197` nDCG@10 vs. `0.280` at `α = 0.65`, `+8.3 pp`). Hybrid fusion also adds `+3.8 pp` `Recall@30` at both `20/5` (`0.736 → 0.774`) and `40/20` (`0.807 → 0.845`).
2. **Dense-heavy weighting (`α ∈ [0.65, 0.90]`) beats unweighted RRF (`α = 0.50`) and Min-Max score fusion:** At `40/20`, unweighted RRF actually hurts `Recall@30` below pure Dense (`0.778` vs. `0.807`), whereas weighted RRF (`α = 0.65, k = 30`) reaches **`0.845` Recall@30** and **`0.452` nDCG@10** (and `α = 0.90, k = 60` peaks at **`0.459` nDCG@10**).
3. **Prefer wider single-query Weighted RRF (`40/20`) over unweighted local decomposition when unreranked:** On `qwen3_grobid_633_recursive`, single-query `40/20` Weighted RRF (`0.845` R@30, `0.452–0.459` nDCG@10) outperformed `2–3×` local `Qwen3-VL-2B` decomposed unweighted RRF (`0.777` R@30, `0.344` MRR@30) with zero decomposition LLM cost. Validate `(k, α)` on held-out v3 queries and evaluate with cross-encoder reranking before locking defaults.
