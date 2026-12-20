# Weighted RRF 2D Grid Tuning (QC44 Verified Subset)

- **Queries scored:** 44 ({'cross_doc': 21, 'single_doc': 23})
- **Corpus version:** `ec81753db9890821291aef55a70914deeecd2e3317020c76a6a6462252db143a` (collection `qwen3_grobid_633_recursive`)
- **Cached candidate depths:** `dense@40`, `bm25@20` (fetched once; reranking disabled)
- **Evaluated slice depths:** `dense@40`, `bm25@20`
- **Validation protocol:** Stratified 5-fold CV (`seed=42`)

## Graph 2 — nDCG@10 Heatmap (mean ± std across 5 folds)

![Weighted RRF nDCG@10 Heatmap](rrf_heatmap_ndcg10.png)

| Dense weight (alpha) | k=5 | k=15 | k=30 | k=60 | k=100 |
|---|---:|---:|---:|---:|---:|
| `0.00` (BM25 only) | 0.325 ± 0.052 | 0.325 ± 0.052 | 0.325 ± 0.052 | 0.325 ± 0.052 | 0.325 ± 0.052 |
| `0.50` (Unweighted RRF) | 0.443 ± 0.053 | 0.434 ± 0.042 | 0.433 ± 0.046 | 0.428 ± 0.047 | 0.428 ± 0.046 |
| `0.65` | 0.454 ± 0.063 | 0.454 ± 0.067 | 0.452 ± 0.059 | 0.435 ± 0.048 | 0.435 ± 0.048 |
| `0.80` | 0.451 ± 0.063 | 0.453 ± 0.065 | 0.453 ± 0.071 | 0.448 ± 0.070 | 0.450 ± 0.068 |
| `0.90` | 0.440 ± 0.068 | 0.446 ± 0.066 | 0.455 ± 0.061 | 0.459 ± 0.074 | 0.451 ± 0.079 |
| `1.00` (Dense only) | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 |

**Best grid cell (nDCG@10):** `alpha=0.90`, `k=60` → **0.459 ± 0.074** (MRR@10 `0.459`, Recall@30 `0.816`).
**Unbiased nested 5-fold CV (nDCG@10):** **0.436 ± 0.062**.

## Graph 2b — Recall@30 Heatmap (candidate coverage for downstream reranking)

![Weighted RRF Recall@30 Heatmap](rrf_heatmap_recall30.png)

| Dense weight (alpha) | k=5 | k=15 | k=30 | k=60 | k=100 |
|---|---:|---:|---:|---:|---:|
| `0.00` (BM25 only) | 0.611 ± 0.063 | 0.611 ± 0.063 | 0.611 ± 0.063 | 0.611 ± 0.063 | 0.611 ± 0.063 |
| `0.50` (Unweighted RRF) | 0.778 ± 0.062 | 0.778 ± 0.062 | 0.778 ± 0.062 | 0.778 ± 0.062 | 0.778 ± 0.062 |
| `0.65` | 0.824 ± 0.067 | 0.832 ± 0.057 | 0.845 ± 0.067 | 0.816 ± 0.062 | 0.816 ± 0.062 |
| `0.80` | 0.845 ± 0.067 | 0.816 ± 0.062 | 0.816 ± 0.062 | 0.816 ± 0.062 | 0.816 ± 0.062 |
| `0.90` | 0.816 ± 0.062 | 0.816 ± 0.062 | 0.816 ± 0.062 | 0.816 ± 0.062 | 0.816 ± 0.062 |
| `1.00` (Dense only) | 0.807 ± 0.068 | 0.807 ± 0.068 | 0.807 ± 0.068 | 0.807 ± 0.068 | 0.807 ± 0.068 |

**Best grid cell (Recall@30):** `alpha=0.65`, `k=30` → **0.845 ± 0.067**.
**Unbiased nested 5-fold CV (Recall@30):** **0.845 ± 0.067**.

## Offline Bonus — Min-Max Convex Combination (Score-Based Fusion)

| Dense weight (alpha) | nDCG@10 (5-fold CV) | MRR@10 (5-fold CV) | Recall@15 | Recall@30 |
|---|---:|---:|---:|---:|
| `0.00` | 0.325 ± 0.052 | 0.298 ± 0.056 | 0.594 | 0.611 |
| `0.50` | 0.434 ± 0.032 | 0.421 ± 0.086 | 0.685 | 0.816 |
| `0.65` | 0.438 ± 0.056 | 0.428 ± 0.110 | 0.702 | 0.823 |
| `0.80` | 0.452 ± 0.066 | 0.460 ± 0.109 | 0.694 | 0.840 |
| `0.90` | 0.440 ± 0.058 | 0.439 ± 0.092 | 0.694 | 0.823 |
| `1.00` | 0.425 ± 0.065 | 0.419 ± 0.096 | 0.679 | 0.807 |

## Interpretation & Scope Caveats

- Because `n=44` (~9 queries per fold), treat narrow single-cell peaks cautiously and prefer broad stable plateaus.
- These 44 queries are a development tuning cohort (`QC44`); confirm any chosen `(k, alpha)` on the remaining held-out v3 queries before generalizing.
- Reranking and answer generation are disabled here; this measures first-stage fusion quality only.
