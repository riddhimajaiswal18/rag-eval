# Weighted RRF 2D Grid Tuning (QC44 Verified Subset)

- **Queries scored:** 44 ({'cross_doc': 21, 'single_doc': 23})
- **Corpus version:** `ec81753db9890821291aef55a70914deeecd2e3317020c76a6a6462252db143a` (collection `qwen3_grobid_633_recursive`)
- **Cached candidate depths:** `dense@40`, `bm25@20` (fetched once; reranking disabled)
- **Evaluated slice depths:** `dense@20`, `bm25@5`
- **Validation protocol:** Stratified 5-fold CV (`seed=42`)

## Graph 2 — nDCG@10 Heatmap (mean ± std across 5 folds)

![Weighted RRF nDCG@10 Heatmap](rrf_heatmap_ndcg10.png)

| Dense weight (alpha) | k=5 | k=15 | k=30 | k=60 | k=100 |
|---|---:|---:|---:|---:|---:|
| `0.00` (BM25 only) | 0.285 ± 0.051 | 0.285 ± 0.051 | 0.285 ± 0.051 | 0.285 ± 0.051 | 0.285 ± 0.051 |
| `0.50` (Unweighted RRF) | 0.431 ± 0.049 | 0.432 ± 0.050 | 0.432 ± 0.050 | 0.432 ± 0.050 | 0.432 ± 0.050 |
| `0.65` | 0.437 ± 0.042 | 0.444 ± 0.054 | 0.441 ± 0.054 | 0.432 ± 0.053 | 0.432 ± 0.053 |
| `0.80` | 0.436 ± 0.049 | 0.435 ± 0.047 | 0.437 ± 0.053 | 0.443 ± 0.059 | 0.443 ± 0.059 |
| `0.90` | 0.429 ± 0.069 | 0.432 ± 0.040 | 0.436 ± 0.042 | 0.449 ± 0.056 | 0.448 ± 0.054 |
| `1.00` (Dense only) | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 | 0.425 ± 0.065 |

**Best grid cell (nDCG@10):** `alpha=0.90`, `k=60` → **0.449 ± 0.056** (MRR@10 `0.475`, Recall@30 `0.774`).
**Unbiased nested 5-fold CV (nDCG@10):** **0.417 ± 0.056**.

## Graph 2b — Recall@30 Heatmap (candidate coverage for downstream reranking)

![Weighted RRF Recall@30 Heatmap](rrf_heatmap_recall30.png)

| Dense weight (alpha) | k=5 | k=15 | k=30 | k=60 | k=100 |
|---|---:|---:|---:|---:|---:|
| `0.00` (BM25 only) | 0.396 ± 0.067 | 0.396 ± 0.067 | 0.396 ± 0.067 | 0.396 ± 0.067 | 0.396 ± 0.067 |
| `0.50` (Unweighted RRF) | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 |
| `0.65` | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 |
| `0.80` | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 |
| `0.90` | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 | 0.774 ± 0.074 |
| `1.00` (Dense only) | 0.736 ± 0.073 | 0.736 ± 0.073 | 0.736 ± 0.073 | 0.736 ± 0.073 | 0.736 ± 0.073 |

**Best grid cell (Recall@30):** `alpha=0.50`, `k=5` → **0.774 ± 0.074**.
**Unbiased nested 5-fold CV (Recall@30):** **0.774 ± 0.074**.

## Offline Bonus — Min-Max Convex Combination (Score-Based Fusion)

| Dense weight (alpha) | nDCG@10 (5-fold CV) | MRR@10 (5-fold CV) | Recall@15 | Recall@30 |
|---|---:|---:|---:|---:|
| `0.00` | 0.285 ± 0.051 | 0.282 ± 0.060 | 0.396 | 0.396 |
| `0.50` | 0.399 ± 0.036 | 0.374 ± 0.081 | 0.697 | 0.774 |
| `0.65` | 0.406 ± 0.029 | 0.395 ± 0.077 | 0.697 | 0.774 |
| `0.80` | 0.434 ± 0.071 | 0.443 ± 0.124 | 0.705 | 0.774 |
| `0.90` | 0.433 ± 0.064 | 0.432 ± 0.099 | 0.679 | 0.774 |
| `1.00` | 0.425 ± 0.065 | 0.419 ± 0.096 | 0.679 | 0.736 |

## Interpretation & Scope Caveats

- Because `n=44` (~9 queries per fold), treat narrow single-cell peaks cautiously and prefer broad stable plateaus.
- These 44 queries are a development tuning cohort (`QC44`); confirm any chosen `(k, alpha)` on the remaining held-out v3 queries before generalizing.
- Reranking and answer generation are disabled here; this measures first-stage fusion quality only.
