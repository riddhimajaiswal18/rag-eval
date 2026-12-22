# 02 — Hybrid vs dense retrieval

## Question

Does combining dense and BM25 candidates improve evidence retrieval over dense retrieval alone, and what latency does it add?

## Setup

The pipeline implements dense retrieval, Qdrant text/BM25, and hybrid reciprocal-rank fusion. The golden evaluator supports controlled runs, but a valid comparison must use identical dataset contents, corpus version, final K, filters, and cross-encoder reranking. Record dense and BM25 prefetch depths as well as the final candidate limit.

## Result

- **Unreranked candidate-stage comparison (full v3 chunk-labeled set, `n = 394`, GROBID `1900`/`100`, corpus `3d64f850…`):** In [`evals/reports/original_query_retrieval/summary.md`](../../evals/reports/original_query_retrieval/summary.md), single-query `BM25@5` achieved **31.5%** recall, `Dense@20` achieved **61.6%** recall, and their union (`BM25@5 ∪ Dense@20`, rank-only RRF `k=15`) achieved **64.8%** candidate recall / Recall@30 (**+3.2 pp** over `Dense@20` alone, using 25 total candidate slots vs. 20). Under runtime query decomposition (`2–3` subqueries per question in [`evals/reports/decomposed_retrieval_pipeline/summary.md`](../../evals/reports/decomposed_retrieval_pipeline/summary.md)), `BM25@5` union recall rose to **40.7%**, `Dense@20` union recall to **70.1%**, and combined candidate recall to **73.3%**.
- **Weighted RRF 2D Grid Tuning (`k × α`, Verified Dev-44 `n = 44`, Recursive GROBID `633`/`75`, corpus `ec81753d…`, collection `qwen3_grobid_633_recursive`):** Using [`rrf_heatmap_qc44.py`](../../evals/experiments/rrf_heatmap_qc44.py), raw `dense@40` and `bm25@20` candidates were fetched once for the 44 unmodified Verified Dev-44 questions (`23` single-paper, `21` cross-paper; blind `qc44-grobid-633-recursive-v1` labels, `91` gold chunks; no decomposition, no reranker) and evaluated via stratified 5-fold CV (`seed=42`) over $k \in \{5, 15, 30, 60, 100\} \times \alpha \in \{0.0, 0.5, 0.65, 0.8, 0.9, 1.0\}$ at two prefetch budgets (`dense@20 + bm25@5` and `dense@40 + bm25@20`).

### Why Both Heatmaps Are Needed & What $k$ Controls

Weighted RRF combines rank positions from Dense and BM25 via $\text{Score}(d) = \frac{\alpha}{k + r_{\text{dense}}(d)} + \frac{1 - \alpha}{k + r_{\text{bm25}}(d)}$. Tuning $(k, \alpha)$ requires **two complementary heatmaps** because first-stage fusion serves two distinct goals:
- **Graph 1 (`rrf_heatmap_ndcg10.png` — `nDCG@10`):** Measures **top-10 ranking precision and ordering quality** (what directly governs answer quality when no reranker runs, or how clean the head of the ranking is).
- **Graph 2 (`rrf_heatmap_recall30.png` — `Recall@30`):** Measures **candidate-pool coverage for the downstream cross-encoder reranker** (`BAAI/bge-reranker-v2-m3`). Because a reranker can only reorder chunks inside its input pool and cannot recover chunks dropped at rank 31+, `Recall@30` sets the hard ceiling for post-reranking recall.

**Why $k$ matters (worked numerical intuition, equal weights for simplicity):** Compare **Chunk A** (ranked **#1** on Dense only, absent from BM25) against **Chunk B** (ranked **#10** on *both* Dense and BM25):
- **Small $k$ (e.g., $k = 5$) — rewards the #1 superstar:** Chunk A gets $\frac{1}{5 + 1} = 0.167$; Chunk B gets $\frac{1}{5 + 10} + \frac{1}{5 + 10} = 0.067 + 0.067 = 0.133$. **Chunk A wins** because a small $k$ creates a steep drop-off after rank 1–3.
- **Large $k$ (e.g., $k = 60$) — rewards two-retriever consensus:** Chunk A gets $\frac{1}{60 + 1} = 0.0164$; Chunk B gets $\frac{1}{60 + 10} + \frac{1}{60 + 10} = 0.0143 + 0.0143 = 0.0286$. **Chunk B wins by nearly 2×** because large $k$ flattens rank differences so appearing in *both* lists outweighs a single-retriever #1 spike.

Choosing $(k, \alpha)$ from a **broad high-scoring plateau** rather than an isolated single-cell peak protects against overfitting on small development cohorts (`n = 44`).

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

*(At `40/20`, `α = 0.65, k = 30` reaches single-paper `R@10 = 0.848 / R@15 = 0.870 / R@30 = 0.978` (`Full@30 = 95.7%`, `Hit@30 = 100%`) and cross-paper `R@10 = 0.373 / R@15 = 0.429 / R@30 = 0.702` (`Full@30 = 42.9%`, `Hit@30 = 100%`), with overall `Hit@30 = 100% (44/44)`, `Full@30 = 70.5% (31/44)`, `micro R@30 = 79.1% (72/91)`, and `Paper R@30 = 95.8%`. Why Pure Dense works so well on single-paper queries yet struggles on cross-paper queries: ~400-token chunks with `Section: ...` breadcrumbs keep single-topic embeddings sharp despite `+47.6%` more indexed chunks (`1,707 → 2,519`), whereas cross-paper queries span two papers at once so a single query vector lands halfway between them—requiring deeper retrieval (`40/20`) plus BM25 hybrid consensus. An offline Weighted RRF sweep over the already-saved local-decomposed per-subquery lists (`decomposed_retrieval_grobid_633_recursive_qc44_k30/`) still peaked at `R@30 = 0.7765` (`CROSS R@30 = 0.5794`, `nDCG@10 = 0.376` at `α=0.80, k=15`), confirming that single-query `40/20` Weighted RRF (`0.8466` overall / `0.7024` cross-paper) outperforms 2B local decomposition on `qwen3_grobid_633_recursive`.)*

### Unified `K = 25` Ablation Table (`qwen3_grobid_633_recursive`, `n = 44`, unreranked)

Because the 64-paper corpus is topically homogeneous (tightly overlapping arXiv RAG/IR papers and multi-paper surveys) and strictly minimal-labeled (`2.07` gold chunks/query), raw `P@25` has an oracle ceiling of **`0.0828`** (`F1@25 <= 0.153`); see [evaluation-methodology.md](../evaluation-methodology.md#why-precisionk-is-structurally-low-on-a-homogeneous-corpus-and-how-it-affects-other-metrics) for how this cascades into `F1`, `MRR`, and `nDCG`:

| Ablation (`n = 44`, `K = 25`) | P@25 | R@25 (macro) | Micro R@25 | F1@25 | MRR@25 | nDCG@25 | Hit@25 | Full@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20/5` Pure BM25 (`α=0.00`) *(≤5 hits)* | 0.1318 | 0.3958 | 0.3187 | 0.1888 | 0.2833 | 0.2856 | 0.5455 | 0.2500 |
| `20/5` Pure Dense (`α=1.00`) *(20 hits)* | 0.0682 | 0.7386 | 0.6593 | 0.1223 | 0.4284 | 0.4710 | 0.9773 | 0.5227 |
| `20/5` Unweighted RRF (`0.50, k=15`) | 0.0658 | 0.7765 | 0.6923 | 0.1190 | 0.4340 | 0.4807 | **1.0000** | 0.5682 |
| `20/5` Weighted RRF (`0.65, k=30`) | 0.0658 | 0.7765 | 0.6923 | 0.1190 | 0.4573 | 0.4912 | **1.0000** | 0.5682 |
| `20/5` Weighted RRF (`0.90, k=60`) | 0.0658 | 0.7765 | 0.6923 | 0.1190 | **0.4843** | 0.4965 | **1.0000** | 0.5682 |
| `20/5` Min-Max Fusion (`α=0.80`) | 0.0658 | 0.7765 | 0.6923 | 0.1190 | 0.4543 | 0.4940 | **1.0000** | 0.5682 |
| `40/20` Pure BM25 (`α=0.00`) *(≤20 hits)* | 0.0534 | 0.6117 | 0.5165 | 0.0962 | 0.3086 | 0.3605 | 0.7727 | 0.4773 |
| `40/20` Pure Dense (`α=1.00`) | 0.0609 | 0.7955 | 0.7363 | 0.1112 | 0.4284 | 0.4880 | 0.9773 | 0.5909 |
| `40/20` Unweighted RRF (`0.50, k=15`) | 0.0527 | 0.7254 | 0.6374 | 0.0967 | 0.4422 | 0.4707 | 0.9318 | 0.5227 |
| `40/20` Weighted RRF (`0.65, k=30`) | 0.0609 | 0.7955 | 0.7363 | 0.1112 | 0.4676 | 0.5048 | 0.9773 | 0.5909 |
| **`40/20` Weighted RRF (`0.80, k=5`)** | **0.0627** | **0.8258** | **0.7582** | **0.1146** | 0.4384 | 0.5027 | **1.0000** | **0.6364** |
| `40/20` Weighted RRF (`0.90, k=60`) | 0.0609 | 0.7955 | 0.7363 | 0.1112 | 0.4651 | **0.5126** | 0.9773 | 0.5909 |
| `40/20` Min-Max Fusion (`α=0.80`) | 0.0609 | 0.8068 | 0.7363 | 0.1113 | 0.4682 | 0.5102 | **1.0000** | 0.6136 |
| Decomposed Unweighted (`0.50, k=15`) | 0.0559 | 0.7633 | 0.6703 | 0.1025 | 0.3443 | 0.4075 | 0.9773 | 0.5455 |

### Query Decomposition vs. Single-Query `40/20`: Uncovering the LLM Decomposer Bottleneck

Comparing the three stages of our retrieval experiments exposed an unexpected plot twist—and a critical root-cause lesson about query decomposition:

1. **Stage 1 — Early promise on `1900/100` (`n = 394`):** On the flat `1900/100` GROBID baseline (`dense@20 + bm25@5`, unweighted `RRF k=15`), runtime query decomposition lifted candidate-pool recall by **`+8.5 pp`** (`64.8% → 73.3%`) and `Recall@30` by `+2.5 pp` (`64.8% → 67.3%`) over a single unmodified query.
2. **Stage 2 — The apparent reversal on `633/75` + Weighted RRF `40/20` (`n = 44`):** After migrating to `recursive_grobid` (`633/75`) and widening single-query prefetch to `dense@40 + bm25@20` with Weighted RRF (`α = 0.65, k = 30`), **a single unmodified query reached `0.845` `Recall@30` (`0.452` `nDCG@10`)**, beating `2–3×` slower local `Qwen3-VL-2B-Instruct` decomposed retrieval (`0.777` `Recall@30`, `0.344` `MRR@30`). On four cross-paper comparison queries (`cross_006`, `cross_025`, `cross_008`, `cross_011`, `12` gold chunks total), single-query `40/20` Weighted RRF achieved **`1.000` `R@30` (`12/12`)**, whereas local 2B decomposition collapsed to **`0.375` `R@30` (`5/12`)** (`0.000`, `0.333`, `0.500`, `0.667`).
3. **Stage 3 — Root-cause diagnosis (an LLM decomposer quality bottleneck, not a flaw in decomposition):** Running un-truncated full-pool RRF (`limit = None`, tracking the exact rank of all 12 gold chunks across the candidate pool and all `2,519` corpus chunks via [`compare_custom_decompositions_qc44.py`](../../evals/experiments/compare_custom_decompositions_qc44.py)) revealed *why* the 2B local VLM failed:
   - It stripped high-signal domain cues (*`"heterogeneous benchmark"`* disappeared from all 3 subqueries on `cross_025`, missing BEIR completely; *`"RAG"`* became *`"automated search systems"`* on `cross_011`), hallucinated mechanisms (*`"through in-context learning"`* on `cross_008`), and emitted generic third subqueries (*`"What are the differences between the two systems..."`*) that flooded unweighted RRF with broad survey chunks (pushing `cross_006`'s two gold chunks to ranks `#42` and `#45` out of `50`).
   - Re-generating blind subqueries for those exact 4 failure queries with a stronger frontier LLM (same evidence-neutral rules, **zero** access to gold chunks or corpus text) while holding `dense@20 + bm25@5, unweighted RRF(k=15)` **100% identical** produced a 4-for-4 sweep ([`custom_4query_decomposition_comparison/summary.md`](../../evals/reports/custom_4query_decomposition_comparison/summary.md)):

| Method (`n = 4` failure cohort, `12` gold chunks, unreranked) | Pool Gold | `R@10` | `R@15` | `R@30` | `MRR@10` | `nDCG@10` | `nDCG@30` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prev `Qwen3-VL-2B` Decomp (`20/5`, unwt `RRF k=15`) | `9/12` | 0.208 | 0.208 | 0.375 | 0.167 | 0.138 | 0.190 |
| **Frontier Blind Decomp (`20/5`, unwt `RRF k=15` — 1:1 match)** | `11/12` | 0.562 | 0.708 | **0.854** | 0.404 | 0.332 | 0.439 |
| Frontier Blind Decomp (`20/5`, `wRRF α=0.65, k=30`) | `11/12` | 0.479 | 0.708 | 0.708 | **0.553** | 0.379 | 0.468 |
| Frontier Blind Decomp (`40/20`, `wRRF α=0.65, k=30`) | **`12/12`** | **0.625** | 0.688 | 0.854 | 0.463 | **0.388** | 0.464 |
| **Frontier Decomp + Orig Query (`40/20`, `wRRF α=0.65, k=30`)** | **`12/12`** | 0.417 | **0.771** | **0.938** | 0.333 | 0.291 | **0.473** |
| Single-Query Orig (`40/20`, unwt `RRF k=15`) | `12/12` | 0.396 | 0.458 | 0.729 | 0.438 | 0.317 | 0.423 |
| Single-Query Orig (`40/20`, `wRRF α=0.65, k=30`) | `12/12` | 0.458 | 0.583 | **1.000** | 0.312 | 0.295 | 0.458 |

- **Architectural implication:** Upgrading the decomposer alone lifted `R@15` by **`+50.0 pp`** (`0.208 → 0.708`) and `R@30` by **`+47.9 pp`** (`0.375 → 0.854`), turning a heavy loss against unweighted Single-Query `40/20` (`0.729`) into a `+12.5 pp` win—and pairing the subqueries with the **Original Query** (`Orig + Subqueries`, `40/20, wRRF α=0.65, k=30`) pushed `R@15` to **`0.771`** (`+18.8 pp` over tuned Single-Query `40/20 wRRF`), `R@20` to **`0.854`** (`+20.8 pp`), `R@30` to **`0.938`** (`11/12`, 12th chunk at `#33`), and `nDCG@30` to **`0.473`**. Consequently, `DECOMPOSITION_PROVIDER=auto` (and `GENERATION_PROVIDER=auto`) now defaults to the **`OpenAI → NVIDIA → Gemini → local Qwen`** fallback cascade so strong cloud decomposers are preferred whenever keyed, while single-query `40/20` Weighted RRF (`α = 0.65, k = 30`) remains the zero-LLM-latency workhorse when no strong cloud decomposer is available.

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
3. **Decomposition quality is gated by the decomposer LLM (and benefits from keeping the original query):** On `qwen3_grobid_633_recursive`, single-query `40/20` Weighted RRF (`0.845` R@30, `0.452–0.459` nDCG@10) beat `2–3×` local `Qwen3-VL-2B` decomposition (`0.777` R@30) because the 2B model stripped technical cues and added noisy comparison subqueries. Replacing the 2B decomposer with a stronger frontier blind LLM on the 4 failure queries lifted 1:1 `R@15` by `+50.0 pp` (`0.208 → 0.708`) and `R@30` by `+47.9 pp` (`0.375 → 0.854`), and fusing `Original Query + Subqueries` (`40/20, wRRF α=0.65, k=30`) outperformed single-query `40/20` on early recall (`R@15 = 0.771` vs. `0.583`) and `nDCG@30` (`0.473` vs. `0.458`). Use the `OpenAI → NVIDIA → Gemini → local Qwen` cascade when `--decompose` is enabled, or single-query `40/20` Weighted RRF when minimizing latency/cost. Validate locked settings on **Held-Out Test-30** (`heldout_test30_*_grobid633.jsonl`) before finalizing defaults.
