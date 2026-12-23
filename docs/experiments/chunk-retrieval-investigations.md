# Chunk Retrieval Debugging Log

The [later three-method comparison](query-decomposer-recomparison.md) records single-query, local Qwen and blind LLM results with BGE input 30, including the chart and JSON-retry limitations. Its entry is also linked from the [experiment log](../../debugging/chunk_retrieval/README.md).

This folder tracks the query-decomposition and chunk-retrieval experiments (Tests 1–11) and the Verified Dev-44 633/75 comparison, why each was run, what was learned, and which test should follow. Newer December 2026 Verified Dev-44 cross-encoder reranking, Weighted RRF 2D grid tuning, and recursive GROBID 633/75 metric-audit entries are recorded in [`debugging/chunk_retrieval/README.md`](../../debugging/chunk_retrieval/README.md). The full ranked outputs remain in their established `evals/` paths; links below point to those source artifacts instead of keeping stale copies here.

## Verified Dev-44 comparison — previous chunking versus full-text 633/75 and recursive GROBID 633/75

The saved Verified Dev-44 RRF baseline (44 strictly audited dev queries; legacy `*qc44*` artifact paths) was compared with both the earlier 633-token/75-overlap full-text run (`--source extracted-text`, `3,283` chunks) and the follow-up tag-aware recursive GROBID 633/75 run (`--strategy recursive_grobid`, `2,519` chunks) after blind-annotating the same 44 questions to exact chunk IDs in each derived chunk set. All tables below use macro averages across the 44 queries (`BM25@5 + Dense@20` per subquery, local `Qwen/Qwen3-VL-2B-Instruct` decomposition, local unweighted `RRF(k=15)`, no cross-encoder reranker). Full-text 633/75 metrics were computed offline from saved per-query retrieval lists; recursive GROBID 633/75 metrics come directly from the completed live Qdrant run on `qwen3_grobid_633_recursive`.

| RRF cutoff | Run and label set | Corpus chunks | Total gold IDs (`mean/q`) | Chunk precision | Chunk recall (macro / micro) | Chunk F1 | Hit rate | Full-gold rate | MRR | Binary DCG (unnorm.) | nDCG |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | Previous GROBID 1900/100 baseline, original labels | 1,707 | 108 (`2.45`) | 5.93% | 63.86% / — | 10.68% | 86.36% (38/44) | — | 0.3250 | 0.6246 | 0.3557 |
| 25 | Full-text 633/75 run, remapped annotations | 3,283 | 85 (`1.93`) | 4.94% | 69.70% / 63.53% | 9.11% | 90.91% (40/44) | 52.27% (23/44) | 0.3973 | 0.6159 | 0.4228 |
| 25 | **Recursive GROBID 633/75, blind annotations** | **2,519** | **91 (`2.07`)** | **5.59%** | **76.33% / 67.03%** | **10.25%** | **97.73% (43/44)** | **54.55% (24/44)** | **0.3443** | **0.6217** | **0.4075** |
| 30 | Previous GROBID 1900/100 baseline, original labels | 1,707 | 108 (`2.45`) | 5.27% | 66.33% / 62.96% | 9.64% | 88.64% (39/44) | 43.18% (19/44) | 0.3258 | 0.6387 | 0.3627 |
| 30 | Full-text 633/75 run, remapped annotations | 3,283 | 85 (`1.93`) | 4.50% | 72.92% / 68.24% | 8.39% | 93.18% (41/44) | 54.55% (24/44) | 0.3990 | 0.6348 | 0.4319 |
| 30 | **Recursive GROBID 633/75, blind annotations** | **2,519** | **91 (`2.07`)** | **4.94%** | **77.65% / 69.23%** | **9.15%** | **97.73% (43/44)** | **56.82% (25/44)** | **0.3443** | **0.6310** | **0.4115** |

*(At `K=15`, Recursive GROBID 633/75 reached `70.27%` macro Recall / `59.34%` micro Recall (`54/91`), `8.18%` Precision, `14.27%` F1, `88.64%` Hit@15, `0.3393` MRR@15, `0.3891` nDCG@15 vs. `63.64%` macro Recall on Full-text 633/75. Paper-level Recall@30 for Recursive GROBID 633/75 was `93.56%` overall: `100.00%` single-paper and `86.51%` cross-paper.)*

**Single-paper vs. cross-paper split:**

| Subset | Run | Gold IDs (`mean/q`) | BM25@5 union R | Dense@20 union R | Candidate R | Fused R@30 (macro) | Hit@30 / Full@30 | MRR@30 | nDCG@30 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-paper (`n = 23`) | Previous GROBID 1900/100 | 39 (`1.70`) | 57.2% | 63.8% | 72.5% | 72.5% | 87.0% / 56.5% | 0.284 | 0.379 |
| Single-paper (`n = 23`) | Full-text 633/75 | 31 (`1.35`) | 58.7% | 87.0% | 91.3% | 87.0% (+14.5 pp) | 91.3% / 82.6% | 0.417 | 0.516 |
| Single-paper (`n = 23`) | **Recursive GROBID 633/75** | **29 (`1.26`)** | **52.2%** | **91.3%** | **95.7%** | **95.7% (+23.2 pp)** | **100.0% / 91.3%** | **0.325** | **0.472** |
| Cross-paper (`n = 21`) | Previous GROBID 1900/100 | 69 (`3.29`) | 30.2% | 62.0% | 67.9% | 59.6% | 90.5% / 28.6% | 0.371 | 0.345 |
| Cross-paper (`n = 21`) | Full-text 633/75 | 54 (`2.57`) | 28.2% (-2.0 pp) | 62.3% | 63.9% (-4.0 pp) | 57.5% (-2.1 pp) | 95.2% / 23.8% | 0.380 | 0.340 |
| Cross-paper (`n = 21`) | **Recursive GROBID 633/75** | **62 (`2.95`)** | **27.4%** | **61.9%** | **66.7% (+2.8 pp vs. ext)** | **57.9% (micro 58.1%)** | **95.2% / 19.1%** | **0.365** | **0.345** |

**Interpretation limit and metric audit:** These rows compare three distinct corpus versions: GROBID `1900/100` (`3d64f850…`, 1,707 chunks), `--source extracted-text` `633/75` (`0f24360e…`, 3,283 chunks), and `--strategy recursive_grobid` `633/75` (`ec81753d…`, 2,519 chunks in `qwen3_grobid_633_recursive`). Six specific findings and caveats apply:

1. **Unnormalized Binary DCG vs. IDCG-normalized `nDCG`:** Unnormalized Binary DCG (`sum(1 / log2(rank + 1))` over hits) dropped slightly on both 633/75 runs (`0.6387 → 0.6348 / 0.6310` at K=30) only because total gold chunk cardinality shrank from 108 (`2.45/query`) in the earlier audit labels to 85 (`1.93/query`, full-text) and 91 (`2.07/query`, recursive GROBID). True IDCG-normalized `nDCG@30` improved over baseline on both 633/75 runs (`0.3627 → 0.4319` full-text, `0.4115` recursive GROBID).
2. **Precision@K ceiling and overlap adjacency:** Fewer gold labels per query lower the theoretical `Precision@30` ceiling (`8.18%` for 1900/100 vs. `6.44%` for full-text 633/75 and `6.89%` for recursive GROBID 633/75), and overlapping continuation chunks can surface adjacent non-gold chunks next to the minimal gold chunk.
3. **Recursive GROBID combines highest recall with 23.3% fewer chunks than `extracted-text` (and `+47.6%` more chunks than `1900/100`):** Compared with `1900/100`, recursive GROBID `633/75` raised overall Dense@20 union recall by `+14.4 pp`, Candidate Recall by `+11.5 pp` (`70.3% → 81.8%`), macro R@30 by `+11.3 pp` (`66.3% → 77.7%`), and Hit@30 from `39/44` to `43/44` (reducing zero-recall queries from `5` to `1`; head-to-head R@30: `18` wins, `20` ties, `6` losses). On single-paper queries it hit `95.7%` R@15 and R@30 (`100%` Hit@30, `91.3%` Full@30, micro R@30 `27/29 = 93.1%` vs. `28/39 = 71.8%`), and on cross-paper queries it recovered `+2.8 pp` Candidate Recall over `extracted-text 633/75` (`63.9% → 66.7%`) while avoiding `extracted-text`'s `55.3%` broken line-wrap hyphenation and unstripped reference sections.
   - **Why Pure Dense single-paper recall jumped (`63.8% → 91.3%`) despite searching 47.6% more chunks (`1,707 → 2,519`, making Top-30 a *smaller* `1.19%` slice of the index vs. `1.76%` before):**
     1. *Sharper embeddings (less topic dilution):* A 1,800-token monolithic section averages 4–6 ideas into one vector; a focused ~400-token chunk encodes a single mechanism or definition cleanly so the query vector lands directly on it.
     2. *Hierarchical section breadcrumbs:* Prefixes such as `Section: 2.1 Models > RAG-Sequence Model` give `Qwen3-Embedding-8B` explicit subsection framing on every chunk.
     3. *Single-topic alignment vs. cross-paper midpoint dilution (plus minimal-evidence cardinality):* A single-paper query targets one topic in embedding space (`1.26` gold chunks/query vs. `1.70` in `1900/100`, which also makes per-query 100% recall easier to reach while lowering the `P@30` ceiling from `5.65%` to `4.20%`), whereas cross-paper queries ask about two distinct papers at once so a single query embedding lands halfway between them.
   - **Reranker depth implication (`K_in` vs. `K_out`):** Keeping `K_in = 30` as the cross-encoder reranker input is both faster (pairs are ~3–4× shorter with zero truncation under the 2,048-token cap) and necessary for cross-paper coverage (`40/20` single-query Weighted RRF gains `+27.4 pp` cross-paper recall between ranks 16 and 30: `42.9%` R@15 → `70.2%` R@30). Low `P@30` / `F1@30` should be solved by shrinking the **post-reranker** output sent to the generator (`K_out = 8–12` or score-thresholded), not by starving the reranker input.
4. **Unweighted RRF ranking loss — confirmed by follow-up Weighted RRF tuning:** On cross-paper queries, unweighted `RRF(k=15)` dropped `-8.7 pp` of candidate recall (`66.7%` candidate recall → `57.9%` R@30) while dropping `0.0 pp` on single-paper queries. In particular, **`cross_006`** (the sole zero-recall query at K=30) had `Candidate Recall = 1.000` (`2/2` gold chunks retrieved) yet `R@30 = 0.000`, and **`cross_008`** had `Candidate Recall = 1.000` (`4/4` gold chunks) yet `R@30 = 0.500`. Sibling subsections sharing section breadcrumbs also lowered unreranked `MRR@30` (`0.344` vs. `0.399` on full-text 633/75) despite higher recall. Follow-up 2D Weighted RRF tuning ([`02-hybrid-vs-dense.md`](02-hybrid-vs-dense.md)) on the same `qwen3_grobid_633_recursive` corpus confirmed that single-query dense-heavy Weighted RRF lifts `MRR@10` to `0.475` (`nDCG@10 = 0.449`) at `20/5` and lifts `Recall@30` to **`0.845`** (`α = 0.65, k = 30`; `nDCG@10 = 0.459` at `α = 0.90, k = 60`) at `40/20`—outperforming unweighted local decomposition (`0.777` R@30, `0.344` MRR@30) without decomposition latency. Cross-encoder reranking (`BAAI/bge-reranker-v2-m3`) over `qwen3_grobid_633_recursive` candidates remains the next ablation.
5. **Separate decompositions and no cross-encoder reranking:** Runtime decompositions were regenerated per run (mean unique candidate pool `38.80` for 1900/100, `41.09` for full-text 633/75, `39.50` for recursive GROBID 633/75), and neither 633/75 run has been cross-encoder reranked yet (`0.416` MRR@25 for BGE-M3 reranked 1900/100 baseline).
6. **Artifacts and pre-annotation cleanup:** The pre-annotation retrieval output directory `evals/reports/decomposed_retrieval_633_overlap75_qc44_k25/` (whose inline `summary.md` reported `0.000` recall before remapped `633/75` annotations existed) was removed; its extracted ranks and metric diffs remain preserved in the [offline annotation diff](../../evals/reports/decomposed_retrieval_633_overlap75_qc44_annotations/retrieval_annotation_diff.json) alongside [`all_qc44_annotations.jsonl`](../../evals/reports/decomposed_retrieval_633_overlap75_qc44_annotations/all_qc44_annotations.jsonl). Recursive GROBID 633/75 blind annotations live in [`evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_annotations/all_qc44_annotations.jsonl`](../../evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_annotations/all_qc44_annotations.jsonl), pipeline-ready datasets in [`evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_input/`](../../evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_input/), and full retrieval results in [`evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_k30/summary.md`](../../evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_k30/summary.md). The old RRF values come from the [Verified Dev-44 saved-RRF summary](../../evals/reports/decomposed_retrieval_qc44_reranked/summary.md) and [decomposed_retrieval_qc44/summary.md](../../evals/reports/decomposed_retrieval_qc44/summary.md). See [design decisions](../design-decisions.md#chunk-size-paradox-and-tag-aware-recursive-grobid-rationale) for the `--strategy recursive_grobid` chunker rationale.

## Experiment rules

- Keep the original query, decomposed queries, corpus version, retrieval settings, and gold chunk IDs together for each run.
- Write and freeze decomposed queries before inspecting gold chunk IDs. A gold-informed query can be useful for debugging, but its retrieval score is not an unbiased test of decomposition.
- Keep retrieval coverage separate from relevance and answer quality. Chunk recall is retrieved gold chunk IDs divided by the total gold chunk IDs.
- The current comparison uses a fused top-15 list as the chunk budget for a possible generator context. The reason for limiting context is the concern that low-precision chunks can distract generation. No answer generation has been run to measure that effect; it remains the experiment rationale.

## Test — Hierarchical RRF candidate observability (implementation; measurement pending)

**Why it was added:** The existing decomposition comparison retained per-query BM25 and dense lists and intermediate modality fusions, but its compact summary did not make each final candidate's rank contributions, provenance, and stage losses easy to inspect together. The objective is error analysis before any reranker; this experiment currently does not invoke one.

**Protocol:** Run the fixed four query definitions in [`query_decomposition_rrf.py`](../../evals/experiments/query_decomposition_rrf.py) against the active corpus version and their exact v3 golden records. Retrieve raw BM25@5 and dense@20 for the original query and three fixed subqueries; hierarchical fusion uses rank-only RRF with k=15, full intermediate lists, and the existing final top-15 budget. The new inspection JSONL records the decomposed candidate union, subquery ranks/provenance, intermediate fusion scores/ranks/contributions, and final fusion scores/ranks/contributions. It also records final Recall@10/@15/@30 and lost gold IDs by stage. The existing full final ordering is emitted for measurement beyond rank 15; the experiment's established top-15 result remains unchanged. Relevance grade is binary: reviewed `gold_chunk_ids` receive grade 1 and other retrieved chunks grade 0; supporting-only IDs are not treated as graded gold.

**Queries and label timing:** Original and decomposed query strings are the fixed definitions in the script. They are development/debugging queries with pre-existing reviewed labels, not a new blind evaluation. Candidate coverage and recall are retrieval evidence metrics only; there is no generation, reranker, latency, or answer-quality measurement here. Chunk/token context budget is not applicable to this retrieval-only report.

**Status and next test:** Code and focused unit coverage were added; no live Qdrant run has been performed, so there are no new measured recall values. Run the experiment with configured `.env`, then inspect `evals/reports/query_decomposition_rrf/pre_reranker_inspection.jsonl` alongside the per-query JSON. The current environment's first unit-test attempt could not import `qdrant_client`; retry from the project's configured environment before interpreting test status.

**Low-recall diagnostic query additions:** The runner now also includes `cross_003` (historical Recall@15 3/6 = 50%), `cross_032` (2/7 = 28.6%, approximately 30%), `cross_108` (1/8 = 12.5%, the closest positive score to 7%), and `cross_006` (0/5). They use their already saved decompositions from the earlier reports. These were selected after seeing prior recall, so this is explicitly a label-informed debugging cohort, not a blind evaluation. The script iterates over each query's actual subquery count. The saved decomposition reports contained no positive Recall@15 near 7%; the user requested both the closest positive and a zero-recall case. These additions have not been rerun against Qdrant.

**Artifacts:** Script: [`query_decomposition_rrf.py`](../../evals/experiments/query_decomposition_rrf.py); labels: [`golden_single_paper_v3.jsonl`](../../evals/datasets/golden_single_paper_v3.jsonl) and [`golden_cross_paper_v3.jsonl`](../../evals/datasets/golden_cross_paper_v3.jsonl); tests: [`test_retrieval_pipeline.py`](../../tests/test_retrieval_pipeline.py); report path (generated on run): [`pre_reranker_inspection.jsonl`](../../evals/reports/query_decomposition_rrf/pre_reranker_inspection.jsonl).

## Test 1 — Initial gold-informed decomposition

**Why it was run:** Explore whether breaking a query into evidence-focused subqueries changes retrieval coverage.

**What happened:** The user reports that this initial decomposition was drafted after looking at the gold chunks. That is label leakage: the known evidence influenced the test query. Treat this run as development/debugging evidence, not a fair estimate of whether decomposition helps on unseen queries.

**What it led to:** The next decomposition should be written without looking at gold IDs, frozen, and only then evaluated against the gold set.

**Artifacts:**

- Script: [`cross_013_decomposition.py`](../../evals/experiments/cross_013_decomposition.py)
- Report: [`cross_013_decomposition_live.json`](../../evals/reports/cross_013_decomposition_live.json)

## Test 2 — Unsupervised versus supervised retriever query

**Why it was run:** Compare an original question about masked-LM versus question–passage-pair training with two decomposed subqueries, retrieving independently with BM25 and dense search.

**Query:** “Unsupervised versus supervised training of dense retrievers: how does learning from a masked-LM signal differ from learning from question-passage pairs?”

**Retrieval setup:** Raw BM25@5 and dense@20 for the original query and each subquery; no reranking or answer generation. The two-stage RRF output was capped at 15 chunks. The seven gold IDs were supplied after the retrieval run, so they did not affect retrieval execution. The subqueries were the follow-up decomposition written without inspecting those IDs.

**Post-run result using the seven supplied gold IDs:**

| Result set | Retrieved gold chunks | Chunk recall |
| --- | ---: | ---: |
| Original raw candidate union | 0/7 | 0.0% |
| Decomposed raw candidate union | 4/7 | 57.1% |
| Original fused top 15 | 0/7 | 0.0% |
| Decomposed fused top 15 | 2/7 | 28.6% |

Gold chunk IDs supplied after the run:

- `2002.08909::s001::introduction::c000`
- `2002.08909::s003::approach::c000`
- `2002.08909::s009::injecting-inductive-biases-into-pre-training::c000`
- `2002.08909::s000::abstract::c000`
- `2004.04906::s005::training::c000`
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`

The decomposed raw candidate union found `2002.08909::s009::injecting-inductive-biases-into-pre-training::c000`, `2004.04906::s000::abstract::c000`, `2004.04906::s001::introduction::c000`, and `2004.04906::s005::training::c000`. The decomposed fused top 15 retained the REALM `s009` chunk and DPR `s005` chunk. The original query found none of these seven IDs.

**Why the original dense@20 query missed all 7 gold chunks (observed in `unsup_vs_sup_retrieval.json`):** The original combined comparison query strongly matched later papers whose retrieved chunks explicitly discuss **both supervised and unsupervised dense-retriever training** side by side:
- **Contriever (`2112.09118`)** occupied 7 of the top 12 dense slots (ranks 1, 2, 3, 4, 6, 11, 12 — e.g., `abstract`, `introduction`, `baselines`, `method`, `results`, `multilingual-retrieval`, `discussion`), contrasting unsupervised dense retrievers (Contriever, ICT, REALM) against supervised dense retrievers trained on MS MARCO or NaturalQuestions (DPR, ANCE).
- **Atlas (`2208.03299`)** occupied ranks 5, 15, and 18 (`training-objectives-for-the-retriever`, `retrieval-in-natural-language-processing`, `pretext-tasks`), explicitly contrasting supervised retrievers such as DPR against unsupervised MLM and language-model-signal retriever pre-training (REALM, ICT, Contriever).
- **HyDE (`2212.10496`)** occupied ranks 8, 14, and 17 (`instructions-following-language-models`, `related-works`, `introduction`), explicitly contrasting supervised MS MARCO dense retrieval against unsupervised / zero-shot dense retrieval without relevance labels.

Together, these comparison-heavy chunks crowded out the two primary source papers: REALM (`2002.08909`) did not appear in original dense@20 at all, and DPR (`2004.04906`) appeared only via secondary sections (`sample-efficiency` #7, `conclusion` #16, `a-distant-supervision` #20) rather than its core `abstract`, `introduction`, or `training` chunks. Splitting the query removed this crowding effect cleanly on the supervised subquery—pulling DPR's `introduction` (#6), `abstract` (#7), and `training` (#10) into dense top 10 (`3/3` DPR gold chunks)—whereas on the unsupervised MLM subquery, dense@20 was still dominated by Contriever, Atlas, and HyDE (`0/4` REALM gold chunks in dense@20; only non-gold `s006` at #14), and **BM25 #5** rescued REALM's `s009` gold chunk once `"masked-LM"` was spelled out as `"masked language modeling (MLM)"` without the competing supervised terms.

**What was learned:** Decomposition recovered more gold chunks in the candidate union, but the top-15 fusion retained only two. Candidate coverage and the final context budget must both be tracked. The concern that extra low-precision context may distract a generator is a motivation for the budget, not a measured generation result.

**Artifacts:**

- Script: [`unsup_vs_sup_retrieval.py`](../../evals/experiments/unsup_vs_sup_retrieval.py)
- Full ranked retrieval report: [`unsup_vs_sup_retrieval.json`](../../evals/reports/unsup_vs_sup_retrieval.json)

## Test 3 — Recall-band query examples

**Why it was run:** Select benchmark queries across low, moderate, and higher observed chunk recall so future subquery rewrites can be compared at different difficulty levels.

These are existing evaluation queries, not new decomposition runs. The values below come from the same saved hybrid configuration: dense candidates@20, BM25 candidates@5, fused top 15. “About 30%” is 33.3% (one third); exact 30% was not present in this run.

### 0% — `single_033` — 0/3

Query: “How is contrastive pre-training of text and code embeddings set up?”

Gold chunks:

- `2201.10005::s003::approach::c000`
- `2201.10005::s004::model::c000`
- `2201.10005::s005::training-objective::c000`

Retrieved gold chunks: none.

### 20% — `single_061` — 1/5

Query: “How is the graph index built and used to answer global questions over a corpus?”

Gold chunks:

- `2404.16130::s009::text-chunks-entities-relationships::c000`
- `2404.16130::s010::entities-relationships-knowledge-graph::c000`
- `2404.16130::s011::knowledge-graph-graph-communities::c000`
- `2404.16130::s012::graph-communities-community-summaries::c000` — retrieved
- `2404.16130::s013::community-summaries-community-answers-global-answer::c000`

### About 30% — `cross_001` — 2/6 (33.3%)

Query: “Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?”

Gold chunks:

- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s007::rag-token::c000`
- `2005.11401::s001::introduction::c000` — retrieved
- `2005.11401::s000::abstract::c000`
- `2007.01282::s004::model::c000` — retrieved
- `2007.01282::s003::method::c000`

### 60% — `cross_009` — 3/5

Query: “What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?”

Gold chunks:

- `2310.11511::s009::training-the-generator-model::c000`
- `2310.11511::s006::self-rag-training::c000`
- `2301.12652::s000::abstract::c000` — retrieved
- `2301.12652::s001::introduction::c000` — retrieved
- `2301.12652::s003::replug::c000` — retrieved

**Source artifacts:**

- Query sets: [`golden_single_paper_v3.jsonl`](../../evals/datasets/golden_single_paper_v3.jsonl), [`golden_cross_paper_v3.jsonl`](../../evals/datasets/golden_cross_paper_v3.jsonl)
- Measured retrieval results: [`golden_hybrid_dense20_bm255_k15_v3.json`](../../evals/reports/golden_hybrid_dense20_bm255_k15_v3.json)

## Test 4 — Query decomposition and RRF strategies

**Why it was run:** Compare raw candidate coverage from the original queries and their three supplied subqueries, then compare original-query RRF, hierarchical RRF, and direct RRF under a fixed top-15 chunk budget.

**Retrieval setup:** Raw Qdrant BM25@5 and dense@20; no reranking, answer generation, or LLM. RRF used `k=15`, rank contributions only, deterministic first-seen tie breaking, and 15 unique final chunks. The run used all golden chunk IDs from the exact matching v3 records: 3 for `single_033`, 5 for `single_061`, 6 for `cross_001`, and 5 for `cross_009`.

**Results:**

| Query | Candidate Recall: original → decomposed | Recall@15: original baseline → best decomposition |
| --- | ---: | ---: |
| `single_033` — Contrastive pre-training | 0.667 → 1.000 | 0.333 → 0.333 |
| `single_061` — Graph index | 0.200 → 1.000 | 0.200 → 0.400 |
| `cross_001` — Generative readers | 0.500 → 0.833 | 0.333 → 0.333 |
| `cross_009` — Training versus black box | 0.600 → 0.600 | 0.600 → 0.600 |

Subqueries found complementary golden evidence for the first three queries. For training versus black box, all subqueries found the same golden chunks. Hierarchical and direct RRF tied for best Recall@15 on each query; both improved over the original baseline only for the graph-index query.

Precision was not calculated: the evaluation labels golden relevant chunks but does not label all other retrieved chunks as irrelevant. Absence from the golden IDs is not enough to count a result as irrelevant. This run measures retrieval coverage only. The report does not record whether the supplied subqueries were drafted without viewing the gold labels, so it should not be presented as a blind decomposition test.

**Artifacts:**

- Runner: [`query_decomposition_rrf.py`](../../evals/experiments/query_decomposition_rrf.py)
- Combined results and analysis: [`query_decomposition_rrf.md`](../../evals/reports/query_decomposition_rrf.md)
- Individual raw-result and fusion reports: [`single_033`](../../evals/reports/query_decomposition_rrf/single_033.json), [`single_061`](../../evals/reports/query_decomposition_rrf/single_061.json), [`cross_001`](../../evals/reports/query_decomposition_rrf/cross_001.json), [`cross_009`](../../evals/reports/query_decomposition_rrf/cross_009.json)


## Test 5 — Expanded query retrieval

**Why it was run:** Replace the short original wording with the seven user-supplied expanded queries and measure raw candidate coverage plus RRF chunk Recall@15 and Recall@30.

**Retrieval setup:** Each expanded query was run independently with raw BM25@5 and dense@20, without reranking or answer generation. Candidate Recall uses the unique union of those two lists. Rank-only RRF with `k=15` combines the lists for top-15 and top-30 recall. Since the raw pool contains at most 25 occurrences, top 30 covers the full candidate union.

**Results:**

| Query ID | Candidate Recall | Recall@15 | Recall@30 |
| --- | ---: | ---: | ---: |
| `cross_013` | 0.000 | 0.000 | 0.000 |
| `unsup_vs_sup_retrieval` | 0.000 | 0.000 | 0.000 |
| `single_022` | 1.000 | 1.000 | 1.000 |
| `single_033` | 0.667 | 0.667 | 0.667 |
| `single_061` | 0.600 | 0.600 | 0.600 |
| `cross_001` | 0.333 | 0.333 | 0.333 |
| `cross_009` | 0.600 | 0.400 | 0.600 |

The `cross_013` expansion is explicitly gold-informed. For the other supplied expansions, whether the wording was written before inspecting labels is unspecified. The unsupervised-versus-supervised query has no exact v3 dataset record; its seven IDs are reused from this log's Test 2 and are identified as post-run labels. Other queries use all gold IDs from their exact v3 records. Precision is not calculated in this report; the active v3 gold questions and evidence mappings have been verified.

**Artifacts:**

- Runner: [`expanded_query_retrieval.py`](../../evals/experiments/expanded_query_retrieval.py)
- Combined report: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)
- Per-query raw results and rankings: [`reports directory`](../../evals/reports/expanded_query_retrieval/)

## Test 6 — Expanded queries versus decomposition

**Why it was run:** Compare whether one longer expanded query retrieves the same golden evidence as multiple independently retrieved decomposed queries.

**Result:** Expanded wording had higher Recall@15 for `single_022` (1.000 vs. 0.667), `single_033` (0.667 vs. 0.333), and `single_061` (0.600 vs. 0.400). Decomposition had higher Recall@15 for `cross_013` (0.400 vs. 0.000) and the unsupervised-vs-supervised retriever query (0.286 vs. 0.000). `cross_001` tied at 0.333. For `cross_009`, both candidate unions reached 0.600 Recall, but expanded-query RRF retained 2/5 gold chunks at rank 15 versus 3/5 for decomposition.

This is diagnostic rather than controlled: the expanded run has one query's BM25@5 and dense@20 lists, while decomposition unions several query lists. RRF `k` also differed in the earlier `cross_013` and retriever-training runs (60 rather than 15). The `cross_013` expansion is gold-informed; leakage status for the other user-supplied expansions is unspecified. The retriever-training query reuses the seven labels supplied after its earlier run; the other queries use their v3 dataset labels. Precision and answer quality were not evaluated.

**Artifacts:**

- Side-by-side analysis: [`expanded_vs_decomposition.md`](../../evals/reports/expanded_vs_decomposition.md)
- Expanded retrieval outputs: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)
- Earlier decomposition outputs: [`query_decomposition_rrf.md`](../../evals/reports/query_decomposition_rrf.md), [`reader_passage_decomposition.md`](../../evals/reports/reader_passage_decomposition.md), [`cross_013_decomposition_live.json`](../../evals/reports/cross_013_decomposition_live.json), [`unsup_vs_sup_retrieval.json`](../../evals/reports/unsup_vs_sup_retrieval.json)

## Test 7 — Selective query decomposition

**Why it was run:** Apply the user-specified selective-expansion rules to the seven expanded-query inputs and prepare a decomposition comparison with the previous single-expanded-query run.

**Decomposition:** The frozen structured spec contains 2–3 independent subqueries per query, with `expand`, `reason`, and `expanded_query` fields. Selected expansions are used as retrieval input; otherwise the original subquery is used. Decisions were phrased from query text without consulting labels or retrieved documents during construction. Earlier experiment outcomes were already known, so this is not a fully blind decomposition test.

**Retrieval status:** The runner validated the seven query records and golden-label sources, then failed on the first BM25 request because the configured Qdrant hostname could not be resolved (`getaddrinfo failed`). The retry with network access approval failed the same way. No new BM25/dense lists or candidate Recall/Recall@15/Recall@30 metrics were produced. Rerun after Qdrant DNS access is restored.

**Artifacts:**

- Frozen JSON specification: [`selective_query_decomposition.json`](../../evals/experiments/selective_query_decomposition.json)
- Retrieval runner: [`selective_query_decomposition.py`](../../evals/experiments/selective_query_decomposition.py)
- Run status and rerun command: [`selective_query_decomposition_status.md`](../../evals/reports/selective_query_decomposition_status.md)
- Existing expanded-query baseline: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)


## Test 8 — Selective query decomposition (completed run)

**Why it was run:** Complete the selective-expansion retrieval run after the earlier attempt stopped because the configured Qdrant hostname did not resolve.

**Retrieval setup:** For each 2–3 subqueries, retrieve raw BM25@5 and dense@20. Run the expanded form only when selected in the frozen JSON spec; otherwise use the original subquery. Candidate Recall is the unique result union. Direct rank-only RRF (`k=15`) produces Recall@15 and Recall@30. No reranking, answer generation, or raw-score addition.

**Results (expanded-query baseline → selective decomposition):**

| Query ID | Candidate Recall | Recall@15 | Recall@30 |
| --- | ---: | ---: | ---: |
| `cross_013` | 0.000 → 0.200 | 0.000 → 0.200 | 0.000 → 0.200 |
| `unsup_vs_sup_retrieval` | 0.000 → 0.714 | 0.000 → 0.143 | 0.000 → 0.714 |
| `single_022` | 1.000 → 1.000 | 1.000 → 0.667 | 1.000 → 1.000 |
| `single_033` | 0.667 → 0.667 | 0.667 → 0.667 | 0.667 → 0.667 |
| `single_061` | 0.600 → 1.000 | 0.600 → 0.200 | 0.600 → 1.000 |
| `cross_001` | 0.333 → 0.667 | 0.333 → 0.500 | 0.333 → 0.667 |
| `cross_009` | 0.600 → 0.600 | 0.400 → 0.600 | 0.600 → 0.600 |

Subqueries and expansion decisions are in the JSON spec. Decisions were phrased from query wording without consulting labels or retrieved documents; earlier experiment outcomes were already known, so this remains a development comparison rather than a fully blind evaluation. The completed run supersedes the failed retrieval status in Test 7; Test 7 is retained as a record of that failed attempt. Precision is unavailable in this report; the active v3 gold questions and evidence mappings have been verified.

**Artifacts:**

- Frozen structured specification: [`selective_query_decomposition.json`](../../evals/experiments/selective_query_decomposition.json)
- Runner: [`selective_query_decomposition.py`](../../evals/experiments/selective_query_decomposition.py)
- Combined report: [`selective_query_decomposition.md`](../../evals/reports/selective_query_decomposition.md)
- Run status/history: [`selective_query_decomposition_status.md`](../../evals/reports/selective_query_decomposition_status.md)
- Previous expanded-query baseline: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)
- Per-query reports: [`reports directory`](../../evals/reports/selective_query_decomposition/)

*(Historical log note: an automated runner rerun previously appended an identical `Test 9` copy of `Test 8`; that duplicate copy was consolidated into `Test 8` above while preserving `Test 10` and `Test 11` numbering.)*

## Test 10 — Runtime selective query decomposition across full v3 (completed)

**Why it was run:** Evaluate whether query-only decomposition with selective terminology expansion improves evidence retrieval across the full v3 query sets (`122` single-paper + `276` cross-paper = `398` total queries; `394` with reviewed, nonempty chunk labels). It followed the completed seven-query selective-decomposition run and makes the model/provider decision once at startup.

**Input and labels:** Full JSONL records from [`golden_single_paper_v3.jsonl`](../../evals/datasets/golden_single_paper_v3.jsonl) and [`golden_cross_paper_v3.jsonl`](../../evals/datasets/golden_cross_paper_v3.jsonl). Each original query is sent alone to the decomposer; all `gold_chunk_ids` from that exact row are retained and used only after generation for scoring. Empty lists for unanswerable (`single_134`) or visual-only (`single_138`–`single_140`) records remain in the run; chunk Recall is marked N/A for those four queries because there are no golden chunks in its denominator.

**Retrieval setup:** Raw BM25@5 and dense@20 for each effective subquery; direct rank-only RRF (`k=15`); unique candidate Recall, Recall@15, and Recall@30, plus macro Precision@30, MRR@30, binary DCG@30, and F1@30. Reranking and answer generation were disabled.

**Execution history & schema-repair hardening:** An initial launch stopped at `single_134` (zero-gold denominator, subsequently handled as `N/A`), and an early batch stopped after 28 queries at `single_036` when NVIDIA emitted duplicate subqueries and the local fallback violated the 2–3 subquery schema. `decomposed_retrieval_pipeline.py` was hardened with up to 3 error-guided JSON-schema repair retries (`format_feedback`), partial-subquery salvaging (`salvage_subqueries`), and an original-query fallback, plus per-query SHA-256 resumable checkpoints. Using those checkpoints, all **398** v3 queries completed on corpus `3d64f850b4d79f430ca2fd66766f5060a01d133a7b58e890622d31328747097c`, and a matched no-decomposition single-query baseline (`original_query_retrieval.py`) was run under identical candidate depths and RRF settings:

| Metric (`n = 394` chunk-labeled v3 queries) | Original query (`1×` retrieval) | Decomposed (`2–3` subqueries) |
| --- | ---: | ---: |
| BM25@5 union Recall | 31.5% | 40.7% |
| Dense@20 union Recall | 61.6% | 70.1% |
| Candidate Recall | 64.8% | 73.3% (+8.5 pp) |
| Chunk Recall@30 | 64.8% | 67.3% (+2.5 pp) |
| Chunk Precision@30 | 13.4% | 10.2% |
| MRR@30 | 0.594 | 0.582 |
| Binary DCG@30 | 1.358 | 1.363 |
| F1@30 | 0.217 | 0.174 |

**Takeaway:** Runtime decomposition lifts candidate recall by `+8.5 pp` (`64.8% → 73.3%`) across the full 394-query set at the cost of `2–3×` retrieval calls and slight unreranked MRR dilution (`0.594 → 0.582`), motivating second-stage long-context cross-encoder reranking over pooled candidates (evaluated on Verified Dev-44 in [`debugging/chunk_retrieval/README.md`](../../debugging/chunk_retrieval/README.md)). Interactive `--decompose` is also wired in `scripts/rag_query.py`, though `retrieval/multimodal_rag.py` currently needs tuple unpacking for `generate_validated()`'s `(subqueries, validation)` return value.

**Artifacts:** Runner [`decomposed_retrieval_pipeline.py`](../../evals/experiments/decomposed_retrieval_pipeline.py); completed summary [`evals/reports/decomposed_retrieval_pipeline/summary.md`](../../evals/reports/decomposed_retrieval_pipeline/summary.md); matched no-decomposition baseline [`original_query_retrieval.py`](../../evals/experiments/original_query_retrieval.py) and [`evals/reports/original_query_retrieval/summary.md`](../../evals/reports/original_query_retrieval/summary.md).

## Test 11 — Blind-written decompositions for four recall bands (completed)

**Status:** This follow-up has already been completed. The original queries and rewritten subqueries for the selected 0%, 20%, about-30%, and 60% cases were prepared without viewing their gold chunk IDs; the gold labels were held fixed and used only for scoring after wording was set. The corresponding comparison is recorded in Test 4 and its linked report, [`query_decomposition_rrf.md`](../../evals/reports/query_decomposition_rrf.md). The runner uses raw BM25@5 and dense@20 and rank-only RRF (`k=15`) with a fused top-15 cutoff.

**Results (original → decomposed):**

| Recall band / query | Raw candidate Recall | Fused Recall@15 |
| --- | ---: | ---: |
| 0% — `single_033` | 0.667 → 1.000 | 0.333 → 0.333 |
| 20% — `single_061` | 0.200 → 1.000 | 0.200 → 0.400 |
| About 30% — `cross_001` (33.3%) | 0.500 → 0.833 | 0.333 → 0.333 |
| 60% — `cross_009` | 0.600 → 0.600 | 0.600 → 0.600 |

Decomposition expanded raw candidate coverage for three of the four queries, substantially for `single_033` and `single_061`. At the fixed top-15 cutoff, it improved recall only for `single_061`; the other three tied. This indicates that query decomposition can expose complementary evidence to the candidate pool, while fusion does not always rank that evidence inside the limited context budget. The result supports adding decomposition as a retrieval-pipeline capability to improve candidate coverage, with top-K fusion and query selection still requiring evaluation. It is retrieval evidence only; no answer-generation benefit or faithfulness effect was measured.

**Artifacts:** See Test 4 for the query definitions, gold-count details, limitations, runner, and per-query outputs. The current pre-reranker inspection output is a separate diagnostic run and should not be confused with this four-query comparison.

## Candidate pool cost and indexing

See [Candidate pool size and retrieval cost](candidate-pool-cost-and-indexing.md) for the four-query comparison, corpus percentages and proposed indexing experiments. The [chronological log](../../debugging/chunk_retrieval/README.md) records the documentation follow-up.
## QC44 full-corpus comparison plan

See the [comparison runner](../../evals/experiments/compare_full_corpus_qc44.py), [blind prompt](../../evals/experiments/qc44_blind_decomposition_prompt.md) and [chronological log](../../debugging/chunk_retrieval/README.md). Compare single-query 40/20 against full-corpus decomposed wRRF at alpha 0.65 and k 30. Results are pending.
### Bounded LLM follow-up

The [QC44 runner](../../evals/experiments/compare_full_corpus_qc44.py) supports `--bounded-llm` for dense@30/BM25@10 per subquery. See the [chronological log](../../debugging/chunk_retrieval/README.md) for the comparison protocol. Results are pending.
### Cross-encoder follow-up

The [QC44 runner](../../evals/experiments/compare_full_corpus_qc44.py) supports `--rerank-candidates` for a matched cross-encoder comparison. See the [chronological log](../../debugging/chunk_retrieval/README.md). Results are pending.

## QC44 retrieval selection

See [QC44 retrieval selection and results](qc44-retrieval-selection.md) for the locked configuration, measured comparison tables and remaining validation.

## Held-Out Test-30 results

See [Held-Out Test-30 retrieval results](heldout-test30-results.md) for the locked evaluation.
