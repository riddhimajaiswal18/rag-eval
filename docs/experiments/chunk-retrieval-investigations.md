# Chunk Retrieval Debugging Log

This folder tracks the query-decomposition and chunk-retrieval experiments, why each was run, what was learned, and which test should follow. The full ranked outputs remain in their established `evals/` paths; links below point to those source artifacts instead of keeping stale copies here.

## QC44 comparison — previous chunking versus full-text 633/75 annotations

The saved QC44 RRF baseline was compared with the later 633-token/75-overlap full-text run after remapping the same 44 questions to exact chunk IDs in that run's derived chunk files. Both tables below use macro averages across 44 queries. The new-run metrics were computed offline from saved per-query retrieval lists and RRF rankings; no Qdrant calls were made for this comparison.

| RRF cutoff | Run and label set | Chunk precision | Chunk recall | Chunk F1 | MRR | Binary DCG |
|---:|---|---:|---:|---:|---:|---:|
| 25 | Previous QC44 baseline, original labels | 5.93% | 63.86% | 10.68% | 0.3250 | 0.6246 |
| 25 | Full-text 633/75 run, remapped annotations | 4.94% | 69.70% | 9.11% | 0.3973 | 0.6159 |
| 30 | Previous QC44 baseline, original labels | 5.27% | 66.33% | 9.64% | 0.3258 | 0.6387 |
| 30 | Full-text 633/75 run, remapped annotations | 4.50% | 72.92% | 8.39% | 0.3990 | 0.6348 |

**Interpretation limit:** These rows are descriptive, not a controlled chunking comparison. The previous report records corpus version `3d64f850…`; the full-text run records `0f24360e…`. They have different chunk boundaries and IDs, and the new annotations contain 85 gold chunk IDs across the 44 questions rather than reusing the previous label set. Decomposition was also generated again. Therefore, metric differences cannot be attributed to the chunking change alone. The old values come from the [QC44 saved-RRF summary](../../evals/reports/decomposed_retrieval_qc44_reranked/summary.md); the new values and per-query comparison are in the [offline annotation diff](../../evals/reports/decomposed_retrieval_633_overlap75_qc44_annotations/retrieval_annotation_diff.json).

Precision and recall count exact chunk-ID matches; unlabelled retrieved chunks count as non-matches. MRR uses the first gold chunk rank. Binary DCG is `sum(1 / log2(rank + 1))` over gold hits and is not normalized. The annotation source is [`all_qc44_annotations.jsonl`](../../evals/reports/decomposed_retrieval_633_overlap75_qc44_annotations/all_qc44_annotations.jsonl).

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

## Test 9 — Selective query decomposition (completed run)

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

## Test 10 — Runtime selective query decomposition (planned)

**Why it is planned:** Evaluate whether query-only decomposition with selective terminology expansion improves evidence retrieval across the full v3 query sets. It follows the completed seven-query selective-decomposition run and makes the model/provider decision once at startup.

**Input and labels:** Full JSONL records from [`golden_single_paper_v3.jsonl`](../../evals/datasets/golden_single_paper_v3.jsonl) and [`golden_cross_paper_v3.jsonl`](../../evals/datasets/golden_cross_paper_v3.jsonl). Each original query is sent alone to the decomposer; all `gold_chunk_ids` from that exact row are retained and used only after generation for scoring. No label subset is selected. Empty lists for unanswerable or visual-only records remain in the run; chunk Recall is marked N/A for those queries because there are no golden chunks in its denominator.

**Planned retrieval:** Raw BM25@5 and dense@20 for each effective subquery; direct rank-only RRF (`k=15`); unique candidate Recall, Recall@15, and Recall@30. No reranking or answer generation. Reports record the dataset filename, query ID, golden chunk count, corpus version, decomposition output/provider, retrieved evidence, and metrics.

**Status:** The first launch stopped at `golden_single_paper_v3.jsonl` line 116 (`single_134`): this unanswerable record correctly has an empty `gold_chunk_ids` list. The runner now preserves and processes such records while marking chunk Recall N/A for a zero-gold denominator. Dataset validation confirmed 122 single-paper rows (4 empty gold lists) and 276 cross-paper rows (0 empty gold lists). Per-query reports act as resumable checkpoints: a rerun skips a report only when its query, labels, corpus version, model/provider settings, prompt, and retrieval settings match; stale or incomplete reports are recomputed. The latest run saved 28 query reports before stopping at `single_036`: NVIDIA produced duplicate subqueries, then the local fallback failed the 2–3 subquery schema. The runner now retries one malformed decomposition with focused schema feedback before switching to or failing on the local provider. The 28 completed reports have been updated offline from their saved retrieval lists with per-subquery BM25@5/dense@20 metrics, unique candidate union recall, and fused chunk precision@30, recall@30, MRR@30, binary DCG@30, and F1@30. No retrieval was rerun for those reports. Resume should reuse them and retry `single_036`. Provider selection is made once at startup; if NVIDIA fails during processing, the current query and all remaining queries use the configured local fallback. This remains a partial run, not a completed experiment.

**Artifacts:** Runner [`decomposed_retrieval_pipeline.py`](../../evals/experiments/decomposed_retrieval_pipeline.py); future summary [`summary.md`](../../evals/reports/decomposed_retrieval_pipeline/summary.md).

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
