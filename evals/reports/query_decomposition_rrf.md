# Query Decomposition + RRF Comparison

Retrieval evidence coverage only. Raw BM25@5 and dense@20 lists are preserved, including duplicate chunk occurrences across lists. No reranking, answer generation, precision, or answer quality is evaluated.

RRF uses k=15, rank contributions only, stable first-seen tie breaking, and a final budget of 15 unique chunks. Raw BM25 and dense scores are not combined.

## Results

| Query ID | Dataset | Gold count | Original candidate Recall | Decomposed candidate Recall | Baseline Recall@15 | Hierarchical Recall@15 | Direct Recall@15 |
|---|---|---:|---:|---:|---:|---:|---:|
| single_033 | golden_single_paper_v3.jsonl | 3 | 0.667 | 1.000 | 0.333 | 0.333 | 0.333 |
| single_061 | golden_single_paper_v3.jsonl | 5 | 0.200 | 1.000 | 0.200 | 0.400 | 0.400 |
| cross_001 | golden_cross_paper_v3.jsonl | 6 | 0.500 | 0.833 | 0.333 | 0.333 | 0.333 |
| cross_009 | golden_cross_paper_v3.jsonl | 5 | 0.600 | 0.600 | 0.600 | 0.600 | 0.600 |
| cross_003 | golden_cross_paper_v3.jsonl | 6 | 0.833 | 0.833 | 0.500 | 0.500 | 0.500 |
| cross_032 | golden_cross_paper_v3.jsonl | 7 | 0.000 | 0.714 | 0.000 | 0.286 | 0.286 |
| cross_108 | golden_cross_paper_v3.jsonl | 8 | 0.750 | 0.875 | 0.375 | 0.125 | 0.125 |
| cross_006 | golden_cross_paper_v3.jsonl | 5 | 0.200 | 0.800 | 0.000 | 0.000 | 0.000 |

## single_033: How is contrastive pre-training of text and code embeddings set up?

Dataset: `golden_single_paper_v3.jsonl`; query identifier: `single_033`; golden chunk count: **3**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | — | 0.000 |
| original | dense | 20 | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 | 0.667 |
| subquery_1 | bm25 | 5 | — | 0.000 |
| subquery_1 | dense | 20 | 2201.10005::s005::training-objective::c000 | 0.333 |
| subquery_2 | bm25 | 5 | — | 0.000 |
| subquery_2 | dense | 20 | 2201.10005::s004::model::c000, 2201.10005::s005::training-objective::c000 | 0.667 |
| subquery_3 | bm25 | 5 | — | 0.000 |
| subquery_3 | dense | 20 | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 | 0.667 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | — | 2201.10005::s005::training-objective::c000 | 2201.10005::s005::training-objective::c000 | 0.333 |
| subquery_2 | — | 2201.10005::s004::model::c000, 2201.10005::s005::training-objective::c000 | 2201.10005::s004::model::c000, 2201.10005::s005::training-objective::c000 | 0.667 |
| subquery_3 | — | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 | 0.667 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 15 | 2201.10005::s005::training-objective::c000 | — | 2201.10005::s004::model::c000 |
| subquery_1 / subquery_3 | 15 | 2201.10005::s005::training-objective::c000 | — | 2201.10005::s003::approach::c000 |
| subquery_2 / subquery_3 | 14 | 2201.10005::s005::training-objective::c000 | 2201.10005::s004::model::c000 | 2201.10005::s003::approach::c000 |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.667 (original; 21 unique candidates) to 1.000 (decomposed; 34 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.667 | 21 | 0.333 | 2201.10005::s005::training-objective::c000 | 2201.10005::s003::approach::c000, 2201.10005::s004::model::c000 | 2201.10005::s003::approach::c000: —; 2201.10005::s004::model::c000: —; 2201.10005::s005::training-objective::c000: 10 | 1 |
| hierarchical_rrf | 1.000 | 34 | 0.333 | 2201.10005::s005::training-objective::c000 | 2201.10005::s003::approach::c000, 2201.10005::s004::model::c000 | 2201.10005::s003::approach::c000: —; 2201.10005::s004::model::c000: —; 2201.10005::s005::training-objective::c000: 11 | 2 |
| direct_rrf | 1.000 | 34 | 0.333 | 2201.10005::s005::training-objective::c000 | 2201.10005::s003::approach::c000, 2201.10005::s004::model::c000 | 2201.10005::s003::approach::c000: —; 2201.10005::s004::model::c000: —; 2201.10005::s005::training-objective::c000: 8 | 2 |

Subquery retrieving the most gold: **subquery_2** (2/3; 2201.10005::s004::model::c000, 2201.10005::s005::training-objective::c000).
Fusion retaining the most gold: **original_baseline, hierarchical_rrf, direct_rrf** (1/3).
Best decomposed Recall@15 versus baseline: **0.333 vs 0.333** (equal).


## single_061: How is the graph index built and used to answer global questions over a corpus?

Dataset: `golden_single_paper_v3.jsonl`; query identifier: `single_061`; golden chunk count: **5**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | — | 0.000 |
| original | dense | 20 | 2404.16130::s012::graph-communities-community-summaries::c000 | 0.200 |
| subquery_1 | bm25 | 5 | 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 0.200 |
| subquery_1 | dense | 20 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 0.600 |
| subquery_2 | bm25 | 5 | 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 0.200 |
| subquery_2 | dense | 20 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 0.600 |
| subquery_3 | bm25 | 5 | — | 0.000 |
| subquery_3 | dense | 20 | 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 0.400 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 0.600 |
| subquery_2 | 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 0.600 |
| subquery_3 | — | 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 0.400 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 11 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000 | 2404.16130::s011::knowledge-graph-graph-communities::c000 |
| subquery_1 / subquery_3 | 9 | 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 2404.16130::s013::community-summaries-community-answers-global-answer::c000 |
| subquery_2 / subquery_3 | 7 | 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000 | 2404.16130::s013::community-summaries-community-answers-global-answer::c000 |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.200 (original; 21 unique candidates) to 1.000 (decomposed; 42 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.200 | 21 | 0.200 | 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000: —; 2404.16130::s010::entities-relationships-knowledge-graph::c000: —; 2404.16130::s011::knowledge-graph-graph-communities::c000: —; 2404.16130::s012::graph-communities-community-summaries::c000: 8; 2404.16130::s013::community-summaries-community-answers-global-answer::c000: — | 0 |
| hierarchical_rrf | 1.000 | 42 | 0.400 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000: —; 2404.16130::s010::entities-relationships-knowledge-graph::c000: 2; 2404.16130::s011::knowledge-graph-graph-communities::c000: —; 2404.16130::s012::graph-communities-community-summaries::c000: 12; 2404.16130::s013::community-summaries-community-answers-global-answer::c000: — | 3 |
| direct_rrf | 1.000 | 42 | 0.400 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000: —; 2404.16130::s010::entities-relationships-knowledge-graph::c000: 2; 2404.16130::s011::knowledge-graph-graph-communities::c000: —; 2404.16130::s012::graph-communities-community-summaries::c000: 10; 2404.16130::s013::community-summaries-community-answers-global-answer::c000: — | 3 |

Subquery retrieving the most gold: **subquery_1** (3/5; 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000).
Fusion retaining the most gold: **hierarchical_rrf, direct_rrf** (2/5).
Best decomposed Recall@15 versus baseline: **0.400 vs 0.200** (improved).


## cross_001: Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_001`; golden chunk count: **6**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000 | 0.333 |
| original | dense | 20 | 2007.01282::s003::method::c000, 2007.01282::s004::model::c000 | 0.333 |
| subquery_1 | bm25 | 5 | 2005.11401::s001::introduction::c000 | 0.167 |
| subquery_1 | dense | 20 | 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2007.01282::s004::model::c000 | 0.500 |
| subquery_2 | bm25 | 5 | — | 0.000 |
| subquery_2 | dense | 20 | 2005.11401::s000::abstract::c000, 2007.01282::s004::model::c000 | 0.333 |
| subquery_3 | bm25 | 5 | 2007.01282::s004::model::c000 | 0.167 |
| subquery_3 | dense | 20 | 2007.01282::s003::method::c000, 2007.01282::s004::model::c000 | 0.333 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | 2005.11401::s001::introduction::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000, 2007.01282::s004::model::c000 | 0.667 |
| subquery_2 | — | 2005.11401::s000::abstract::c000, 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2007.01282::s004::model::c000 | 0.333 |
| subquery_3 | 2007.01282::s004::model::c000 | 2007.01282::s003::method::c000, 2007.01282::s004::model::c000 | 2007.01282::s003::method::c000, 2007.01282::s004::model::c000 | 0.333 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 10 | 2005.11401::s000::abstract::c000, 2007.01282::s004::model::c000 | 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000 | — |
| subquery_1 / subquery_3 | 10 | 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000 | 2007.01282::s003::method::c000 |
| subquery_2 / subquery_3 | 6 | 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000 | 2007.01282::s003::method::c000 |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.500 (original; 21 unique candidates) to 0.833 (decomposed; 44 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.500 | 21 | 0.333 | 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s003::method::c000 | 2005.11401::s000::abstract::c000: —; 2005.11401::s001::introduction::c000: 5; 2005.11401::s002::rag-sequence-model::c000: —; 2005.11401::s007::rag-token::c000: —; 2007.01282::s003::method::c000: —; 2007.01282::s004::model::c000: 2 | 1 |
| hierarchical_rrf | 0.833 | 44 | 0.333 | 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s003::method::c000 | 2005.11401::s000::abstract::c000: —; 2005.11401::s001::introduction::c000: 9; 2005.11401::s002::rag-sequence-model::c000: —; 2005.11401::s007::rag-token::c000: —; 2007.01282::s003::method::c000: —; 2007.01282::s004::model::c000: 2 | 3 |
| direct_rrf | 0.833 | 44 | 0.333 | 2005.11401::s000::abstract::c000, 2007.01282::s004::model::c000 | 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s003::method::c000 | 2005.11401::s000::abstract::c000: 15; 2005.11401::s001::introduction::c000: —; 2005.11401::s002::rag-sequence-model::c000: —; 2005.11401::s007::rag-token::c000: —; 2007.01282::s003::method::c000: —; 2007.01282::s004::model::c000: 2 | 3 |

Subquery retrieving the most gold: **subquery_1** (4/6; 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000, 2007.01282::s004::model::c000).
Fusion retaining the most gold: **original_baseline, hierarchical_rrf, direct_rrf** (2/6).
Best decomposed Recall@15 versus baseline: **0.333 vs 0.333** (equal).


## cross_009: What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_009`; golden chunk count: **5**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000 | 0.400 |
| original | dense | 20 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |
| subquery_1 | bm25 | 5 | 2301.12652::s001::introduction::c000 | 0.200 |
| subquery_1 | dense | 20 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |
| subquery_2 | bm25 | 5 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000 | 0.400 |
| subquery_2 | dense | 20 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |
| subquery_3 | bm25 | 5 | 2301.12652::s001::introduction::c000 | 0.200 |
| subquery_3 | dense | 20 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | 2301.12652::s001::introduction::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |
| subquery_2 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |
| subquery_3 | 2301.12652::s001::introduction::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 0.600 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 15 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | — | — |
| subquery_1 / subquery_3 | 11 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | — | — |
| subquery_2 / subquery_3 | 12 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | — | — |

Decomposition adds complementary golden evidence across subqueries: **no**.
Combined decomposed candidate Recall changes from 0.600 (original; 20 unique candidates) to 0.600 (decomposed; 36 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.600 | 20 | 0.600 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000 | 2301.12652::s000::abstract::c000: 3; 2301.12652::s001::introduction::c000: 2; 2301.12652::s003::replug::c000: 9; 2310.11511::s006::self-rag-training::c000: —; 2310.11511::s009::training-the-generator-model::c000: — | 0 |
| hierarchical_rrf | 0.600 | 36 | 0.600 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000 | 2301.12652::s000::abstract::c000: 3; 2301.12652::s001::introduction::c000: 1; 2301.12652::s003::replug::c000: 14; 2310.11511::s006::self-rag-training::c000: —; 2310.11511::s009::training-the-generator-model::c000: — | 0 |
| direct_rrf | 0.600 | 36 | 0.600 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000 | 2301.12652::s000::abstract::c000: 4; 2301.12652::s001::introduction::c000: 1; 2301.12652::s003::replug::c000: 10; 2310.11511::s006::self-rag-training::c000: —; 2310.11511::s009::training-the-generator-model::c000: — | 0 |

Subquery retrieving the most gold: **subquery_1** (3/5; 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000).
Fusion retaining the most gold: **original_baseline, hierarchical_rrf, direct_rrf** (3/5).
Best decomposed Recall@15 versus baseline: **0.600 vs 0.600** (equal).


## cross_003: Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_003`; golden chunk count: **6**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 0.333 |
| original | dense | 20 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s003::retriever-dpr::c000 | 0.500 |
| subquery_1 | bm25 | 5 | 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 0.333 |
| subquery_1 | dense | 20 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s003::retriever-dpr::c000 | 0.500 |
| subquery_2 | bm25 | 5 | — | 0.000 |
| subquery_2 | dense | 20 | — | 0.000 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s003::retriever-dpr::c000 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s003::retriever-dpr::c000 | 0.833 |
| subquery_2 | — | — | — | 0.000 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 4 | — | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s003::retriever-dpr::c000 | — |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.833 (original; 24 unique candidates) to 0.833 (decomposed; 43 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.833 | 24 | 0.500 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 2004.04906::s004::overview::c000, 2004.04906::s005::training::c000, 2005.11401::s003::retriever-dpr::c000 | 2004.04906::s003::dense-passage-retriever-dpr::c000: 11; 2004.04906::s004::overview::c000: —; 2004.04906::s005::training::c000: —; 2005.11401::s000::abstract::c000: 2; 2005.11401::s001::introduction::c000: 6; 2005.11401::s003::retriever-dpr::c000: — | 2 |
| hierarchical_rrf | 0.833 | 43 | 0.500 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 2004.04906::s004::overview::c000, 2004.04906::s005::training::c000, 2005.11401::s003::retriever-dpr::c000 | 2004.04906::s003::dense-passage-retriever-dpr::c000: 10; 2004.04906::s004::overview::c000: —; 2004.04906::s005::training::c000: —; 2005.11401::s000::abstract::c000: 4; 2005.11401::s001::introduction::c000: 9; 2005.11401::s003::retriever-dpr::c000: — | 2 |
| direct_rrf | 0.833 | 43 | 0.500 | 2004.04906::s003::dense-passage-retriever-dpr::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000 | 2004.04906::s004::overview::c000, 2004.04906::s005::training::c000, 2005.11401::s003::retriever-dpr::c000 | 2004.04906::s003::dense-passage-retriever-dpr::c000: 8; 2004.04906::s004::overview::c000: —; 2004.04906::s005::training::c000: —; 2005.11401::s000::abstract::c000: 7; 2005.11401::s001::introduction::c000: 11; 2005.11401::s003::retriever-dpr::c000: — | 2 |

Subquery retrieving the most gold: **subquery_1** (5/6; 2004.04906::s003::dense-passage-retriever-dpr::c000, 2004.04906::s004::overview::c000, 2005.11401::s000::abstract::c000, 2005.11401::s001::introduction::c000, 2005.11401::s003::retriever-dpr::c000).
Fusion retaining the most gold: **original_baseline, hierarchical_rrf, direct_rrf** (3/6).
Best decomposed Recall@15 versus baseline: **0.500 vs 0.500** (equal).


## cross_032: Unsupervised versus supervised training of dense retrievers: how does learning from a masked-LM signal differ from learning from question-passage pairs?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_032`; golden chunk count: **7**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | — | 0.000 |
| original | dense | 20 | — | 0.000 |
| subquery_1 | bm25 | 5 | — | 0.000 |
| subquery_1 | dense | 20 | — | 0.000 |
| subquery_2 | bm25 | 5 | 2002.08909::s000::abstract::c000 | 0.143 |
| subquery_2 | dense | 20 | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 | 0.429 |
| subquery_3 | bm25 | 5 | 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 | 0.286 |
| subquery_3 | dense | 20 | 2004.04906::s005::training::c000 | 0.143 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | — | — | — | 0.000 |
| subquery_2 | 2002.08909::s000::abstract::c000 | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 | 0.429 |
| subquery_3 | 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 | 2004.04906::s005::training::c000 | 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 | 0.286 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 1 | — | — | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 |
| subquery_1 / subquery_3 | 1 | — | — | 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 |
| subquery_2 / subquery_3 | 0 | — | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 | 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.000 (original; 21 unique candidates) to 0.714 (decomposed; 63 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.000 | 21 | 0.000 | — | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000, 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 | 2002.08909::s000::abstract::c000: —; 2002.08909::s001::introduction::c000: —; 2002.08909::s003::approach::c000: —; 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000: —; 2004.04906::s000::abstract::c000: —; 2004.04906::s001::introduction::c000: —; 2004.04906::s005::training::c000: — | 0 |
| hierarchical_rrf | 0.714 | 63 | 0.286 | 2002.08909::s000::abstract::c000, 2004.04906::s005::training::c000 | 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000, 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000 | 2002.08909::s000::abstract::c000: 7; 2002.08909::s001::introduction::c000: —; 2002.08909::s003::approach::c000: —; 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000: —; 2004.04906::s000::abstract::c000: —; 2004.04906::s001::introduction::c000: —; 2004.04906::s005::training::c000: 5 | 3 |
| direct_rrf | 0.714 | 63 | 0.286 | 2002.08909::s000::abstract::c000, 2004.04906::s005::training::c000 | 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000, 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000 | 2002.08909::s000::abstract::c000: 10; 2002.08909::s001::introduction::c000: —; 2002.08909::s003::approach::c000: —; 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000: —; 2004.04906::s000::abstract::c000: —; 2004.04906::s001::introduction::c000: —; 2004.04906::s005::training::c000: 5 | 3 |

Subquery retrieving the most gold: **subquery_2** (3/7; 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000).
Fusion retaining the most gold: **hierarchical_rrf, direct_rrf** (2/7).
Best decomposed Recall@15 versus baseline: **0.286 vs 0.000** (improved).


## cross_108: Sparse learned retrievers on out-of-domain benchmarks: what do zero-shot evaluations reveal?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_108`; golden chunk count: **8**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | — | 0.000 |
| original | dense | 20 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s005::the-beir-benchmark::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s007::conclusion::c000 | 0.750 |
| subquery_1 | bm25 | 5 | — | 0.000 |
| subquery_1 | dense | 20 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s007::conclusion::c000 | 0.750 |
| subquery_2 | bm25 | 5 | — | 0.000 |
| subquery_2 | dense | 20 | 2104.08663::s005::the-beir-benchmark::c000 | 0.125 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | — | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s007::conclusion::c000 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s007::conclusion::c000 | 0.750 |
| subquery_2 | — | 2104.08663::s005::the-beir-benchmark::c000 | 2104.08663::s005::the-beir-benchmark::c000 | 0.125 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 1 | — | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s007::conclusion::c000 | 2104.08663::s005::the-beir-benchmark::c000 |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.750 (original; 24 unique candidates) to 0.875 (decomposed; 46 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.750 | 24 | 0.375 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000 | 2104.08663::s005::the-beir-benchmark::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s006::experimental-setting-and-results::c000, 2107.05720::s007::conclusion::c000 | 2104.08663::s000::abstract::c000: 14; 2104.08663::s001::introduction::c000: 15; 2104.08663::s005::the-beir-benchmark::c000: —; 2104.08663::s010::results-and-analysis::c000: 12; 2104.08663::s010::results-and-analysis::c001: —; 2107.05720::s001::introduction::c000: —; 2107.05720::s006::experimental-setting-and-results::c000: —; 2107.05720::s007::conclusion::c000: — | 3 |
| hierarchical_rrf | 0.875 | 46 | 0.125 | 2107.05720::s007::conclusion::c000 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s005::the-beir-benchmark::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s006::experimental-setting-and-results::c000 | 2104.08663::s000::abstract::c000: —; 2104.08663::s001::introduction::c000: —; 2104.08663::s005::the-beir-benchmark::c000: —; 2104.08663::s010::results-and-analysis::c000: —; 2104.08663::s010::results-and-analysis::c001: —; 2107.05720::s001::introduction::c000: —; 2107.05720::s006::experimental-setting-and-results::c000: —; 2107.05720::s007::conclusion::c000: 13 | 6 |
| direct_rrf | 0.875 | 46 | 0.125 | 2107.05720::s007::conclusion::c000 | 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s005::the-beir-benchmark::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s006::experimental-setting-and-results::c000 | 2104.08663::s000::abstract::c000: —; 2104.08663::s001::introduction::c000: —; 2104.08663::s005::the-beir-benchmark::c000: —; 2104.08663::s010::results-and-analysis::c000: —; 2104.08663::s010::results-and-analysis::c001: —; 2107.05720::s001::introduction::c000: —; 2107.05720::s006::experimental-setting-and-results::c000: —; 2107.05720::s007::conclusion::c000: 12 | 6 |

Subquery retrieving the most gold: **subquery_1** (6/8; 2104.08663::s000::abstract::c000, 2104.08663::s001::introduction::c000, 2104.08663::s010::results-and-analysis::c000, 2104.08663::s010::results-and-analysis::c001, 2107.05720::s001::introduction::c000, 2107.05720::s007::conclusion::c000).
Fusion retaining the most gold: **original_baseline** (3/8).
Best decomposed Recall@15 versus baseline: **0.125 vs 0.375** (lower).


## cross_006: Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?

Dataset: `golden_cross_paper_v3.jsonl`; query identifier: `cross_006`; golden chunk count: **5**.

### Raw list evidence

| Query/list | Retriever | Results | Golden found | Candidate Recall |
|---|---|---:|---|---:|
| original | bm25 | 5 | — | 0.000 |
| original | dense | 20 | 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | 0.200 |
| subquery_1 | bm25 | 5 | — | 0.000 |
| subquery_1 | dense | 20 | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | 0.400 |
| subquery_2 | bm25 | 5 | 2401.15884::s008::action-trigger::c000 | 0.200 |
| subquery_2 | dense | 20 | 2401.15884::s007::retrieval-evaluator::c000 | 0.200 |
| subquery_3 | bm25 | 5 | — | 0.000 |
| subquery_3 | dense | 20 | — | 0.000 |

Subquery golden coverage and overlap:

| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |
|---|---|---|---|---:|
| subquery_1 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | 0.400 |
| subquery_2 | 2401.15884::s008::action-trigger::c000 | 2401.15884::s007::retrieval-evaluator::c000 | 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000 | 0.400 |
| subquery_3 | — | — | — | 0.000 |

| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |
|---|---:|---|---|---|
| subquery_1 / subquery_2 | 8 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000 |
| subquery_1 / subquery_3 | 4 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000 | — |
| subquery_2 / subquery_3 | 7 | — | 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000 | — |

Decomposition adds complementary golden evidence across subqueries: **yes**.
Combined decomposed candidate Recall changes from 0.200 (original; 22 unique candidates) to 0.800 (decomposed; 52 unique candidates).

### Fusion results

| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |
|---|---:|---:|---:|---|---|---|---:|
| original_baseline | 0.200 | 22 | 0.000 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000, 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000, 2401.15884::s010::web-search::c000 | 2310.11511::s001::introduction::c000: —; 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000: —; 2401.15884::s007::retrieval-evaluator::c000: —; 2401.15884::s008::action-trigger::c000: —; 2401.15884::s010::web-search::c000: — | 1 |
| hierarchical_rrf | 0.800 | 52 | 0.000 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000, 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000, 2401.15884::s010::web-search::c000 | 2310.11511::s001::introduction::c000: —; 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000: —; 2401.15884::s007::retrieval-evaluator::c000: —; 2401.15884::s008::action-trigger::c000: —; 2401.15884::s010::web-search::c000: — | 4 |
| direct_rrf | 0.800 | 52 | 0.000 | — | 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000, 2401.15884::s007::retrieval-evaluator::c000, 2401.15884::s008::action-trigger::c000, 2401.15884::s010::web-search::c000 | 2310.11511::s001::introduction::c000: —; 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000: —; 2401.15884::s007::retrieval-evaluator::c000: —; 2401.15884::s008::action-trigger::c000: —; 2401.15884::s010::web-search::c000: — | 4 |

Subquery retrieving the most gold: **subquery_1** (2/5; 2310.11511::s001::introduction::c000, 2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000).
Fusion retaining the most gold: **original_baseline, hierarchical_rrf, direct_rrf** (0/5).
Best decomposed Recall@15 versus baseline: **0.000 vs 0.000** (equal).


## Interpretation limits

Recall is calculated against all golden chunk IDs in the exact matching v3 record for each query. Results describe retrieval and evidence coverage; they do not establish precision, answer quality, or faithfulness.
