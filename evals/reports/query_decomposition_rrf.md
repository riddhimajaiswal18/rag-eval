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


## Interpretation limits

Recall is calculated against all golden chunk IDs in the exact matching v3 record for each query. Results describe retrieval and evidence coverage; they do not establish precision, answer quality, or faithfulness.
