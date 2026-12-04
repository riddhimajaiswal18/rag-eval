# Reader passage retrieval decomposition

Query: Why does the reader keep improving as more passages are retrieved?

Retrieval only: raw BM25@5 and dense@20; no LLM, answer generation, reranking, or precision calculation.

## Raw retrieval

| Query | Retriever | Results | Unique chunks | Golden chunks (candidate Recall) |
|---|---:|---:|---:|---|
| original | bm25 | 5 | 5 | none (0.000) |
| original | dense | 20 | 20 | 2007.01282::s000::abstract::c000 (0.333) |
| subquery_1 | bm25 | 5 | 5 | 2007.01282::s001::introduction::c000 (0.333) |
| subquery_1 | dense | 20 | 20 | 2007.01282::s000::abstract::c000 (0.333) |
| subquery_2 | bm25 | 5 | 5 | none (0.000) |
| subquery_2 | dense | 20 | 20 | 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000 (0.667) |
| subquery_3 | bm25 | 5 | 5 | none (0.000) |
| subquery_3 | dense | 20 | 20 | 2007.01282::s000::abstract::c000 (0.333) |

Unique candidates across all six subquery lists: **47**.
Subquery golden-hit counts (union of BM25 and dense): `{"subquery_1": 2, "subquery_2": 2, "subquery_3": 1}`. Subqueries 1 and 2 tie for the most golden chunks (2 each).

## Subquery overlap

| Pair | Shared candidate chunks |
|---|---:|
| subquery_1-subquery_2 | 11 |
| subquery_1-subquery_3 | 10 |
| subquery_2-subquery_3 | 8 |

Subqueries provide complementary golden evidence: **no**. Subqueries 1 and 2 retrieve the same two golden IDs; subquery 3 retrieves only a subset.

## RRF evaluation

RRF uses k=15; each strategy returns 15 unique chunks. Golden rank `—` means absent.

| Strategy | Candidate unique | Found | Missed | Recall@15 | Golden final ranks | Lost after fusion |
|---|---:|---:|---|---:|---|---|
| original_baseline | 21 | 0/3 | 3 | 0.000 | 2007.01282::s000::abstract::c000: —; 2007.01282::s001::introduction::c000: —; 2007.01282::s005::experiments::c000: — | 1 |
| hierarchical_rrf | 47 | 2/3 | 1 | 0.667 | 2007.01282::s000::abstract::c000: 9; 2007.01282::s001::introduction::c000: 5; 2007.01282::s005::experiments::c000: — | 0 |
| direct_rrf | 47 | 2/3 | 1 | 0.667 | 2007.01282::s000::abstract::c000: 5; 2007.01282::s001::introduction::c000: 14; 2007.01282::s005::experiments::c000: — | 0 |

Strategy retaining the most golden chunks: **hierarchical_rrf, direct_rrf** (2/3).

Candidate retrieval may contain repeated chunk IDs across lists; raw occurrences and their ranks/scores are retained in the JSON report. No precision or answer-quality claim is made.
