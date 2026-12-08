# Query Decomposition + RRF Reports

These reports compare raw BM25@5 and dense@20 retrieval for each original query and its three manually specified subqueries. They then compare the original-query baseline with hierarchical RRF and direct RRF, using `k=15` and a final budget of 15 unique chunks.

## Precision limitation

Precision is not reported in these historical reports. The active v3 gold questions and evidence mappings have been verified; the reports calculate candidate Recall and Recall@15 against every golden chunk ID associated with each exact query. No answer quality or faithfulness claim is made.

## Files

- [`single_033.json`](single_033.json): contrastive pre-training; `golden_single_paper_v3.jsonl`.
- [`single_061.json`](single_061.json): graph index; `golden_single_paper_v3.jsonl`.
- [`cross_001.json`](cross_001.json): generative readers; `golden_cross_paper_v3.jsonl`.
- [`cross_009.json`](cross_009.json): training versus black box; `golden_cross_paper_v3.jsonl`.
- [Combined Markdown summary](../query_decomposition_rrf.md): per-query retrieval, candidate coverage, fusion and Recall@15 findings.

Each JSON report records the source dataset filename, query identifier, actual golden chunk count, every raw result occurrence, and the RRF contributions and total scores. Golden labels are copied from the matching v3 records without modification.

## Reproduce

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -u evals\experiments\query_decomposition_rrf.py
```

The run uses the existing embedding cache and Qdrant collection. It does not modify the golden datasets, corpus, embeddings, or index. It requires the configured Qdrant endpoint and the existing query-embedding environment.
