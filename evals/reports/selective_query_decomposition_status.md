# Selective Query Decomposition Run Status

The structured decomposition specification contains seven queries and 21 subqueries, each with an expansion decision and reason. The runner matched the v3 records and label counts, then completed all per-subquery retrieval on the user's rerun.

## Latest run

The completed run wrote seven parseable per-query JSON reports and the combined [results summary](selective_query_decomposition.md). It used the existing embedding cache and Qdrant index; golden datasets and source data were not changed. The command exited with an error only after those reports were written, when the old runner tried to append a duplicate Test 7 section. The debugging log now preserves that first failed attempt as Test 7 and records the completed run as Test 8. The runner has been updated to append the next chronological test on future successful reruns.

## Earlier attempt

The initial attempt failed at the first BM25@5 request because the configured Qdrant hostname could not be resolved (`getaddrinfo failed`); the network-approved retry had the same DNS failure. The user's later run resolved connectivity and completed retrieval.

To rerun after future query-spec changes:

```powershell
.\.venv\Scripts\python.exe -u evals\experiments\selective_query_decomposition.py
```

The run uses the existing cache and index and writes per-query reports only after the full retrieval run completes. Golden datasets and source data were not changed.
