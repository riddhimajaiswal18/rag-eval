# Design decisions

This page records current choices and their trade-offs. It does not claim that each choice is optimal.

| Choice | Rationale | Trade-off / boundary |
|---|---|---|
| GROBID TEI for structured parsing, with extracted-text fallback | TEI provides sections, headings, and structured table/figure context that plain text can lose. | Requires a reachable GROBID service when TEI is not cached. The fallback has less structure. |
| Section-aware, tokenizer-aware chunking | Keeps chunks within the embedding models' actual tokenizer limits and associates text with section metadata. | Current chunks do not retain sentence IDs or offsets. The splitter is not a language-aware sentence parser. |
| Qdrant for vector storage and text BM25 | One service supports dense vector search and a text payload index for BM25-style search. | BM25 uses the text-query API, not uploaded sparse embeddings. Native text queries require Qdrant server and Python client v1.20 or newer. |
| Dense vectors stored as float32 | Preserves the current baseline and avoids silently changing retrieval behavior. | Storage reduction from Qdrant quantization has not been measured; Qdrant quantization is not currently configured. |
| Cross-encoder reranking for text modes | Reranks candidates consistently after dense, BM25, hybrid, or ColBERT candidate retrieval. | Adds query-time compute and latency. Comparisons must use the same reranking policy and candidate budget. |
| Separate collections for optional ColBERT and visual indexes | Keeps the established dense/BM25 collection compatible and allows each path to be evaluated independently. | Additional indexing, storage, model, and configuration costs. |
| Explicit text/visual/both selection; RRF for combined results | Enables controlled isolated and combined retrieval. | Automatic corpus-aware routing is not implemented; query-only visual-intent rules are not reliable routing. |
| Retrieval evaluation separated from answer evaluation | Evidence retrieval can be evaluated without generator variability and cost. | Retrieval success alone does not show answer correctness or faithfulness. |

## Rejected or deferred choices

- **Assuming a universal best embedding model:** public or historical rankings do not guarantee performance on this corpus and query set.
- **Treating the optional int8 archive as Qdrant quantization:** it is only an exported archive; retrieval continues to use float32 Qdrant vectors.
- **Claiming sentence-level provenance:** chunk output has no source sentence IDs or offsets.
- **Enabling automatic visual routing now:** the query-only heuristic can miss implicit visual questions, and corpus-aware routing has not been evaluated.

Implementation details may evolve; preserve collection/version and cache compatibility when changing IDs, chunking, or embedding configuration.
