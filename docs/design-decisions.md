# Design decisions

This page records current choices and their trade-offs. It does not claim that each choice is optimal.

| Choice | Rationale | Trade-off / boundary |
|---|---|---|
| GROBID TEI for structured parsing, with extracted-text fallback | Parsing TEI XML exposes sections, headings, and structured table/figure context before chunking, which can be lost in plain text. | Requires a reachable GROBID service when TEI is not cached. The fallback has less structure. |
| Shared tokenizer-aware chunking | Native Yuan, E5-Mistral, and Qwen3 tokenizers measure each candidate chunk; the maximum count enforces a common chunk-size budget and accounts for tokenizer-specific differences. | A shared budget does not make chunks semantically complete. An equation and its explanation can be split. The current splitter does not preserve sentence IDs or offsets and is not a language-aware sentence parser. Alternative strategies remain unevaluated. |
| Flat section-aware chunks as the current baseline | Keeps each chunk associated with its source document and section while using one shared token budget. | Hierarchical parent-child chunking and coarse-to-fine retrieval are not implemented; they remain planned alternatives to evaluate against this baseline. |
| Qdrant for vector storage and text BM25 | One service supports dense vector search and a text payload index for BM25-style search. | BM25 uses the text-query API, not uploaded sparse embeddings. Native text queries require Qdrant server and Python client v1.20 or newer. |
| Dense vectors stored as float32 | Preserves the current baseline and avoids silently changing retrieval behavior. | Storage reduction from Qdrant quantization has not been measured; Qdrant quantization is not currently configured. A planned sweep will compare quantization levels before and after the fixed cross-encoder reranker to measure the memory/quality trade-off. The reranker can reorder retrieved text candidates but cannot recover candidates lost during quantized retrieval. |
| Cross-encoder reranking for text modes | Reranks candidates consistently after dense, BM25, hybrid, or ColBERT candidate retrieval. | Adds query-time compute and latency. Comparisons must use the same reranking policy and candidate budget. |
| Separate collections for optional ColBERT and visual indexes | Keeps the established dense/BM25 collection compatible and allows each path to be evaluated independently. | Additional indexing, storage, model, and configuration costs. |
| Explicit text/visual/both selection; RRF for combined results | Enables controlled isolated and combined retrieval. | Automatic corpus-aware routing is not implemented; the initial query-only keyword heuristic was removed after it missed implicit visual questions. |
| Retrieval evaluation separated from answer evaluation | Evidence retrieval can be evaluated without generator variability and cost. | Retrieval success alone does not show answer correctness or faithfulness. |

## Rejected or deferred choices

- **Assuming a universal best embedding model:** public or historical rankings do not guarantee performance on this corpus and query set.
- **Treating the optional int8 archive as Qdrant quantization:** it is only an exported archive; retrieval continues to use float32 Qdrant vectors.
- **Claiming sentence-level provenance:** chunk output has no source sentence IDs or offsets.
- **Treating retrieval models as a router:** Qwen3-Embedding-8B encodes text queries, BM25 searches indexed text, BAAI/bge-reranker-v2-m3 reranks text candidates, and SauerkrautLM-ColQwen3-1.7b-Turbo retrieves visual regions. These are retrieval components, not a model trained or evaluated to choose a modality. Qwen3-VL-2B-Instruct is an answer-generation option, not a routing model.

## Routing experiment and pivot

The initial routing attempt was a query-only keyword heuristic. Phrases such as “show the diagram,” “display the chart,” or “show the table” selected visual retrieval; other wording selected text retrieval. It was removed because visual dependence is not reliably expressed in the query: a question can ask about values, arrows, or relationships without saying “chart,” “diagram,” or “table.” No learned routing model was tried, and the heuristic has no measured routing-accuracy result.

The current interface therefore makes the route explicit (`text`, `visual`, or `both`); combined retrieval uses reciprocal-rank fusion. The planned direction is corpus-aware routing that can consult what evidence is available in the paper's text and visual regions before selecting a path. This is future work, not an implemented or measured capability. The router should be evaluated for route accuracy, downstream evidence retrieval, and the latency and retrieval cost of its decision and selected path.

Implementation details may evolve; preserve collection/version and cache compatibility when changing IDs, chunking, or embedding configuration.
