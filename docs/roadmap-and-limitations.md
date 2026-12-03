# Roadmap and limitations

## Current limitations

- The project lacks a broadly validated, independently reviewed gold dataset for the active corpus. v3 labels were provided and have not all been independently audited.
- Some gold chunk mappings need manual review; these queries are not eligible for chunk-level metrics.
- Visual-region labels are sparse, and unknown visual requirements must not be treated as no visual evidence.
- There is no validated answer-quality or answer-faithfulness evaluator. Citation ID validation does not verify semantic support.
- Chunk records do not preserve source sentence IDs or offsets, so sentence-level provenance cannot be claimed.
- Current Qdrant dense vectors are float32; Qdrant quantization and actual collection-storage comparison remain unmeasured.
- General concurrency/load-test results and normalized cost measurements are not established.
- Automatic query routing is not implemented; current modes are selected explicitly. The removed prototype was a query-only keyword heuristic (“diagram,” “chart,” “table” wording), not a learned model. It missed implicit visual questions and was not measured for routing accuracy. Qwen3-Embedding-8B, BM25, BAAI/bge-reranker-v2-m3, and SauerkrautLM-ColQwen3-1.7b-Turbo are retrieval components, while Qwen3-VL-2B-Instruct is an answer model; none is a router.
- Historical embedding rankings need a current, aligned rerun.

## Roadmap

1. Audit and improve gold question/evidence labels; maintain stable dataset versions and report eligibility counts.
2. Run controlled dense, BM25, hybrid, and reranking ablations with fixed candidate budgets and current labels.
3. Benchmark visual retrieval on reviewed visual evidence and compare text-only, visual-only, and fused retrieval.
4. Add an actual Qdrant quantization comparison with an unquantized baseline and server-reported storage.
5. Add concurrency and load tests with documented hardware, warmup, throughput, and latency percentiles.
6. Investigate a corpus-aware router that uses available paper text and visual evidence to choose text, visual, or both. Compare it with explicit text-only, visual-only, and fused baselines; report routing accuracy, downstream evidence retrieval, and decision/query-time cost. Query rewriting may be evaluated as a separate factor.
7. Extend evaluation to generated answer quality and faithfulness only with suitable reviewed references and support labels.

ColPali-family retrieval is already present as an optional experimental path; further validation and comparison remain roadmap work.
