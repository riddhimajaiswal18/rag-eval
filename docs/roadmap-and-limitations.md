# Roadmap and limitations

## Current limitations

- The active v3 gold dataset and its evidence mappings have been verified (398 total queries: 122 single-paper, 276 cross-paper; 394 with reviewed nonempty chunk labels). Keep the verified dataset version fixed when comparing systems.
- Visual-region labels cover only the queries that require visual evidence; unknown visual requirements must not be treated as “no visual evidence.”
- `scripts/rag_query.py` streams cited LLM answers by default, but there is no validated answer-quality or answer-faithfulness evaluator. Citation ID validation does not verify semantic support.
- The default reranker (`BAAI/bge-reranker-v2-m3`, 2,048-token query/chunk pair budget, float16, batch size 1) is a memory-conscious configuration for 6 GB VRAM; full-corpus reranker ablations against a no-reranker baseline remain planned.
- Saved benchmark reports are tied to exact dataset hashes, corpus versions, and settings; treat them as run-specific artifacts rather than universal rankings.
- Chunk records do not preserve source sentence IDs or offsets, so sentence-level provenance cannot be claimed.
- Current section/block and tokenizer-aware chunking does not guarantee semantic completeness; related content such as an equation and its explanation can land in separate chunks.
- Hierarchical chunking is not implemented or evaluated. Current chunks are built within flat sections; there is no parent-child chunk index or coarse-to-fine retrieval path.
- Current Qdrant dense vectors are float32; Qdrant quantization and actual collection-storage comparison remain unmeasured. Planned work will sweep compression levels and compare candidate retrieval with the same cross-encoder reranking applied, keeping candidate depth and reranker settings fixed; reranking cannot recover missed candidates. See [experiment 04](experiments/04-qdrant-quantization.md).
- General concurrency/load-test results and normalized cost measurements are not established.
- Automatic query routing is not implemented; current modes are selected explicitly. The removed prototype was a query-only keyword heuristic (“diagram,” “chart,” “table” wording), not a learned model. It missed implicit visual questions and was not measured for routing accuracy. Qwen3-Embedding-8B, BM25, BAAI/bge-reranker-v2-m3, and SauerkrautLM-ColQwen3-1.7b-Turbo are retrieval components, while Qwen3-VL-2B-Instruct is an answer model; none is a router.
- Historical embedding rankings need a current, aligned rerun.

## Roadmap

1. Maintain the verified gold question/evidence labels, stable dataset versions, and reported eligibility counts.
2. **Future scope: chunking strategy evaluation, including hierarchical chunking.** Compare fixed-size, recursive character/text, sentence-based, section-aware, semantic, and hierarchical parent-child chunking under controlled corpus, query, embedding, and retrieval settings. For hierarchical chunking, evaluate coarse-to-fine retrieval (locate a relevant parent section or larger passage, then retrieve its child chunks) against the current flat section-aware baseline. Also vary chunk sizes and overlap configurations, and compare model-specific chunking configurations with a shared configuration. Test whether the best chunking strategy differs for Yuan, E5-Mistral, and Qwen3. Measure retrieval quality alongside chunk counts, embedding/index storage, and relevant preprocessing/embedding costs; these are planned experiments, not current capabilities or results.
3. Run controlled dense, BM25, hybrid, and reranking ablations with fixed candidate budgets and current labels.
4. Benchmark visual retrieval on reviewed visual evidence and compare text-only, visual-only, and fused retrieval.
5. Sweep Qdrant quantization levels against an unquantized baseline, record server-reported storage, and measure candidate and post-reranking quality/latency under fixed retrieval and reranking settings.
6. Add concurrency and load tests with documented hardware, warmup, throughput, and latency percentiles.
7. Investigate a corpus-aware router that uses available paper text and visual evidence to choose text, visual, or both. Compare it with explicit text-only, visual-only, and fused baselines; report routing accuracy, downstream evidence retrieval, and decision/query-time cost. Query rewriting may be evaluated as a separate factor.
8. Extend evaluation to generated answer quality and faithfulness only with suitable reviewed references and support labels.

ColPali-family retrieval is already present as an optional experimental path; further validation and comparison remain roadmap work.
