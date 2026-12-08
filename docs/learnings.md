# Learnings

These notes distinguish observations from conclusions that still need testing.

- **Historical embedding comparison:** Qwen led evidence recall while Yuan was faster in the saved v2 run. Because the run predates current chunk IDs, it needs reproduction before guiding a current model choice.
- **Text and visual retrieval need separate evidence labels:** multimodal comparisons are only meaningful for queries with known visual evidence; unknown visual labels cannot be counted as text-only cases.
- **High chunk recall can reflect how the dataset is written:** In my own evaluation, chunk recall was high, but inspecting the questions and labels showed that the dataset contributed to the result. Some questions explicitly ask for a visual artifact, such as “find the flow chart which shows X” or “what does Table 4.3 say?”, making the target evidence unusually direct. This matters for my ColPali work as well: the dataset is synthetic with manual edits, so I try to add ambiguity and irrelevant context to make retrieval harder and reduce the risk that synthetic examples overstate performance. These changes do not make the set representative of real user queries; high recall should be interpreted alongside dataset provenance and query difficulty, and tested on independently written or real queries before making broader claims.
- **Model loading affects interactive latency:** a persistent server can reuse model instances across queries; first-use load time and steady-state query time should be reported separately.
- **Resume behavior is stage-specific:** embedding and retrieval evaluators checkpoint, but interrupted chunking may require rerunning a paper's chunking stage.
- **Vector quantization has several distinct meanings:** 4-bit model loading, an int8 cache archive, and Qdrant's vector quantization are separate mechanisms. Only the first two are currently present in these paths.

## Query routing: what was tried and why it changed

An initial query-only keyword heuristic tried to send queries containing phrases such as “show the diagram,” “display the chart,” or “show the table” to visual retrieval, and other queries to text retrieval. It was removed because wording is a weak signal: questions can depend on arrows, spatial relations, or plotted values without naming a visual. No learned routing/classification model was used. The retrieval models are separate: Qwen3-Embedding-8B encodes text queries, BM25 searches indexed text, BAAI/bge-reranker-v2-m3 reranks text candidates, and SauerkrautLM-ColQwen3-1.7b-Turbo retrieves visual regions. Qwen3-VL-2B-Instruct is an optional answer-generation model, not a router. The pivot is to investigate corpus-aware routing that can use the available text and visual evidence for a paper; that is future work and has not been evaluated yet. See [design decisions](design-decisions.md) and [evaluation methodology](evaluation-methodology.md).

## Findings and status

- A historical embedding comparison found higher recall for Qwen3-Embedding-8B and faster encoding/querying for Yuan on that run; it predates current section-qualified chunk IDs. See [experiment 01](experiments/01-embedding-model-comparison.md).
- Hybrid retrieval, reranking, and visual retrieval need to be compared on the same current evidence labels and settings before drawing general conclusions.
- Current Qdrant vectors are float32. The optional int8 archive is a cache export diagnostic, not a quantized Qdrant index.
- The available generation path does not establish answer faithfulness. Visual evidence labels apply to the queries requiring visual evidence.

## Reranker input bug and current mitigation

The previous default, `cross-encoder/ms-marco-MiniLM-L-6-v2`, supports at most 512 tokens for the combined query and chunk. Since chunks can be as large as 1,900 tokens, the reranker could score a truncated view of a chunk. The current default is `BAAI/bge-reranker-v2-m3`, whose configuration supports up to 8,194 positions; the pipeline currently caps each pair at 2,048 tokens. The pair budget includes the query and special tokens, so unusually long queries or tokenizer differences can still cause truncation. [BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [BGE model configuration](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/config.json)

For the 6 GB RTX 3050 target, reranking defaults to float16 and batch size 1 to reduce peak memory. A previous BGE run did not complete in the then-current environment, so this configuration still needs a live retrieval/evaluation run. Keep MiniLM available with `--reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-max-length 512` for a controlled baseline; compare both on the same corpus version, query set, candidate pool, and K. The previous MiniLM report predates the current precision setting, so rerun both models under the current configuration for a direct comparison.

These are practical observations from implementation and recorded runs, not universal RAG rules.
