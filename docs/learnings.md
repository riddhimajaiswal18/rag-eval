# Learnings

These notes distinguish observations from conclusions that still need testing.

- **Historical embedding comparison:** Qwen led evidence recall while Yuan was faster in the saved v2 run. Because the run predates current chunk IDs, it needs reproduction before guiding a current model choice.
- **Text and visual retrieval need separate evidence labels:** multimodal comparisons are only meaningful for queries with known visual evidence; unknown visual labels cannot be counted as text-only cases.
- **Query-only routing was tried and removed:** a keyword heuristic used phrases such as “show the diagram,” “display the chart,” and “show the table” to select visual retrieval. It missed implicit visual questions, and no routing-accuracy benchmark was run. No learned routing model was used. Qwen3-Embedding-8B and BM25 retrieve text, BAAI/bge-reranker-v2-m3 reranks text candidates, SauerkrautLM-ColQwen3-1.7b-Turbo retrieves visual regions, and Qwen3-VL-2B-Instruct can generate an answer; these are not modality routers. The next direction is corpus-aware routing that can inspect available text and visual evidence before choosing a path.
- **Model loading affects interactive latency:** a persistent server can reuse model instances across queries; first-use load time and steady-state query time should be reported separately.
- **Resume behavior is stage-specific:** embedding and retrieval evaluators checkpoint, but interrupted chunking may require rerunning a paper's chunking stage.
- **Vector quantization has several distinct meanings:** 4-bit model loading, an int8 cache archive, and Qdrant's vector quantization are separate mechanisms. Only the first two are currently present in these paths.

## Reranker input bug and current mitigation

The previous default, `cross-encoder/ms-marco-MiniLM-L-6-v2`, supports at most 512 tokens for the combined query and chunk. Since chunks can be as large as 1,900 tokens, the reranker could score a truncated view of a chunk. The current default is `BAAI/bge-reranker-v2-m3`, whose configuration supports up to 8,194 positions; the pipeline currently caps each pair at 2,048 tokens. The pair budget includes the query and special tokens, so unusually long queries or tokenizer differences can still cause truncation. [BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [BGE model configuration](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/config.json)

For the 6 GB RTX 3050 target, reranking defaults to float16 and batch size 1 to reduce peak memory. A previous BGE run did not complete in the then-current environment, so this configuration still needs a live retrieval/evaluation run. Keep MiniLM available with `--reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-max-length 512` for a controlled baseline; compare both on the same corpus version, query set, candidate pool, and K. The previous MiniLM report predates the current precision setting, so rerun both models under the current configuration for a direct comparison.

These are practical observations from implementation and recorded runs, not universal RAG rules.
