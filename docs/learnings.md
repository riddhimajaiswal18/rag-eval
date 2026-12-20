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
- Initial multimodal v3 (`evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json`), figure-only (`golden_visual_required_v1.json`), formula/table (`colpali_formulas_v1.json`), and Verified Dev-44 reranking (`decomposed_retrieval_qc44_reranked/summary.md`) runs have been recorded, while full-corpus equal-budget dense vs. BM25 vs. hybrid and reranker vs. no-reranker ablations still need controlled comparison on the same fixed labels and settings before drawing general conclusions.
- Current Qdrant vectors are float32. The optional int8 archive is a cache export diagnostic, not a quantized Qdrant index.
- The available generation path does not establish answer faithfulness. Visual evidence labels apply to the queries requiring visual evidence.

## Reranker input bug and current mitigation

The previous default, `cross-encoder/ms-marco-MiniLM-L-6-v2`, supports at most 512 tokens for the combined query and chunk. Since chunks can be as large as 1,900 tokens, the reranker could score a truncated view of a chunk. The current default is `BAAI/bge-reranker-v2-m3`, whose configuration supports up to 8,194 positions; the pipeline currently caps each pair at 2,048 tokens. The pair budget includes the query and special tokens, so unusually long queries or tokenizer differences can still cause truncation. [BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [BGE model configuration](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/config.json)

For the 6 GB RTX 3050 target, reranking defaults to float16 and batch size 1 to reduce peak memory. While an earlier BGE attempt exited during inference before those mitigations, `BAAI/bge-reranker-v2-m3` (`2048` max pair tokens, `float16`, `batch_size=1`) has since completed both the 398-query live multimodal v3 evaluation (`evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json`) and the 44-query Verified Dev-44 fixed-candidate-pool reranking run (`0.325 → 0.416` MRR@25, `0.356 → 0.426` nDCG@25 in `evals/reports/decomposed_retrieval_qc44_reranked/summary.md`). Keep MiniLM available with `--reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-max-length 512` for a controlled full-corpus baseline; the saved `evals/reports/reranker_minilm.json` run (`n = 276` cross-paper queries, `K=5`, `candidate_limit=100`) predates the current float16 setting and still needs a matched full-corpus BGE-M3 and no-reranker rerun under identical settings.

These are practical observations from implementation and recorded runs, not universal RAG rules.
