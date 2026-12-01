# Learnings

These notes distinguish observations from conclusions that still need testing.

- **Historical embedding comparison:** Qwen led evidence recall while Yuan was faster in the saved v2 run. Because the run predates current chunk IDs, it needs reproduction before guiding a current model choice.
- **Text and visual retrieval need separate evidence labels:** multimodal comparisons are only meaningful for queries with known visual evidence; unknown visual labels cannot be counted as text-only cases.
- **Query wording is a weak visual router:** asking for a “diagram” or “table” misses implicit visual questions. Corpus-aware routing remains future work.
- **Model loading affects interactive latency:** a persistent server can reuse model instances across queries; first-use load time and steady-state query time should be reported separately.
- **Resume behavior is stage-specific:** embedding and retrieval evaluators checkpoint, but interrupted chunking may require rerunning a paper's chunking stage.
- **Vector quantization has several distinct meanings:** 4-bit model loading, an int8 cache archive, and Qdrant's vector quantization are separate mechanisms. Only the first two are currently present in these paths.

These are practical observations from implementation and recorded runs, not universal RAG rules.
