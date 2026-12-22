# Architecture

## Data flow

```mermaid
flowchart LR
  PDF[arXiv PDFs] --> TEI[GROBID TEI XML, default]
  PDF -. --source extracted-text .-> EX[pypdf extracted text]
  TEI --> CH[Baseline 1900/100 or Recursive GROBID 633/75 chunks]
  EX -.-> CH
  CH --> EM[Qwen embeddings and cache]
  EM --> Q[Qdrant text collection]
  Q --> RET[Dense / BM25 / hybrid / optional ColBERT]
  RET --> RR[Cross-encoder reranker]
  RR --> EV[Retrieved evidence]
  EV --> EVAL[Retrieval evaluation]
  EV --> GEN[Quote-verified answer generation, emitted after validation]
  PDF --> VR[Optional visual-region crops]
  VR --> VE[ColQwen3 visual vectors]
  VE --> VQ[Separate Qdrant visual collection]
  VQ --> FUSE[Optional RRF with text results]
  RR --> FUSE
  FUSE --> GEN
  QX[Optional query decomposition] -. opt-in .-> RET
```

## Pipeline stages

1. **Acquire:** `download_corpus/download_pdfs.py` downloads the configured arXiv PDFs, extracts text, and writes per-paper records. PDFs and records are source inputs for later stages.
2. **Extract structure:** `preprocessing/chunking.py` can parse GROBID's TEI XML or use extracted text. In the TEI path, XML structure exposes sections, headings, paragraphs (`<p>`/`<s>`), formulas, figures, tables (`<row>`), and `<back><div type="annex">` appendices before chunking, rather than treating the full paper as undifferentiated text. All 64 corpus TEI files are cached in `preprocessing/data/grobid_tei/`; uncached GROBID mode requires a reachable service. The extracted-text fallback has less structural information and retains raw PDF line-wrap hyphenation and reference lists.
3. **Chunk:** `preprocessing/chunking.py` supports two GROBID strategies configured via `preprocessing/config.py`:
   - `--strategy baseline` (default, writing to `preprocessing/data/chunks/`): flat top-level `<abstract>` and `<body>` `<div>` sections with `CHUNK_SIZE_TOKENS = 1900` and `OVERLAP_TOKENS = 100`, preserving compatibility with the active v3 golden labels and embedding cache.
   - `--strategy recursive_grobid` (writing to `preprocessing/data/chunks_grobid_633_recursive/`): tag-aware recursive GROBID chunking with `EXPERIMENT_CHUNK_SIZE_TOKENS = 633`, `EXPERIMENT_OVERLAP_TOKENS = 75`, and `MIN_CHUNK_TOKENS = 120`. It attaches empty parent `<head>` `<div>`s as `Section: <breadcrumb>` prefixes, merges micro-subsections only within the same major section (`n="2.*"`), packs sibling XML blocks and recursively splits oversized `<p>` along native GROBID `<s>` tags (and `<table>` into multi-`<row>` groups with repeated caption/headers), applies `<= 75`-token `<s>` overlap strictly within a split `<div>` (`0` cross-section overlap), and recovers `<back><div type="annex">` appendices while still filtering `<listBibl>` and acknowledgements.

   In all modes, token counts are measured with the native tokenizers for Yuan, E5-Mistral, and Qwen3; the maximum of the three counts enforces one shared chunk-size budget (`<= MAX_SEQ_LENGTH = 2000`). Chunks do not include source sentence IDs or character offsets. Two-stage hierarchical parent-child indexing and coarse-to-fine retrieval remain planned for comparison, not yet implemented or measured; see [design decisions](design-decisions.md) and the [roadmap](roadmap-and-limitations.md).
4. **Embed:** `preprocessing/embeddings.py` maintains a resumable Qwen3-Embedding-8B cache. The model is loaded in 4-bit mode; saved vectors are float32. Document embeddings are L2-normalized when encoded (`normalize_embeddings=True`), and query embeddings use the same normalization. This gives vectors unit length, so their dot product equals cosine similarity; vector magnitude does not independently affect dense ranking. Qdrant defaults to cosine distance (`QDRANT_DISTANCE=Cosine`), which also compares vector direction rather than raw magnitude.
5. **Index:** `retrieval/qdrant_setup.py` validates cache alignment and uploads dense vectors and payloads (`vectors_config={"dense": ...}`) to Qdrant; no sparse-vector slot is created. A scored `text` payload index supports BM25 queries. Current dense vectors are unquantized float32. Direct execution of `qdrant_setup.py` (and `scripts/ingest_corpus.py`) requires `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION` in the process environment (`start.ps1` sets `QDRANT_COLLECTION=qwen3_embeddings` when unset).
6. **Retrieve and rerank:** `retrieval/search.py` supports `dense`, `bm25`, `hybrid`, and optional `colbert` retrieval; each mode reranks its candidates with a cross-encoder (`BAAI/bge-reranker-v2-m3`, 2,048 max pair tokens, float16, batch size 1 by default). Optional ColBERT (`colbert-ir/colbertv2.0` via FastEmbed `LateInteractionTextEmbedding`) writes 128-dimensional per-token vectors to a separate `<QDRANT_COLLECTION>_colbert` collection (`retrieval/colbert_index.py`, `MultiVectorComparator.MAX_SIM`), splitting long chunks into overlapping 900-character / 100-character windows and concatenating their token vectors before Qdrant `MAX_SIM` retrieval and BGE-M3 cross-encoder reranking. Optional visual retrieval (`retrieval/visual_search.py`) uses a separate collection (`colpali_visual_regions`) and MAX_SIM scoring.
7. **Retrieve, move models, fuse, and generate:** `scripts/rag_query.py` and `retrieval/multimodal_rag.py` select `text`, `visual`, or `both` (`both` fuses text and visual rankings with RRF, `constant=60`). `--decompose` splits the original question into 2–3 evidence-neutral subqueries via `evals/experiments/decomposed_retrieval_pipeline.py::decompose_with_chain` (unpacking `(subqueries, provider, model, validation_meta, fallbacks)`), retrieves each independently, and fuses subquery rankings within each modality. In `auto` mode (default), `DECOMPOSITION_PROVIDER` cascades **`OpenAI → NVIDIA → Gemini → local Qwen`** (`OPENAI_API_KEY` → `NVIDIA_API_KEY` → `GEMINI_API_KEY`/`GOOGLE_API_KEY` → local `Qwen/Qwen3-VL-2B-Instruct` on CUDA; reads `OPENAI_DECOMPOSITION_MODEL`, `NVIDIA_DECOMPOSITION_MODEL`, `GEMINI_DECOMPOSITION_MODEL`, and `LOCAL_DECOMPOSITION_MODEL`/`QUERY_DECOMPOSITION_LOCAL_MODEL`). Decomposition stays off by default.

   To manage limited GPU VRAM, the live path runs local models in stages and offloads them between stages: local decomposition uses CUDA, then its model is moved to CPU; dense/hybrid text query encoding uses CUDA, and the reranker is released from CUDA when it is resident there; after text retrieval, the encoder and reranker are moved to CPU; optional visual retrieval runs on its configured device and its encoder is then moved to CPU; local answer generation runs last and its model is moved to CPU after successful generation. The code uses `.to("cuda")` / `.to("cpu")` for model movement; `torch.cuda.empty_cache()` releases unused PyTorch allocator blocks after offloading, but does not free live model memory. This lowers simultaneous VRAM use at the cost of model loading and device-transfer latency. The local answer cleanup is best-effort and is not guaranteed if generation raises an exception. See [hardware and reproducibility](hardware-and-reproducibility.md) for model-loading details and limitations.

   The command generates an evidence-grounded answer by default via `generation/local_answer.py::LocalAnswerer`. In `auto` mode, `LocalAnswerer` cascades **`OpenAI → NVIDIA → Gemini → local Qwen`** (`Qwen/Qwen3-VL-2B-Instruct`), except when retrieved evidence includes local visual crop files and OpenAI is unavailable/unkeyed, in which case vision-capable Gemini is tried before text-only NVIDIA (explicit `provider="nvidia"` also appends Gemini as a fallback when a Gemini key is set). Generation requests mandatory JSON (`claims` with `source_id` and `exact_quote`, plus `answer` and `evidence_gap`), buffers the full model output without passing `on_token` during inference, drops claims whose `exact_quote` does not match retrieved text after whitespace normalization, rebuilds the final answer string by concatenating verified `claim [source_id]` items (discarding the model's free-form `answer` field), validates bracketed citation IDs, and emits the checked answer in one `on_token` callback / SSE `token` event after validation completes. `--retrieval-report` with `--query-id` loads saved ranked chunk IDs (`rrf_ranking_top30`) and hydrates their text from `preprocessing/data/chunks/`, skipping fresh Qdrant retrieval. `--no-generate` returns retrieved evidence without loading the answer model; `--no-stream` skips the callback/SSE transport and returns plain JSON. The lower-level `scripts/query.py` remains retrieval-only.
8. **Evaluate:** retrieval evaluators score paper/chunk/visual evidence according to eligible labels. They do not validate generated answer faithfulness.

### Query transformation experiments

Query decomposition and expansion began as evaluation experiments. The runtime `scripts/rag_query.py --decompose` option now makes selective decomposition available for interactive queries; it is opt-in and does not by itself validate answer quality. The experiment runners continue to compare retrieval evidence against fixed gold chunk labels:

- `evals/experiments/expanded_query_retrieval.py` runs supplied expanded queries through raw BM25 and dense retrieval.
- `evals/experiments/query_decomposition_rrf.py` and `evals/experiments/selective_query_decomposition.py` retrieve independently for each subquery and merge ranked lists with reciprocal-rank fusion (RRF). The selective runner reads its frozen query specification from `evals/experiments/selective_query_decomposition.json`.
- These runs report candidate coverage and fused chunk recall. They do not measure answer quality. The verified gold evidence IDs define relevance for chunk-level metrics, so retrieved chunks outside the gold set count as non-matches. Some comparisons vary both query wording and the number of retrieval lists, and should be read as diagnostics rather than controlled evidence that one strategy is better. See the [chunk retrieval experiment log](experiments/chunk-retrieval-investigations.md) and the [expanded-query vs. decomposition report](../evals/reports/expanded_vs_decomposition.md).

The separate [runtime decomposition evaluator](../evals/experiments/decomposed_retrieval_pipeline.py) submits only each original question to a decomposition model, retrieves for the resulting subqueries, and uses gold IDs for scoring. It is a fixed-dataset evaluation path; interactive decomposition is the opt-in `scripts/rag_query.py --decompose` feature described above. Neither path evaluates generated-answer faithfulness.

### Modality selection and routing history

The current query path takes an explicit `text`, `visual`, or `both` selection; it does not run an automatic router. An initial query-only keyword heuristic sent phrases such as “show the diagram,” “display the chart,” or “show the table” to visual retrieval. It was removed because it missed implicit visual questions whose wording does not name a chart or diagram. No learned routing model was used. Qwen3-Embedding-8B, BM25, and BAAI/bge-reranker-v2-m3 are text retrieval components; SauerkrautLM-ColQwen3-1.7b-Turbo is the visual retriever; Qwen3-VL-2B-Instruct is an optional answer model. None of these currently selects the modality. Corpus-aware routing based on available paper evidence is planned, but has not been implemented or evaluated.

## Main entry points

| Task | Entry point |
|---|---|
| PowerShell end-to-end orchestration / server / eval | `start.ps1` |
| Full text (+ optional visual / ColBERT) ingestion | `scripts/ingest_corpus.py` |
| Local corpus & chunk count summary | `scripts/corpus_status.py` |
| Optional archival int8 embedding cache export | `scripts/export_quantized_embeddings.py` |
| Query retrieval (JSON output) | `scripts/query.py` |
| RAG query with quote-verified answer generation | `scripts/rag_query.py` |
| Persistent loopback HTTP / SSE RAG server | `scripts/rag_server.py` |
| Golden text retrieval evaluation | `evals/evaluate_golden_retrieval.py` |
| Multimodal (`RAG_hybrid` / `ColPali` / RRF) evaluation | `evals/evaluate_multimodal_retrieval.py` |
| LLM-assisted golden evidence screening audit | `evals/audit_golden_evidence.py` |
| Visual region extraction/indexing | `scripts/extract_visual_regions.py`, `scripts/index_visual_regions.py` |
| ColBERT index | `scripts/index_colbert.py` |

See [design decisions](design-decisions.md) for rationale and [evaluation methodology](evaluation-methodology.md) for comparison controls.

## Retrieval component roles

The [retrieval component table](experiments/candidate-pool-cost-and-indexing.md#retrieval-and-reranking-components) distinguishes dense retrieval, BM25, weighted RRF and the optional BGE cross-encoder. The QC44 comparisons run without the cross-encoder measure fusion ranking only.

### Local answer JSON recovery

Local generation attempts up to three repairs after invalid structured output. If all attempts fail, complete claim objects from the JSON prefix may be retained when their source IDs and exact quotes match the retrieved evidence. These results are marked `partial_json` and may omit requested information. If no claims pass, the result is marked `invalid_json`. Quote matching does not establish that a claim follows semantically from the quote. The research-question runner retries `invalid_json` results on resume and preserves completed results.

The research runner supports `--answer-provider nvidia-first`. It tries NVIDIA, then configured OpenAI and Gemini providers, then local Qwen. After switching to Qwen it stays local for the remaining questions. Each output records the provider, model, and attempt statuses. Failed or partial outputs retain the last raw model text when available. `--reuse-checkpoints` copies matching decomposition, retrieval, and reranking checkpoints into a new output directory without reusing answers.

For text-only Qwen fallback in this mode, the runner labels evidence chunks and numbers their runtime text spans. Qwen returns a chunk label and span number with each claim. Python resolves these to the original chunk ID and verbatim span. This reduces copying in the generated JSON. The numbering is temporary and does not represent source-paper sentence IDs. A valid reference establishes text provenance, not semantic entailment. The output-token limit remains unchanged.

NVIDIA Bolt requests set `chat_template_kwargs.enable_thinking` to false to reduce reasoning overhead. This setting may reduce latency and can affect answer quality. The runner records it in the experiment manifest. Service-side delays can still cause timeouts.

The research runner also accepts `--answer-provider groq`. It uses Groq's chat completions endpoint with strict JSON schema and numbered text evidence references. Set `GROQ_API_KEY` and optionally `GROQ_GENERATION_MODEL` in the environment or `.env`. The default model is `openai/gpt-oss-120b`. Groq is opt-in and is not part of the automatic provider order. Free-plan token-rate limits may reject long prompts. The runner preserves the same retrieved chunks and records provider failures without silently shortening evidence.

With `--groq-batch`, an HTTP 413 response splits the evidence list in half recursively until each request fits. All chunks are processed in order. A final request synthesizes claims using their verified source references. The output records batch membership and claims. If synthesis fails, the runner retains the batch claims and marks the result `partial_synthesis`. HTTP 429 responses are retried up to three times when the provider supplies a numeric `Retry-After` of at most 60 seconds. Batching adds calls and may take longer due to token-rate limits. It changes the generation procedure and should be recorded in comparisons.

If Groq reports `json_validate_failed`, the runner retries in JSON-object mode, then plain-text mode. The application parses JSON and checks claim references against the retrieved text in every mode. GPT-OSS requests use low reasoning effort and hide reasoning in the response. Batch and synthesis records identify the response format used. Successful batches are checkpointed under `_checkpoints/groq_batches` and reused on resume when their inputs and configuration match.
