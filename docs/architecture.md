# Architecture

## Data flow

```mermaid
flowchart LR
  PDF[arXiv PDFs] --> EX[PDF text extraction]
  EX --> TEI[GROBID TEI, optional]
  TEI --> CH[Section-aware chunks]
  CH --> EM[Qwen embeddings and cache]
  EM --> Q[Qdrant text collection]
  Q --> RET[Dense / BM25 / hybrid]
  RET --> RR[Cross-encoder reranker]
  RR --> EV[Retrieved evidence]
  EV --> EVAL[Retrieval evaluation]
  EV --> GEN[Evidence-grounded answer generation, streamed in rag_query]
  PDF --> VR[Optional visual-region crops]
  VR --> VE[ColQwen3 visual vectors]
  VE --> VQ[Separate Qdrant visual collection]
  VQ --> FUSE[Optional RRF with text results]
  RR --> FUSE
  QX[Optional query decomposition] -. opt-in .-> RET
```

## Pipeline stages

1. **Acquire:** `download_corpus/download_pdfs.py` downloads the configured arXiv PDFs, extracts text, and writes per-paper records. PDFs and records are source inputs for later stages.
2. **Extract structure:** `preprocessing/chunking.py` can parse GROBID's TEI XML or use extracted text. In the TEI path, XML structure exposes sections, headings, paragraphs, figures, and tables before chunking, rather than treating the full paper as undifferentiated text. TEI is cached; uncached GROBID mode requires a reachable service. The extracted-text fallback has less structural information.
3. **Chunk:** chunks are built within flat sections and retain document and section metadata. Token counts are measured with the native tokenizers for Yuan, E5-Mistral, and Qwen3; the maximum of the three counts enforces one shared chunk-size budget, accounting for tokenizer-specific differences. This is intended to keep shared chunks within model input limits when comparing these embedding models. It does not guarantee semantic completeness: for example, an equation and its explanation may be separated, and current chunks do not include source sentence IDs or offsets. The current splitter is sentence/block-aware. Hierarchical parent-child chunking and coarse-to-fine retrieval are planned for comparison, but are not implemented or measured; see the [roadmap](roadmap-and-limitations.md).
4. **Embed:** `preprocessing/embeddings.py` maintains a resumable Qwen3-Embedding-8B cache. The model is loaded in 4-bit mode; saved vectors are float32. Document embeddings are L2-normalized when encoded (`normalize_embeddings=True`), and query embeddings use the same normalization. This gives vectors unit length, so their dot product equals cosine similarity; vector magnitude does not independently affect dense ranking. Qdrant defaults to cosine distance (`QDRANT_DISTANCE=Cosine`), which also compares vector direction rather than raw magnitude.
5. **Index:** `retrieval/qdrant_setup.py` validates cache alignment and uploads dense vectors and payloads to Qdrant. A text payload index supports BM25 queries. Current dense vectors are unquantized float32.
6. **Retrieve and rerank:** `retrieval/search.py` supports dense, BM25, and hybrid retrieval; each mode reranks its candidates with a cross-encoder. Optional ColBERT uses its own collection. Optional visual retrieval uses a separate collection and MAX_SIM scoring.
7. **Retrieve, move models, fuse, and generate:** `scripts/rag_query.py` can select text, visual, or both; the both mode fuses text and visual rankings with reciprocal-rank fusion (RRF). `--decompose` optionally splits the original question into 2–3 evidence-neutral subqueries, retrieves each independently, and fuses the subquery rankings within each modality. The answer model receives the original question with the resulting evidence. `DECOMPOSITION_PROVIDER=auto` uses NVIDIA when `NVIDIA_API_KEY` is set, otherwise the cached local Qwen model; `--decomposition-provider` can select either explicitly. Use `NVIDIA_DECOMPOSITION_MODEL` or `LOCAL_DECOMPOSITION_MODEL` to configure the model, or override it with `--decomposition-model`. Local decomposition requires CUDA and model weights already cached. Decomposition stays off by default.

   To manage limited GPU VRAM, the live path runs local models in stages and offloads them between stages: local decomposition uses CUDA, then its model is moved to CPU; dense/hybrid text query encoding uses CUDA, and the reranker is released from CUDA when it is resident there; after text retrieval, the encoder and reranker are moved to CPU; optional visual retrieval runs on its configured device and its encoder is then moved to CPU; local answer generation runs last and its model is moved to CPU after successful generation. The code uses `.to("cuda")` / `.to("cpu")` for model movement; `torch.cuda.empty_cache()` releases unused PyTorch allocator blocks after offloading, but does not free live model memory. This lowers simultaneous VRAM use at the cost of model loading and device-transfer latency. The local answer cleanup is best-effort and is not guaranteed if generation raises an exception. See [hardware and reproducibility](hardware-and-reproducibility.md) for model-loading details and limitations.

   The command generates an evidence-grounded answer by default and streams generated text to the terminal. `--retrieval-report` with `--query-id` instead loads saved ranked chunk IDs and hydrates their text from the local chunk cache, skipping fresh retrieval. `--no-generate` returns live-retrieval evidence without loading the answer model; `--no-stream` waits for the complete answer before printing the result. The lower-level `scripts/query.py` remains retrieval-only.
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
| Full text ingestion | `scripts/ingest_corpus.py` |
| Query retrieval | `scripts/query.py` |
| RAG query with streamed answer generation | `scripts/rag_query.py` |
| Golden retrieval evaluation | `evals/evaluate_golden_retrieval.py` |
| Visual region extraction/indexing | `scripts/extract_visual_regions.py`, `scripts/index_visual_regions.py` |
| ColBERT index | `scripts/index_colbert.py` |

See [design decisions](design-decisions.md) for rationale and [evaluation methodology](evaluation-methodology.md) for comparison controls.
