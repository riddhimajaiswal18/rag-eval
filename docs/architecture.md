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
  EV --> GEN[Optional answer generation]
  PDF --> VR[Optional visual-region crops]
  VR --> VE[ColQwen3 visual vectors]
  VE --> VQ[Separate Qdrant visual collection]
  VQ --> FUSE[Optional RRF with text results]
  RR --> FUSE
```

## Pipeline stages

1. **Acquire:** `download_corpus/download_pdfs.py` downloads the configured arXiv PDFs, extracts text, and writes per-paper records. PDFs and records are source inputs for later stages.
2. **Extract structure:** `preprocessing/chunking.py` can parse GROBID TEI or use extracted text. TEI is cached; uncached GROBID mode requires a reachable service.
3. **Chunk:** section-aware, tokenizer-measured chunks preserve document and section metadata. Current output does not include source sentence IDs or source offsets.
4. **Embed:** `preprocessing/embeddings.py` maintains a resumable Qwen3-Embedding-8B cache. The model is loaded in 4-bit mode; saved vectors are float32.
5. **Index:** `retrieval/qdrant_setup.py` validates cache alignment and uploads dense vectors and payloads to Qdrant. A text payload index supports BM25 queries. Current dense vectors are unquantized float32.
6. **Retrieve and rerank:** `retrieval/search.py` supports dense, BM25, and hybrid retrieval; each mode reranks its candidates with a cross-encoder. Optional ColBERT uses its own collection. Optional visual retrieval uses a separate collection and MAX_SIM scoring.
7. **Fuse and generate:** `scripts/rag_query.py` can select text, visual, or both; the both mode fuses rankings with reciprocal-rank fusion. Answer generation is optional.
8. **Evaluate:** retrieval evaluators score paper/chunk/visual evidence according to eligible labels. They do not validate generated answer faithfulness.

### Modality selection and routing history

The current query path takes an explicit `text`, `visual`, or `both` selection; it does not run an automatic router. An initial query-only keyword heuristic sent phrases such as “show the diagram,” “display the chart,” or “show the table” to visual retrieval. It was removed because it missed implicit visual questions whose wording does not name a chart or diagram. No learned routing model was used. Qwen3-Embedding-8B, BM25, and BAAI/bge-reranker-v2-m3 are text retrieval components; SauerkrautLM-ColQwen3-1.7b-Turbo is the visual retriever; Qwen3-VL-2B-Instruct is an optional answer model. None of these currently selects the modality. Corpus-aware routing based on available paper evidence is planned, but has not been implemented or evaluated.

## Main entry points

| Task | Entry point |
|---|---|
| Full text ingestion | `scripts/ingest_corpus.py` |
| Query retrieval | `scripts/query.py` |
| RAG query with optional generation | `scripts/rag_query.py` |
| Golden retrieval evaluation | `evals/evaluate_golden_retrieval.py` |
| Visual region extraction/indexing | `scripts/extract_visual_regions.py`, `scripts/index_visual_regions.py` |
| ColBERT index | `scripts/index_colbert.py` |

See [design decisions](design-decisions.md) for rationale and [evaluation methodology](evaluation-methodology.md) for comparison controls.
