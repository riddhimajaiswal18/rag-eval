# RagAndEval

**An experimental platform for evaluating RAG architectures, retrieval strategies, and their quality–performance–cost trade-offs.**

RAG systems are built by combining document processing, chunking strategies, embedding models, vector databases, and retrieval techniques. However, choosing an architecture involves more than simply retrieving relevant documents.

Different workloads introduce different requirements. A configuration that performs well on one corpus or query distribution may perform poorly on another. Improvements in retrieval quality may also introduce additional indexing costs, storage overhead, or query latency.

**RagAndEval explores these trade-offs through reproducible experiments, retrieval evaluation, and architectural comparisons.**

The goal is to understand not just *which configuration performs better*, but:

- Under what conditions does it perform better?
- What does the improvement cost?
- Which architectural choices are justified for a particular workload?
- How can developers make informed decisions instead of relying on default configurations?

---

## 1. Problem Statement

There is no universally optimal RAG architecture.

Its performance depends on several interacting variables:

- **Corpus characteristics:** document length, structure, content distribution, and information density.
- **Query characteristics:** semantic queries, keyword-heavy queries, mathematical queries, and multi-hop questions.
- **Chunking:** chunk boundaries, size, overlap, and structural preservation.
- **Retrieval:** dense, sparse, hybrid, and reranking strategies.
- **Infrastructure:** embedding computation, index construction, retrieval latency, and storage.
- **Resource constraints:** compute availability, throughput, and inference costs.

A retrieval strategy that improves recall may also increase latency or storage requirements. Similarly, more sophisticated chunking does not necessarily justify its preprocessing and indexing overhead.

RagAndEval investigates these interactions rather than assuming that more complex architectures are always better.

## 2. Areas of Investigation

### Retrieval quality

- How do dense, BM25, and hybrid retrieval compare?
- When does hybrid retrieval provide meaningful improvements over individual retrieval methods?
- What is the effect of reranking on retrieval quality and latency?
- How do different query characteristics influence retrieval performance?

### Chunking and document representation

- How do chunk size and overlap affect evidence retrieval?
- Does structure-aware chunking improve retrieval over flat chunking?
- How does changing chunk boundaries affect the ability to retrieve relevant evidence?
- What information is lost when documents are converted into plain text?

### Multimodal and visual retrieval

Text extraction can lose information from mathematical equations, diagrams, and complex document layouts.

An experimental ColPali-family visual retrieval path is now implemented with the local ColQwen3 checkpoint. It complements the text retriever and is being evaluated as an additional evidence source.

The objective is to understand:

- Whether visual retrieval recovers relevant evidence missed by text retrieval.
- Which query types benefit from visual document representations.
- Whether retrieval improvements justify additional inference and storage costs.
- When a visual retrieval path is preferable to conventional text retrieval.

The visual path remains experimental: retrieval quality, indexing cost, and answer quality have not yet been measured on reviewed visual evidence labels for this corpus.

#### Initial query-only routing experiment

An initial keyword-rule experiment used explicit visual-intent wording such as “show the diagram,” “display the chart,” or “show the table” to select ColPali visual retrieval. That behavior was a limited query-only heuristic, not a reliable multimodal router. It can miss questions that implicitly depend on visual evidence, such as relationships conveyed by arrows or connections between diagram components, when the query does not mention a visual. Query wording alone cannot reliably identify where answer-bearing evidence resides in the corpus. No measured routing accuracy was established, and implicit visual routing remains unsolved.

### Infrastructure and resource efficiency

- How does corpus size affect indexing and retrieval performance?
- How do vector quantisation strategies affect storage and retrieval quality?
- How does query concurrency affect latency and throughput?
- What are the trade-offs between embedding generation, index construction, and query-time costs?
- Can retrieval quality be improved without proportionally increasing compute and inference costs?

## 3. Architecture

The current implementation consists of a document acquisition and processing pipeline, followed by shared embedding, indexing, and retrieval infrastructure.

### High-level architecture

```text
              ARXIV RESEARCH PAPERS
                        |
                 PDF Acquisition
                        |
                PDF Text Extraction
                        |
                 GROBID / TEI
                        |
             Document Structure Parsing
                        |
                    Chunking
                        |
                Embedding Pipeline
                        |
                 Embedding Cache
                        |
                  Qdrant Index
                        |
                 Retrieval Layer
                        |
          +-------------+-------------+
          |             |             |
         Dense         BM25         Hybrid
          |             |             |
          +-------------+-------------+
                        |
                   Reranking
                   (required for every retrieval mode)
                        |
                 Retrieved Evidence
                        |
                Evaluation Pipeline
                        |
               Retrieval Metrics
                        |
                Experiment Reports
```

The architecture separates document processing, embedding generation, indexing, retrieval, and evaluation so that individual components can be investigated independently.

## 4. Current Implementation

### Corpus processing

The current corpus pipeline supports research-paper acquisition and processing.

- Acquisition of arXiv research-paper PDFs.
- PDF text extraction.
- GROBID-based TEI/XML extraction.
- Section and document-block extraction.
- Tokenizer-aware chunking.
- Metadata preservation.

The implementation supports extracted-text input as an alternative to GROBID processing.

GROBID converts PDFs into TEI/XML, which preserves useful document structure such as sections, headings, paragraphs, tables, and figure captions. Chunking from this structured representation helps keep related content together and retain section metadata; plain PDF text extraction is available as a simpler fallback but loses much of that structure.

### Embedding experiments

The project compared three locally runnable embedding candidates: `IEITYuan/Yuan-embedding-2.0-en`, `intfloat/e5-mistral-7b-instruct`, and `Qwen/Qwen3-Embedding-8B`. The saved v2 run encoded 2,906 chunks from 64 candidate papers and evaluated 50 questions. Its results are historical measurements from that run, not a fresh benchmark against the current corpus. The saved rankings predate section-qualified chunk IDs, so use them as historical evidence rather than a fully reproducible current comparison. Full metrics are in `evals/embeddings/results_v2.csv`.

| Model | Evidence recall@1 | Evidence recall@5 | Evidence recall@10 | Chunks/s | Encode time | Median query time |
|---|---:|---:|---:|---:|---:|---:|
| Yuan 0.8B fp16 | 0.143 | 0.363 | 0.490 | 17.6 | 164.8 s | 82.1 ms |
| E5 Mistral 7B 4-bit | 0.077 | 0.190 | 0.270 | 2.0 | 1,440.8 s | 155.4 ms |
| Qwen3 8B 4-bit | 0.210 | 0.530 | 0.687 | 1.1 | 2,578.4 s | 181.6 ms |

In this saved run, Qwen had the strongest evidence recall, while Yuan encoded chunks and answered retrieval queries faster. Qwen was selected for the retrieval pipeline as a quality/runtime trade-off for this workload; this does not establish it as the best model for other corpora or query sets. The experiment also recorded GPU memory and temperature in `results_v2.csv`.

Chunking and embedding a corpus can take a long time and sustained model inference heats the device. The pipeline is designed to resume: Ctrl+C during PDF acquisition leaves completed files reusable, PDF and extracted-text writes use temporary files before replacement, and embedding generation checkpoints batches and atomically writes cache artifacts. Rerun the same stage to continue from completed/cached work rather than rebuilding everything. Embedding model-comparison runs also checkpoint chunk vectors and include a 45-second cooldown between models. Transient download and GROBID failures are retried up to three times; Qdrant upload batches are retried up to four times, with delays/backoff. A GROBID TEI response is cached for reuse once written; a request interrupted before it is saved must be retried. Resume behavior is stage-specific, so interruption during chunking may require rerunning that paper's chunking stage.

MTEB covers different embedding task types, and its leaderboard is updated over time. There is no single model that should be assumed to be best for every task. Treat leaderboard results as a way to shortlist models, then test them on the project's own fixed queries, corpus, and evidence labels. Record the leaderboard version or access date when using it to justify a published model choice.

Model selection also has deployment constraints. The evaluation considered whether model weights can be downloaded and self-hosted, the applicable license and usage terms, and whether the model and its software stack can run on the available machine. For this Windows laptop setup, relevant limits include GPU VRAM, system RAM, disk space for model weights and caches, CUDA/runtime compatibility, batch size, and sustained inference speed. The current Qwen embedding path uses 4-bit loading to fit the 8B model within limited GPU memory; such configuration choices are practical trade-offs and should be recorded and evaluated for any effect on retrieval quality.

These are realistic production concerns: organizations also choose within budgets for accelerators, memory, storage, hosted inference, and operations, while meeting latency, privacy, licensing, and reliability requirements. A useful selection is therefore the best measured quality-cost-feasibility trade-off for the target workload and deployment environment, not simply the highest public leaderboard score. Quantization, reduced batch sizes, smaller checkpoints, or hosted APIs may help meet constraints, but each changes cost, performance, or deployment assumptions and should be compared explicitly.

The embedding pipeline supports:

- Configurable embedding generation.
- Tokenizer-aware input handling.
- Persistent embedding caches.
- Resumable processing.
- Cache validation.

Qwen3-Embedding-8B is also used in the existing embedding infrastructure, with a 4-bit model configuration.

Embedding model comparisons and historical results should be distinguished from newly reproduced benchmark results. The pipeline's current Qwen cache stores float32 embedding arrays; the model's 4-bit loading configuration concerns model memory and does not mean its output vectors are quantized.

### Vector indexing

Qdrant is used as the vector database.

The indexing infrastructure includes:

- Embedding cache validation.
- Vector and payload storage.
- Collection/version separation.
- Upload retries.
- Upload count verification.

Chunk text and metadata are stored in each Qdrant point payload alongside the dense vector. The setup step creates a word-tokenized BM25 scoring index on the `text` payload field. Native text-query BM25 requires Qdrant server and `qdrant-client` version 1.20 or newer. On an existing collection, `retrieval/qdrant_setup.py --setup-only` creates or rebuilds the payload indexes from stored payloads without re-uploading embeddings.

The current indexing code uploads dense vectors as float32 and does not configure Qdrant quantization or report collection storage usage. `scripts/export_quantized_embeddings.py` optionally writes a separate int8 archive (`embeddings.int8.npz`) from the validated float32 cache. It is an archival export only: Qdrant and retrieval still use float32 vectors. There is not yet a measured retrieval/storage benchmark for quantized Qdrant vectors.

The storage design under consideration keeps compact quantized codes on disk while retaining full-precision vectors in Qdrant for accurate candidate retrieval and cross-encoder reranking. This prioritizes retrieval quality and latency, with an expected storage cost that has not yet been measured. Keeping all vectors unquantized would preserve retrieval behavior but use more disk and Qdrant storage; quantizing all vectors could reduce storage but may reduce retrieval accuracy. Reranking can still run on candidates retrieved from quantized vectors, but the quantization may change which candidates are found. These are trade-offs to benchmark, not measured conclusions about the current system.

Create or refresh the local archive with:

```powershell
.\.venv\Scripts\python.exe scripts\export_quantized_embeddings.py
```

The command reports the actual archive size, reconstruction error, and minimum cosine similarity after dequantization. These are artifact diagnostics, not retrieval-quality measurements.

### Retrieval

The current retrieval implementation supports:

- Dense retrieval.
- BM25 / sparse text retrieval.
- Hybrid retrieval.
- Cross-encoder reranking is applied to every retrieved candidate list.

ColBERT-related encoding experimentation exists, but should not be interpreted as a complete end-to-end ColBERT retrieval implementation.

### Visual retrieval and answer generation

An opt-in visual path is available alongside the existing text baseline:

- `scripts/extract_visual_regions.py` requests GROBID coordinates for figures/tables and display formulas, then renders crops from the original PDFs. It can also run the optional Docling layout fallback (`uv sync --extra visual-fallback`) and merges overlapping detections. The generated crops and `regions.jsonl` manifest are under `preprocessing/data/visual_regions/`; source PDFs are unchanged.
- `scripts/index_visual_regions.py` encodes crops with the local `models/colqwen3` checkpoint by default (`VAGOsolutions/SauerkrautLM-ColQwen3-1.7b-Turbo-v0.1`) and writes Qdrant MaxSim multivectors to the separate collection configured by `QDRANT_VISUAL_COLLECTION` (default `colpali_visual_regions`). Model, pixel limit, and collection can be overridden with `VISUAL_EMBEDDING_MODEL`, `VISUAL_MAX_PIXELS`, and `QDRANT_VISUAL_COLLECTION`.
- `scripts/rag_query.py` supports `--mode text`, `visual`, or `both`. `both` retrieves top-K text chunks and visual regions and combines their rankings with reciprocal rank fusion. Retrieval mode is selected explicitly on the command line; automatic query routing is not implemented.
- When generation is enabled, the retrieved text and image crops are sent to a local `Qwen/Qwen3-VL-2B-Instruct` model loaded in 4-bit mode by default. Set `GENERATION_MODEL` or `--answer-model` to select another compatible local model. `--no-generate` returns evidence only.
- Per-query local latency and token/resource telemetry is appended to `outputs/rag_runs.jsonl`; visual indexing records elapsed time, vector bytes, crop bytes, and cache reuse under `preprocessing/data/visual_embeddings/`. Monetary cost remains null unless a hardware price model is configured.

The selected visual retriever is SauerkrautLM-ColQwen3-1.7b-Turbo, matching the checkpoint already being downloaded for this workspace. Its model card reports 1.7B parameters, 128-dimensional multivectors, and a ViDoRe v1 score; these are publisher-reported figures, not results on this corpus. GROBID and optional layout detections, crop quality, Qdrant multivector compatibility, retrieval quality, and answer quality have not yet been validated end to end. The new answer path does not establish faithfulness; the golden dataset's visual labels are initially `unknown` pending manual review.

Run the opt-in visual indexing stage after normal ingestion, or invoke the stages separately:

```powershell
uv sync --extra visual-fallback
.\.venv\Scripts\python.exe scripts\extract_visual_regions.py --ids 2301.12345
.\.venv\Scripts\python.exe scripts\index_visual_regions.py
.\.venv\Scripts\python.exe scripts\rag_query.py "What does the table show about retrieval accuracy?" --mode both --top-k 5
```

For subsequent full ingestions, `scripts/ingest_corpus.py --with-visual` runs both visual stages after building the text index.

### Future scope: corpus-aware multimodal routing

Automatic routing is future work. Investigation should include:

- **Corpus evidence mapping:** Build document- and page-level inventories of textual and visual evidence, including equations, tables, figures, and diagrams. Link visual descriptions to their original pages. Treat descriptions as metadata that can guide retrieval, not as ground truth.
- **Evidence-aware routing:** Use the query together with retrieved corpus evidence to select Text, ColPali Visual, or Both. Query wording alone should not be assumed to reveal where answer-bearing evidence is stored.
- **Transformer-based router:** Explore a pretrained Transformer encoder with a trainable classification head for the routing decision. This would fine-tune a pretrained model, not train a Transformer from scratch.
- **Evaluation:** Compare query-only, rule-based, corpus-conditioned, and always-on multimodal retrieval across explicit visual, implicit visual, text-only, multimodal, and unanswerable queries. Measure routing accuracy, visual evidence miss rate, retrieval and answer quality, latency, and compute cost.

These are proposed experiments; none of the corpus-aware or Transformer-based routing functionality is implemented today.

### Evaluation

The project includes embedding comparison experiments and a retrieval evaluation pipeline.

The evaluation dimensions include:

| Metric | Purpose |
|---|---|
| Recall@K | Whether relevant evidence is retrieved |
| Precision@K | How much of the retrieved set is relevant |
| MRR | How highly the first relevant result is ranked |
| nDCG@K | Ranking quality with graded relevance where available |

`evals/evaluate_golden_retrieval.py` checkpoints each completed query. Pressing Ctrl+C saves progress; rerunning the same command resumes from the checkpoint and skips completed retrievals. Checkpoints are tied to dataset contents, corpus version, collection, retrieval mode, K, candidate limit, and document-diversity setting, so changing those inputs starts a fresh run. A restarted Python process still reloads model weights if unfinished queries remain; model objects cannot remain in GPU memory after the process exits.

Golden retrieval metrics are paper-level: repeated chunks from the same paper count as one retrieved paper. For cross-paper queries, `--candidate-limit 20 --unique-documents` retrieves and reranks 20 chunks, then returns up to K distinct papers. This is an opt-in comparison setting; ordinary retrieval defaults remain unchanged. Example:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py "C:\Users\User\Downloads\golden_cross_paper.jsonl" --k 5 --mode hybrid --candidate-limit 20 --unique-documents --output evals\reports\golden_cross_paper_k5_hybrid_c20_unique.json
```

The existing golden retrieval evaluator focuses on retrieval and evidence relevance. The local answer-generation path is separate and does not yet have a validated answer-quality or faithfulness evaluator.

## 5. Evaluation Methodology

A central principle of RagAndEval is to separate retrieval quality from infrastructure performance.

A retrieval configuration should not be considered better solely because it achieves a higher retrieval score.

The experiments aim to measure multiple dimensions:

| Dimension | Measurements |
|---|---|
| Retrieval quality | Recall@K, Precision@K, MRR, nDCG |
| Latency | Mean, p50, p95 |
| Throughput | Queries per second |
| Storage | Embedding and index size |
| Compute | Embedding generation and indexing time |
| Cost | Compute and inference cost per workload |

Experiments should control the corpus version, query set, relevance labels, embedding model, and retrieval parameters wherever possible.

For the planned Qdrant quantization comparison, capture a storage snapshot for the unquantized baseline and the quantized collection. Record the collection configuration, corpus version, point count, vector and index storage (where the server exposes those fields), payload storage, and RAM usage. Compare retrieval with the same query set, retrieval mode, K, filters, embedding model, and required cross-encoder reranking. Report Recall@K, Precision@K, and F1@K alongside storage and latency; do not treat expected compression ratios as measured results. Keep the unquantized collection as the baseline and use a separate collection or restorable snapshot for the quantized condition.

Results from different corpus versions or evaluation datasets should not be compared as though they were equivalent experiments.

### Evaluation data

A major challenge in RAG evaluation is establishing reliable ground-truth evidence for retrieval experiments.

The project aims to maintain consistent evaluation datasets, stable evidence identifiers, and reproducible experimental configurations.

The versioned copies under `evals/datasets/` expose `gold_paper_ids`, `gold_chunk_ids`, and `visual_requirement`. `visual_requirement` uses `none`, `table`, `chart`, `diagram`, `equation`, `other_visual`, or `unknown`; until reviewed, records are `unknown` with `visual_annotation_status: "needs_manual_review"`. Do not treat unknown as no visual evidence. `gold_paper_ids` are normalized from the existing paper relevance labels. A `null` `gold_chunk_ids` value with `gold_chunk_annotation_status: "needs_manual_evidence_review"` means the supporting chunk has not yet been verified; it must not be treated as an empty gold set or used for chunk metrics. An empty list is reserved for unanswerable questions. The current 320-query cross-paper dataset identifies source papers but lacks passage/page locations for its evidence entries, so exact gold chunk IDs still require evidence review against the source papers and chunk text.

Synthetic questions may help expand experimental coverage, but they should not automatically be treated as equivalent to human-validated ground truth.

Evaluation results are meaningful only when the underlying evidence mapping and corpus version are verified.

## 6. Planned Experiments

The following are research and engineering directions, not claims about completed implementation.

| Area | Planned investigation |
|---|---|
| Retrieval | More controlled dense, BM25, hybrid and reranking comparisons |
| Chunking | Recursive, semantic and structure-aware strategies |
| Visual retrieval | Validate ColQwen3 crop retrieval against text-only and page-level baselines; compare other ColPali-family models when hardware permits |
| Storage | Capture Qdrant storage snapshots, then compare scalar/binary vector quantisation and index-size trade-offs |
| Performance | Concurrent query load testing and latency profiling |
| Evaluation | Stable evidence mapping and stronger query coverage |
| Efficiency | Embedding and indexing cost optimisation |

## 7. Cost and Efficiency Considerations

Efficiency is treated as an architectural requirement rather than an afterthought.

The project explores several opportunities:

- Reusing cached embeddings instead of recomputing them.
- Separating indexing costs from query-time costs.
- Measuring the storage overhead of different representations.
- Investigating quantisation.
- Avoiding unnecessary LLM invocations during retrieval-only evaluation.
- Comparing retrieval improvements against their computational overhead.

An important distinction is that retrieval evaluation does not require answer generation for every query.

This allows retrieval experiments to measure evidence quality without introducing unnecessary generation costs.

## 8. Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Document extraction | GROBID, TEI/XML |
| Embeddings | Hugging Face embedding models |
| Vector database | Qdrant |
| Retrieval | Dense, BM25, hybrid |
| Reranking | Cross-encoder |
| Evaluation | Custom evaluation pipelines |
| Data processing | JSON, JSONL |
| Experimentation | Reproducible scripts and benchmark artifacts |

## 9. Repository Structure

```text
RagAndEval/
├── download_corpus/
│   ├── download_pdfs.py
│   └── rag_corpus/                  # downloaded PDFs, extracted text, metadata
├── preprocessing/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── diagnostics.py
│   ├── visual_regions.py
│   └── data/                        # TEI, chunks, embeddings, visual artifacts
├── retrieval/
│   ├── qdrant_setup.py
│   ├── search.py
│   └── visual_search.py
├── evals/
│   ├── datasets/
│   ├── embeddings/                  # comparison scripts, CSV results, logs
│   ├── reports/
│   └── evaluate_golden_retrieval.py
├── scripts/
│   ├── ingest_corpus.py
│   ├── query.py
│   ├── rag_query.py
│   ├── extract_visual_regions.py
│   ├── index_visual_regions.py
│   └── export_quantized_embeddings.py
├── generation/                      # local answer generation
├── outputs/                         # local run telemetry
├── docs/
├── tests/
├── start.ps1
├── pyproject.toml
└── README.MD
```

Generated data, embedding caches, credentials, and corpus artifacts should be managed separately from source code.

## 10. Current Limitations

Current limitations include:

- No sufficiently validated, general-purpose gold evaluation dataset for the current corpus.
- The current synthetic evaluation dataset is less reliable than a carefully reviewed, real-world dataset; its questions and evidence labels may not fully represent actual user queries or verified supporting passages.
- Historical embedding evaluation artifacts require consistency checks and reproduction against the current corpus.
- Chunk identifiers and evidence mappings require careful version management.
- Visual retrieval and local answer-generation code paths exist, but have not been validated against live GROBID, Qdrant, or model inference on the golden datasets.
- Golden visual-evidence labels are unreviewed; answer faithfulness is not established.
- Vector quantisation trade-offs require controlled benchmarking.
- Quantization storage and retrieval trade-offs are not yet benchmarked end to end. The current Qdrant collection stores float32 vectors; archive size diagnostics do not measure Qdrant storage or retrieval quality.
- Query routing can add latency through its decision step and, when it selects multiple paths, the additional retrieval work. Automatic routing is not currently implemented; a future direction is a pretrained, corpus-aware router that uses the query and mapped corpus evidence to choose text, visual (ColPali-family), or both. Its routing quality, latency, and retrieval impact still need evaluation.
- Comprehensive concurrency and load-testing results are not yet established.
- Answer faithfulness is outside the current evaluator's scope.

## 11. Project Objective

The long-term objective is to move from isolated RAG experiments towards reproducible evaluation and architectural comparison infrastructure.

Rather than providing another predefined RAG pipeline, RagAndEval aims to investigate:

**How should a retrieval architecture be selected when quality, latency, storage, compute and workload requirements compete with one another?**

The intended outcome is a system that helps developers understand architectural trade-offs, reproduce experiments, and make evidence-based retrieval configuration decisions.

---

**Status:** Active experimental development(project is still in progress)
