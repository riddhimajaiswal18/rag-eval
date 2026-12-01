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

The current implementation has parallel text and visual indexing paths from the same arXiv PDFs. At query time, text retrieval, visual retrieval, or both can be selected; combined results are fused before optional answer generation.

### High-level architecture

```mermaid
flowchart TD
    PDF[arXiv research papers] --> ACQ[PDF acquisition]

    ACQ --> TXT[PDF text extraction]
    TXT --> TEI[GROBID TEI/XML]
    TEI --> PARSE[Document structure parsing]
    PARSE --> CHUNK[Section-aware chunking]
    CHUNK --> EMBED[Qwen text embeddings]
    EMBED --> CACHE[Embedding cache]
    CACHE --> TQ[Qdrant text collection]

    ACQ --> COORD[GROBID visual-region coordinates]
    COORD --> CROP[Crop figures, tables, and formulas]
    CROP --> COLQ[ColQwen3 visual encoding]
    COLQ --> VQ[Qdrant visual collection]

    QUERY[User query] --> TR[Text retrieval: dense, BM25, or hybrid]
    TQ --> TR
    TR --> RERANK[Cross-encoder reranking]
    QUERY --> VR[ColPali-family visual retrieval: MaxSim]
    VQ --> VR

    RERANK --> MODE{Selected mode}
    VR --> MODE
    MODE -->|text or visual| EVIDENCE[Retrieved evidence]
    MODE -->|both| FUSION[Reciprocal-rank fusion]
    FUSION --> EVIDENCE
    EVIDENCE --> GEN[Optional local Qwen3-VL answer generation]
    EVIDENCE --> EVAL[Retrieval evaluation]
    GEN --> ANSEVAL[Answer evaluation when enabled]
    EVAL --> REPORT[Experiment reports]
    ANSEVAL --> REPORT
```

Visual-region extraction and indexing are opt-in stages. The text and visual collections are separate; combined retrieval uses reciprocal-rank fusion, and answer generation runs only when requested. This separation lets the text baseline and visual path be evaluated independently as well as together.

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
- BM25 text retrieval through Qdrant's scored text payload index.
- Hybrid retrieval.
- Cross-encoder reranking is applied to every retrieved candidate list.

ColBERT late-interaction retrieval is now available as an optional end-to-end path. See [ColBERT Text Retrieval](#6-colbert-text-retrieval) for dependency setup, index creation, and evaluation commands.

### Visual retrieval and answer generation

An opt-in visual path is available alongside the existing text baseline:

- `scripts/extract_visual_regions.py` requests GROBID coordinates for figures/tables and display formulas, then renders crops from the original PDFs. It can also run the optional Docling layout fallback (`uv sync --extra visual-fallback`) and merges overlapping detections. The generated crops and `regions.jsonl` manifest are under `preprocessing/data/visual_regions/`; source PDFs are unchanged.
- `scripts/index_visual_regions.py` encodes crops with the local `models/colqwen3` checkpoint by default (`VAGOsolutions/SauerkrautLM-ColQwen3-1.7b-Turbo-v0.1`) and writes Qdrant MaxSim multivectors to the separate collection configured by `QDRANT_VISUAL_COLLECTION` (default `colpali_visual_regions`). Model, pixel limit, and collection can be overridden with `VISUAL_EMBEDDING_MODEL`, `VISUAL_MAX_PIXELS`, and `QDRANT_VISUAL_COLLECTION`.
- `scripts/rag_query.py` supports `--mode text`, `visual`, or `both`. `both` retrieves top-K text chunks and visual regions and combines their rankings with reciprocal rank fusion. Retrieval mode is selected explicitly on the command line; automatic query routing is not implemented.
- When generation is enabled, `GENERATION_PROVIDER=auto` prefers Gemini when a retrieved image crop is available and a Gemini key is set, then falls back to NVIDIA; without visual crops, it tries NVIDIA first and Gemini second. If no cloud key is configured, it uses the local `Qwen/Qwen3-VL-2B-Instruct` model. NVIDIA uses `NVIDIA_GENERATION_MODEL` (default `nvidia/nemotron-3.5-bolt-e4b`) and receives text evidence; Gemini uses `GEMINI_GENERATION_MODEL` (default `gemini-3.8-flash`) and can inspect up to three retrieved visual crops. Each provider receives the grounding prompt through its system-instruction channel. Evidence includes the stable chunk or visual-region ID; the model is asked to cite those IDs inline, and source-shaped citations not present in the retrieved evidence are removed and reported in `citation_validation`. This validates IDs, not whether a citation semantically supports a claim. Gemini's read timeout defaults to 300 seconds and can be changed with `GEMINI_READ_TIMEOUT_SECONDS`; transient server errors and timeouts are retried up to three times. The local model is loaded in 4-bit mode. Set `GENERATION_PROVIDER` to `nvidia`, `gemini`, or `local` to select a provider explicitly, or use `--answer-provider`. Supply API keys through process environment variables; `.env` files are not loaded. `--no-generate` returns evidence only.
- Per-query generation provider and latency telemetry is appended to `outputs/rag_runs.jsonl`; visual indexing records elapsed time, vector bytes, crop bytes, and cache reuse under `preprocessing/data/visual_embeddings/`. Monetary cost remains null because provider billing and a local hardware price model are not measured by this path.

#### Repeated-query model loading

**Problem:** `scripts/rag_query.py` normally exits after one question. A new process for every question discards in-memory model instances, so text retrieval and ColPali can pay model initialization costs repeatedly.

**Fix:** `scripts/rag_server.py` keeps the RAG process alive and caches the text retriever, visual retriever, reranker, and answerer. To fit the available GPU memory, compatible models are moved to system RAM between pipeline stages and moved back to the GPU when needed. The server handles one request at a time. The first query still loads the models; later queries can reuse cached weights without loading them again from model files. If the installed quantization backend cannot move a model to CPU, that model falls back to its existing reload behavior.

Start the server in one PowerShell window, then send one or more queries from another:

```powershell
.\start.ps1 -Serve
# Or run the Python entry point directly:
# .\.venv\Scripts\python.exe scripts\rag_server.py
.\.venv\Scripts\python.exe scripts\rag_query.py "What does the table show about retrieval accuracy?" --mode both --server http://127.0.0.1:8765
```

Set `QDRANT_URL` and `QDRANT_API_KEY` in the same PowerShell window before running `start.ps1 -Serve`. The server checks these at startup and exits with a clear message if either is missing. The `-Serve` mode does not ingest the corpus.

The server prints startup stages and a `ready` message after it binds to the port. Confirm it is responding from the second PowerShell window with `Invoke-RestMethod http://127.0.0.1:8765/health`; a working server returns `status : ok`. The first query can still take longer because retrieval/generation models load when first used.

When a query request fails, the server prints the rejection reason and the CLI displays the HTTP response detail. Configured API keys are redacted from server-side error messages.

The selected visual retriever is SauerkrautLM-ColQwen3-1.7b-Turbo, matching the checkpoint already being downloaded for this workspace. Its model card reports 1.7B parameters, 128-dimensional multivectors, and a ViDoRe v1 score; these are publisher-reported figures, not results on this corpus. Visual retrieval has been exercised manually, but corpus-level region recall and answer quality have not been established. Only reviewed visual-region labels are included in region metrics; unknown visual labels are excluded.

Run the opt-in visual indexing stage after normal ingestion, or invoke the stages separately. The answer-generation query defaults to the measured single-paper K values (text@10, ColPali@5, fused@10) and the 5-dense/5-BM25 hybrid candidate budget. Use `--text-top-k`, `--visual-top-k`, `--fused-top-k`, `--dense-candidates`, and `--bm25-candidates` to override them; `--top-k` remains as a compatibility override for all result K values.

```powershell
uv sync --extra visual-fallback
.\.venv\Scripts\python.exe scripts\extract_visual_regions.py --ids 2301.12345
.\.venv\Scripts\python.exe scripts\index_visual_regions.py
.\.venv\Scripts\python.exe scripts\rag_query.py "What does the table show about retrieval accuracy?" --mode both --top-k 5
```

For subsequent full ingestions, `scripts/ingest_corpus.py --with-visual` runs both visual stages after building the text index.

#### Controlled hybrid RAG + ColPali candidate-budget comparison

`evals/evaluate_multimodal_retrieval.py` runs the same queries through three hybrid-text candidate configurations, ColPali visual retrieval, and RRF fusion of the top-K results from both sources:

| Experiment | Dense prefetch K | BM25 prefetch K | Maximum hybrid pool before reranking | RAG output K |
|---|---:|---:|---:|---:|
| `hybrid_bm25_20_dense_5` | 5 | 20 | 25 | 5 |
| `hybrid_bm25_5_dense_5` | 5 | 5 | 10 | 5 |
| `hybrid_dense_10_bm25_5` | 10 | 5 | 15 | 5 |

The script defaults to RAG@10, ColPali@5, and RRF@10 in all three experiments. The hybrid pool is the maximum possible union of dense and BM25 prefetch candidates; overlap between those lists can make the actual pool smaller. After cross-encoder reranking, RAG returns top 10 and ColPali returns top 5 visual regions. The combined arm applies RRF to those two result lists and evaluates the fused top 10. The evaluator reports paper Recall@K, paper precision, required-paper-set coverage, provided or reviewed text chunk recall, provided or reviewed visual-region recall, joint evidence coverage for annotated `both` queries, and retrieval latency for RAG, ColPali, and the combined arm. Its JSON report stores the three candidate settings, each arm's K, dataset hashes, text and visual corpus versions, collection names, model identifiers, visual pixel limit, run timestamps, model-load timing, summary metrics, and per-query results. Answer generation is not included.

Before loading retrieval models, the evaluator checks Qdrant credentials, network access, and collection availability. It reuses pooled Qdrant HTTP connections, retries transient Qdrant connection/server errors during ColPali queries, checkpoints text and visual retrieval every ten queries, and prints progress during both stages. It first replaces the standard checkpoint file, retrying transient Windows file locks up to five times with exponential delays. If replacement still fails, it writes a uniquely named snapshot instead; the latest two snapshots are retained and resume selects the compatible one with the most completed queries. This fallback is automatic, so the same command works whether the standard replacement succeeds or a snapshot is needed. A rerun with the same dataset hashes, corpus version, K, and model/configuration resumes completed text and visual queries; mismatched checkpoints are ignored. Phase timings are included in a successful report, and a `.run-status.json` sidecar records elapsed time, current phase, progress, and failure reason if the run stops early.

#### Windows checkpoint replacement issue

During a multimodal retrieval evaluation, Windows returned `PermissionError [WinError 5]` when `os.replace()` tried to move the temporary visual checkpoint over the existing checkpoint. The exact process holding the file was not identified. A separate replacement probe also saw intermittent `WinError 5` results, but did not establish that checkpoint frequency alone caused them.

Both retrieval evaluators handle this automatically: they retry replacement up to five times with exponential delays (0.25, 0.5, 1, and 2 seconds). If Windows continues to reject the replacement, the evaluator writes the same completed-query data to a unique `.snapshot-<count>-<timestamp>.json` file. Resume checks these snapshots alongside the standard checkpoint and uses the compatible one containing the most completed queries. The newest two snapshots are retained. No command-line change is needed; rerun the same command with the same dataset, settings, and output path to resume. If Windows also prevents creating a new snapshot in that directory, the write still fails; choose an output directory outside a synced or locked folder.

To resume after stopping or pressing Ctrl+C, run the **same command again**, keeping the same dataset files, settings, and `--output` path. Replace each angle-bracketed placeholder below with your actual value before running it in PowerShell:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_multimodal_retrieval.py `
  <SINGLE_DATASET.jsonl> <CROSS_DATASET.jsonl> `
  --text-k <TEXT_K> --visual-k <VISUAL_K> --fusion-k <FUSION_K> `
  --output evals\reports\<RUN_NAME>.json
```

To run the evaluation from the beginning, use a **new output name** so it gets a new set of checkpoints. Keep the datasets and settings as desired, but do not reuse the previous run's output path:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_multimodal_retrieval.py `
  <SINGLE_DATASET.jsonl> <CROSS_DATASET.jsonl> `
  --text-k <TEXT_K> --visual-k <VISUAL_K> --fusion-k <FUSION_K> `
  --output evals\reports\<NEW_RUN_NAME>.json
```

Run the full comparison against the active v3 datasets with:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_multimodal_retrieval.py evals\datasets\golden_single_paper_v3.jsonl evals\datasets\golden_cross_paper_v3.jsonl --output evals\reports\multimodal_retrieval_comparison_v3.json
```

K can be set independently per arm. For a shorter first pass, run only the 119-query single-paper dataset; the defaults measure RAG@10 while holding ColPali at 5 and fusing to 10:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_multimodal_retrieval.py evals\datasets\golden_single_paper_v3.jsonl --output evals\reports\multimodal_single_v3_rag10_colpali5.json
```

The active v3 dataset is derived from the supplied `matched_questions.jsonl` and `question_chunk_matches.csv`: 119 single-paper queries and 276 cross-paper queries. Its 582 distinct gold chunk IDs were checked against the current chunk cache; all were present. One query is explicitly unanswerable. Existing v2 files are retained for reproducibility. The v3 archive annotations are marked `provided`, not independently re-reviewed in this repository; the evaluator includes provided and reviewed labels in chunk and region metrics. Only seven queries have provided visual-region IDs, while unannotated visual requirements remain `unknown`, so report scored-query counts with region metrics. Treat results as a controlled retrieval comparison, not as answer-quality or faithfulness results.

Run the evaluator through `start.ps1 -EvaluateOnly` to use the current Qdrant index without repeating ingestion. Add `-EvaluateRetrieval` to the normal ingestion command to run the evaluation after indexing. It evaluates RAG@10, ColPali@5, and RRF@10 across the three hybrid candidate settings: BM25 20 + dense 5, BM25 5 + dense 5, and BM25 5 + dense 10. `start.ps1` reads `QDRANT_URL` and `QDRANT_API_KEY` from the current PowerShell process and trims surrounding whitespace. Set them in that shell before invoking the script; it does not read `.env` files.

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

`evals/evaluate_golden_retrieval.py` checkpoints each completed query. Pressing Ctrl+C saves progress; rerunning the same command resumes from the checkpoint and skips completed retrievals. It first replaces the standard checkpoint file, retrying transient Windows file locks up to five times with exponential delays. If replacement still fails, it writes a uniquely named snapshot instead; the latest two snapshots are retained and resume selects the compatible one with the most completed queries. This fallback is automatic, so the same command works whether the standard replacement succeeds or a snapshot is needed. Checkpoints are tied to dataset contents, corpus version, collection, retrieval mode, K, candidate limit, and document-diversity setting, so changing those inputs starts a fresh run. A restarted Python process still reloads model weights if unfinished queries remain; model objects cannot remain in GPU memory after the process exits.

Resume a stopped golden evaluation by rerunning its exact command with the same dataset paths, retrieval options, and `--output` path. For a fresh run, use `--no-resume` to ignore and replace that run's checkpoint, or choose a new output path. Replace placeholders before running these PowerShell templates:

```powershell
# Resume: repeat the original command and output path.
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py `
  <DATASET_PATHS> --k <K> --mode <MODE> `
  --candidate-limit <CANDIDATE_LIMIT> `
  --output evals\reports\<RUN_NAME>.json

# Fresh run: a distinct output path keeps the prior checkpoint intact.
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py `
  <DATASET_PATHS> --k <K> --mode <MODE> `
  --candidate-limit <CANDIDATE_LIMIT> `
  --output evals\reports\<NEW_RUN_NAME>.json
```

Golden retrieval metrics are paper-level: repeated chunks from the same paper count as one retrieved paper. For cross-paper queries, `--candidate-limit 20 --unique-documents` retrieves and reranks 20 chunks, then returns up to K distinct papers. This is an opt-in comparison setting; ordinary retrieval defaults remain unchanged. Example:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py "C:\Users\User\Downloads\golden_cross_paper.jsonl" --k 5 --mode hybrid --candidate-limit 20 --unique-documents --output evals\reports\golden_cross_paper_k5_hybrid_c20_unique.json
```

To measure chunk recall@15 with the dense 10 + BM25 5 hybrid candidate setting, use the explicit prefetch depths and a fused candidate limit of 15:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py `
  evals\datasets\golden_single_paper_v3.jsonl `
  evals\datasets\golden_cross_paper_v3.jsonl `
  --k 15 --mode hybrid --candidate-limit 15 `
  --dense-candidate-limit 10 --bm25-candidate-limit 5 `
  --output evals\reports\golden_hybrid_dense10_bm255_k15_v3.json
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

The active v3 files under `evals/datasets/` expose `gold_paper_ids`, `gold_chunk_ids`, `answerability`, and `visual_requirement`; v2 files are retained as the previous benchmark. `visual_requirement` can be `none`, `table`, `chart`, `diagram`, `equation`, `other_visual`, `both`, or `unknown`. Do not treat unknown as no visual evidence. A `null` `gold_chunk_ids` value with `gold_chunk_annotation_status: "needs_manual_evidence_review"` means the supporting chunk has not yet been verified; it must not be treated as an empty gold set or used for chunk metrics. An empty list is reserved for unanswerable questions. The v3 chunk and paper labels came from the supplied archive and are identified as `provided`; they have not been independently audited here.

Synthetic questions may help expand experimental coverage, but they should not automatically be treated as equivalent to human-validated ground truth.

Evaluation results are meaningful only when the underlying evidence mapping and corpus version are verified.

## 6. ColBERT Text Retrieval

ColBERT text retrieval is implemented as an optional late-interaction baseline. It encodes document/query tokens with `colbert-ir/colbertv2.0` through FastEmbed and scores token vectors with Qdrant's `MAX_SIM` multivector comparator. The index lives in a separate `<QDRANT_COLLECTION>_colbert` collection, leaving the existing dense/BM25 collection and its corpus version intact. Text chunks are encoded in overlapping short windows so the ColBERT model's input limit does not silently discard the tail of the repository's larger chunks; the window token vectors are stored together for MaxSim scoring. Results are passed through the same cross-encoder reranker used by the other text modes.

Install the optional dependency and build the index after the standard corpus ingestion/indexing:

```powershell
uv sync --extra colbert
.\.venv\Scripts\python.exe scripts\index_colbert.py
```

Then query it through the existing golden retrieval evaluator or CLI:

```powershell
.\.venv\Scripts\python.exe scripts\query.py "your query" --mode colbert --limit 10
.\.venv\Scripts\python.exe evals\evaluate_golden_retrieval.py evals\datasets\golden_single_paper_v3.jsonl evals\datasets\golden_cross_paper_v3.jsonl --mode colbert --k 10 --output evals\reports\golden_colbert_v3.json
```

The multimodal comparison also accepts `--dense-candidates` and `--bm25-candidates` to add a hybrid candidate-depth setting while retaining its existing baselines. For example, compare dense 15 + BM25 10 with ColPali@10 and RRF@10:

```powershell
.\.venv\Scripts\python.exe evals\evaluate_multimodal_retrieval.py `
  evals\datasets\golden_single_paper_v3.jsonl `
  evals\datasets\golden_cross_paper_v3.jsonl `
  --text-k 10 --dense-candidates 15 --bm25-candidates 10 `
  --visual-k 10 --fusion-k 10 `
  --output evals\reports\multimodal_dense15_bm2510_colpali10_v3.json
```

Alternatively, `scripts/ingest_corpus.py --with-colbert` builds the optional index as part of ingestion. This requires `QDRANT_URL` and `QDRANT_API_KEY`, adds a separate token-vector index with higher storage and indexing cost, and needs to be rerun when the chunk corpus changes. Uploads use a 120-second request timeout and retry transient failures; reruns skip chunks already present for the current corpus/model. The project does not yet claim a ColBERT benchmark result; evaluate it on the same fixed golden data and settings before comparing it with dense, BM25, or hybrid retrieval.

## 7. Planned Experiments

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

## 8. Cost and Efficiency Considerations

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

## 9. Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Document extraction | GROBID, TEI/XML |
| Embeddings | Hugging Face embedding models |
| Vector database | Qdrant |
| Retrieval | Dense, BM25, hybrid, ColBERT late interaction |
| Reranking | Cross-encoder |
| Evaluation | Custom evaluation pipelines |
| Data processing | JSON, JSONL |
| Experimentation | Reproducible scripts and benchmark artifacts |

### Configuration and secrets

The application reads configuration from process environment variables only. It does not load `.env` files; values in an existing `.env` file are ignored unless you export them into the launching process. `python-dotenv` is not a direct project dependency and the codebase does not call `load_dotenv`; it may remain in `uv.lock` as a transitive dependency of another package. Qdrant requires `QDRANT_URL` and `QDRANT_API_KEY`; hosted answer generation can use `NVIDIA_API_KEY` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Inject the variables before launching the application. This works with GitHub Actions, Docker, and cloud deployment secret managers.

```python
import os

qdrant_url = os.environ["QDRANT_URL"]
qdrant_key = os.environ["QDRANT_API_KEY"]
nvidia_key = os.getenv("NVIDIA_API_KEY")
gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
```

This keeps secrets out of source files, works with GitHub Actions, Docker, and cloud deployment environments, and makes credentials easy to replace in tests. Use `.env.example` only as a variable-name template; the application does not read it or a local `.env` file. Set environment variables in the launching shell or inject them through the deployment platform's secret manager. Never commit real keys. `start.ps1` checks that the Qdrant URL and key are set in the current process before it begins ingestion and defaults `QDRANT_COLLECTION` to `qwen3_embeddings` when it is not set.

For a local PowerShell session, set the variables before starting the server or query command. These values apply only to that shell and its child processes:

```powershell
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
$env:NVIDIA_API_KEY = "your-nvidia-key"
$env:GEMINI_API_KEY = "your-gemini-key"
.\.venv\Scripts\python.exe scripts\rag_server.py
```

To run corpus ingestion through the PowerShell helper, set the same Qdrant variables in that PowerShell session and run:

```powershell
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
./start.ps1
```

The `.env.example` file is a template only. Copy needed values into the process environment; neither it nor an existing `.env` file is read automatically.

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

## 10. Implemented safeguards and capabilities

| Area | What has been implemented | Why it matters |
|---|---|---|
| Data integrity | Stable arXiv document IDs, deterministic section-qualified chunk IDs, and SHA-256 corpus-version fingerprints | Keeps document, chunk, embedding, and index versions aligned |
| Embedding cache | Validates model/configuration, vector dimensions, ordered chunk IDs, text fingerprints, and completion metadata before reuse | Rejects stale, partial, or mismatched caches |
| Atomic writes | Writes generated files to temporary paths and replaces destinations only after successful completion | Reduces the chance of leaving partially written artifacts |
| Qdrant indexing | Deterministic UUID5 point IDs, corpus-version payload filters, retryable batch uploads, and exact point-count verification | Makes interrupted uploads safer to resume and confirms the expected points were indexed |
| Resumability | Embedding checkpoints and retrieval-evaluation checkpoints bound to dataset and run settings | Allows interrupted processing and evaluations to continue without silently mixing configurations |
| Reliability | Bounded retries with backoff for PDF downloads, GROBID requests, Qdrant upload batches, and transient Gemini failures/timeouts | Recovers from temporary network and service errors |
| Retrieval | Dense, BM25 via Qdrant text search, hybrid reciprocal-rank fusion, and cross-encoder reranking | Supports controlled comparisons between retrieval approaches |
| Evaluation | Golden retrieval datasets, optional paper-level result diversity, paper-level and chunk-level metrics, and unanswerable-query tracking | Measures evidence retrieval beyond exact chunk matching alone |
| Observability | Per-query retrieval/generation latency, text and visual candidate counts, model/provider details, and evidence IDs in run telemetry | Makes query behavior and its costs inspectable |
| Python package structure | Explicit `__init__.py` markers for importable source packages; CLI scripts and test-discovery folders remain entrypoint/test directories | Makes package boundaries consistent and imports predictable |

BM25 uses the indexed `text` payload with Qdrant's text query API; the uploader does not send sparse vectors. New text collections therefore configure only the dense vector and the BM25 text index. Existing collections created with an unused sparse-vector slot remain compatible; this change does not migrate or rewrite them.

## 11. Current Limitations

Current limitations include:

- No sufficiently validated, general-purpose gold evaluation dataset for the current corpus.
- The current synthetic evaluation dataset is less reliable than a carefully reviewed, real-world dataset; its questions and evidence labels may not fully represent actual user queries or verified supporting passages.
- Historical embedding evaluation artifacts require consistency checks and reproduction against the current corpus.
- Golden visual-evidence labels are unreviewed; answer faithfulness is not established.
- Vector quantisation trade-offs require controlled benchmarking.
- Quantization storage and retrieval trade-offs are not yet benchmarked end to end. The current Qdrant collection stores float32 vectors; archive size diagnostics do not measure Qdrant storage or retrieval quality.
- Query routing can add latency through its decision step and, when it selects multiple paths, the additional retrieval work. Automatic routing is not currently implemented; a future direction is a pretrained, corpus-aware router that uses the query and mapped corpus evidence to choose text, visual (ColPali-family), or both. Its routing quality, latency, and retrieval impact still need evaluation.
- Comprehensive concurrency and load-testing results are not yet established.
- Answer faithfulness is outside the current evaluator's scope.

## 12. Project Objective

The long-term objective is to move from isolated RAG experiments towards reproducible evaluation and architectural comparison infrastructure.

Rather than providing another predefined RAG pipeline, RagAndEval aims to investigate:

**How should a retrieval architecture be selected when quality, latency, storage, compute and workload requirements compete with one another?**

The intended outcome is a system that helps developers understand architectural trade-offs, reproduce experiments, and make evidence-based retrieval configuration decisions.

---

**Status:** Active experimental development(project is still in progress)
