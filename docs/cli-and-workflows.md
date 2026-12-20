# CLI usage, workflows, and evaluation commands

This guide collects the detailed CLI options, PowerShell orchestration flags, example queries, saved-report workflows, and focused evaluation commands for `rag-eval`. For high-level architecture and design trade-offs, see [architecture](architecture.md) and [design decisions](design-decisions.md).

## Interactive RAG queries (`scripts/rag_query.py`)

`scripts/rag_query.py` retrieves evidence and generates a quote-verified, cited LLM answer by default. During generation, `LocalAnswerer` buffers the full structured JSON output from the model, drops claims whose `exact_quote` does not match the cited retrieved text after whitespace normalization, rebuilds the final answer by joining verified `claim [source_id]` sentences, strips unknown bracketed citation IDs, and then emits the checked answer in a single `on_token` callback (or single SSE `token` event when using `--server`) before printing answer-generation latency.

```powershell
uv run python scripts/rag_query.py "Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?" --mode text --text-mode hybrid --text-top-k 30
```

### Providers, outputs, and flags

- **Answer providers & fallback rules:** Supports `nvidia`, `gemini`, and `local` generation providers. Set `GENERATION_PROVIDER` and corresponding API-key/model variables in the process environment (core CLI, server, and main evaluator scripts do **not** load `.env` automatically; only batch runners under `evals/experiments/` call `load_dotenv`).
  - In `auto` mode, if retrieved evidence contains a local visual crop and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set, `LocalAnswerer` tries **Gemini first**, then **NVIDIA**; otherwise it tries **NVIDIA first**, then **Gemini**. If any hosted API key is set and hosted requests fail, `auto` raises an error rather than falling back to `local`; `local` (`Qwen/Qwen3-VL-2B-Instruct`, requires CUDA) is selected in `auto` mode only when no hosted API keys are configured.
  - Note: in current code, explicit `--answer-provider nvidia` also appends `gemini` as a fallback provider whenever `GEMINI_API_KEY` or `GOOGLE_API_KEY` is present in the environment. `--answer-model` overrides the selected provider's model.
- **Generation token cap:** The answer-generation cap is 550 new tokens across providers (covering the full structured JSON `claims` + `answer` response). It is a maximum, not a target; responses truncated mid-JSON fail validation for that provider.
- **Outputs:** Answers include retrieved source IDs. Each run writes a full JSON record (including retrieved chunk text, validated `claims`, `rejected_claims`, and metadata) to a unique file under `outputs/llm_generated_ans/` and prints that file's path. `outputs/rag_runs.jsonl` records compact latency and evidence-ID logs.
- **Display and mode controls:**
  - `--no-stream`: use a standard JSON response / print after completion instead of the `on_token` callback / SSE event transport (both modes emit output only after full JSON claim validation completes).
  - `--no-generate`: save and report retrieved evidence without generating an answer.
  - `--show-details`: print the full JSON record after the answer.
  - `scripts/query.py`: lower-level retrieval-only CLI with JSON output.

### Opt-in query decomposition (`--decompose`)

`--decompose` is designed to split a question into 2–3 focused subqueries, retrieve each independently, and fuse their results with reciprocal-rank fusion (RRF) while passing the original question to answer generation.

- **Current implementation caveat:** `evals/experiments/decomposed_retrieval_pipeline.py::generate_validated()` returns a 2-tuple `(subqueries, validation_metadata)`, whereas `retrieval/multimodal_rag.py` currently assigns `subqueries = generate_validated(...)` without tuple unpacking—so passing `--decompose` to `scripts/rag_query.py` or `scripts/rag_server.py` currently raises `TypeError: list indices must be integers or slices, not str` until unpacked. Batch evaluation via `evals/experiments/decomposed_retrieval_pipeline.py` unpacks the tuple and runs normally.
- `DECOMPOSITION_PROVIDER=auto` uses NVIDIA when `NVIDIA_API_KEY` is set; otherwise it uses the cached local Qwen model (CUDA required).
- Select a provider explicitly with `--decomposition-provider nvidia` or `--decomposition-provider local`.
- Environment variables differ by entry point in current code: interactive `retrieval/multimodal_rag.py` reads `NVIDIA_DECOMPOSITION_MODEL` and `LOCAL_DECOMPOSITION_MODEL`, while batch `evals/experiments/decomposed_retrieval_pipeline.py` reads `NVIDIA_DECOMPOSITION_MODEL` and `QUERY_DECOMPOSITION_LOCAL_MODEL` (falling back to `GENERATION_MODEL`). Override either via `--decomposition-model` (interactive) or `--nvidia-model` / `--local-model` (batch).

#### Example: Self-RAG vs. CRAG with local decomposition and local generation

```powershell
uv run python scripts/rag_query.py "A RAG system can retrieve relevant documents but still produce an unreliable answer. Compare how Self-RAG and Corrective RAG (CRAG) address retrieval failures. Explain how each system detects insufficient or unreliable retrieved evidence, what action it takes next, and how their approaches differ." --mode text --text-top-k 30 --decompose --decomposition-provider local --answer-provider local
```

Flag breakdown:

- `uv run`: runs the command in the project's managed Python environment.
- `python scripts/rag_query.py`: starts the RAG query program.
- Quoted question: the original question. Decomposition generates subqueries for retrieval; answer generation still receives this original question.
- `--mode text`: retrieves text chunks only.
- `--text-top-k 30`: keeps up to 30 text results after retrieval and reranking/fusion.
- `--decompose`: splits the question into 2–3 focused retrieval subqueries, retrieves each independently, and fuses ranked lists with RRF.
- `--decomposition-provider local`: uses the cached local Qwen model to generate subqueries (requires CUDA and locally cached weights).
- `--answer-provider local`: uses a local model to generate the final answer.

**Latency note:** Running both decomposition and answer generation with local LLMs can take longer because each stage performs local inference. To fit models within limited GPU VRAM, the pipeline moves model weights between CUDA and CPU RAM between retrieval, optional visual search, and generation stages. Moving models off the GPU and back adds transfer/reload time; CPU is used to park model weights, not to run the configured Qwen inference. The first run may also include loading weights from disk or the model cache. Actual latency depends on GPU, available system RAM, and cache state. See [hardware and reproducibility](hardware-and-reproducibility.md).

### Generating from a saved retrieval report (`--retrieval-report`)

To stream an answer from a saved per-query retrieval report and local chunk cache without making a new Qdrant call:

```powershell
uv run python scripts/rag_query.py --retrieval-report "<path-to-per-query-report.json>" --saved-top-k 30
```

This requires the corresponding chunk files under `preprocessing/data/chunks/` and a configured answer provider, but does not require Qdrant access. Without `--retrieval-report`, `rag_query.py` runs fresh live retrieval.

### Example test questions

- Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?
- Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?
- Extending context beyond a fixed window: how does reusing the previous segment's hidden states compare with a retrievable memory bank?
- If a one-shot similarity retriever cannot fetch all statements needed for multi-step reasoning, how does interleaving retrieval with reasoning help?
- What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output?
  - **Recorded answer-generation latency: 114.424 s** using local `Qwen3-VL-2B-Instruct` with 30 saved chunks. This single run includes local model setup/loading and excludes retrieval time.

## Pipeline orchestration with `start.ps1`

From the repository root in PowerShell, `start.ps1` orchestrates corpus acquisition, chunking, embedding, and Qdrant indexing. `uv sync` creates the `.venv` used by the script. Set `QDRANT_URL` and `QDRANT_API_KEY` in the current PowerShell session before running pipeline, evaluation, or server modes (`start.ps1` does not load `.env` automatically).

```powershell
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
.\start.ps1
```

The default run processes the full configured corpus and may take a long time. `-Limit N` limits only the downloader to its first `N` configured papers; chunking, embedding, and indexing still operate on the local corpus/cache, so it is not an end-to-end subset evaluation.

Common options:

```powershell
.\start.ps1 -Limit 5                    # Download/extract the first five configured papers; later stages use local artifacts
.\start.ps1 -Force                      # Re-extract source text and refresh GROBID TEI/chunks
.\start.ps1 -ArxivSource extracted-text # Chunk extracted text without requiring uncached GROBID TEI
.\start.ps1 -DownloadOnly -Limit 5      # Download PDFs only; no Qdrant credentials needed
.\start.ps1 -EvaluateOnly               # Evaluate the existing Qdrant index
.\start.ps1 -EvaluateRetrieval          # Ingest, then run the retrieval evaluation
.\start.ps1 -WithVisual                 # Also extract, embed, and index visual regions
.\start.ps1 -Serve                      # Start the persistent RAG server only
```

- `-EvaluateOnly` requires the active index and evaluates at `text@10`, `visual@5`, and `fused@10`, writing `evals/reports/multimodal_retrieval_comparison_v3.json`.
- `-Serve` prints its health-check URL when ready. In another PowerShell window, send a streamed query with:

  ```powershell
  uv run python scripts/rag_query.py "your question" --mode text --server http://127.0.0.1:8765
  ```

  Keep the server window open while it handles queries. After ingestion, `start.ps1` also prints retrieval and streamed-answer commands.

## Chunking strategies, recursive 633-token pipeline, and diagnostics

`preprocessing/chunking.py` and `scripts/ingest_corpus.py` keep the flat 1,900-token GROBID chunker (`--strategy baseline` / `--chunk-strategy baseline`, writing to `preprocessing/data/chunks/` and `qwen3_embeddings`) as the default so existing caches and v3 chunk IDs remain intact, and provide `recursive_grobid` (`633` max tokens, `75` intra-`<div>` `<s>` overlap tokens, `0` cross-section overlap, `120`-token same-major-section merge threshold, parent `<head>` breadcrumbs, `<p>` → `<s>` and `<table>` → `<row>` recursive splitting, and `<back><div type="annex">` appendix recovery):

```powershell
# 1. End-to-end chunking + Qwen3 4-bit embedding + Qdrant upload into an isolated collection
#    (--skip-download reuses the 64 already-downloaded PDFs and cached GROBID TEI XMLs)
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
uv run python -u scripts/ingest_corpus.py --chunk-strategy recursive_grobid --skip-download

# 2. Point interactive queries (or server) at the recursive_grobid corpus & collection, and run with --decompose
$env:RAG_CHUNKS_DIR = "preprocessing/data/chunks_grobid_633_recursive"
$env:RAG_EMBEDDING_DIR = "preprocessing/data/embeddings/chunks_grobid_633_recursive"
$env:QDRANT_COLLECTION = "qwen3_grobid_633_recursive"

uv run python -u scripts/rag_query.py "Compare how Self-RAG and Corrective RAG address retrieval failures." --mode text --text-mode hybrid --dense-candidates 20 --bm25-candidates 5 --text-top-k 30 --decompose

# 3. Audit multi-tokenizer lengths (Yuan, E5-Mistral, Qwen3) and per-paper section retention
uv run python -u preprocessing/diagnostics.py --chunks-dir preprocessing/data/chunks_grobid_633_recursive
```

> **Important label-alignment note for batch evaluations (`decomposed_retrieval_pipeline.py` & `rrf_heatmap_qc44.py`):** Chunk-level metrics (`Recall@K`, `MRR`, `nDCG`) match exact `chunk_id` strings. `evals/datasets/golden_*_v3.jsonl` and `evals/reports/decomposed_retrieval_qc44_input/*_qc44.jsonl` contain baseline `1900/100` chunk IDs (`2005.11401::s002::rag-sequence-model::c000`), whereas `chunks_grobid_633_recursive` produces breadcrumb-qualified IDs (`2005.11401::s002::2-1-models-rag-sequence-model::c000`). Remap `gold_chunk_ids` to `chunks_grobid_633_recursive` before interpreting chunk-ID recall/nDCG on that collection (paper-level `evals/evaluate_golden_retrieval.py` scores `document_id` and works immediately across any chunking strategy).

## Optional ColBERT multi-vector indexing, search, and evaluation

Optional text late-interaction retrieval uses `colbert-ir/colbertv2.0` via FastEmbed (`LateInteractionTextEmbedding`), writing 128-dimensional per-token vectors into a separate `<QDRANT_COLLECTION>_colbert` collection (`MultiVectorComparator.MAX_SIM`, Cosine distance) so the dense/BM25 collection stays untouched. Long chunks are split into overlapping 900-character (`100`-character overlap) windows whose token vectors are concatenated per chunk; at query time, Qdrant `MAX_SIM` candidates are reranked with `BAAI/bge-reranker-v2-m3` (`2,048` tokens, fp16) like the other text modes.

```powershell
# 1. Install the optional FastEmbed dependency
uv sync --extra colbert

# 2. Build or resume the <QDRANT_COLLECTION>_colbert index (or pass --with-colbert to scripts/ingest_corpus.py)
uv run python -u scripts/index_colbert.py --batch-size 16

# 3. Query or run RAG with ColBERT + BGE-M3 reranking
uv run python -u scripts/query.py "How does late interaction compute MaxSim?" --mode colbert --limit 15
uv run python -u scripts/rag_query.py "How does late interaction compute MaxSim?" --mode text --text-mode colbert --text-top-k 15 --decompose

# 4. Run paper-level golden evaluation in ColBERT mode
uv run python -u evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode colbert --k 15 --output evals/reports/golden_colbert_v3.json
```

*(Note: ColBERT indexing and retrieval are implemented in code, but no saved ColBERT benchmark report exists under `evals/reports/` yet.)*

## Evaluation commands

### Golden retrieval evaluation (full v3 set)

Run the golden retrieval evaluator with active Qdrant settings:

```powershell
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 30 --output evals/reports/golden_hybrid_v3.json
```

### No-decomposition baseline vs. query decomposition

Run each original v3 query once through BM25@5 and dense@20 with rank-only RRF (`k=15`):

```powershell
uv run python evals/experiments/original_query_retrieval.py
```

This checkpoints per-query results and writes a macro summary to `evals/reports/original_query_retrieval/summary.md` for direct comparison with `evals/reports/decomposed_retrieval_pipeline/summary.md` (same candidate depths, RRF settings, gold-label eligibility, and metric definitions; does not invoke a decomposition model).

### Weighted RRF 2D grid tuning & heatmaps (Verified Dev-44, fetch-once cached)

Fetch raw `dense@40` and `bm25@20` candidates **once** for the Verified Dev-44 subset (44 strictly audited dev queries), then run offline 5-fold CV sweeps (`k × alpha`) and render PNG heatmaps without re-querying Qdrant:

```powershell
# First run: fetches and caches raw candidates once, then generates heatmaps + summary
uv run python -u evals/experiments/rrf_heatmap_qc44.py

# Subsequent offline experiments on the exact same cache (<1s, zero Qdrant/GPU calls):
uv run python -u evals/experiments/rrf_heatmap_qc44.py --analyze-only --dense-k 20 --bm25-k 5
uv run python -u evals/experiments/rrf_heatmap_qc44.py --analyze-only --dense-k 40 --bm25-k 20
```

Outputs are written under `evals/reports/rrf_tuning_qc44/` (`raw_candidates_qc44.json`, `rrf_heatmap_ndcg10.png`, `rrf_heatmap_recall30.png`, `summary.json`, `summary.md`). Pass `--refresh-cache` only if you intentionally want to re-fetch candidates from Qdrant.

### Focused formula, table, and chart visual retrieval

- **Formula and table diagnostic (`evals/datasets/golden_visual_retrieval_v1.jsonl`):** Six-query set (three formula questions, three table questions) with reviewed text-chunk and visual-region labels. Run standalone hybrid RAG and ColPali without fusion, saving retrieved content in the report:

  ```powershell
  uv run python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_retrieval_v1.jsonl --text-k 15 --visual-k 10 --dense-candidates 20 --bm25-candidates 5 --separate-only --include-retrieved-content --output evals/reports/golden_visual_retrieval_v1.json
  ```

  The report keeps `RAG_hybrid` chunks and `ColPali` visual regions separate (ColPali retrieves page regions, not text chunks). An earlier checked-in run on this six-query diagnostic set is stored at `evals/reports/colpali_formulas_v1.json`.

- **Figure-only chart diagnostic (`evals/datasets/golden_visual_required_v1.jsonl`):** Three chart-reading questions also included in `golden_single_paper_v3.jsonl` (122 single-paper + 276 cross-paper = 398 total; earlier reports have different dataset hashes). These ask about values/comparisons visible in FlashAttention figures that are not stated at that detail in extracted text:

  ```powershell
  uv run python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_required_v1.jsonl --text-k 15 --visual-k 10 --separate-only --include-retrieved-content --output evals/reports/golden_visual_required_v1.json
  ```

  These rows have reviewed visual-region labels and no gold text chunks because the answers are figure-only; score ColPali visual-region recall and treat text chunk recall as not applicable.
