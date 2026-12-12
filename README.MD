# rag-eval

rag-eval is a research codebase for comparing RAG retrieval architectures on a fixed arXiv corpus. It studies evidence retrieval quality alongside latency, storage, compute, and operational trade-offs.

## Current snapshot

- Text ingestion, chunking, Qwen embeddings, Qdrant indexing, dense/BM25/hybrid retrieval, and cross-encoder reranking are implemented.
- Optional ColBERT text retrieval and ColPali-family visual retrieval are available as separate retrieval paths.
- `scripts/rag_query.py` retrieves evidence and generates an evidence-grounded LLM answer by default, streaming answer text as it arrives. There is no validated answer-quality or faithfulness evaluation.
- The runtime query-decomposition run covers 398 v3 queries; 394 have reviewed, nonempty chunk labels and are included in these macro averages. See the [full report](evals/reports/decomposed_retrieval_pipeline/summary.md).
- The default reranker is BGE reranker v2 M3, configured for 2,048-token query/chunk pairs in float16 with inference batch size 1. This is a memory-conscious configuration, not a measured quality improvement.
- Saved benchmark reports are tied to specific datasets, corpus versions, and settings. Treat them as run artifacts, not general rankings.
- Qdrant currently stores dense vectors as float32. Quantization is a planned comparison, not an implemented Qdrant feature.

### Query-decomposition metrics

Macro averages over the same 394 queries with reviewed, nonempty chunk labels. Both runs use corpus version `3d64f850b4d79f430ca2fd66766f5060a01d133a7b58e890622d31328747097c`, BM25@5, dense@20 per query/list, rank-only RRF (`k=15`), and top-30 chunk metrics. Reranking and answer generation are disabled.

| Metric | Original query (no decomposition) | Decomposed queries |
|---|---:|---:|
| BM25@5 union Recall | 31.5% | 40.7% |
| Dense@20 union Recall | 61.6% | 70.1% |
| Candidate Recall | 64.8% | 73.3% |
| Chunk Precision@30 | 13.4% | 10.2% |
| Chunk Recall@30 | 64.8% | 67.3% |
| MRR@30 | 0.594 | 0.582 |
| DCG@30 | 1.358 | 1.363 |
| F1@30 | 0.217 | 0.174 |

The original-query baseline sends each query once to BM25 and dense retrieval. The decomposed run unions results from multiple generated subqueries, so its greater candidate coverage also uses more retrieval calls. The active v3 gold questions and evidence mappings have been verified; precision is measured against those verified labels. See the [original-query baseline report](evals/reports/original_query_retrieval/summary.md) and the [decomposed-query report](evals/reports/decomposed_retrieval_pipeline/summary.md) for per-query results and run details.

BM25@5 and Dense@20 union Recall combine results across the generated subqueries; they are not single-query top-5/top-20 baselines. Precision is measured against the verified golden labels, with retrieved chunks outside the gold set counted as non-matches. Because papers in the corpus can share topics, terminology, and methods, retrieval may return semantically similar chunks that are not labeled relevant. This could contribute to the low measured Precision@30 and, in turn, F1@30, which combines precision and recall. This is a possible contributing factor, not a demonstrated full explanation for the low scores.

### Planned reranker and chunking experiments

Next, compare the current reranker with a no-reranker baseline, then evaluate alternative chunking strategies against the existing section-aware baseline. Keep the query set, evidence labels, corpus, retrieval settings, and token budgets consistent; vary one main factor at a time. Report retrieval quality and latency, plus chunk counts and preprocessing, embedding, and index costs where measured. These experiments are planned; no results are claimed here.

## Quickstart

Requires Python dependencies from `pyproject.toml`, a reachable Qdrant collection, and the environment variables `QDRANT_URL` and `QDRANT_API_KEY`. The default embedding path uses CUDA and Qwen3-Embedding-8B.

```powershell
uv sync
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
uv run python scripts/ingest_corpus.py
uv run python scripts/rag_query.py "Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?" --mode text --text-mode hybrid --text-top-k 30
```

`rag_query.py` streams the generated answer to the terminal by default after retrieval completes and prints answer-generation latency after each answer. It supports NVIDIA, Gemini, and local generation providers; set `GENERATION_PROVIDER` and any corresponding API-key/model variables in the process environment (the scripts do not load `.env` automatically). In `auto` mode, configured hosted providers are used when available; otherwise the default local model is `Qwen/Qwen3-VL-2B-Instruct`, which requires CUDA. `--answer-model` can override the model. The answer uses retrieved evidence and includes its source IDs. Each run writes a full JSON record, including retrieved chunk text and metadata, to a unique file under `outputs/llm_generated_ans/`; the terminal prints that file's path. Use `--no-stream` to wait for the complete answer before printing, `--no-generate` to save and report retrieved evidence without generating an answer, or `--show-details` to also print the full record. `outputs/rag_runs.jsonl` keeps the compact latency and evidence-ID log. The lower-level `scripts/query.py` command remains available for retrieval-only JSON output.

Add `--decompose` to opt into query decomposition. It generates 2–3 subqueries, retrieves each independently, and fuses their results with RRF; answer generation still uses your original question. `DECOMPOSITION_PROVIDER=auto` uses NVIDIA when `NVIDIA_API_KEY` is set, otherwise it uses the cached local Qwen model (CUDA required). Choose a provider with `--decomposition-provider nvidia` or `--decomposition-provider local`. Models can be set with `NVIDIA_DECOMPOSITION_MODEL` or `LOCAL_DECOMPOSITION_MODEL`, or overridden with `--decomposition-model`.
The answer-generation cap is 550 new tokens across providers. It is a maximum, not a target; longer answers can take longer to generate.

Example: run the Self-RAG vs. CRAG question with local query decomposition:

```powershell
uv run python scripts/rag_query.py "A RAG system can retrieve relevant documents but still produce an unreliable answer. Compare how Self-RAG and Corrective RAG (CRAG) address retrieval failures. Explain how each system detects insufficient or unreliable retrieved evidence, what action it takes next, and how their approaches differ." --mode text --text-top-k 30 --decompose --decomposition-provider local --answer-provider local
```

What each part means:

- `uv run`: run the command in the project's managed Python environment.
- `python scripts/rag_query.py`: start the RAG query program.
- The quoted sentence: the original question. Decomposition makes subqueries for retrieval; answer generation still receives this original question.
- `--mode text`: retrieve text chunks only.
- `--text-top-k 30`: keep up to 30 text results after retrieval and reranking/fusion.
- `--decompose`: split the question into 2–3 focused retrieval subqueries, retrieve for each, then combine their ranked results with reciprocal-rank fusion (RRF).
- `--decomposition-provider local`: use the cached local Qwen model to create the subqueries. This requires CUDA and the model weights to be available locally.
- `--answer-provider local`: use a local model to generate the final answer too.

**Latency note:** Running both decomposition and answer generation with local LLMs can take longer because each stage performs inference on your machine. To fit models within limited GPU VRAM, the pipeline moves model weights between CUDA and CPU RAM between retrieval, optional visual search, and generation stages. Moving models off the GPU and back adds transfer/reload time; CPU is used to park model weights, not to run the configured Qwen inference. The first run may also include loading weights from disk or the model cache. Actual latency depends on the GPU, available system RAM, and which weights are already cached.

### Run the pipeline with `start.ps1`

From the repository root in PowerShell, `start.ps1` orchestrates corpus acquisition, chunking, embedding, and Qdrant indexing. `uv sync` creates the `.venv` that the script uses. Set `QDRANT_URL` and `QDRANT_API_KEY` in the current PowerShell session before running pipeline, evaluation, or server modes; `start.ps1` does not load `.env` automatically.

```powershell
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
.\start.ps1
```

The default run processes the configured corpus and may take a long time. `-Limit N` limits the downloader to its first N configured papers; chunking, embedding, and indexing then operate on the local corpus/cache, so it is not an end-to-end subset evaluation. Common options:

```powershell
.\start.ps1 -Limit 5                    # Download/extract the first five configured papers; later stages use local artifacts
.\start.ps1 -Force                      # Re-extract source text and refresh GROBID TEI/chunks
.\start.ps1 -ArxivSource extracted-text # Chunk extracted text without requiring uncached GROBID TEI
.\start.ps1 -DownloadOnly -Limit 5      # Download PDFs only; no Qdrant credentials are needed
.\start.ps1 -EvaluateOnly               # Evaluate the existing Qdrant index
.\start.ps1 -EvaluateRetrieval          # Ingest, then run the retrieval evaluation
.\start.ps1 -WithVisual                 # Also extract, embed, and index visual regions
.\start.ps1 -Serve                      # Start the persistent RAG server only
```

`-EvaluateOnly` requires the active index and evaluates at text@10, visual@5, and fused@10, writing `evals/reports/multimodal_retrieval_comparison_v3.json`. `-Serve` prints its health-check URL when ready; in another PowerShell window, send a streamed query with `uv run python scripts/rag_query.py "your question" --mode text --server http://127.0.0.1:8765`. The server window must remain open while it handles queries. After ingestion, the script also prints retrieval and streamed-answer commands.

Example questions:

- Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?
- Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?
- Extending context beyond a fixed window: how does reusing the previous segment's hidden states compare with a retrievable memory bank?
- If a one-shot similarity retriever cannot fetch all statements needed for multi-step reasoning, how does interleaving retrieval with reasoning help?
- What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output? **Recorded answer-generation latency: 114.424 s** using local Qwen3-VL-2B-Instruct with 30 saved chunks. This one run includes local model setup/loading and excludes retrieval time.

To stream an answer from a saved per-query retrieval report and local chunk cache, pass the report file. The question and ranked evidence are read from the report, so this does not make a new Qdrant retrieval:

```powershell
uv run python scripts/rag_query.py --retrieval-report "<path-to-per-query-report.json>" --saved-top-k 30
```

This requires the corresponding chunk files under `preprocessing/data/chunks/` and a configured answer provider, but does not require Qdrant access. Without `--retrieval-report`, `rag_query.py` performs a new live retrieval.

Run the golden retrieval evaluator with the same Qdrant settings:

```powershell
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 30 --output evals/reports/golden_hybrid_v3.json
```

To measure the no-decomposition baseline on the same reviewed v3 chunk-label queries used by the decomposition report, run each original query once through BM25@5 and dense@20:

```powershell
uv run python evals/experiments/original_query_retrieval.py
```

The script checkpoints per-query results and writes a macro summary to `evals/reports/original_query_retrieval/summary.md`. Compare it with `evals/reports/decomposed_retrieval_pipeline/summary.md`; both use the same candidate depths, RRF settings, gold-label eligibility, and chunk metric definitions. These runs retrieve directly from Qdrant and do not call a query-decomposition model.

### Focused formula and table retrieval

`evals/datasets/golden_visual_retrieval_v1.jsonl` is a separate six-query set: three formula questions and three table questions. Each query has reviewed text-chunk and visual-region labels. The active v3 set now includes three additional chart-reading questions in `golden_single_paper_v3.jsonl` (122 single-paper + 276 cross-paper = 398 total); reports from before this update have different dataset hashes. Run standalone hybrid RAG and ColPali retrieval without fusion, with the returned text and region metadata in the report:

```powershell
uv run python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_retrieval_v1.jsonl --text-k 15 --visual-k 10 --dense-candidates 20 --bm25-candidates 5 --separate-only --include-retrieved-content --output evals/reports/golden_visual_retrieval_v1.json
```

The report keeps `RAG_hybrid` chunks and `ColPali` visual regions in separate result lists. ColPali retrieves page regions, not text chunks.

For a focused visual test, `evals/datasets/golden_visual_required_v1.jsonl` contains the same three chart questions added to the single-paper v3 set. They ask about values/comparisons visible in FlashAttention figures but not stated at that detail in the extracted text. Run this small subset separately:

```powershell
uv run python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_required_v1.jsonl --text-k 15 --visual-k 10 --separate-only --include-retrieved-content --output evals/reports/golden_visual_required_v1.json
```

This set scores ColPali visual-region recall. Its rows have no gold text chunks because the target answers are figure-only; text retrieval can still return the paper's general discussion, but chunk recall is not applicable to these labels.

## Hardware note

The default embedding and local generation paths target CUDA. To fit limited GPU VRAM, the query pipeline moves models between CUDA and CPU RAM between stages; this lowers simultaneous GPU memory use but adds loading and transfer latency. See [hardware and reproducibility](docs/hardware-and-reproducibility.md) for which models move, how cache clearing works, and the CPU/RAM requirements.

## Repository layout

See [the repository layout guide](docs/repository-layout.md) for the source, data, evaluation, and local artifact directories.

## Documentation

- [Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [Evaluation methodology](docs/evaluation-methodology.md)
- [Learnings](docs/learnings.md) · [Hardware and reproducibility](docs/hardware-and-reproducibility.md) · [Roadmap and limitations](docs/roadmap-and-limitations.md)
- Experiments: [embeddings](docs/experiments/01-embedding-model-comparison.md), [hybrid vs dense](docs/experiments/02-hybrid-vs-dense.md), [reranking](docs/experiments/03-reranking.md), [Qdrant quantization](docs/experiments/04-qdrant-quantization.md)

Project details and implementation status are summarized in these docs. See `evals/reports/` for run-specific output and `evals/datasets/` for versioned retrieval labels.
