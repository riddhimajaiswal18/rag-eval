# RagAndEval

RagAndEval is a research codebase for comparing RAG retrieval architectures on a fixed arXiv corpus. It studies evidence retrieval quality alongside latency, storage, compute, and operational trade-offs.

## Current snapshot

- Text ingestion, chunking, Qwen embeddings, Qdrant indexing, dense/BM25/hybrid retrieval, and cross-encoder reranking are implemented.
- Optional ColBERT text retrieval and ColPali-family visual retrieval are available as separate retrieval paths.
- Retrieval evaluation exists; answer generation is optional, but there is no validated answer-quality or faithfulness evaluation.
- The default reranker is BGE reranker v2 M3, configured for 2,048-token query/chunk pairs in float16 with inference batch size 1. This is a memory-conscious configuration, not a measured quality improvement.
- Saved benchmark reports are tied to specific datasets, corpus versions, and settings. Treat them as run artifacts, not general rankings.
- Qdrant currently stores dense vectors as float32. Quantization is a planned comparison, not an implemented Qdrant feature.

## Reranker input bug and current mitigation

The previous default, `cross-encoder/ms-marco-MiniLM-L-6-v2`, supports at most 512 tokens for the combined query and chunk. Since chunks can be as large as 1,900 tokens, the reranker could score a truncated view of a chunk. The current default is `BAAI/bge-reranker-v2-m3`, whose configuration supports up to 8,194 positions; the pipeline currently caps each pair at 2,048 tokens. The pair budget includes the query and special tokens, so unusually long queries or tokenizer differences can still cause truncation. [BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [BGE model configuration](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/config.json)

For the 6 GB RTX 3050 target, reranking defaults to float16 and batch size 1 to reduce peak memory. A previous BGE run did not complete in the then-current environment, so this configuration still needs a live retrieval/evaluation run. Keep MiniLM available with `--reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-max-length 512` for a controlled baseline; compare both on the same corpus version, query set, candidate pool, and K. The previous MiniLM report predates the current precision setting, so rerun both models under the current configuration for a direct comparison.

## Quickstart

Requires Python dependencies from `pyproject.toml`, a reachable Qdrant collection, and the environment variables `QDRANT_URL` and `QDRANT_API_KEY`. The default embedding path uses CUDA and Qwen3-Embedding-8B.

```powershell
uv sync
$env:QDRANT_URL = "https://your-cluster-url"
$env:QDRANT_API_KEY = "your-qdrant-key"
python scripts/ingest_corpus.py
python scripts/query.py "your question" --mode hybrid --limit 10
```

Run the golden retrieval evaluator with the same Qdrant settings:

```powershell
python evals/evaluate_golden_retrieval.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 10 --output evals/reports/golden_hybrid_v3.json
```

### Focused formula and table retrieval

`evals/datasets/golden_visual_retrieval_v1.jsonl` is a separate six-query set: three formula questions and three table questions. Each query has reviewed text-chunk and visual-region labels. The active v3 set now includes three additional chart-reading questions in `golden_single_paper_v3.jsonl` (122 single-paper + 276 cross-paper = 398 total); reports from before this update have different dataset hashes. Run standalone hybrid RAG and ColPali retrieval without fusion, with the returned text and region metadata in the report:

```powershell
python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_retrieval_v1.jsonl --text-k 15 --visual-k 10 --dense-candidates 20 --bm25-candidates 5 --separate-only --include-retrieved-content --output evals/reports/golden_visual_retrieval_v1.json
```

The report keeps `RAG_hybrid` chunks and `ColPali` visual regions in separate result lists. ColPali retrieves page regions, not text chunks.

For a focused visual test, `evals/datasets/golden_visual_required_v1.jsonl` contains the same three chart questions added to the single-paper v3 set. They ask about values/comparisons visible in FlashAttention figures but not stated at that detail in the extracted text. Run this small subset separately:

```powershell
python evals/evaluate_multimodal_retrieval.py evals/datasets/golden_visual_required_v1.jsonl --text-k 15 --visual-k 10 --separate-only --include-retrieved-content --output evals/reports/golden_visual_required_v1.json
```

This set scores ColPali visual-region recall. Its rows have no gold text chunks because the target answers are figure-only; text retrieval can still return the paper's general discussion, but chunk recall is not applicable to these labels.

### Query routing: what was tried and why it changed

An initial query-only keyword heuristic tried to send queries containing phrases such as “show the diagram,” “display the chart,” or “show the table” to visual retrieval, and other queries to text retrieval. It was removed because wording is a weak signal: questions can depend on arrows, spatial relations, or plotted values without naming a visual. No learned routing/classification model was used. The retrieval models are separate: Qwen3-Embedding-8B encodes text queries, BM25 searches indexed text, BAAI/bge-reranker-v2-m3 reranks text candidates, and SauerkrautLM-ColQwen3-1.7b-Turbo retrieves visual regions. Qwen3-VL-2B-Instruct is an optional answer-generation model, not a router. The pivot is to investigate corpus-aware routing that can use the available text and visual evidence for a paper; that is future work and has not been evaluated yet. See [design decisions](docs/design-decisions.md) and [evaluation methodology](docs/evaluation-methodology.md).

## Findings and status

- A historical embedding comparison found higher recall for Qwen3-Embedding-8B and faster encoding/querying for Yuan on that run; it predates current section-qualified chunk IDs. See [experiment 01](docs/experiments/01-embedding-model-comparison.md).
- Hybrid retrieval, reranking, and visual retrieval need to be compared on the same current evidence labels and settings before drawing general conclusions.
- Current Qdrant vectors are float32. The optional int8 archive is a cache export diagnostic, not a quantized Qdrant index.
- The available generation path does not establish answer faithfulness, and visual evidence labels are sparse or unreviewed.

## Hardware note

The default embedding and local generation paths target CUDA. Model size, VRAM, RAM, disk, and CUDA compatibility affect feasibility; consult [hardware and reproducibility](docs/hardware-and-reproducibility.md) before running large jobs.

## Documentation

- [Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [Evaluation methodology](docs/evaluation-methodology.md)
- [Learnings](docs/learnings.md) · [Hardware and reproducibility](docs/hardware-and-reproducibility.md) · [Roadmap and limitations](docs/roadmap-and-limitations.md)
- Experiments: [embeddings](docs/experiments/01-embedding-model-comparison.md), [hybrid vs dense](docs/experiments/02-hybrid-vs-dense.md), [reranking](docs/experiments/03-reranking.md), [Qdrant quantization](docs/experiments/04-qdrant-quantization.md)

Project details and implementation status are summarized in these docs. See `evals/reports/` for run-specific output and `evals/datasets/` for versioned retrieval labels.
