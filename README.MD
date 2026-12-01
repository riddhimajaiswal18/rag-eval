# RagAndEval

RagAndEval is a research codebase for comparing RAG retrieval architectures on a fixed arXiv corpus. It studies evidence retrieval quality alongside latency, storage, compute, and operational trade-offs.

## Current snapshot

- Text ingestion, chunking, Qwen embeddings, Qdrant indexing, dense/BM25/hybrid retrieval, and cross-encoder reranking are implemented.
- Optional ColBERT text retrieval and ColPali-family visual retrieval are available as separate retrieval paths.
- Retrieval evaluation exists; answer generation is optional, but there is no validated answer-quality or faithfulness evaluation.
- Saved benchmark reports are tied to specific datasets, corpus versions, and settings. Treat them as run artifacts, not general rankings.
- Qdrant currently stores dense vectors as float32. Quantization is a planned comparison, not an implemented Qdrant feature.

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
