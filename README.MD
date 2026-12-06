# RagAndEval

RagAndEval is a research codebase for comparing RAG retrieval architectures on a fixed arXiv corpus. It studies evidence retrieval quality alongside latency, storage, compute, and operational trade-offs.

## Current snapshot

- Text ingestion, chunking, Qwen embeddings, Qdrant indexing, dense/BM25/hybrid retrieval, and cross-encoder reranking are implemented.
- Optional ColBERT text retrieval and ColPali-family visual retrieval are available as separate retrieval paths.
- Retrieval evaluation exists; answer generation is optional, but there is no validated answer-quality or faithfulness evaluation.
- The runtime query-decomposition run covers 398 v3 queries; 394 have reviewed, nonempty chunk labels and are included in these macro averages. See the [full report](evals/reports/decomposed_retrieval_pipeline/summary.md).
- The default reranker is BGE reranker v2 M3, configured for 2,048-token query/chunk pairs in float16 with inference batch size 1. This is a memory-conscious configuration, not a measured quality improvement.
- Saved benchmark reports are tied to specific datasets, corpus versions, and settings. Treat them as run artifacts, not general rankings.
- Qdrant currently stores dense vectors as float32. Quantization is a planned comparison, not an implemented Qdrant feature.

### Query-decomposition metrics

| Metric | Macro average over 394 eligible queries |
|---|---:|
| BM25@5 union Recall | 40.7% |
| Dense@20 union Recall | 70.1% |
| Combined candidate Recall | 73.3% |
| Chunk Precision@30 | 10.2% |
| Chunk Recall@30 | 67.3% |
| MRR@30 | 0.582 |
| DCG@30 | 1.363 |
| F1@30 | 0.174 |

BM25@5 and Dense@20 union Recall combine results across the generated subqueries; they are not single-query top-5/top-20 baselines. Precision is measured against the available golden labels; retrieved chunks without labels count as non-matches, though they may be unjudged. Because papers in the corpus can share topics, terminology, and methods, retrieval may return semantically similar chunks that are not in the gold set. This could contribute to the low measured Precision@30 and, in turn, F1@30, which combines precision and recall. The golden dataset may also omit chunks that could reasonably be relevant, limiting how completely precision can be judged. These are possible contributing factors and evaluation limitations, not a demonstrated full explanation for the low scores.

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

## Hardware note

The default embedding and local generation paths target CUDA. Model size, VRAM, RAM, disk, and CUDA compatibility affect feasibility; consult [hardware and reproducibility](docs/hardware-and-reproducibility.md) before running large jobs.

## Repository layout

See [the repository layout guide](docs/repository-layout.md) for the source, data, evaluation, and local artifact directories.

## Documentation

- [Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [Evaluation methodology](docs/evaluation-methodology.md)
- [Learnings](docs/learnings.md) · [Hardware and reproducibility](docs/hardware-and-reproducibility.md) · [Roadmap and limitations](docs/roadmap-and-limitations.md)
- Experiments: [embeddings](docs/experiments/01-embedding-model-comparison.md), [hybrid vs dense](docs/experiments/02-hybrid-vs-dense.md), [reranking](docs/experiments/03-reranking.md), [Qdrant quantization](docs/experiments/04-qdrant-quantization.md)

Project details and implementation status are summarized in these docs. See `evals/reports/` for run-specific output and `evals/datasets/` for versioned retrieval labels.
