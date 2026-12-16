# Repository layout

This repository is organized by pipeline stage and research artifact. Keep these paths stable: scripts, caches, reports, and evaluation datasets refer to them directly.

- `download_corpus/`: acquisition code and downloaded corpus inputs in `rag_corpus/`.
- `preprocessing/`: extraction, chunking, and embedding code; generated TEI, chunks, embeddings, and visual artifacts live under ignored `preprocessing/data/`.
- `retrieval/`: Qdrant setup, retrieval, and optional text/visual indexing.
- `generation/`: optional local answer-generation code.
- `evals/datasets/`: versioned benchmark questions and evidence labels.
- `evals/experiments/`: evaluation and retrieval experiment runners.
- `evals/reports/`: run outputs, checkpoints, and historical reports. Preserve these with their dataset/configuration provenance.
- `evals/embeddings/`: historical embedding-comparison code and artifacts.
- `scripts/`: ingestion, query, indexing, and service entry points.
- `tests/`: focused local tests.
- `docs/`: architecture, CLI/workflow guides (`cli-and-workflows.md`), methods, decisions, and experiment notes.
- `models/`, `.venv/`, `.uv-cache/`, `.deepeval/`, and `.agents/`: local model, environment, cache, or agent state; these are not source modules.
- `outputs/`: local workspace outputs. It is ignored by Git and is separate from reproducible evaluation reports.

The chunk-retrieval experiment log is maintained in `docs/experiments/chunk-retrieval-investigations.md`. The old `debugging/chunk_retrieval/README.md` path remains as a compatibility pointer for historical links.
