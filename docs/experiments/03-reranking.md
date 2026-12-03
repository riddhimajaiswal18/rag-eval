# 03 — Reranking

## Question

How much does cross-encoder reranking improve evidence ordering, and what query-time cost does it add?

## Setup

The current text retrieval modes apply a cross-encoder to retrieved candidates. The former default `cross-encoder/ms-marco-MiniLM-L-6-v2` has a 512-position limit ([model config](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/blob/main/config.json)), while chunks are capped at 1,900 tokens. Sentence Transformers truncates longer query/document pairs to the configured/model maximum ([CrossEncoder docs](https://www.sbert.net/docs/package_reference/cross_encoder/model.html)), so long chunks could be truncated before scoring. The default is now `BAAI/bge-reranker-v2-m3`, configured for 2,048 tokens per pair, float16, and batch size 1. BGE M3 supports up to 8,194 positions ([model config](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/main/config.json)).

The golden evaluator accepts `--reranker-model`, `--reranker-max-length`, and `--reranker-batch-size`. For a controlled comparison, use the same dataset, corpus version, retrieval mode, `K`, and candidate limit. The 2,048-token setting is the current mitigation for 1,900-token chunks; the pair limit includes query and special tokens, so long queries or tokenizer differences may still cause truncation.

Example (run both commands with the same dataset and remaining retrieval settings):

```powershell
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 5 --candidate-limit 100 --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --reranker-max-length 512 --reranker-batch-size 1 --output evals/reports/reranker_minilm.json
uv run python evals/evaluate_golden_retrieval.py evals/datasets/golden_cross_paper_v3.jsonl --mode hybrid --k 5 --candidate-limit 100 --reranker-model BAAI/bge-reranker-v2-m3 --reranker-max-length 2048 --reranker-batch-size 1 --output evals/reports/reranker_bge_m3_2048.json
```

The evaluator checkpoint signature includes model, max length, batch size, and precision, preventing incompatible runs from being resumed together.

## Result

Baseline reranker evaluation on `golden_cross_paper_v3.jsonl` completed over 276 queries (hybrid, K=5, candidate limit 100): paper precision@5 0.239, recall@5 0.598, F1@5 0.342; reviewed-chunk precision@5 0.254, recall@5 0.230, F1@5 0.238; required-document-set coverage 0.308. These are measured with the 512-position MiniLM reranker.

The earlier BGE-M3 2,048-token attempt did not complete: the process exited during initial inference after loading weights on the then-available 6 GB GPU, at batch sizes 32, 4, and 1, without an error message or report. The current default uses float16 and batch size 1 as a memory mitigation. No long-context quality or latency result is available; rerun the controlled comparison before treating the change as a quality improvement.

## Takeaway

Reranking is an implemented second stage with a compute/latency cost. Quantify its effect through an ablation with a fixed candidate pool and report both quality and timing.
