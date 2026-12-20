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

- **MiniLM 512-token baseline (`golden_cross_paper_v3.jsonl`, `n = 276`, hybrid, `K=5`, `candidate_limit=100`):** Recorded in [`evals/reports/reranker_minilm.json`](../../evals/reports/reranker_minilm.json): paper precision@5 `0.239`, recall@5 `0.598`, F1@5 `0.342`; reviewed-chunk precision@5 `0.254`, recall@5 `0.230`, F1@5 `0.238`; required-document-set coverage `0.308`.
- **BGE-M3 2,048-token float16 (`batch_size=1`) completed runs:** While an initial pre-mitigation BGE-M3 attempt exited during inference on the 6 GB GPU, the float16 + batch-size-1 configuration has since completed two checked-in evaluations:
  1. **Fixed-candidate-pool reranking on Verified Dev-44 (`n = 44`, `K=20/25/30`):** Scoring the saved decomposed candidate pools (`BM25@5 ∪ Dense@20` per subquery, mean `38.8` unique candidates/query) with `BAAI/bge-reranker-v2-m3` (`max_length=2048`, `float16`, `batch_size=1`) lifted **MRR@25 from `0.325 → 0.416` (+28% relative)**, **nDCG@25 from `0.356 → 0.426`**, and **Chunk Recall@25 from `63.9% → 65.2%`** over saved RRF on the exact same candidates ([`evals/reports/decomposed_retrieval_qc44_reranked/summary.md`](../../evals/reports/decomposed_retrieval_qc44_reranked/summary.md), logged in [`debugging/chunk_retrieval/README.md`](../../debugging/chunk_retrieval/README.md)).
  2. **Full v3 live multimodal retrieval run (`n = 398`, `K=15`):** Completed all 398 v3 queries end-to-end with `BAAI/bge-reranker-v2-m3` (`2048`, `float16`, `batch_size=1`, `text_retrieval_total = 693.05 s` across four candidate sweeps) in [`evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json`](../../evals/reports/golden_text_visual_v3_k15_dense20_bm25_5.json).
- **Remaining full-corpus ablation:** A direct `evaluate_golden_retrieval.py` rerun matching `reranker_minilm.json` (`n = 276` cross-paper or full `n = 394` chunk-labeled v3, identical `K=5`/`30` and `candidate_limit=100`, comparing `MiniLM-512` vs. `BGE-M3-2048` vs. no-reranker) has not yet been executed.

## Takeaway

Long-context cross-encoder reranking (`BAAI/bge-reranker-v2-m3`, 2,048 tokens, fp16, batch size 1) runs reliably within 6 GB VRAM and substantially improves top-rank ordering (`MRR@25` `0.325 → 0.416`) over unreranked RRF on the 44-query Verified Dev-44 cohort, though it cannot recover gold chunks missed at candidate generation. Run the matched full-corpus ablation to quantify full-v3 quality lift and per-query latency overhead against `MiniLM-512` and unreranked RRF.
