# Query decomposer comparison on 44 development questions

![Macro recall at 10, 15 and 20 after BGE reranking](figures/query-decomposer-recall.svg)

## Setup

The [local run](../../evals/reports/recompare_qwen_local/summary.json) and [external LLM run](../../evals/reports/recompare_blind_llm/summary.json) use the same 44 questions, 91 gold query–chunk assignments and recursive GROBID 633/75 corpus. The corpus contains 2,519 chunks. These are development questions used in earlier tuning.

The blind LLM is designated **ChatGPT Free** for this comparison. It received each original question and instructions for dividing it into subqueries. It received no corpus chunks, gold labels or retrieval results. The exact model ID used for the saved run was not recorded. OpenAI's [model selection guide](https://help.openai.com/en/articles/20001354-choosing-a-model-in-chatgpt) currently lists GPT-6 Luna as the Free default, which does not establish the model used for this historical run.

The single-query baseline retrieves dense@40 and BM25@20. Each decomposed arm retrieves dense@30 and BM25@10 per subquery and excludes the original query from its fusion. All arms use weighted RRF with dense weight 0.65 and k=30, then BGE reranks the top 30 fused candidates against the original question. The local model is Qwen3-VL-2B-Instruct. The external model ID was not recorded.

## Results

| Metric | Single 40/20 | Local Qwen 30/10 | External LLM 30/10 |
| --- | ---: | ---: | ---: |
| Recall@10 | 60.04% | 56.63% | 64.77% |
| Recall@15 | 69.51% | 66.29% | 75.00% |
| Recall@20 | 71.40% | 69.70% | 78.22% |
| Recall@30 | 84.66% | 75.57% | 84.66% |
| Precision@10 | 10.68% | 10.23% | 11.59% |
| F1@10 | 17.50% | 16.71% | 18.99% |
| MRR@30 | 0.4712 | 0.4611 | 0.4828 |
| nDCG@30 | 0.5216 | 0.4832 | 0.5285 |
| Gold@30 | 72/91 | 62/91 | 72/91 |

Recall is macro-averaged across questions. Gold counts sum query–chunk assignments. The chart omits Recall@30 because BGE can only reorder its 30 input candidates. Recall@30 measures candidate coverage, while smaller cutoffs also reflect the ordering. Single-query retrieval and external decomposition happened to retain the same amount of gold at 30. This equality is not guaranteed.

## JSON validation and retries

The local decomposer's Python validator checks the response structure and requires 2–3 distinct subqueries with the required fields. On a validation or JSON parsing error, `generate_validated` sends the error and instructions for a corrected JSON object in `format_feedback` on the next attempt. It allows up to three repair retries. The local model receives the original query and feedback in the next prompt.

After retries, the code can salvage usable subqueries or fall back to the original question. The comparison runner saves the chosen subqueries but discards the validation metadata. The saved summary therefore cannot establish how many retries failed or how much of the recall difference came from format failures. Valid JSON alone does not establish that a subquery preserves the question's meaning.

An [earlier local run](../../debugging/chunk_retrieval/README.md) recorded one example, cross_007, that exhausted three repair retries and retained one usable subquery. That run used a different corpus version and does not supply a failure rate for the comparison above.

## Artifacts and limits

- [Comparison runner](../../evals/experiments/compare_full_corpus_qc44.py)
- [Question and gold labels, single-paper](../../evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_input/single_paper_qc44_grobid633.jsonl) and [cross-paper](../../evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_input/cross_paper_qc44_grobid633.jsonl)
- [Local subqueries](../../evals/reports/recompare_qwen_local/decompositions.json) and [external LLM subqueries](../../evals/experiments/qc44_blind_subqueries.json)
- [Validation and retry code](../../evals/experiments/decomposed_retrieval_pipeline.py)

The external LLM’s subqueries led to earlier gold rankings in this comparison. Decomposition adds model and retrieval calls. Matched latency, cost and final-answer quality were not measured.

## BGE without weighted RRF — optional comparison

The [runner](../../evals/experiments/compare_full_corpus_qc44.py) accepts `--bge-union` with `--bounded-llm` and a positive `--rerank-candidates`. It adds an arm for each strategy that deduplicates all returned dense and BM25 chunks by ID and scores the whole union with BGE against the original question. No wRRF is used for those arms. The final output is limited to the requested candidate count after BGE scoring.

This compares the existing wRRF → BGE pipeline with direct BGE on the union. The direct arm may score more pairs, so report its input count alongside quality and measure latency separately. The summary records mean BGE input counts and per-query results record individual counts. No new results have been measured for this option.

Reuse the saved external-LLM retrieval cache in a new output directory to avoid overwriting the earlier results.

```powershell
.\.venv\Scripts\python.exe -u evals/experiments/compare_full_corpus_qc44.py `
  --decompositions-file evals/experiments/qc44_blind_subqueries.json `
  --bounded-llm --rerank-candidates 30 --bge-union `
  --retrieval-cache evals/reports/recompare_blind_llm/raw_bounded_rankings.json `
  --output-dir evals/reports/recompare_blind_bge_union
```
