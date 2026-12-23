# QC44 retrieval selection and results

## Later comparison of local and blind decomposition

The [three-method comparison](query-decomposer-recomparison.md) includes the chart and results for single-query 40/20, local Qwen 30/10 and external blind LLM 30/10. All use BGE input 30. Recall@30 measures coverage of those candidates and cannot show changes in their order after reranking. The chart therefore shows Recall@10, @15 and @20. The full table retains Recall@30.

## Locked configuration for the next evaluation

1. Keep the original question and generate 2–3 blind subqueries using the fixed [QC44 decomposition specification](../../evals/experiments/qc44_blind_subqueries.json) for this development comparison.
2. Retrieve dense@30 and BM25@10 for each query string, including the original.
3. Deduplicate by chunk ID and fuse with weighted RRF, using dense weight 0.65, BM25 weight 0.35 and k=30. Each query contributes its own ranked lists with the same weights.
4. Pass the top 30 fused chunks to `BAAI/bge-reranker-v2-m3`, scoring each chunk against the original question. Return the top 25.
5. Select primarily on macro Recall@25. Report precision, F1, MRR, DCG, nDCG and gold counts at 25, with smaller cutoffs and retrieval/reranker cost as supporting measures.

The input of 30 and output of 25 follow the best measured Recall@25 among the tested BGE input sizes. This is a **locked configuration for the next evaluation**, not a measured result for the original-plus-subqueries pipeline. The saved LLM runs used subqueries alone. Adding the original changes the candidate lists and requires a fresh QC44 comparison before held-out testing. The existing runner does not yet implement original-plus-subqueries for the bounded LLM arm.

## Measured QC44 comparisons

All rows use the recursive GROBID 633/75 corpus with 2,519 chunks, 44 development queries and 91 gold assignments. The single-query arm uses dense@40/BM25@20. The LLM arm uses dense@30/BM25@10 per subquery, excluding the original. Both use wRRF alpha=0.65 and k=30. BGE scores against the original question. These queries were used in tuning, so the results are development results.

Macro metrics average per-query values. Gold counts sum query–chunk assignments. Precision uses the number of returned chunks at each cutoff. BGE input K limits the evaluated pool to K, so cutoffs beyond K include only the available reranked chunks.

### wRRF only

[Saved results](../../evals/reports/qc44_single_vs_llm_30_10_wrrf/summary.json)

| Strategy | K | Recall | Precision | F1 | MRR | DCG | nDCG | Gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single 40/20 | 10 | 62.12% | 10.91% | 17.91% | 0.4572 | 0.6418 | 0.4513 | 48/91 |
| Single 40/20 | 15 | 65.91% | 7.88% | 13.72% | 0.4625 | 0.6659 | 0.4643 | 52/91 |
| Single 40/20 | 20 | 71.97% | 6.70% | 12.02% | 0.4666 | 0.7041 | 0.4838 | 59/91 |
| Single 40/20 | 25 | 79.55% | 6.09% | 11.12% | 0.4676 | 0.7435 | 0.5048 | 67/91 |
| Single 40/20 | 30 | 84.66% | 5.45% | 10.10% | 0.4684 | 0.7667 | 0.5178 | 72/91 |
| Single 40/20 | 40 | 85.80% | 4.15% | 7.82% | 0.4684 | 0.7712 | 0.5206 | 73/91 |
| Single 40/20 | 50 | 87.50% | 3.53% | 6.71% | 0.4684 | 0.7796 | 0.5248 | 75/91 |
| LLM 30/10 | 10 | 65.34% | 11.36% | 18.67% | 0.3971 | 0.6039 | 0.4351 | 50/91 |
| LLM 30/10 | 15 | 71.78% | 8.79% | 15.24% | 0.4019 | 0.6515 | 0.4581 | 58/91 |
| LLM 30/10 | 20 | 75.76% | 7.16% | 12.80% | 0.4032 | 0.6783 | 0.4710 | 63/91 |
| LLM 30/10 | 25 | 82.20% | 6.27% | 11.45% | 0.4053 | 0.7081 | 0.4883 | 69/91 |
| LLM 30/10 | 30 | 84.66% | 5.45% | 10.10% | 0.4053 | 0.7220 | 0.4951 | 72/91 |
| LLM 30/10 | 40 | 89.20% | 4.38% | 8.25% | 0.4053 | 0.7444 | 0.5069 | 77/91 |
| LLM 30/10 | 50 | 91.10% | 3.70% | 7.05% | 0.4053 | 0.7568 | 0.5121 | 80/91 |

### BGE input 30

[Saved results](../../evals/reports/qc44_bge_rerank_30/summary.json)

| Strategy | K | Recall | Precision | F1 | MRR | DCG | nDCG | Gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single 40/20 | 10 | 60.04% | 10.68% | 17.50% | 0.4579 | 0.6438 | 0.4479 | 47/91 |
| Single 40/20 | 15 | 69.51% | 8.33% | 14.49% | 0.4671 | 0.6927 | 0.4784 | 55/91 |
| Single 40/20 | 20 | 71.40% | 6.48% | 11.63% | 0.4684 | 0.7036 | 0.4843 | 57/91 |
| Single 40/20 | 25 | 79.55% | 6.00% | 10.96% | 0.4704 | 0.7483 | 0.5074 | 66/91 |
| Single 40/20 | 30 | 84.66% | 5.45% | 10.10% | 0.4712 | 0.7763 | 0.5216 | 72/91 |
| Single 40/20 | 40 | 84.66% | 5.45% | 10.10% | 0.4712 | 0.7763 | 0.5216 | 72/91 |
| Single 40/20 | 50 | 84.66% | 5.45% | 10.10% | 0.4712 | 0.7763 | 0.5216 | 72/91 |
| LLM 30/10 | 10 | 64.77% | 11.59% | 18.99% | 0.4733 | 0.6781 | 0.4669 | 51/91 |
| LLM 30/10 | 15 | 75.00% | 9.09% | 15.79% | 0.4805 | 0.7314 | 0.4991 | 60/91 |
| LLM 30/10 | 20 | 78.22% | 7.27% | 13.03% | 0.4818 | 0.7527 | 0.5095 | 64/91 |
| LLM 30/10 | 25 | 82.58% | 6.27% | 11.46% | 0.4828 | 0.7776 | 0.5222 | 69/91 |
| LLM 30/10 | 30 | 84.66% | 5.45% | 10.10% | 0.4828 | 0.7918 | 0.5285 | 72/91 |
| LLM 30/10 | 40 | 84.66% | 5.45% | 10.10% | 0.4828 | 0.7918 | 0.5285 | 72/91 |
| LLM 30/10 | 50 | 84.66% | 5.45% | 10.10% | 0.4828 | 0.7918 | 0.5285 | 72/91 |

### BGE input 40

[Saved results](../../evals/reports/qc44_bge_rerank_40/summary.json)

| Strategy | K | Recall | Precision | F1 | MRR | DCG | nDCG | Gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single 40/20 | 10 | 60.04% | 10.68% | 17.50% | 0.4530 | 0.6361 | 0.4441 | 47/91 |
| Single 40/20 | 15 | 66.48% | 8.03% | 13.96% | 0.4583 | 0.6722 | 0.4652 | 53/91 |
| Single 40/20 | 20 | 70.27% | 6.36% | 11.43% | 0.4611 | 0.6887 | 0.4759 | 56/91 |
| Single 40/20 | 25 | 71.97% | 5.27% | 9.65% | 0.4621 | 0.6986 | 0.4808 | 58/91 |
| Single 40/20 | 30 | 79.55% | 5.00% | 9.27% | 0.4638 | 0.7358 | 0.5008 | 66/91 |
| Single 40/20 | 40 | 85.80% | 4.15% | 7.82% | 0.4644 | 0.7663 | 0.5166 | 73/91 |
| Single 40/20 | 50 | 85.80% | 4.15% | 7.82% | 0.4644 | 0.7663 | 0.5166 | 73/91 |
| LLM 30/10 | 10 | 59.09% | 10.45% | 17.14% | 0.4577 | 0.6357 | 0.4418 | 46/91 |
| LLM 30/10 | 15 | 70.83% | 8.48% | 14.77% | 0.4713 | 0.6970 | 0.4799 | 56/91 |
| LLM 30/10 | 20 | 76.14% | 6.93% | 12.44% | 0.4726 | 0.7244 | 0.4955 | 61/91 |
| LLM 30/10 | 25 | 80.87% | 6.09% | 11.13% | 0.4737 | 0.7541 | 0.5098 | 67/91 |
| LLM 30/10 | 30 | 84.85% | 5.45% | 10.10% | 0.4746 | 0.7775 | 0.5211 | 72/91 |
| LLM 30/10 | 40 | 89.20% | 4.38% | 8.25% | 0.4746 | 0.7998 | 0.5325 | 77/91 |
| LLM 30/10 | 50 | 89.20% | 4.38% | 8.25% | 0.4746 | 0.7998 | 0.5325 | 77/91 |

## Candidate coverage before reranking

| Strategy | Mean unique pool | Corpus share | Pool recall | Gold in pool |
| --- | ---: | ---: | ---: | ---: |
| Single 40/20 | 49.66 | 1.97% | 87.50% | 75/91 |
| LLM 30/10 | 61.61 | 2.45% | 92.42% | 82/91 |
| Full-corpus LLM | 2519.00 | 100.00% | 100.00% | 91/91 |

The full-corpus run is a diagnostic comparison. It uses all dense results per subquery and all BM25 matches, with no BGE reranking. Pool share measures returned unique chunks. Internal database comparisons and latency were not measured.

## Interpretation and next steps

At BGE input 30, the decomposed-only arm achieved 82.58% Recall@25 (69/91) and the single-query arm achieved 79.55% (66/91). Both achieved 84.66% Recall@30. Increasing BGE input to 40 lowered Recall@25 to 80.87% and 71.97% respectively. The LLM arm used more retrieval calls, while both arms reranked up to 30 pairs per question in the selected experiment.

The proposed original-plus-subqueries configuration adds up to 40 raw hits per original question before deduplication. Measure its recall and latency on QC44. The subsequent held-out run is reported in [Held-Out Test-30 retrieval results](heldout-test30-results.md). No answer correctness or faithfulness was measured in these retrieval experiments. The answer generator's ability to use the evidence requires separate evaluation.

## Held-Out Test-30

The separate [Held-Out Test-30 retrieval results](heldout-test30-results.md) page reports the locked evaluation.
