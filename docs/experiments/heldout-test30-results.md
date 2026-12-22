# Held-Out Test-30 retrieval results

## Held-Out Test-30 locked evaluation

The [held-out runner](../../evals/experiments/evaluate_locked_heldout.py) implements the [locked configuration](qc44-retrieval-selection.md) with the original question and 2–3 blind subqueries, dense@30/BM25@10 per query, wRRF 0.65/30, BGE input 30 and output 25. The [blind prompt](../../evals/experiments/heldout_test30_blind_prompt.md) contains original questions only. Save the blind LLM response as JSON and pass it with `--decompositions-file`.

The runner records macro retrieval metrics at 10, 15, 20 and 25, gold counts and stage timings. It refuses a nonempty output directory to discourage accidental repeat evaluation. No held-out retrieval was run while preparing this runner.

## Held-Out Test-30 results

The [saved summary](../../evals/reports/heldout_test30_locked/summary.json) records the locked original-plus-subqueries pipeline on 30 held-out queries. The [per-query results](../../evals/reports/heldout_test30_locked/per_query.jsonl) retain gold matches and stage timings. The corpus version is `ec81753db9890821291aef55a70914deeecd2e3317020c76a6a6462252db143a`.

| Cutoff | Macro recall | Precision | F1 | MRR | DCG | nDCG | Gold found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 57.74% | 26.67% | 34.96% | 0.7694 | 1.5178 | 0.5480 | 80/153 |
| 15 | 67.29% | 21.56% | 31.59% | 0.7720 | 1.6662 | 0.5930 | 97/153 |
| 20 | 77.44% | 19.00% | 29.72% | 0.7720 | 1.8012 | 0.6353 | 114/153 |
| **25** | **80.39%** | **15.87%** | **25.92%** | **0.7720** | **1.8380** | **0.6467** | **119/153** |

The primary result is macro Recall@25 of 80.39%. Micro recall is 119/153, or 77.78%. Macro recall averages each query's recall equally. Micro recall weights queries by their number of gold assignments.

The earlier QC44 decomposed-only BGE-input-30 run reached 82.58% Recall@25. The held-out run uses different queries and includes the original query in retrieval, so the difference cannot be attributed to generalization alone. No matched held-out baseline was run in this evaluation. Preserve this result and avoid tuning on Test-30. Answer correctness and faithfulness remain unmeasured.
