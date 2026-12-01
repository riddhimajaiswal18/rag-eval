# Evaluation methodology

## What is evaluated

The implemented golden evaluators measure retrieval and evidence relevance. They do not provide a validated answer-quality or answer-faithfulness path, even though optional answer generation exists.

Available report metrics depend on the evaluator and dataset: paper Recall@K, precision/F1, required-paper-set coverage, chunk evidence recall/precision, unanswerable-query behavior, visual-region recall for labeled cases, and retrieval latency. MRR and nDCG should only be reported where the evaluator actually computes them and relevance grades are defined; do not assume every report contains these metrics.

## Gold data and eligibility

Active v3 datasets are `evals/datasets/golden_single_paper_v3.jsonl` and `golden_cross_paper_v3.jsonl`; v2 files are retained. The single-paper file now contains 122 rows, including three visual-only chart-reading queries; the cross-paper file contains 276, for 398 total. This extends the prior 395-query set, so reports generated before the extension have different dataset hashes and should be treated as the old baseline. Annotation eligibility is explicit: only a status of `reviewed` is scored for that annotation type. Changing a status to `reviewed` records the dataset's review status; it does not itself revalidate the referenced evidence IDs. Unknown visual requirements are not equivalent to “no visual evidence.”

For chunk labels, only `gold_chunk_annotation_status: reviewed` with a nonempty `gold_chunk_ids` list is eligible for chunk metrics. `needs_manual_evidence_review` is ineligible; an empty list is reserved for unanswerable queries. Report scored-query counts and label provenance with metrics.

## Comparison controls

For each run, record and hold fixed where applicable:

- Dataset paths, content hashes, annotation provenance, and eligible query counts.
- Corpus and index version, collection, document filters, chunk artifacts, and embedding model/configuration.
- Retrieval mode, candidate depths, final K, reranking model/policy, and diversity options.
- Hardware, software versions, cache state, and whether model load is included in timing.

Vary one primary factor at a time. Keep an unquantized float32 Qdrant baseline. Measure end-to-end retrieval latency under identical settings and measure actual Qdrant storage from the collection/server; an exported archive size or theoretical compression ratio is not a Qdrant storage measurement.

## Latency and cost

Use report telemetry only for the stages and definitions it records. Separate model loading from steady-state query latency when possible, and state whether timing is per query, aggregate, or includes candidate generation and reranking. Do not claim throughput, p95 latency, or monetary cost unless those values were instrumented. Existing paths may record per-query latency and phase/model-load timing, but this does not imply a standardized load test.

## Run and resume

`evals/evaluate_golden_retrieval.py` checkpoints completed queries. Resume only with the same dataset contents and settings; use a new output path or `--no-resume` for a fresh run. See the evaluator's `--help` for current options. Preserve each JSON report with its dataset hashes and configuration metadata.

## Interpreting results

`evals/datasets/golden_visual_retrieval_v1.jsonl` is a separate six-query focused set with three formula and three table questions. It has reviewed text-chunk and visual-region labels and does not change the fixed v3 baseline. Run `evals/evaluate_multimodal_retrieval.py --separate-only --include-retrieved-content` to compare standalone hybrid RAG chunks with ColPali regions, without RRF fusion; the report includes retrieved text and region metadata.

`evals/datasets/golden_visual_required_v1.jsonl` is a focused copy of the three chart-reading queries also included in `golden_single_paper_v3.jsonl` as `single_138`–`single_140`. Their answers require reading approximate bar heights or comparing bars in FlashAttention figures; the associated text chunk discusses overall trends but does not give those individual plotted values. These rows have reviewed visual-region labels and `gold_chunk_annotation_status: not_applicable_visual_only`, so score region recall for ColPali and treat text chunk recall as not applicable. The set is a small targeted diagnostic, not a broad estimate of ColPali quality.

Historical reports and embedding comparisons are evidence about their recorded run only. Check their dataset/chunk versions before comparing them with current runs. Retrieval metrics do not establish that a generated answer is correct or supported by its cited evidence.
