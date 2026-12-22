# Evaluation methodology

## What is evaluated

The implemented golden evaluators measure retrieval and evidence relevance. They do not provide a validated answer-quality or answer-faithfulness path, even though optional answer generation exists.

## LLM-assisted golden evidence audit

`evals/audit_golden_evidence.py` is an optional NVIDIA API screening tool for question quality and chunk-to-answer support. At startup it makes one small NVIDIA API health check. If the check fails or no key is set, the run uses the locally cached model configured by `GENERATION_MODEL` (default `Qwen/Qwen3-VL-2B-Instruct`) without trying NVIDIA again. If NVIDIA passes preflight but a later request fails, the run switches to local immediately and does not retry or probe NVIDIA again. Local fallback requires the configured CUDA/4-bit Transformers stack and an already cached model; it uses `local_files_only=True` and does not download weights. The report records the preflight result and provider/model for each judgment. It does not change golden JSONL files or count as a validated metric. The question review is deliberately non-strict: broad or mildly vague wording is a review flag, not an automatic rejection; only clear, material defects should be marked `likely_flaw`. The chunk judge checks each candidate against answer claims and asks for exact supporting quotes, which the script verifies against the local chunk text.

Set `NVIDIA_API_KEY` in the process environment, then run for a small initial sample:

```powershell
.venv\Scripts\python.exe -u evals/audit_golden_evidence.py evals/datasets/golden_single_paper_v3.jsonl evals/datasets/golden_cross_paper_v3.jsonl --reports evals/reports/golden_hybrid_dense40_bm255_k15_v3.json --limit 5 --output evals/reports/golden_evidence_audit_sample.json
```

Remove `--limit 5` to audit all rows. Add more report paths to inspect more prior retrieval runs. The tool prioritizes repeatedly retrieved chunks, includes the dataset's gold and supporting chunk IDs, checkpoints after each query, and writes a separate JSON report. `--fallback-provider none` disables local fallback. It uses current local chunk text for historical retrieved IDs because the existing reports store IDs rather than text; verify that the local chunk cache matches the corpus version used by those runs before interpreting historical chunk verdicts. LLM verdicts and confidence-like language are screening signals only; manually review uncertain cases and a sample of apparently clear cases before changing annotation status.

Available report metrics depend on the evaluator and dataset: paper Recall@K, precision/F1, required-paper-set coverage, chunk evidence recall/precision, unanswerable-query behavior, visual-region recall for labeled cases, and retrieval latency. MRR and nDCG should only be reported where the evaluator actually computes them and relevance grades are defined; do not assume every report contains these metrics.

The multimodal evaluator defaults to `--text-k 15`, so reviewed chunk labels are scored as chunk precision@15 and recall@15. Its report also lists the best text candidate setting for each supported retrieval metric under `best_candidate_settings_by_metric`; eligible query counts accompany each score. These are best settings among the configured candidate-depth sweep for this dataset and run, not evidence that a model is generally best. ColPali-only results are not ranked across text candidate settings because they are identical between those settings.

## Routing history and future evaluation

The removed routing prototype was a query-only keyword heuristic: wording such as “show the diagram,” “display the chart,” or “show the table” selected the visual path. It missed implicit visual questions, and no routing-accuracy score was measured. No learned routing model was used. Qwen3-Embedding-8B and BM25 provide text retrieval, BAAI/bge-reranker-v2-m3 reranks text candidates, SauerkrautLM-ColQwen3-1.7b-Turbo retrieves visual regions, and Qwen3-VL-2B-Instruct is an optional answer-generation model; none currently chooses the route. Current multimodal evaluation runs text, visual, and optionally fused retrieval explicitly, rather than scoring a router.

Future corpus-aware routing should be compared against these explicit paths using reviewed evidence labels. Report route-selection accuracy or coverage where route labels are defined, the downstream paper/chunk/visual evidence metrics for the selected route, and the added decision and retrieval latency. Do not treat the old keyword prototype as a measured baseline or infer that any current retrieval/generation model has router performance.

## Gold data and eligibility

Active v3 datasets are `evals/datasets/golden_single_paper_v3.jsonl` and `golden_cross_paper_v3.jsonl`; v2 files are retained. The single-paper file contains 122 rows, including three visual-only chart-reading queries; the cross-paper file contains 276, for 398 total. The active v3 questions and evidence mappings have been verified. This extends the prior 395-query set, so reports generated before the extension have different dataset hashes and should be treated as the old baseline. Annotation eligibility is explicit: only a status of `reviewed` is scored for that annotation type. Unknown visual requirements are not equivalent to “no visual evidence.”

For chunk labels, only `gold_chunk_annotation_status: reviewed` with a nonempty `gold_chunk_ids` list is eligible for chunk metrics. `needs_manual_evidence_review` is ineligible; an empty list is reserved for unanswerable queries. Report scored-query counts and label provenance with metrics. For fast iterative ablations (reranking, chunk-size analysis, and RRF weight tuning), **Verified Dev-44** designates the 44-query strictly audited development/tuning subset (23 single-paper and 21 cross-paper queries whose redundant chunk labels were pruned during a 50-query audit; saved report and input paths retain `*qc44*` filenames for checkpoint hash compatibility). For locked out-of-sample evaluation on `recursive_grobid` (`633`/`75`), **Held-Out Test-30** (`evals/datasets/heldout_test30_single_grobid633.jsonl` and `evals/datasets/heldout_test30_cross_grobid633.jsonl`, `seed=20261221`, audited in `evals/reports/heldout_test30_grobid633_chunk_audit.md`) provides 30 untouched, quote-verified queries (15 single-paper and 15 cross-paper) strictly disjoint from Verified Dev-44 and all prior audit/debug cohorts.

## Comparison controls

For each run, record and hold fixed where applicable:

- Dataset paths, content hashes, annotation provenance, and eligible query counts.
- Corpus and index version, collection, document filters, chunk artifacts, and embedding model/configuration.
- Chunking strategy and hierarchy configuration (parent/child sizes, overlap, and parent-to-child retrieval policy) when comparing hierarchical chunking with the flat baseline.
- Embedding normalization and Qdrant distance metric. In the current pipeline, document and query vectors are L2-normalized and the collection defaults to cosine distance; if either setting changes, record it because it changes how dense similarity scores are computed.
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

### Macro Recall vs. Micro Recall (and why Macro Recall is primary)

Both **Macro Recall** and **Micro Recall** evaluate the **final merged list of chunks** retrieved for each user question against its required gold evidence set $G_i$ (they are invariant to how many internal subqueries a decomposition step generates; what matters is the final evidence set handed to reranking / answer generation). They differ in how queries with different numbers of gold chunks are weighted:

$$\text{Macro Recall} = \frac{1}{N}\sum_{i=1}^{N}\frac{\text{TP}_i}{G_i} \qquad\qquad \text{Micro Recall} = \frac{\sum_{i=1}^{N}\text{TP}_i}{\sum_{i=1}^{N} G_i}$$

**Worked 2-query example** (mirroring our single-paper vs. cross-paper split):
- **Query 1 (single-paper):** `1` gold chunk, retriever finds `1 / 1` → per-query Recall = `1.00` (`100%`).
- **Query 2 (cross-paper):** `4` gold chunks, retriever finds `2 / 4` → per-query Recall = `0.50` (`50%`).
- **Macro Recall** = `(1.00 + 0.50) / 2 = 0.75 (75.0%)` — every user question gets **1 equal vote**, regardless of how many gold chunks it requires.
- **Micro Recall** = `(1 + 2) / (1 + 4) = 3 / 5 = 0.60 (60.0%)` — every gold chunk gets **1 equal vote**, so missing 2 chunks on a 4-chunk cross-paper question pulls Micro Recall down much harder.

**Metric hierarchy and rationale:**
1. **Use Macro Recall (plus Single-Paper / Cross-Paper stratification) as the primary retrieval metric:** In end-to-end RAG, each user submits one question and judges one final answer, irrespective of whether retrieval ran 1 query or 3 subqueries or whether the evidence spans 1 chunk or 4 chunks. Giving every user question equal weight matches per-query user impact and prevents a few chunk-heavy cross-paper questions (4–6 gold chunks) from receiving 4–6× the voting power of single-paper questions and masking regressions on simpler queries. Reporting Single-Paper and Cross-Paper Macro Recall separately ensures easy single-paper queries never hide cross-paper weaknesses.
2. **Keep Micro Recall and Full-Evidence Recall (`Full@K`) as secondary answer-readiness diagnostics:** Macro Recall alone can look healthy even when a multi-part comparison misses half its evidence (e.g., retrieving 2 chunks from Paper A and 0 from Paper B scores `0.50`, yet the answer generator cannot answer the comparison). **Micro Recall** flags multi-chunk evidence drag whenever it trails Macro Recall (for example, `0.7912` Micro vs. `0.8466` Macro `Recall@30` on `40/20` Weighted RRF in [02-hybrid-vs-dense.md](experiments/02-hybrid-vs-dense.md)), while **Full-Evidence Recall (`Full@K`)** directly measures the fraction of questions where *100%* of required gold chunks reached the context window (`0.7045` at `K = 30`).

### Why Precision@K is structurally low on a homogeneous corpus (and how it affects other metrics)

All 64 papers in this corpus belong to a tightly overlapping domain (RAG, dense/sparse retrieval, reranking, and LLM evaluation), including multi-paper RAG surveys whose background and related-work chunks reuse the exact terminology of individual target papers. Combined with strict minimal-evidence annotation (`2.07` gold chunks/query on Verified Dev-44 `recursive_grobid`, `1.26` single-paper / `2.95` cross-paper), this creates three measurable metric effects that must be accounted for when reading reports:

1. **Hard ceiling on Precision@K:** Even a 100% oracle retriever cannot exceed `mean_gold / K` (`P@10 <= 20.7%`, `P@25 <= 8.28%`, `P@30 <= 6.89%` on Verified Dev-44). Topically relevant chunks from RAG surveys or adjacent subsections of the *correct* paper are counted as non-matches if they are outside the minimal gold set.
2. **Compression of F1@K:** Because `F1` is the harmonic mean of Precision and Recall, low `P@K` dominates `F1@K` — at `K = 25`, even `100%` Recall can score at most `F1@25 = 0.153` (`2 × 0.0828 × 1.0 / 1.0828`). Observed `F1@25 ≈ 0.11` therefore represents ~73% of the theoretical maximum, not poor retrieval.
3. **Top-rank depression of MRR@K and nDCG@K (despite near-ceiling Paper Recall):** In a highly similar corpus, sibling subsections sharing the same `Section: ...` breadcrumb or high-level survey paragraphs frequently land at ranks 1–3 ahead of the exact gold chunk, depressing unreranked `MRR` and `nDCG` even when `Paper Recall@30` reaches `95.8%` (`100%` single-paper). Always interpret `Precision@K` and `F1@K` alongside their oracle ceilings, `Recall@25/@30`, `nDCG@10`, and `Paper Recall`.

### Separating signal from noise & small verified-dataset limitations

Constructing huge *human-verified, quote-checked* golden chunk datasets (or auditing large synthetic datasets after every chunking revision) is not practically feasible at scale in this research setup—unverified synthetic labels risk injecting LLM hallucination bias into the ground truth itself. Compact verified subsets such as **Verified Dev-44 (`n = 44`)** therefore provide high-integrity ground truth, but come with an explicit statistical power trade-off: a single chunk changing rank moves macro recall by `~1–2 pp`, and tuning and testing on the same 44 queries risks selection optimism. Follow a four-step decision rule (applied in [02-hybrid-vs-dense.md](experiments/02-hybrid-vs-dense.md#paired-statistical-significance-analysis-n--44-dense40--bm2520)):

1. **Paired significance testing & nested CV:** Use nested stratified cross-validation to estimate out-of-fold generalization when selecting hyperparameters, and compare systems query-by-query using paired permutation tests, 95% paired bootstrap confidence intervals, and win/tie/loss counts rather than aggregate means alone. Require the 95% CI to exclude `0` (and `p < 0.05`) before claiming a statistically significant improvement.
2. **Primary downstream metric first:** Pre-commit to the metric aligned with the downstream stage (`Recall@30` when feeding a cross-encoder reranker; `nDCG@10` / `MRR@10` when no reranker runs) instead of cherry-picking across cutoffs.
3. **Frozen held-out validation:** Treat Verified Dev-44 as a development/tuning cohort. Before locking production defaults or distinguishing small (`1–2 pp`) effects, freeze hyperparameters and evaluate on a separate, untouched held-out query subset — specifically **Held-Out Test-30** (`evals/datasets/heldout_test30_single_grobid633.jsonl` and `evals/datasets/heldout_test30_cross_grobid633.jsonl`), a stratified `15` single-paper + `15` cross-paper sample drawn from the untouched `v3` pool and blind-audited against `chunks_grobid_633_recursive` (`evals/reports/heldout_test30_grobid633_chunk_audit.md`).
4. **Robustness tie-breaker:** When two methods are statistically tied (`p >= 0.05`), prefer broad hyperparameter plateaus over sharp single-cell peaks and favor scale-invariant mechanisms (e.g., rank-only Weighted RRF over raw-score Min-Max normalization, which degrades under single-query BM25 score outliers).
## Proposed answer evaluation and revision

The [answer judge and feedback experiment](experiments/answer-judge-feedback-plan.md)
describes a proposed comparison using frozen retrieved evidence, claim-level
citation support, question coverage and relevance. Current quote checks
establish text provenance. Semantic support and completeness still require
review. The proposal includes independent review and human calibration.
