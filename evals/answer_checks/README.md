# Research answer checks

The runner retrieves evidence for the original questions and supplied blind subqueries, reranks the fused candidates, and generates answers in separate stages. It releases GPU memory between stages and keeps the answer model resident across the answer batch.

Use the same output directory and settings to resume an interrupted run. The `_checkpoints` directory stores decomposition, retrieval and reranking results. Completed answer files are skipped. The manifest rejects changed settings or corpus versions. Existing output without a manifest requires a new directory.

```powershell
python -u evals/answer_checks/run_research_questions.py `
  --decompositions-file evals/answer_checks/blind_subqueries.json `
  --answer-provider local `
  --answer-model Qwen/Qwen3-VL-2B-Instruct `
  --output-dir evals/reports/research_answer_checks_qwen_staged
```

Review the generated answers against the separate [reviewer rubric](research_questions_reviewer_rubric.md). Citation and quote checks are deterministic. Semantic correctness and completeness require review.

The proposed [judge-feedback experiment](../../docs/experiments/answer-judge-feedback-plan.md)
describes claim support, citation alignment and coverage checks with bounded
revision. The runner does not currently execute this loop.

## OpenRouter free model

Set `OPENROUTER_API_KEY` in your project `.env`. The provider accepts explicit
`:free` model IDs only. It sends the question and all text evidence together in
one request and resolves numbered references back to the original chunk IDs.
Free endpoint availability and rate limits can vary. The runner records the
selected model in its checkpoint manifest.

The generation budget defaults to `GENERATION_MAX_NEW_TOKENS` (550). For
reasoning models, output limits can include reasoning tokens. Use
`--max-new-tokens` to test a larger budget and a new output directory.
Larger budgets may increase latency and encounter provider limits.
Use `--openrouter-no-reasoning` to request disabled reasoning on endpoints
that support it. Length failures report token usage when supplied by the provider.
Malformed OpenRouter JSON receives up to three repair attempts with the full
original evidence. Completed answers are skipped on resume, and failed answers
are retried using the same output directory and settings.

```powershell
python -u evals/answer_checks/run_research_questions.py `
  --decompositions-file evals/answer_checks/blind_subqueries.json `
  --answer-provider openrouter `
  --answer-model google/gemma-4-31b-it:free `
  --reuse-checkpoints evals/reports/research_answer_checks_qwen_staged `
  --output-dir evals/reports/research_answer_checks_openrouter_free
```
