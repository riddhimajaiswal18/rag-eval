# Proposed answer judge and feedback experiment

## Motivation

The research answer checks surfaced a reported Q1 failure in which the answer
omitted the distinction between selecting from an initially retrieved set and
retrieving new documents during generation. The review also flagged irrelevant
claims and citations that appeared unrelated to the claims. Review the saved
question, evidence and answer in
[`q1.json`](../../evals/reports/research_answer_checks_nemotron_nothinking/q1.json)
to verify each diagnosis against the actual cited text.

### Similarity in this corpus

The corpus contains closely related RAG and retrieval papers. Background
sections, surveys and related-work discussions often use the same terms as
the paper or method asked about. Dense semantic search can therefore retrieve
passages that are topically similar while failing to establish the specific
fact, comparison or source attribution required by the question. BM25 can
also match shared terminology. Low precision against the minimal gold chunk
labels reflects both this overlap and the annotation policy. Some unlabelled
chunks may still contain useful evidence.

The BGE cross-encoder reranker scores query–chunk relevance and can improve
ordering. Its scores do not guarantee that a passage answers every requested
part or supports a generated claim. Similar passages can still rank highly.
The reported Q1 review illustrates why citation support and coverage need
separate checks. These observations do not establish the frequency of such
errors across the corpus.

### Context size and generation

The research checks pass the top 25 reranked chunks to the generator.
Keeping a broad evidence set helps retain evidence for multi-part questions,
while also exposing the generator to overlapping or irrelevant passages.
The chosen Nemotron 3.5 Lightning free endpoint advertised a large context
window on [OpenRouter](https://openrouter.ai/nvidia/nemotron-3.5-lightning:free),
which made it a candidate for sending the evidence together in one request.
The advertised window does not measure how accurately the model uses the
evidence. Availability, rate limits, output budgets and effective provider
limits also matter.

### Generator model choice

Answer quality can depend substantially on the generator model. Models can
differ in scientific reasoning, instruction following, use of long contexts,
selection of supporting passages and citation formatting. A large advertised
context window makes it possible to submit more evidence together, but does not
guarantee that the model will use the most relevant passages or distinguish
similar papers. Model size alone does not establish which generator works best.

The Nemotron run is a diagnostic example. We have not measured the size of the
model-choice effect on this corpus. Compare candidate generators on the same
questions and frozen reranked chunks, with equivalent instructions and output
schemas. Record model and provider IDs, reasoning settings, actual input and
output tokens, truncation, latency and cost. Check that each model receives
the full evidence within its own token limits. Evaluate citation support,
coverage and relevance using the same independent rubric.

First compare generators without feedback. Then compare each selected
generator with and without the judge-feedback loop. This separates the
contribution of model choice from the effect of feedback. Prefer a separate
judge model and check its judgments against human review.

The proposed judge would assess whether claims answer the question and are
supported by their cited passages. Feedback would guide the generator to
remove irrelevant claims, correct citations and cover missing parts using
the same evidence. Whether this improves answers enough to justify extra
calls, latency and cost remains an experimental question.

### Reading plan

| Paper | What to study |
| --- | --- |
| [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | Judge reliability, agreement with humans and biases such as position and verbosity. |
| [RAGAS](https://arxiv.org/abs/2309.15217) | Separating faithfulness, answer relevance and context relevance. |
| [ARES](https://aclanthology.org/2024.naacl-long.20/) | Calibrating RAG judgments with a human-annotated sample. |
| [ALCE](https://aclanthology.org/2023.emnlp-main.398/) | Evaluating whether cited passages support generated statements. |

Use these papers to design a rubric and validation protocol for this corpus.
The proposed feedback loop still requires a controlled comparison and human
review of a sample.

The current generator returns claims with evidence references. Python resolves
those references, checks quote presence and assembles the answer. A matching
quote and a known source ID establish provenance. They do not establish that
the claim follows from the quote, that the citation is appropriate, or that
the answer covers the question.

## Proposed workflow

1. Freeze the retrieved and reranked evidence, including the original chunk IDs.
2. Generate an initial answer and run the existing deterministic checks.
3. Give a judge the original question, subqueries, answer, citations and exact
   evidence supplied to the generator.
4. Assess each claim against its cited chunk. Separately assess question
   coverage, relevance and contradictions across the answer.
5. If revision is needed, send the generator the original evidence, prior
   answer and structured feedback. Ask it to correct or remove unsupported
   claims, repair citations and address missing parts when evidence permits.
6. Repeat validation and judging after revision. Allow at most two revision
   rounds in the proposed experiment. Flag unresolved issues for review.

The judge should identify missing evidence explicitly when the supplied
context cannot answer a part of the question. It should not invent a source or
require the generator to assert an unsupported point. Verify any suggested
source ID against the frozen evidence.

## Judge output

Use structured feedback with a verdict, per-claim support labels, reasons,
missing question parts and irrelevant claims. Suggested replacement citations
should include the supporting passage for review. For example, a judge could
flag an answer for omitting whether the original RAG formulations perform
additional retrieval during generation. The generator should state only what
the supplied evidence establishes.

Suggested labels include supported, contradicted, insufficient evidence and
irrelevant. Record claim-level citation support separately from overall
coverage. Subqueries can help identify requested dimensions, but may omit
parts of the original question.

## Controlled comparison

Compare the following on identical frozen questions and reranked chunks.

| Configuration | Procedure |
| --- | --- |
| A | Generator with its initial output |
| B | Generator with existing deterministic quote and citation checks |
| C | The same checks plus judge feedback and bounded revision |

Record supported-claim rate, citation support, question coverage, relevance,
revision count, latency, token usage and provider cost. Preserve initial and
revised answers, feedback, model IDs, prompts and settings. Assess final
answers independently of the feedback judge where possible and compare a
human-reviewed sample with judge labels. A judge can make errors or favor
similar wording, especially when judging its own model's output.

Use a different judge model when practical. Keep development questions separate
from held-out evaluation and freeze the procedure before evaluating held-out
answers. The four research questions are a diagnostic sample.

## Status

This is a proposed experiment. The repository has deterministic reference and
quote checks and a separate reviewer rubric. It does not yet have a validated
end-to-end semantic answer evaluator or an automatic judge-feedback loop.
See the [research answer checks](../../evals/answer_checks/README.md) and
[evaluation methodology](../evaluation-methodology.md).

The [RAGAS paper](https://arxiv.org/abs/2309.15217) provides background on
evaluating faithfulness and relevance in RAG.
