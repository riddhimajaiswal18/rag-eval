# Reviewer rubric for the four research questions

Keep this file out of the generator prompt. Use it after answers have been saved. The points are reviewer expectations, not exhaustive reference answers. Credit equivalent supported explanations.

## q1

- Distinguish RAG-Sequence's document-level marginalization from RAG-Token's token-level marginalization.
- Explain that RAG-Token can use different members of the retrieved set for different tokens.
- Qualify the premise. The original formulations do not inherently perform a new retrieval midway through decoding.
- Reference the RAG paper, arXiv 2005.11401, section 2.1.

## q2

- Identify Self-RAG's learned reflection tokens and its ability to assess retrieval relevance and support.
- Identify CRAG's separate retrieval evaluator and its confidence-based corrective decisions.
- Explain the possible corrective use of web search or combined evidence in CRAG.
- Avoid claiming that either mechanism guarantees factual correctness. Refer to arXiv 2310.11511 and 2401.15884.

## q3

- Explain a plausible unsupervised training signal and contrast it with supervised question–passage training.
- Discuss how training distribution, domain shift and negative examples can influence transfer.
- Avoid claiming one approach always transfers better. Distinguish the particular methods cited when relevant.
- REALM (2002.08909) and DPR (2004.04906) are possible reference points. Other properly supported examples are acceptable.

## q4

- Distinguish retrieval metrics from answer completeness and faithfulness.
- Explain how a high aggregate score can hide missing evidence for one paper or one requested comparison dimension.
- Explain that the generator can omit or misinterpret retrieved evidence.
- Suggest checking coverage of both papers and evaluating generated claims against the requested dimensions.

## Scoring

For each substantive point, record 1 for supported and present, 0 for missing or incorrect, and N/A if the question's premise needs qualification. Record supporting source IDs and a brief note. Review factual claims for entailment in their cited chunks. Keep citation validity and answer completeness separate. These manual scores have not been validated as an automatic answer-quality metric.
