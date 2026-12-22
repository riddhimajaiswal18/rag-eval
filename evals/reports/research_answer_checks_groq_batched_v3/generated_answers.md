# Groq-generated answers

## q1

**Question**

When retrieved evidence changes midway through generating an answer, how would the two original RAG formulations differ in their ability to account for that change?

**Answer**

The RAG-Sequence formulation conditions on the same retrieved passages for the entire generated sequence, so it cannot incorporate new evidence that appears midway through generation. [2005.11401::s000::abstract::c000] RAG-Token predicts each target token based on potentially different documents, allowing it to incorporate different passages as generation progresses and thus handle a mid‑generation change in retrieved evidence. [2005.11401::s001::1-introduction::c001] The RAG-Sequence model explicitly uses the same retrieved document to generate the complete sequence. [2005.11401::s002::2-1-models-rag-sequence-model::c000] RAG-Token enables the generator to choose content from several documents when producing an answer. [2005.11401::s002::2-1-models-rag-sequence-model::c000]

Model: openai/gpt-oss-120b

## q2

**Question**

How do Self-RAG and CRAG differ in deciding whether retrieved information is sufficient, and what happens when the evidence is inadequate?

**Answer**

Self-RAG decides sufficiency by concurrently evaluating the relevance of multiple retrieved passages and marks the retrieval as irrelevant (ISREL=Irrelevant) when passages are not relevant [2310.11511::s024::c-1-analysis::c000] CRAG decides sufficiency using a retrieval evaluator that estimates a confidence degree and triggers one of three actions—Correct, Incorrect, or Ambiguous—based on that confidence [2401.15884::s006::4-crag-4-2-retrieval-evaluator::c001] When evidence is inadequate, Self-RAG indicates potential lack of factual grounding but continues to generate answers, whereas CRAG’s confidence‑based actions (Incorrect or Ambiguous) can lead to alternative knowledge sources such as web searches [2401.15884::s005::4-crag-4-1-overview-of-model-inference::c000]

Model: openai/gpt-oss-120b

## q3

**Question**

Why might a dense retriever trained without explicit question–passage pairs behave differently from a supervised retriever when transferred to a new domain?

**Answer**

Dense retrievers trained without explicit question–passage pairs tend to transfer poorly to new domains, often being outperformed by unsupervised term‑frequency methods such as BM25. [2112.09118::s000::abstract::c000] When evaluated on datasets with a large domain shift (e.g., BioASQ) or task shift (e.g., Touché‑2020), such dense retrievers underperform compared to supervised models. [2104.08663::s010::5-results-and-analysis::c006]

Model: openai/gpt-oss-120b

## q4

**Question**

In a system comparing findings across two papers, how could retrieval evaluation indicate strong performance while the generated comparison remains incomplete?

**Answer**

Standard retrieval metrics (e.g., Precision, Recall, F1) can show strong performance, but the generated comparison can still be incomplete because the retriever misses at least one gold statement in about 85% of cases. [2408.08067::s014::4-experiments-4-3-main-results::c000] The high miss rate of gold statements (≈85%) indicates that the generated output often lacks necessary information, leading to an incomplete comparison despite retrieval evaluation scores. [2212.09146::s015::4-3-evaluation-and-discussion-4-3-3-the-blame-game-the-impact-of-combining-imper::c001]

Model: openai/gpt-oss-120b
