# Blind held-out decomposition prompt

You decompose retrieval questions under strict evidence-neutral rules.
Return only JSON with the schema {"subqueries":[{"subquery":string,"expand":boolean,"reason":string,"expanded_query":string|null}]}.

Given the original retrieval query:
1. Decompose it into 2–3 independent subqueries covering its distinct information requirements.
2. Preserve meaning and intent. Add no assumptions or unrelated concepts.
3. For each subquery decide whether terminology expansion is useful.

Expand only when terminology is broad or informal, literature may use meaning-equivalent alternatives, and the alternatives can improve vocabulary coverage without changing intent.
Do not expand precise terminology, add redundant terms, resolve ambiguity unsupported by the query, or introduce concepts not implied by it.
Preserve each original subquery. Add only meaning-equivalent terminology and closely related retrieval vocabulary. Do not add explanations, answers, hypotheses, or conclusions. Do not force a fixed number of expanded subqueries.
The only input is the original query. Never request or use labels, documents, retrieval results, or evaluation outcomes.

For each item: subquery is the original decomposed question; expand is Boolean; reason is brief; expanded_query contains the expanded version when expand is true and null otherwise.
## Batch instructions

Apply the rules independently to each original question below. Return JSON only
with this structure
{"queries":[{"query_id":"example_id","subqueries":["subquery 1","subquery 2"]}]}

Return 2–3 distinct strings per ID, using expanded wording when appropriate.
Include every ID exactly once. The original question is already retained by
the retrieval pipeline, so do not repeat it as an additional subquery.

## Original questions
- `single_036` What does 'reproducible' mean for this embedding model?
- `single_037` Which three retrieval functionalities does the multi-lingual embedding model unify?
- `single_043` How does the sparse model derive its term weights and expansion, and how is sparsity enforced?
- `single_052` How can zero-shot dense retrieval work without any relevance labels?
- `single_073` What does the hallucination corpus contain and how are hallucinations categorized?
- `single_084` How does the survey position RAG relative to fine-tuning?
- `single_086` Why evaluate retrieval models zero-shot on heterogeneous data?
- `single_090` Why annotate supporting facts?
- `single_091` Which tasks does the benchmark cover and what shared resource do they use?
- `single_095` What does the GPU similarity-search work contribute for billion-scale search?
- `single_100` Why do ranking losses help T5 rerankers compared with classification losses?
- `single_103` What is scaled dot-product attention and why is the scaling applied?
- `single_116` Why replace human harm labels with principle-guided AI feedback?
- `single_124` What does IO-awareness mean and why does it matter for attention?
- `single_127` How does the neurobiologically-inspired retrieval method use a knowledge graph?
- `cross_038` Strong instruction-tuned LMs degrade when combined with imperfect retrievers. What was the effect and what does instruction tuning add?
- `cross_049` Which benchmark with provenance covers several knowledge-intensive tasks used to test retrieval-augmented models?
- `cross_065` A unified model supporting dense, sparse and multi-vector retrieval relies on which multi-vector formulation?
- `cross_070` How did contrastive training batch sizes and objectives change from siamese triplet/classification training to large-batch in-batch negative training?
- `cross_074` Compressing PQ-style versus truncating nested embeddings for billion-scale search: what distinguishes them?
- `cross_112` Complement lexical retrieval with a dense model, or learn sparse expansion: how do they handle vocabulary mismatch?
- `cross_118` In-batch negatives from a contrastive recipe versus global ANN negatives: how do they differ?
- `cross_130` Does zero-shot retrieval with generated documents work across domains? Which benchmark?
- `cross_160` Which iterative strategies correspond to the complex route besides interleaving?
- `cross_169` Adapting an LM through gradients on soft prompts versus through retrieval around a black box: what access is required?
- `cross_206` Which work exemplifies the original naive retrieve-then-read paradigm?
- `cross_221` Which retrieval approach is evaluated on this and other multi-hop datasets using a knowledge graph?
- `cross_278` Evaluating candidate thoughts versus critiquing retrieved passages with learned tokens.
- `cross_284` Generalization to longer or harder problems: how do decomposition prompting and plain chain-of-thought prompting each handle problems beyond their exemplars?
- `cross_287` AI-generated labels to replace human annotation: preference labels versus synthetic judge training data.
