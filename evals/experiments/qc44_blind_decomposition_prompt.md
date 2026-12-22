# Blind QC44 query decomposition prompt

Use only the original questions below. No gold labels, papers or retrieval results are provided.

## Existing single-query system prompt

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

## Batch output instructions

Apply the above decomposition rules independently to every question below. Return one valid JSON object only, with this structure:
```json
{"queries":[{"query_id":"example_id","subqueries":["effective subquery 1","effective subquery 2"]}]}
```
Keep the original query IDs. Return 2–3 strings per ID. If a subquery needs terminology expansion, put its expanded wording in the string. Otherwise use its original wording. Do not include the original query as an extra subquery. Do not answer the questions. Process all 44 IDs exactly once.

## Original questions

- `single_001` In the retrieval-augmented generator that pairs a pre-trained seq2seq model with a dense Wikipedia index, how do the two formulations differ in how they use retrieved documents?
- `single_002` Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?
- `single_003` Which special reflection tokens does the self-reflective retrieval model emit, and what does each one judge?
- `single_004` What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output?
- `single_005` In the corrective retrieval approach, what does the lightweight retrieval evaluator do, and which actions can its output trigger?
- `single_007` How does the tree-organized retrieval method build its hierarchy from a document's chunks?
- `single_008` What limitation of retrieving short contiguous chunks does recursive summarization address?
- `single_009` What training objective and negative-sampling choices does the dense passage retriever's dual encoder use?
- `single_010` Why can learned dense representations beat sparse term matching for open-domain QA retrieval?
- `single_012` What limitation of fixed-length context motivates adding a cached memory bank to an LLM?
- `single_014` Why train a retriever with a language-modeling signal rather than only supervised labels?
- `single_015` Which retriever-augmented models were evaluated for reasoning over retrieved statements, and what did they find about the retriever's similarity measure?
- `single_016` When retrieval-augmented models fail at reasoning, is the retriever or the language model to blame?
- `single_018` What does the retrieval-enhanced transformer suggest about scaling language models?
- `single_020` Why can retrieval augmentation let a comparatively small model do well on few-shot knowledge tasks?
- `single_022` Why does the reader keep improving as more passages are retrieved?
- `single_023` What is the late interaction scoring mechanism?
- `single_024` How does late interaction trade off the effectiveness of cross-encoders against their cost?
- `single_027` What architecture and pooling does the sentence-embedding model use, and with which training objectives?
- `single_028` Why is plain BERT cross-encoding impractical for large-scale semantic similarity search?
- `single_029` How is the nested-dimension embedding training objective formulated?
- `single_030` What practical benefit does nested representation learning give retrieval systems?
- `single_032` What notable zero-shot result do these embeddings achieve on BEIR?
- `cross_002` How did the idea of training a retriever together with a language model develop from masked-LM pre-training with a latent retriever to fine-tuned generative models with a dense index?
- `cross_003` Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?
- `cross_004` Compared with retrieving once per input before generating, how does retrieval triggered by uncertainty during long generation differ?
- `cross_005` Which benchmark ties knowledge-intensive tasks to a single Wikipedia snapshot with provenance scoring, and how did it treat a retrieve-then-generate baseline?
- `cross_006` Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?
- `cross_007` How does deciding retrieval need per query before generation, via a complexity classifier, differ from deciding it per segment inside decoding via a learned token?
- `cross_008` How could support-checking of generated text against passages be both learned inside a model and measured by a reference-free metric?
- `cross_009` What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?
- `cross_010` Which resource supports building detectors for unsupported generations that a self-critiquing generator tries to avoid?
- `cross_011` How do a fixed evaluator-triggered fallback to web search and an LLM that chooses search actions through its own reasoning differ?
- `cross_012` How can a retrieval-quality signal be both used operationally to trigger correction and defined as an evaluation metric?
- `cross_013` To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?
- `cross_014` Improving retrieval at query time versus checking retrieved documents afterwards: how do the two strategies differ?
- `cross_015` Escalating to a costlier resource when a cheap one seems inadequate appears in both RAG and LLM serving. How do the two escalation policies compare?
- `cross_016` Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?
- `cross_017` Tree of summaries versus knowledge graph with Personalized PageRank: how do they integrate knowledge across passages?
- `cross_018` Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?
- `cross_021` How do single-vector dense retrieval and learned sparse expansion differ in representation and index?
- `cross_022` How did negative sampling for dense retrievers evolve from in-batch plus BM25 negatives to global negatives mined from the model itself?
- `cross_023` Single-vector versus token-level multi-vector scoring for passage retrieval: how do they differ?
- `cross_025` In-domain open-domain QA results show dense retrieval beating BM25, yet a heterogeneous benchmark shows a different picture. What is the difference?
