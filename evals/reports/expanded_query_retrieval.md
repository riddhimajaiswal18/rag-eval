# Expanded Query Retrieval Results

Each supplied expanded query was used as the retrieval input. Raw BM25@5 and dense@20 results are preserved. Candidate Recall is computed over their unique union. Recall@15 and Recall@30 use rank-only RRF (`k=15`) over those two lists.

There are at most 25 raw result occurrences per expanded query (5 BM25 + 20 dense), so RRF@30 contains the full unique candidate union and Recall@30 equals candidate Recall.

Precision is not calculated for this historical run. The active v3 gold questions and evidence mappings have since been verified; retrieved chunks outside the gold IDs are not treated as positive matches.

| Query ID | Dataset / label source | Gold count | Candidate Recall | Recall@15 | Recall@30 | Gold found by RRF@30 | Gold missed in candidates |
|---|---|---:|---:|---:|---:|---|---|
| cross_013 | golden_cross_paper_v3.jsonl | 5 | 0.000 | 0.000 | 0.000 | — | 2401.15884::s009::knowledge-refinement::c000, 2401.15884::s010::web-search::c000, 2408.08067::s009::retriever-metrics::c000, 2408.08067::s010::generator-metrics::c000, 2408.08067::s016::suggestions-to-rag-builders::c000 |
| unsup_vs_sup_retrieval | post-run gold IDs in debugging log | 7 | 0.000 | 0.000 | 0.000 | — | 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000, 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 |
| single_022 | golden_single_paper_v3.jsonl | 3 | 1.000 | 1.000 | 1.000 | 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000, 2007.01282::s005::experiments::c000 | — |
| single_033 | golden_single_paper_v3.jsonl | 3 | 0.667 | 0.667 | 0.667 | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 | 2201.10005::s004::model::c000 |
| single_061 | golden_single_paper_v3.jsonl | 5 | 0.600 | 0.600 | 0.600 | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000 |
| cross_001 | golden_cross_paper_v3.jsonl | 6 | 0.333 | 0.333 | 0.333 | 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000 | 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s003::method::c000 |
| cross_009 | golden_cross_paper_v3.jsonl | 5 | 0.600 | 0.400 | 0.600 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 | 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000 |

## cross_013

Original: To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?

Expanded retrieval input: How can failures in a Corrective Retrieval-Augmented Generation (CRAG) or corrected RAG pipeline be diagnosed and attributed to the retrieval component versus the generation component? What retrieval diagnostics evaluate document relevance, retrieval quality, recall, ranking and retrieval errors? What generation diagnostics evaluate answer correctness, faithfulness, hallucination, grounding and use of retrieved evidence? How can retrieval evaluation and generation evaluation distinguish retriever failures from generator failures?

Gold count: **5**. Label source: Exact query_id/query record in golden_cross_paper_v3.jsonl

BM25@5 gold: —
Dense@20 gold: —
Candidate Recall: 0.000 (0/5); Recall@15: 0.000; Recall@30: 0.000.
Gold missed from candidates: 2401.15884::s009::knowledge-refinement::c000, 2401.15884::s010::web-search::c000, 2408.08067::s009::retriever-metrics::c000, 2408.08067::s010::generator-metrics::c000, 2408.08067::s016::suggestions-to-rag-builders::c000.
Gold found by RRF@15: none.
Gold found by RRF@30: none.

## unsup_vs_sup_retrieval

Original: Unsupervised versus supervised training of dense retrievers: how does learning from a masked-LM signal differ from learning from question-passage pairs?

Expanded retrieval input: How do unsupervised and supervised training approaches differ for dense passage retrieval and neural information retrieval? How does unsupervised retriever pre-training use masked language modeling (MLM), masked-token prediction and self-supervised learning objectives to learn document representations? How does supervised retriever training use question-passage pairs, query-document relevance labels, positive and negative passages, contrastive learning and ranking losses? How do their training signals, objectives and learned embedding spaces differ?

Gold count: **7**. Label source: Seven gold chunk IDs recorded in debugging/chunk_retrieval/README.md after the earlier retrieval run; standalone query has no exact dataset record.

BM25@5 gold: —
Dense@20 gold: —
Candidate Recall: 0.000 (0/7); Recall@15: 0.000; Recall@30: 0.000.
Gold missed from candidates: 2002.08909::s000::abstract::c000, 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000, 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000.
Gold found by RRF@15: none.
Gold found by RRF@30: none.

## single_022

Original: Why does the reader keep improving as more passages are retrieved?

Expanded retrieval input: Why does increasing the number of retrieved passages improve reader performance in retrieval-augmented question answering (Open-Domain QA)? How does the number of retrieved documents or evidence passages affect answer accuracy, evidence coverage and the probability of retrieving relevant information? How do additional passages provide complementary evidence and improve answer generation? Are there diminishing returns, context-window limitations, noise accumulation or performance degradation when too many irrelevant passages are included?

Gold count: **3**. Label source: Exact query_id/query record in golden_single_paper_v3.jsonl

BM25@5 gold: 2007.01282::s001::introduction::c000
Dense@20 gold: 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000, 2007.01282::s005::experiments::c000
Candidate Recall: 1.000 (3/3); Recall@15: 1.000; Recall@30: 1.000.
Gold missed from candidates: none.
Gold found by RRF@15: 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000, 2007.01282::s005::experiments::c000.
Gold found by RRF@30: 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000, 2007.01282::s005::experiments::c000.

## single_033

Original: How is contrastive pre-training of text and code embeddings set up?

Expanded retrieval input: How is contrastive learning used to pre-train joint text and code embeddings? How are text and code representations learned in a shared embedding space using contrastive objectives? How are positive and negative pairs constructed from natural-language descriptions, source code, documentation and code snippets? How are matching text-code pairs pulled closer and non-matching pairs pushed apart? What training objectives, similarity functions, batch construction strategies and negative sampling methods are used?

Gold count: **3**. Label source: Exact query_id/query record in golden_single_paper_v3.jsonl

BM25@5 gold: —
Dense@20 gold: 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000
Candidate Recall: 0.667 (2/3); Recall@15: 0.667; Recall@30: 0.667.
Gold missed from candidates: 2201.10005::s004::model::c000.
Gold found by RRF@15: 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000.
Gold found by RRF@30: 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000.

## single_061

Original: How is the graph index built and used to answer global questions over a corpus?

Expanded retrieval input: How is a graph-based index constructed over a document corpus to support global question answering? How are documents processed to extract entities, concepts, relationships and communities, and how are these represented as graph nodes and edges? How are graph structures, entity relationships, community detection and hierarchical summaries used to represent corpus-wide information? How does graph retrieval, graph traversal and multi-hop reasoning help answer global questions that require synthesizing information across multiple documents?

Gold count: **5**. Label source: Exact query_id/query record in golden_single_paper_v3.jsonl

BM25@5 gold: 2404.16130::s010::entities-relationships-knowledge-graph::c000
Dense@20 gold: 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000
Candidate Recall: 0.600 (3/5); Recall@15: 0.600; Recall@30: 0.600.
Gold missed from candidates: 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000.
Gold found by RRF@15: 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000.
Gold found by RRF@30: 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000.

## cross_001

Original: Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?

Expanded retrieval input: In retrieval-augmented open-domain question answering, how do generative readers combine evidence from multiple retrieved Wikipedia documents? How does a latent-variable approach marginalize over retrieved documents by treating the document as a latent variable and combining document-conditioned answer probabilities? How does a fusion-in-decoder (FiD) architecture encode retrieved passages separately and fuse their representations through the decoder's cross-attention mechanism? How do document-level marginalization and decoder-level passage fusion differ in evidence aggregation, conditioning, information sharing and answer generation?

Gold count: **6**. Label source: Exact query_id/query record in golden_cross_paper_v3.jsonl

BM25@5 gold: 2005.11401::s001::introduction::c000
Dense@20 gold: 2007.01282::s004::model::c000
Candidate Recall: 0.333 (2/6); Recall@15: 0.333; Recall@30: 0.333.
Gold missed from candidates: 2005.11401::s000::abstract::c000, 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s003::method::c000.
Gold found by RRF@15: 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000.
Gold found by RRF@30: 2005.11401::s001::introduction::c000, 2007.01282::s004::model::c000.

## cross_009

Original: What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?

Expanded retrieval input: How do optimization strategies for retrieval-augmented language models differ when the underlying language model can be fine-tuned versus when it is accessible only as a black-box API? How can model weights be updated through supervised fine-tuning, joint retriever-generator training, end-to-end optimization and gradient-based learning? How can a black-box language model be improved without modifying its parameters, using prompt engineering, query rewriting, retrieval optimization, reranking, context selection and external feedback? What are the differences in optimization objectives, gradient access, trainability, controllability and performance trade-offs?

Gold count: **5**. Label source: Exact query_id/query record in golden_cross_paper_v3.jsonl

BM25@5 gold: 2301.12652::s001::introduction::c000
Dense@20 gold: 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000
Candidate Recall: 0.600 (3/5); Recall@15: 0.400; Recall@30: 0.600.
Gold missed from candidates: 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000.
Gold found by RRF@15: 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000.
Gold found by RRF@30: 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000.

## Interpretation limits

The first expansion is explicitly marked gold-informed. For the other user-supplied expansions, the record does not establish whether wording was created before inspecting labels. These retrieval results are evidence coverage only; they do not measure precision, answer quality, or faithfulness.
