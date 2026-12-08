# Selective Query Decomposition Results

The retrieval input for each subquery is its expanded form only when `expand` is true; otherwise it is the original subquery. Raw BM25@5 and dense@20 results are retained for every effective subquery. Candidate Recall uses the unique union. Direct RRF (`k=15`) fuses all per-subquery lists for Recall@15 and Recall@30.

The baseline is the previous single expanded-query run on the same input text. It uses two retrieval lists; decomposition uses multiple lists, so the comparison is diagnostic rather than a controlled test of wording alone.

| Query | Gold | Baseline candidate Recall | Decomposed candidate Recall | Baseline Recall@15 | Decomposed Recall@15 | Baseline Recall@30 | Decomposed Recall@30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cross_013 | 5 | 0.000 | 0.200 | 0.000 | 0.200 | 0.000 | 0.200 |
| unsup_vs_sup_retrieval | 7 | 0.000 | 0.714 | 0.000 | 0.143 | 0.000 | 0.714 |
| single_022 | 3 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 |
| single_033 | 3 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 |
| single_061 | 5 | 0.600 | 1.000 | 0.600 | 0.200 | 0.600 | 1.000 |
| cross_001 | 6 | 0.333 | 0.667 | 0.333 | 0.500 | 0.333 | 0.667 |
| cross_009 | 5 | 0.600 | 0.600 | 0.400 | 0.600 | 0.600 | 0.600 |

## cross_013

Input: How can failures in a Corrective Retrieval-Augmented Generation (CRAG) or corrected RAG pipeline be diagnosed and attributed to the retrieval component versus the generation component? What retrieval diagnostics evaluate document relevance, retrieval quality, recall, ranking and retrieval errors? What generation diagnostics evaluate answer correctness, faithfulness, hallucination, grounding and use of retrieved evidence? How can retrieval evaluation and generation evaluation distinguish retriever failures from generator failures?

Golden labels: 5 from Exact original query record in golden_cross_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| What diagnostics evaluate retrieval-component quality and retrieval errors in a corrected RAG pipeline? | yes | — | — |
| What diagnostics evaluate generation-component answer correctness and use of retrieved evidence? | no | — | 2408.08067::s010::generator-metrics::c000 |
| How can retrieval and generation evaluation distinguish retriever failures from generator failures? | no | — | 2408.08067::s010::generator-metrics::c000 |

Candidate Recall: 0.200 (1/5); Recall@15: 0.200; Recall@30: 0.200.
Candidate-missed gold: 2401.15884::s009::knowledge-refinement::c000, 2401.15884::s010::web-search::c000, 2408.08067::s009::retriever-metrics::c000, 2408.08067::s016::suggestions-to-rag-builders::c000.
Gold ranks in top-30 RRF: 2401.15884::s009::knowledge-refinement::c000: —; 2401.15884::s010::web-search::c000: —; 2408.08067::s009::retriever-metrics::c000: —; 2408.08067::s010::generator-metrics::c000: 13; 2408.08067::s016::suggestions-to-rag-builders::c000: —.

## unsup_vs_sup_retrieval

Input: How do unsupervised and supervised training approaches differ for dense passage retrieval and neural information retrieval? How does unsupervised retriever pre-training use masked language modeling (MLM), masked-token prediction and self-supervised learning objectives to learn document representations? How does supervised retriever training use question-passage pairs, query-document relevance labels, positive and negative passages, contrastive learning and ranking losses? How do their training signals, objectives and learned embedding spaces differ?

Golden labels: 7 from Seven gold chunk IDs recorded in debugging/chunk_retrieval/README.md after the earlier retrieval run; standalone query has no exact dataset record..

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How does unsupervised dense-retriever pre-training use masked language modeling to learn document representations? | no | 2002.08909::s000::abstract::c000, 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000 | 2004.04906::s000::abstract::c000 |
| How does supervised dense-retriever training use question-passage pairs and relevance labels? | yes | — | 2004.04906::s000::abstract::c000, 2004.04906::s001::introduction::c000, 2004.04906::s005::training::c000 |
| How do the unsupervised and supervised retriever training signals and objectives differ? | no | — | — |

Candidate Recall: 0.714 (5/7); Recall@15: 0.143; Recall@30: 0.714.
Candidate-missed gold: 2002.08909::s001::introduction::c000, 2002.08909::s003::approach::c000.
Gold ranks in top-30 RRF: 2002.08909::s000::abstract::c000: 22; 2002.08909::s001::introduction::c000: —; 2002.08909::s003::approach::c000: —; 2002.08909::s009::injecting-inductive-biases-into-pre-training::c000: 18; 2004.04906::s000::abstract::c000: 14; 2004.04906::s001::introduction::c000: 28; 2004.04906::s005::training::c000: 25.

## single_022

Input: Why does increasing the number of retrieved passages improve reader performance in retrieval-augmented question answering (Open-Domain QA)? How does the number of retrieved documents or evidence passages affect answer accuracy, evidence coverage and the probability of retrieving relevant information? How do additional passages provide complementary evidence and improve answer generation? Are there diminishing returns, context-window limitations, noise accumulation or performance degradation when too many irrelevant passages are included?

Golden labels: 3 from Exact original query record in golden_single_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How does the number of retrieved passages affect reader performance and answer accuracy in retrieval-augmented question answering? | yes | 2007.01282::s001::introduction::c000 | 2007.01282::s000::abstract::c000, 2007.01282::s001::introduction::c000, 2007.01282::s005::experiments::c000 |
| How can additional relevant passages provide complementary evidence for answer generation? | no | — | 2007.01282::s000::abstract::c000 |
| What diminishing returns or noise effects occur when too many irrelevant passages are retrieved? | yes | — | — |

Candidate Recall: 1.000 (3/3); Recall@15: 0.667; Recall@30: 1.000.
Candidate-missed gold: none.
Gold ranks in top-30 RRF: 2007.01282::s000::abstract::c000: 6; 2007.01282::s001::introduction::c000: 11; 2007.01282::s005::experiments::c000: 25.

## single_033

Input: How is contrastive learning used to pre-train joint text and code embeddings? How are text and code representations learned in a shared embedding space using contrastive objectives? How are positive and negative pairs constructed from natural-language descriptions, source code, documentation and code snippets? How are matching text-code pairs pulled closer and non-matching pairs pushed apart? What training objectives, similarity functions, batch construction strategies and negative sampling methods are used?

Golden labels: 3 from Exact original query record in golden_single_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How does contrastive learning pre-train joint text and code embeddings in a shared embedding space? | no | — | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 |
| How are positive and negative text-code pairs constructed, and how are matching and non-matching pairs treated? | no | — | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 |
| Which contrastive training objectives, similarity functions, batch construction strategies, and negative-sampling methods are used? | no | — | 2201.10005::s003::approach::c000, 2201.10005::s005::training-objective::c000 |

Candidate Recall: 0.667 (2/3); Recall@15: 0.667; Recall@30: 0.667.
Candidate-missed gold: 2201.10005::s004::model::c000.
Gold ranks in top-30 RRF: 2201.10005::s003::approach::c000: 6; 2201.10005::s004::model::c000: —; 2201.10005::s005::training-objective::c000: 4.

## single_061

Input: How is a graph-based index constructed over a document corpus to support global question answering? How are documents processed to extract entities, concepts, relationships and communities, and how are these represented as graph nodes and edges? How are graph structures, entity relationships, community detection and hierarchical summaries used to represent corpus-wide information? How does graph retrieval, graph traversal and multi-hop reasoning help answer global questions that require synthesizing information across multiple documents?

Golden labels: 5 from Exact original query record in golden_single_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How are entities, concepts, and relationships extracted from documents and represented as graph nodes and edges? | yes | 2404.16130::s010::entities-relationships-knowledge-graph::c000 | 2404.16130::s009::text-chunks-entities-relationships::c000, 2404.16130::s010::entities-relationships-knowledge-graph::c000 |
| How do community detection and hierarchical summaries represent information across a document corpus? | yes | — | 2404.16130::s010::entities-relationships-knowledge-graph::c000, 2404.16130::s011::knowledge-graph-graph-communities::c000, 2404.16130::s012::graph-communities-community-summaries::c000, 2404.16130::s013::community-summaries-community-answers-global-answer::c000 |
| How does graph retrieval support global questions requiring multi-hop reasoning across documents? | no | — | — |

Candidate Recall: 1.000 (5/5); Recall@15: 0.200; Recall@30: 1.000.
Candidate-missed gold: none.
Gold ranks in top-30 RRF: 2404.16130::s009::text-chunks-entities-relationships::c000: 26; 2404.16130::s010::entities-relationships-knowledge-graph::c000: 3; 2404.16130::s011::knowledge-graph-graph-communities::c000: 21; 2404.16130::s012::graph-communities-community-summaries::c000: 17; 2404.16130::s013::community-summaries-community-answers-global-answer::c000: 27.

## cross_001

Input: In retrieval-augmented open-domain question answering, how do generative readers combine evidence from multiple retrieved Wikipedia documents? How does a latent-variable approach marginalize over retrieved documents by treating the document as a latent variable and combining document-conditioned answer probabilities? How does a fusion-in-decoder (FiD) architecture encode retrieved passages separately and fuse their representations through the decoder's cross-attention mechanism? How do document-level marginalization and decoder-level passage fusion differ in evidence aggregation, conditioning, information sharing and answer generation?

Golden labels: 6 from Exact original query record in golden_cross_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How does a latent-variable generative reader marginalize over retrieved documents and combine document-conditioned answer probabilities? | no | 2005.11401::s001::introduction::c000, 2005.11401::s002::rag-sequence-model::c000 | 2005.11401::s002::rag-sequence-model::c000, 2007.01282::s004::model::c000 |
| How does Fusion-in-Decoder encode retrieved passages and fuse their representations through decoder cross-attention? | no | 2007.01282::s004::model::c000 | 2007.01282::s004::model::c000 |
| How do document-level marginalization and decoder-level passage fusion differ in evidence aggregation? | no | 2007.01282::s004::model::c000 | 2005.11401::s002::rag-sequence-model::c000, 2005.11401::s007::rag-token::c000, 2007.01282::s004::model::c000 |

Candidate Recall: 0.667 (4/6); Recall@15: 0.500; Recall@30: 0.667.
Candidate-missed gold: 2005.11401::s000::abstract::c000, 2007.01282::s003::method::c000.
Gold ranks in top-30 RRF: 2005.11401::s000::abstract::c000: —; 2005.11401::s001::introduction::c000: 15; 2005.11401::s002::rag-sequence-model::c000: 2; 2005.11401::s007::rag-token::c000: 21; 2007.01282::s003::method::c000: —; 2007.01282::s004::model::c000: 1.

## cross_009

Input: How do optimization strategies for retrieval-augmented language models differ when the underlying language model can be fine-tuned versus when it is accessible only as a black-box API? How can model weights be updated through supervised fine-tuning, joint retriever-generator training, end-to-end optimization and gradient-based learning? How can a black-box language model be improved without modifying its parameters, using prompt engineering, query rewriting, retrieval optimization, reranking, context selection and external feedback? What are the differences in optimization objectives, gradient access, trainability, controllability and performance trade-offs?

Golden labels: 5 from Exact original query record in golden_cross_paper_v3.jsonl.

| Subquery | Expanded? | BM25 gold | Dense gold |
|---|---|---|---|
| How can a retrieval-augmented language model be improved by updating its weights through fine-tuning or joint retriever-generator optimization? | no | 2301.12652::s001::introduction::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s003::replug::c000 |
| How can a black-box language model be improved without modifying its weights using retrieval and prompting methods? | yes | 2301.12652::s001::introduction::c000 | 2301.12652::s000::abstract::c000, 2301.12652::s001::introduction::c000, 2301.12652::s003::replug::c000 |
| How do weight-training and black-box approaches differ in gradient access, controllability, and performance trade-offs? | no | 2301.12652::s001::introduction::c000 | — |

Candidate Recall: 0.600 (3/5); Recall@15: 0.600; Recall@30: 0.600.
Candidate-missed gold: 2310.11511::s006::self-rag-training::c000, 2310.11511::s009::training-the-generator-model::c000.
Gold ranks in top-30 RRF: 2301.12652::s000::abstract::c000: 6; 2301.12652::s001::introduction::c000: 2; 2301.12652::s003::replug::c000: 11; 2310.11511::s006::self-rag-training::c000: —; 2310.11511::s009::training-the-generator-model::c000: —.

## Interpretation limits

Decomposition decisions are recorded in `evals/experiments/selective_query_decomposition.json`. They were phrased from the query wording and not from labels or retrieval documents; however, this run follows earlier experiments whose outcomes were already known, so it is not a fully blind decomposition evaluation. Precision is unavailable in this report. The active v3 gold questions and evidence mappings have been verified. No answer generation or answer-quality evaluation was performed.
