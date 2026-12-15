# QC of v3 independent gold chunk mapping audit

Reviewed 50 questions (25 single-paper, 25 cross-paper) against expected answers and actual chunk records: 44 complete, 0 incomplete, 6 requiring human review; 0 not reviewed. Source datasets and previous report were left unchanged.

## single_001 — complete

**Question:** In the retrieval-augmented generator that pairs a pre-trained seq2seq model with a dense Wikipedia index, how do the two formulations differ in how they use retrieved documents?

**Original recommended set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`
**Corrected recommended set:** `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`

**Removed**

- `2005.11401::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures.Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems.Pretrained”
- `2005.11401::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.We propose two models that marginalize over the latent documents in different ways to produce a distribution over generated text.In one approach, RAG-Sequence, the model uses the same document to predict each target token.The second approach, RAG-Token, can predict each target token based on a”

**Answer components and supporting chunks**

- One formulation conditions the whole output sequence on the same retrieved document and marginalizes over documents per sequence
  - `2005.11401::s002::rag-sequence-model::c000` — “the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using the retriever, and the generator produces the output”
- the other lets each generated token draw on a different document and marginalizes at every token.
  - `2005.11401::s002::rag-sequence-model::c000` — “z∈top-k(p(•|x)) p η (z|x)p θ (y|x, z) = z∈top-k(p(•|x)) p η (z|x) N i p θ (y i |x, z, y 1:i-1 ) RAG-Token Model In the RAG-Token model we can draw a different latent document for each target token”

## single_002 — complete

**Question:** Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?

**Original recommended set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s009::open-domain-question-answering::c000`, `2005.11401::s017::additional-results::c000`
**Corrected recommended set:** `2005.11401::s001::introduction::c000`, `2005.11401::s009::open-domain-question-answering::c000`

**Removed**

- `2005.11401::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures.Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems.Pretrained”
- `2005.11401::s017::additional-results::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time.Parametric-only models like T5 or BART need further training to update their behavior as the world changes.To demonstrate, we build an index using the DrQA [5] Wikipedia dump from December 2016 and compare outputs from RAG using this index to the”

**Other candidates reviewed**

- `2005.11401::s017::additional-results::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “for Open-Domain QA, where it is crucial. Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time.Parametric-only models like T5 or”
- `2005.11401::s009::open-domain-question-answering::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “Open-domain question answering (QA) is an important real-world application and common testbed for knowledge-intensive tasks [20].We treat questions and answers as input-output text pairs (x, y) and train RAG by directly”

**Answer components and supporting chunks**

- Parametric-only models cannot easily expand or revise their knowledge, give no provenance for predictions and can hallucinate
  - `2005.11401::s001::introduction::c000` — “47].They can do so without any access to an external memory, as a parameterized implicit knowledge base [51,52].While this development is exciting, such models do have downsides: They cannot easily expand or revise their memory, can't straightforwardly provide insight into their predictions”
- a retrievable index is updatable and lets the model cite or inspect its evidence.
  - `2005.11401::s001::introduction::c000` — “to learn a substantial amount of in-depth knowledge from data [47].They can do so without any access to an external memory, as a parameterized implicit knowledge base [51,52].While this development is exciting, such models do have downsides: They cannot easily expand or”

## single_003 — complete

**Question:** Which special reflection tokens does the self-reflective retrieval model emit, and what does each one judge?

**Original recommended set:** `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s018::a-self-rag-details::c000`
**Corrected recommended set:** `2310.11511::s005::problem-formalization-and-overview::c000`

**Removed**

- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM M generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens.These reflection tokens (Table”
- `2310.11511::s018::a-self-rag-details::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given an input and previous-step generation (if applicable), an LM determines whether the continuation requires factual grounding.No indicates retrieval is unnecessary as the sequence does not require factual grounding or may not be enhanced by knowledge retrieval, Yes indicates retrieval is necessary.We additionally have continue to use evidence, which indicates that a model can continue to use the evidence retrieved”

**Other candidates reviewed**

- `2310.11511::s018::a-self-rag-details::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “information in the output is entailed by the evidence.We evaluate attributions in three scale, • Useful ( ISUSE ): Following the definitions from Liu et al. (2023a), we define the perceived utility as whether the response is a”

**Answer components and supporting chunks**

- A retrieve token decides whether retrieval is needed
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “at inference.For every x and preceding generation y <t , the model decodes a retrieval token to evaluate the utility of retrieval.If retrieval is not required, the model predicts the next output segment, as it does in a standard LM.If retrieval is needed”
- relevance, support and utility tokens judge whether a passage is relevant, whether the generation is supported by it, and how useful the response is.
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “x, d {relevant, irrelevant} d provides useful information to solve x.ISSUP x, d, y {fully supported, partially supported, no support} All of the verification-worthy statement in y is supported by d.ISUSE x, y {5, 4, 3, 2, 1} y is a useful response”

## single_004 — complete

**Question:** What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output?

**Original recommended set:** `2310.11511::s000::abstract::c000`, `2310.11511::s001::introduction::c000`
**Corrected recommended set:** `2310.11511::s000::abstract::c000`, `2310.11511::s001::introduction::c000`

**Answer components and supporting chunks**

- Indiscriminate retrieval can inject irrelevant passages and reduce versatility, and generations are not guaranteed to be grounded in the passages, so the model learns to retrieve only when useful and to critique itself.
  - `2310.11511::s001::introduction::c000` — “However, these methods may hinder the versatility of LLMs or introduce unnecessary or off-topic passages that lead to low-quality generations (Shi et al., 2023) since they retrieve passages indiscriminately regardless of whether the factual grounding is helpful.Moreover, the output is not guaranteed to be”

## single_005 — complete

**Question:** In the corrective retrieval approach, what does the lightweight retrieval evaluator do, and which actions can its output trigger?

**Original recommended set:** `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s009::knowledge-refinement::c000`
**Corrected recommended set:** `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s009::knowledge-refinement::c000`

**Removed**

- `2401.15884::s007::retrieval-evaluator::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “2On the other hand, the negative samples for fine-tuning were all randomly sampled from the retrieval results, which are rather similar to the input query but 2 https://huggingface.co/datasets/akariasai/PopQA not relevant.More details about this fine-tuning step can be referred to in Appendix B.3.For every question, there are generally 10 documents retrieved.The question is concatenated with each single document as the input,”

**Other candidates reviewed**

- `2401.15884::s006::overview-of-model-inference::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions”

**Answer components and supporting chunks**

- It scores the relevance of retrieved documents to the query and assigns a confidence that triggers one of three actions: use and refine the documents, discard them and fall back to web search, or combine both
  - `2401.15884::s006::overview-of-model-inference::c000` — “the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions”
- refinement uses a decompose-then-recompose filter.
  - `2401.15884::s006::overview-of-model-inference::c000` — “is quantified into a total of three confidence degrees and then triggered the corresponding actions: {Correct, Incorrect, Ambiguous} (Section 4.3).If the action Correct is triggered, the retrieved documents will be refined into more precise knowledge strips.This refinement operation involves knowledge decomposition, filter”

## single_007 — complete

**Question:** How does the tree-organized retrieval method build its hierarchy from a document's chunks?

**Original recommended set:** `2401.18059::s003::methods::c000`, `2401.18059::s003::methods::c001`
**Corrected recommended set:** `2401.18059::s003::methods::c000`

**Removed**

- `2401.18059::s003::methods::c001` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Qualitative Study We conduct a qualitative analysis to understand the benefits of RAP-TOR's retrieval process compared to Dense Passage Retrieval (DPR) methods.Our study focuses on thematic, multi-hop questions using a 1500-word Cinderella fairytale.As illustrated in Figure 4, RAPTOR's tree-based retrieval allows it to choose nodes from different tree layers, matching the question's detail level.This approach often yields more relevant and”

**Other candidates reviewed**

- `2401.18059::s003::methods::c001` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “traversal method offers control over the specificity and breadth of the information retrieved.The algorithm starts with a broad outlook by considering the top layers of the tree and progressively focuses on finer details as it”

**Answer components and supporting chunks**

- It embeds chunks, clusters them (Gaussian mixture models after dimensionality reduction), summarizes each cluster with an LLM, and repeats recursively on the summaries to build a tree whose layers can all be retrieved from.
  - `2401.18059::s003::methods::c000` — “that it offers an effective model for our purpose.We run an ablation comparing GMM Clustering with summarizing contiguous chunks and provide details in Appendix B. Model-Based Summarization After clustering the nodes using Gaussian Mixture Models, the nodes in each cluster are sent to a”

## single_008 — complete

**Question:** What limitation of retrieving short contiguous chunks does recursive summarization address?

**Original recommended set:** `2401.18059::s000::abstract::c000`, `2401.18059::s001::introduction::c000`
**Corrected recommended set:** `2401.18059::s000::abstract::c000`

**Removed**

- `2401.18059::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text.As shown in Figure 1, our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from the bottom up.This structure enables RAPTOR to load into an LLM's”

**Answer components and supporting chunks**

- Flat chunk retrieval misses holistic, high-level understanding of long documents
  - `2401.18059::s000::abstract::c000` — “Retrieval-augmented language models can better adapt to changes in world state and incorporate long-tail knowledge.However, most existing methods retrieve only short contiguous chunks from a retrieval corpus, limiting holistic understanding of the overall document context.We introduce the novel approach of recursively embedding, clustering”
- multi-level summaries let retrieval pick the right level of abstraction for the question.
  - `2401.18059::s000::abstract::c000` — “and summarizing chunks of text, constructing a tree with differing levels of summarization from the bottom up.At inference time, our RAPTOR model retrieves from this tree, integrating information across lengthy documents at different levels of abstraction.Controlled experiments show that retrieval with recursive summaries”

## single_009 — complete

**Question:** What training objective and negative-sampling choices does the dense passage retriever's dual encoder use?

**Original recommended set:** `2004.04906::s004::overview::c000`, `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`
**Corrected recommended set:** `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`

**Removed**

- `2004.04906::s004::overview::c000` — Retrieval/index overview does not establish the training objective or negative-sampling choices. Quote: “(1) Although more expressive model forms for measuring the similarity between a question and a passage do exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be precomputed.Most decomposable similarity functions are some transformations of Euclidean distance (L2).For instance, cosine is”

**Answer components and supporting chunks**

- It optimizes the negative log-likelihood of the positive passage against negatives
  - `2004.04906::s005::training::c000` — “question/passage pairs in each batch.Any (q i , p j ) pair is a positive example when i = j, and negative otherwise.This creates B training instances in each batch, where there are B -1 negative passages for each question.The trick of in-batch negatives”
- in-batch negatives (optionally with one BM25 hard negative) give the best practical setup.
  - `2004.04906::s005::training::c000` — “in Section 5.2.Our best model uses gold passages from the same mini-batch and one BM25 negative passage.In particular, re-using gold passages from the same batch as negatives can make the computation efficient while achieving great performance.We discuss this approach below. In-batch”

## single_010 — complete

**Question:** Why can learned dense representations beat sparse term matching for open-domain QA retrieval?

**Original recommended set:** `2004.04906::s000::abstract::c000`, `2004.04906::s001::introduction::c000`, `2004.04906::s011::main-results::c000`, `2004.04906::s024::c-qualitative-analysis::c000`
**Corrected recommended set:** `2004.04906::s000::abstract::c000`, `2004.04906::s024::c-qualitative-analysis::c000`

**Removed**

- `2004.04906::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Our contributions are twofold.First, we demonstrate that with the proper training setup, simply fine-tuning the question and passage encoders on existing question-passage pairs is sufficient to greatly outperform BM25.Our empirical results also suggest that additional pretraining may not be needed.Second, we verify that, in the context of open-domain question answering, a higher retrieval precision indeed translates to a higher end-to-end”
- `2004.04906::s011::main-results::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Table 2 compares different passage retrieval systems on five QA datasets, using the top-k accuracy (k ∈ {20, 100}).With the exception of SQuAD, DPR performs consistently better than BM25 on all datasets.The gap is especially large when k is small (e.g., 78.4% vs.”

**Other candidates reviewed**

- `2004.04906::s024::c-qualitative-analysis::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “and phrases, but cannot capture lexical variations or semantic relationships well.In contrast, DPR excels at semantic representation, but might lack sufficient capacity to represent salient phrases which appear rarely.Table 6: Retrieval Top-k accuracy”

**Answer components and supporting chunks**

- Dense embeddings capture semantic similarity beyond exact lexical overlap and can be learned from a modest number of question-passage pairs, and they outperformed BM25 in top-k retrieval accuracy.
  - `2004.04906::s000::abstract::c000` — “retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method.In this work, we show that retrieval can be practically implemented using dense representations alone, where embeddings are learned from a small number of”

## single_011 — human review required

**Question:** How does the long-term-memory language model separate memory encoding from memory retrieval and fusion, and why is the backbone frozen?

**Original recommended set:** `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s004::residual-sidenet::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`
**Corrected recommended set:** `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s004::residual-sidenet::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Answer components and supporting chunks**

- A frozen backbone LLM encodes and caches past key-value pairs
  - `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — “fit are denoted as previous inputs, which are used for memory augmentations.To tap into the learned knowledge of the pretrained LLM, both previous and current inputs are encoded using the frozen backbone LLM but different representations are extracted.For previous inputs, the key-value pairs”
- a trainable residual side-network retrieves from the memory bank and fuses it.
  - `2306.07174::s005::memory-retrieval-and-fusion::c000` — “LONGMEM is achieved via a memory-augmentation module for retrieval and fusion. Token-to-Chunk Memory Retrieval.Instead of performing token-to-token retrieval, we focus on token-to-chunk retrieval for acceleration and integrity.A text-chunk refers to an n-gram structure of chunk-size csz number of contiguous tokens.The memory bank”
- Freezing the backbone avoids memory staleness as the encoder would otherwise change.
  - `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — “problem setup and defer more component details to later sections.Given its wide adoption for pretrained LLMs, our LONGMEM model is built on the Transformer architecture [VSP + 17].For LONGMEM, there are three key components: the frozen backbone LLM, SideNet, and Cache Memory Bank.As”

**QC notes**

- Available chunks describe frozen backbone and memory fusion, but do not clearly establish the stated rationale that freezing prevents memory staleness.

## single_012 — complete

**Question:** What limitation of fixed-length context motivates adding a cached memory bank to an LLM?

**Original recommended set:** `2306.07174::s000::abstract::c000`, `2306.07174::s001::introduction::c000`
**Corrected recommended set:** `2306.07174::s000::abstract::c000`

**Removed**

- `2306.07174::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this paper, we propose a framework for Language Models Augmented with Long-Term Memory (LONGMEM), which enables language models to cache long-form previous context or knowledge into the non-differentiable memory bank, and further take advantage of them via a decoupled memory module to address the memory staleness problem.To achieve decoupled memory, we design a novel residual side-network (SideNet).Paired attention keys”

**Answer components and supporting chunks**

- Input length limits prevent the model from using long histories or many demonstrations
  - `2306.07174::s000::abstract::c000` — “large language models (LLMs) can only afford fix-sized inputs due to the input length limit, preventing them from utilizing rich long-context information from past inputs.To address this, we propose a framework, Language Models Augmented with Long-Term Memory (LONGMEM), which enables LLMs to memorize long”
- a retrievable long-term memory extends usable context without retraining the backbone.
  - `2306.07174::s000::abstract::c000` — “We design a novel decoupled network architecture with the original backbone LLM frozen as a memory encoder and an adaptive residual side-network as a memory retriever and reader.Such a decoupled memory design can easily cache and update long-term past contexts for memory retrieval without”

## single_014 — complete

**Question:** Why train a retriever with a language-modeling signal rather than only supervised labels?

**Original recommended set:** `2002.08909::s000::abstract::c000`, `2002.08909::s001::introduction::c000`, `2002.08909::s003::approach::c000`, `2002.08909::s007::training::c000`
**Corrected recommended set:** `2002.08909::s000::abstract::c000`, `2002.08909::s007::training::c000`

**Removed**

- `2002.08909::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To capture knowledge in a more interpretable and modular way, we propose a novel framework, Retrieval-Augmented Language Model (REALM) pre-training, which augments language model pre-training algorithms with a learned textual knowledge retriever.In contrast to models that store knowledge in their parameters, this approach explicitly exposes the role of world knowledge by asking the model to decide what knowledge to retrieve”
- `2002.08909::s003::approach::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We start by formalizing REALM's pre-training and finetuning tasks as a retrieve-then-predict generative process in Section 3.1.Then in Section 3.2, we describe the model architectures for each component of that process.In Section 3.3, we show how to implement REALM pre-training and fine-tuning by maximizing the likelihood of REALM's generative process.En route, we address important computational challenges, explain why training works,”

**Other candidates reviewed**

- `2002.08909::s007::training::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “optimize using stochastic gradient descent. The key computational challenge is that the marginal probability p(y | x) = z∈Z p(y | x, z) p(z | x) involves a summation over all documents z in the knowledge”

**Answer components and supporting chunks**

- The unsupervised signal rewards retrieving documents that improve predictions, making the knowledge access explicit, modular and interpretable without labeled retrieval data.
  - `2002.08909::s000::abstract::c000` — “implicitly in the parameters of a neural network, requiring ever-larger networks to cover more facts.To capture knowledge in a more modular and interpretable way, we augment language model pretraining with a latent knowledge retriever, which allows the model to retrieve and attend over documents”

## single_015 — complete

**Question:** Which retriever-augmented models were evaluated for reasoning over retrieved statements, and what did they find about the retriever's similarity measure?

**Original recommended set:** `2212.09146::s000::abstract::c000`, `2212.09146::s024::conclusion::c000`
**Corrected recommended set:** `2212.09146::s000::abstract::c000`

**Removed**

- `2212.09146::s024::conclusion::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “This paper analyzes the reasoning abilities of retriever-augmented language models.We first evaluate popular retrieve-then-read models, including kNN-LM, REALM, DPR + FiD, Contriever + ATLAS, and Contriever + Flan-T5, through language modeling and question answering tasks.”

**Answer components and supporting chunks**

- kNN-LM, REALM, DPR+FiD, Contriever+Atlas and Contriever+Flan-T5
  - `2212.09146::s000::abstract::c000` — “pretrained language models with retrievers has shown promise in effectively solving common NLP problems, such as language modeling and question answering.In this paper, we evaluate the strengths and weaknesses of popular retriever-augmented language models, namely kNN-LM, REALM, DPR + FiD, Contriever + ATLAS, and Contriever + Flan-T5”
- simple similarity-based retrieval was insufficient to retrieve all statements needed for reasoning.
  - `2212.09146::s000::abstract::c000` — “In this paper, we evaluate the strengths and weaknesses of popular retriever-augmented language models, namely kNN-LM, REALM, DPR + FiD, Contriever + ATLAS, and Contriever + Flan-T5, in reasoning over retrieved statements across different tasks.Our findings indicate that the simple similarity metric employed by retrievers is insufficient”

## single_016 — complete

**Question:** When retrieval-augmented models fail at reasoning, is the retriever or the language model to blame?

**Original recommended set:** `2212.09146::s000::abstract::c000`, `2212.09146::s005::moons-orbit-planets-atlas::c000`, `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000`, `2212.09146::s024::conclusion::c000`
**Corrected recommended set:** `2212.09146::s000::abstract::c000`, `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000`

**Removed**

- `2212.09146::s005::moons-orbit-planets-atlas::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “1) Retrievers struggle to select all the necessary statements for reasoning when using the similarity between query and knowledge statements ( §4.3.1); 2) Language models are imperfect reasoners even when provided with a perfect retriever that retrieves all the essential information ( §4.3.2); 3) Moreover, the performance of language models deteriorates further if the retriever is imperfect, a closer setting”
- `2212.09146::s024::conclusion::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Our experimental results indicate that retrievers fail to select all essential statements for reasoning when relying on the similarity between the query and statements.Moreover, we observe that language models also struggle to reason over statements even when distracting information is absent.The performance deteriorates further when coupled with imperfect retrievers, as Flan-T5's performance drops by 28.6% when retrieving 5 statements using”

**Other candidates reviewed**

- `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “of the language model to reason on the retrieved statements.Additionally, Figure 8 illustrates the performance of language models on QA EB-Hard dataset, when coupled with either ideal retrievers (given only gold statements) or imperfect”

**Answer components and supporting chunks**

- Both: retrievers miss necessary statements, language models reason weakly even when given exactly the needed statements, and imperfect retrieval degrades performance further.
  - `2212.09146::s000::abstract::c000` — “findings indicate that the simple similarity metric employed by retrievers is insufficient for retrieving all the necessary statements for reasoning.Additionally, the language models do not exhibit strong reasoning even when provided with only the required statements.Furthermore, when combined with imperfect retrievers, the performance”

## single_017 — human review required

**Question:** How does the retrieval-enhanced transformer incorporate retrieved neighbours, and over what database?

**Original recommended set:** `2112.04426::s002::method::c000`, `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`, `2112.04426::s005::nearest-neighbour-retrieval::c000`, `2112.04426::s006::encoding-retrieval-neighbours::c000`
**Corrected recommended set:** `2112.04426::s002::method::c000`, `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`, `2112.04426::s005::nearest-neighbour-retrieval::c000`, `2112.04426::s006::encoding-retrieval-neighbours::c000`

**Answer components and supporting chunks**

- The input is split into chunks, neighbours for each chunk are retrieved by frozen BERT embeddings from a database of about two trillion tokens, and a chunked cross-attention mechanism lets the decoder attend to them.
  - `2112.04426::s002::method::c000` — “a key-value database, where values store raw chunks of text tokens and keys are frozen Bert embedddings (Devlin et al., 2019).We use a frozen model to avoid having to periodically re-compute embeddings over the entire database during training.Each training sequence is then split”

**QC notes**

- Several neighboring chunks supply scale and mechanism; confirm the exact chunked cross-attention formulation and two-trillion-token scope against source PDF if strict wording matters.

## single_018 — complete

**Question:** What does the retrieval-enhanced transformer suggest about scaling language models?

**Original recommended set:** `2112.04426::s000::abstract::c000`, `2112.04426::s001::introduction::c000`, `2112.04426::s014::language-modelling::c000`
**Corrected recommended set:** `2112.04426::s000::abstract::c000`

**Removed**

- `2112.04426::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this work, we endeavor to decouple these, by exploring efficient means of augmenting language models with a massive-scale memory without significantly increasing computations.Specifically, we suggest retrieval from a large text database as a complementary path to scaling language models.Instead of increasing the size of the model and training on more data, we equip models with the ability to directly”
- `2112.04426::s014::language-modelling::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “3 we show the language modelling performance as we scale models from 150 million to 7 billion (non-embedding) parameters.We see that on all datasets, Retro outperforms the baseline at all model sizes.Furthermore, we observe that improvements do not diminish as we scale the models.The performance is dataset dependent, with the largest gains on Wikitext103 and C4.Wikipedia articles and other web”

**Other candidates reviewed**

- `2112.04426::s014::language-modelling::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “in our retrieval database.On our "future" Wikipedia September 2021 dataset, we also observe consistent gains for all model sizes.Data scaling.Fig. 1 (middle) shows how scaling the retrieval database at evaluation improves the language”

**Answer components and supporting chunks**

- Retrieval from a trillion-token database lets a much smaller model match far larger ones on language modeling, so explicit memory is an additional scaling axis besides parameters.
  - `2112.04426::s000::abstract::c000` — “We enhance auto-regressive language models by conditioning on document chunks retrieved from a large corpus, based on local similarity with preceding tokens.With a 2 trillion token database, our Retrieval-Enhanced Transformer (Re t ro) obtains comparable performance to GPT-3 and Jurassic-1 on the Pile, despite”

## single_020 — complete

**Question:** Why can retrieval augmentation let a comparatively small model do well on few-shot knowledge tasks?

**Original recommended set:** `2208.03299::s000::abstract::c000`, `2208.03299::s001::introduction::c000`, `2208.03299::s025::performance-vs-parameters::c000`, `2208.03299::s026::open-domain-question-answering-results::c000`
**Corrected recommended set:** `2208.03299::s000::abstract::c000`, `2208.03299::s025::performance-vs-parameters::c000`

**Removed**

- `2208.03299::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large language models (LLMs) are impressive few-shot learners (Brown et al., 2020;Rae et al., 2021;Hoffmann et al., 2022;Chowdhery et al., 2022).They are able to learn new tasks with very few examples or even from instructions alone.For this generalisation ability to emerge, the key ingredients are scaling both the parameter count of the model, and the size of the training data.Large”
- `2208.03299::s026::open-domain-question-answering-results::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “NaturalQuestions and TriviaQA.We compare to prior work, both in a few-shot setting using 64 examples, and using the full training set, and report results in Table 8.On these benchmarks, which require high-degree of memorisation, we clearly see the benefits of retrieval-augmentation.Atlas-11B obtains state-of-the-art results on 64-shot question answering, for both NaturalQuestions and TriviaQA.In particular, it outperforms significantly larger models, such”

**Other candidates reviewed**

- `2208.03299::s025::performance-vs-parameters::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “770M models do not benefit as much from few-shot multitask learning compared to larger models (for closed-book, it actually loses 3 points) suggesting smaller models struggle to grasp the synergies between the tasks in”

**Answer components and supporting chunks**

- Factual knowledge lives in the updatable index rather than the parameters, so a much smaller model can match or exceed far larger parametric-only models given few examples.
  - `2208.03299::s025::performance-vs-parameters::c000` — “25%) in few-shot settings with 770M parameters, whereas the equivalent Atlas achieves around 40%, significantly better than random, despite its small size.All models improve with more data, but interestingly, the 770M models do not benefit as much from few-shot multitask learning compared to larger”

## single_022 — complete

**Question:** Why does the reader keep improving as more passages are retrieved?

**Original recommended set:** `2007.01282::s000::abstract::c000`, `2007.01282::s001::introduction::c000`, `2007.01282::s005::experiments::c000`, `2007.01282::s006::conclusion::c000`
**Corrected recommended set:** `2007.01282::s000::abstract::c000`

**Removed**

- `2007.01282::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this paper, we explore a simple approach having the best of both worlds, by building on the exciting developments in generative modeling and retrieval for open domain question answering.This method proceeds in two steps, by first retrieving supporting passages using either sparse or dense representations.Then, a sequence-to-sequence model generates the answer, taking as input the retrieved passages in addition”
- `2007.01282::s005::experiments::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In particular, generative models seem to perform well when evidence from multiple passages need to be aggregated, compared to extractive approaches.Our method also performs better than other generative models, showing that scaling to large number of passages and processing them jointly leads to improvement in accuracy.Second, we observe that using additional knowledge in generative models by using retrieval lead to”
- `2007.01282::s006::conclusion::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this paper, we study a simple approach to open domain question answering, which relies on retrieving support passages before processing them with a generative model.We show that while conceptually simple, this approach is competitive with existing methods, and that it scales well with the number of retrieved passages.In future work, we plan to make this model more efficient, in”

**Other candidates reviewed**

- `2007.01282::s006::conclusion::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “on retrieving support passages before processing them with a generative model.We show that while conceptually simple, this approach is competitive with existing methods, and that it scales well with the number of retrieved passages.In”

**Answer components and supporting chunks**

- Evidence is aggregated in the decoder, so more passages add more evidence and performance grows with the number of retrieved passages, showing generative models are good at combining evidence.
  - `2007.01282::s000::abstract::c000` — “how much these models can benefit from retrieving text passages, potentially containing evidence.We obtain state-of-theart results on the Natural Questions and Triv-iaQA open benchmarks.Interestingly, we observe that the performance of this method significantly improves when increasing the number of retrieved passages.This is”

## single_023 — complete

**Question:** What is the late interaction scoring mechanism?

**Original recommended set:** `2004.12832::s004::architecture::c000`, `2004.12832::s005::ery-document-encoders::c000`, `2004.12832::s006::late-interaction::c000`
**Corrected recommended set:** `2004.12832::s004::architecture::c000`, `2004.12832::s006::late-interaction::c000`

**Removed**

- `2004.12832::s005::ery-document-encoders::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “e result is that the dot-product of any two embeddings becomes equivalent to their cosine similarity, falling in the [-1, 1] range.Document Encoder.Our document encoder has a very similar architecture.We first segment a document d into its constituent tokens d 1 d 2 ...d m , to which we prepend BERT's start token [CLS] followed by our special token [D]”

**Answer components and supporting chunks**

- Queries and documents are encoded independently into token-level embeddings
  - `2004.12832::s004::architecture::c000` — “Figure 3 depicts the general architecture of ColBERT, which comprises: (a) a query encoder f Q , (b) a document encoder f D , and (c) the late interaction mechanism.Given a query q and document d, f Q encodes q into a bag of fixed-size embeddings”
- relevance is the sum, over query tokens, of the maximum similarity to any document token (MaxSim), so document embeddings can be precomputed.
  - `2004.12832::s004::architecture::c000` — “embeddings, quantifying the strength of the "match" via the largest similarity score between t q and a document term t d .Given these term scores, it then estimates the document relevance by summing the matching evidence across all query terms.While more sophisticated matching is”

## single_024 — complete

**Question:** How does late interaction trade off the effectiveness of cross-encoders against their cost?

**Original recommended set:** `2004.12832::s000::abstract::c000`, `2004.12832::s001::body::c000`, `2004.12832::s006::late-interaction::c000`, `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`
**Corrected recommended set:** `2004.12832::s000::abstract::c000`, `2004.12832::s006::late-interaction::c000`, `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`

**Removed**

- `2004.12832::s001::body::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “ese increasingly expressive architectures are in tension.While interaction-based models (i.e., Figure 2 (b) and (c)) tend to be superior for IR tasks [8,21], a representation-focused model-by isolating the computations among q and d-makes it possible to precompute document representations o ine [41], greatly reducing the computational load per query.In this work, we observe that the fine-grained matching of interaction-based models”

**Other candidates reviewed**

- `2004.12832::s001::body::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “BERT-based rankers [25,27] against a representative set of ranking models.e figure uses MS MARCO Ranking [24], a recent collection of 9M passages and 1M queries from Bing's logs.It reports retrieval effectiveness”

**Answer components and supporting chunks**

- It keeps much of BERT-based ranking effectiveness while being orders of magnitude faster than cross-encoders because document representations are computed offline.
  - `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000` — “performs no worse than the original adaptation of BERT base for ranking by Nogueira and Cho [25,27] and is only marginally less effective than BERT large and our training of BERT base (described above).While highly competitive in effectiveness, ColBERT is orders of magnitude”

## single_027 — complete

**Question:** What architecture and pooling does the sentence-embedding model use, and with which training objectives?

**Original recommended set:** `1908.10084::s003::model::c000`, `1908.10084::s004::training-details::c000`
**Corrected recommended set:** `1908.10084::s003::model::c000`, `1908.10084::s004::training-details::c000`

**Answer components and supporting chunks**

- A siamese (or triplet) network with shared BERT encoders and mean pooling, trained with a classification objective on sentence pairs, a regression (cosine) objective, or a triplet loss.
  - `1908.10084::s003::model::c000` — “The default configuration is MEAN. In order to fine-tune BERT / RoBERTa, we create siamese and triplet networks (Schroff et al., 2015) to update the weights such that the produced sentence embeddings are semantically meaningful and can be compared with cosine-similarity. The network structure depends on”

## single_028 — complete

**Question:** Why is plain BERT cross-encoding impractical for large-scale semantic similarity search?

**Original recommended set:** `1908.10084::s000::abstract::c000`, `1908.10084::s001::introduction::c000`
**Corrected recommended set:** `1908.10084::s000::abstract::c000`

**Removed**

- `1908.10084::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To alleviate this issue, we developed SBERT.The siamese network architecture enables that fixed-sized vectors for input sentences can be derived.Using a similarity measure like cosinesimilarity or Manhatten / Euclidean distance, semantically similar sentences can be found.These similarity measures can be performed extremely efficient on modern hardware, allowing SBERT to be used for semantic similarity search as well as for clustering.The”

**Answer components and supporting chunks**

- Pairs must be fed through the network together, so finding the most similar pair among thousands of sentences needs tens of millions of inferences (tens of hours), whereas precomputed embeddings take seconds.
  - `1908.10084::s000::abstract::c000` — “modification of the pretrained BERT network that use siamese and triplet network structures to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity.This reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds”

## single_029 — complete

**Question:** How is the nested-dimension embedding training objective formulated?

**Original recommended set:** `2205.13147::s002::we-introduce::c000`
**Corrected recommended set:** `2205.13147::s004::related-work::c000`, `2205.13147::s014::in-conclusion-we-presented::c000`

**Removed**

- `2205.13147::s002::we-introduce::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Matryoshka Representation Learning (MRL) to induce flexibility in the learned representation.MRL learns representations of varying capacities within the same high-dimensional vector through explicit optimization of O(log(d)) lower-dimensional vectors in a nested fashion, hence the name Matryoshka.MRL can be adapted to any existing representation pipeline and is easily extended to many standard tasks in computer vision and natural language processing.Figure 1”

**Added**

- `2205.13147::s004::related-work::c000` — supports: The loss is applied to several nested prefixes of the same embedding vector (e.g. Quote: “embeddings nested within the original representation vector (Section 4).All other aforementioned efficiency techniques are complementary and can be readily applied to the learned Matryoshka Representations obtained from MRL. Several works in efficient neural network literature [9,93,100] aim at packing neural networks of”
- `2205.13147::s014::in-conclusion-we-presented::c000` — supports: The loss is applied to several nested prefixes of the same embedding vector (e.g. Quote: “embedding vector.This enables the MRL to adapt to a downstream task's statistical complexity as well as the available compute resources.We demonstrate that MRL can be used for large-scale adaptive classification as well as adaptive retrieval.On standard benchmarks, MRL matches the accuracy of”

**Answer components and supporting chunks**

- The loss is applied to several nested prefixes of the same embedding vector (e.g.
  - `2205.13147::s004::related-work::c000` — “embeddings nested within the original representation vector (Section 4).All other aforementioned efficiency techniques are complementary and can be readily applied to the learned Matryoshka Representations obtained from MRL. Several works in efficient neural network literature [9,93,100] aim at packing neural networks of”
- 8, 16, ..., full size) and summed, so each prefix is itself a usable representation.
  - `2205.13147::s004::related-work::c000` — “that powers large-capacity cross-modal models [18,46,71,101].Similarly, natural language applications are built [40] on large language models [8] that are pretrained [68,75] in a un/self-supervised fashion with masked language modelling [19] or autoregressive training [70]. Matryoshka Representation Learning (MRL) is”

## single_030 — complete

**Question:** What practical benefit does nested representation learning give retrieval systems?

**Original recommended set:** `2205.13147::s000::abstract::c000`, `2205.13147::s001::introduction::c000`, `2205.13147::s002::we-introduce::c000`, `2205.13147::s009::retrieval::c000`, `2205.13147::s010::adaptive-retrieval::c000`
**Corrected recommended set:** `2205.13147::s000::abstract::c000`, `2205.13147::s010::adaptive-retrieval::c000`

**Removed**

- `2205.13147::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Human perception of the natural world has a naturally coarse-to-fine granularity [28,32].However, perhaps due to the inductive bias of gradient-based training [84], deep learning models tend to diffuse "information" across the entire representation vector.The desired elasticity is usually enabled in the existing flat and fixed representations either through training multiple low-dimensional models [29], jointly optimizing sub-networks of varying capacity [9,100]”
- `2205.13147::s002::we-introduce::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “large-scale classification and retrieval.For classification, we use adaptive cascades with the variable-size representations from a model trained with MRL, significantly reducing the average dimension of embeddings needed to achieve a particular accuracy.For example, on ImageNet-1K, MRL + adaptive classification results in up to a 14× smaller representation size at the same accuracy as baselines (Section 4.2.1).Similarly, we use MRL in”
- `2205.13147::s009::retrieval::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “ImageNet-1K has a database size of ∼1.3M and a query set of 50K samples uniformly spanning 1000 classes.We also introduce ImageNet-4K which has a database size of ∼4.2M and query set of ∼200K samples uniformly spanning 4202 classes (see Appendix B for details).A single forward pass on ResNet50 costs 4 GFLOPs while exact retrieval costs 2.6 GFLOPs per query for”

**Other candidates reviewed**

- `2205.13147::s002::we-introduce::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “single-shot retrieval system that uses a standard embedding vector; note that MRL's retrieval accuracy is comparable to that of single-shot retrieval (Section 4.3.1).Finally, as MRL explicitly learns coarse-to-fine”

**Answer components and supporting chunks**

- A single model supports flexible embedding sizes: one can truncate to a smaller dimension for cheaper storage and search with limited accuracy loss, e.g.
  - `2205.13147::s010::adaptive-retrieval::c000` — “from the database using a lower-dimensional representation, e.g.D s = 16 followed by reranking with a higher capacity representation, e.g.D r = 2048.In real-world scenarios where top ranking performance is the key objective, measured with mAP@k where k covers a limited”
- coarse-to-fine retrieval.
  - `2205.13147::s000::abstract::c000` — “contribution is Matryoshka Representation Learning (MRL) which encodes information at different granularities and allows a single embedding to adapt to the computational constraints of downstream tasks.MRL minimally modifies existing representation learning pipelines and imposes no additional cost during inference and deployment.MRL learns coarse-to-fine”

## single_032 — complete

**Question:** What notable zero-shot result do these embeddings achieve on BEIR?

**Original recommended set:** `2212.03533::s000::abstract::c000`, `2212.03533::s001::introduction::c000`
**Corrected recommended set:** `2212.03533::s013::results-on-beir-benchmark::c000`

**Removed**

- `2212.03533::s000::abstract::c000` — Abstract context does not establish the specific zero-shot BEIR comparison; direct result evidence was available. Quote: “This paper presents E5 1 , a family of state-of-the-art text embeddings that transfer well to a wide range of tasks.The model is trained in a contrastive manner with weak supervision signals from our curated large-scale text pair dataset (called CCPairs).E5 can be readily used as a general-purpose embedding model for any tasks requiring a single-vector representation of texts such”
- `2212.03533::s001::introduction::c000` — Introduction frames the problem but does not report the BEIR result. Quote: “In this work, we learn a high-quality general-purpose text embedding termed E5, EmbEddings from bidirEctional Encoder rEpresentations.E5 aims to provide strong off-the-shelf text embeddings suitable for any tasks requiring single-vector representations in both zero-shot or fine-tuned settings.To achieve this goal, instead of relying on limited labeled data or low-quality synthetic text pairs, we contrastively train E5 embeddings from CCPairs, a”

**Added**

- `2212.03533::s013::results-on-beir-benchmark::c000` — supports: They are the first embeddings reported to beat BM25 on BEIR in the zero-shot setting without using any labeled data. Quote: “do not use any labeled data.When averaged over all 15 datasets, E5-PT base outperforms the classic BM25 algorithm by 1.2 points.To the best of our knowledge, this is the first reported result that an unsupervised model can beat BM25 on the BEIR”

**Answer components and supporting chunks**

- They are the first embeddings reported to beat BM25 on BEIR in the zero-shot setting without using any labeled data.
  - `2212.03533::s013::results-on-beir-benchmark::c000` — “do not use any labeled data.When averaged over all 15 datasets, E5-PT base outperforms the classic BM25 algorithm by 1.2 points.To the best of our knowledge, this is the first reported result that an unsupervised model can beat BM25 on the BEIR”

## cross_001 — human review required

**Question:** Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?

**Original recommended set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`, `2007.01282::s003::method::c000`
**Corrected recommended set:** `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`, `2007.01282::s004::model::c000`

**Removed**

- `2005.11401::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures.Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems.Pretrained”
- `2005.11401::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “1).The retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with the input to generate the output.We marginalize the latent documents with a top-K approximation, either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token”
- `2007.01282::s003::method::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this section, we describe our approach to open domain question answering.It proceeds in two steps, first retrieving support passages before processing them with a sequence to sequence model.”

**Added**

- `2007.01282::s004::model::c000` — supports: The retrieval-augmented generator conditions generation on documents and marginalizes over them, at sequence or token level, with one document in view at a time. Quote: “passages independently in the encoder allows to scale to large number of contexts, as it only performs self attention over one context at a time.This means that the computation time of the model grows linearly with the number of passages, instead of quadratically.On”

**Answer components and supporting chunks**

- The retrieval-augmented generator conditions generation on documents and marginalizes over them, at sequence or token level, with one document in view at a time.
  - `2005.11401::s002::rag-sequence-model::c000` — “p(•|x)) p η (z|x) N i p θ (y i |x, z, y 1:i-1 ) RAG-Token Model In the RAG-Token model we can draw a different latent document for each target token and marginalize accordingly.This allows the generator to choose content from several documents”
- The fusion-in-decoder reader encodes every passage separately and lets the decoder attend over all concatenated encodings jointly.
  - `2007.01282::s004::model::c000` — “generates the answer.More precisely, each retrieved passage and its title are concatenated with the question, and processed independently from other passages by the encoder.We add special tokens question:, title: and context: before the question, title and text of each passage.Finally, the decoder”
- The first aggregates by probability marginalization over per-document generations
  - `2005.11401::s002::rag-sequence-model::c000` — “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are”
- the second aggregates evidence inside the decoder.
  - `2007.01282::s004::model::c000` — “title: and context: before the question, title and text of each passage.Finally, the decoder performs atten-1 lucene.apache.org 2 spacy.io 3 github.com/facebookresearch/faisstion over the concatenation of the resulting representations of all the retrieved passages.The model thus performs evidence”

**QC notes**

- The FiD model chunk includes table spill; inspect source PDF to confirm passage-wise encoding and joint decoder attention despite the readable chunk wording.

## cross_002 — complete

**Question:** How did the idea of training a retriever together with a language model develop from masked-LM pre-training with a latent retriever to fine-tuned generative models with a dense index?

**Original recommended set:** `2002.08909::s000::abstract::c000`, `2002.08909::s001::introduction::c000`, `2002.08909::s007::training::c000`, `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000`, `2005.11401::s000::abstract::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s005::training::c000`
**Corrected recommended set:** `2002.08909::s007::training::c000`, `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s005::training::c000`

**Removed**

- `2002.08909::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Language model pre-training has been shown to capture a surprising amount of world knowledge, crucial for NLP tasks such as question answering.However, this knowledge is stored implicitly in the parameters of a neural network, requiring ever-larger networks to cover more facts.To capture knowledge in a more modular and interpretable way, we augment language model pretraining with a latent knowledge retriever,”
- `2002.08909::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To capture knowledge in a more interpretable and modular way, we propose a novel framework, Retrieval-Augmented Language Model (REALM) pre-training, which augments language model pre-training algorithms with a learned textual knowledge retriever.In contrast to models that store knowledge in their parameters, this approach explicitly exposes the role of world knowledge by asking the model to decide what knowledge to retrieve”
- `2005.11401::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures.Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems.Pretrained”

**Other candidates reviewed**

- `2005.11401::s002::rag-sequence-model::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using the retriever, and the generator”

**Answer components and supporting chunks**

- The retrieval-augmented generator applies a latent-document formulation to seq2seq generation, using a pre-trained dense retriever and fine-tuning end to end.
  - `2005.11401::s002::rag-sequence-model::c000` — “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are”
- Retrieval-augmented pre-training introduced the latent-document formulation for masked language modeling, training the retriever from the LM signal with an asynchronously refreshed MIPS index.
  - `2002.08909::s007::training::c000` — “with p(z | x) if the parameters θ of Embed doc are later updated.Hence, the search index goes "stale" after every gradient update on θ. Our solution is to "refresh" the index by asynchronously re-embedding and re-indexing all documents every several hundred training steps.The MIPS”
- Generative retrieval-augmented models extend the earlier latent-retrieval pre-training idea from extractive reading to free-form generation.
  - `2005.11401::s005::training::c000` — “negative marginal log-likelihood of each target, j -log p(y j |x j ) using stochastic gradient descent with Adam [28].Updating the document encoder BERT d during training is costly as it requires the document index to be periodically updated as REALM does during pre-training”

## cross_003 — complete

**Question:** Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?

**Original recommended set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.04906::s005::training::c000`, `2005.11401::s003::retriever-dpr::c000`, `2005.11401::s005::training::c000`
**Corrected recommended set:** `2005.11401::s003::retriever-dpr::c000`, `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`

**Removed**

- `2004.04906::s004::overview::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “(1) Although more expressive model forms for measuring the similarity between a question and a passage do exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be precomputed.Most decomposable similarity functions are some transformations of Euclidean distance (L2).For instance, cosine is”
- `2005.11401::s005::training::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We jointly train the retriever and generator components without any direct supervision on what document should be retrieved.Given a fine-tuning training corpus of input/output pairs (x j , y j ), we minimize the negative marginal log-likelihood of each target, j -log p(y j |x j ) using stochastic gradient descent with Adam [28].Updating the document encoder BERT d during”

**Added**

- `2004.04906::s014::in-batch-negative-training::c000` — supports: That bi-encoder consists of separate BERT question and passage encoders trained with a negative log-likelihood loss using in-batch and hard negatives. Quote: “and summarize the results in Table 3.The top block is the standard 1-of-N training setting, where each question in the batch is paired with a positive passage and its own set of n negative passages (Eq.( 2)).We find that the choice of negatives”

**Other candidates reviewed**

- `2005.11401::s005::training::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “the retriever and generator components without any direct supervision on what document should be retrieved.Given a fine-tuning training corpus of input/output pairs (x j , y j ), we minimize the negative marginal log-likelihood”

**Answer components and supporting chunks**

- The generator uses a bi-encoder retriever with a maximum-inner-product index over Wikipedia passages.
  - `2005.11401::s003::retriever-dpr::c000` — “of k documents z with highest prior probability p η (z|x), is a Maximum Inner Product Search (MIPS) problem, which can be approximately solved in sub-linear time [23].We use a pre-trained bi-encoder from DPR to initialize our retriever and to build the document index”
- That bi-encoder consists of separate BERT question and passage encoders trained with a negative log-likelihood loss using in-batch and hard negatives.
  - `2004.04906::s005::training::c000` — “question/passage pairs in each batch.Any (q i , p j ) pair is a positive example when i = j, and negative otherwise.This creates B training instances in each batch, where there are B -1 negative passages for each question.The trick of in-batch negatives”
- The generator's retriever is a dual-encoder trained on question-passage pairs with contrastive-style negatives.
  - `2004.04906::s005::training::c000` — “size B. S = QP T is a (B × B) matrix of similarity scores, where each row of which corresponds to a question, paired with B passages. In this way, we reuse computation and effectively train on B 2 (q i , p j ) question/passage pairs”

## cross_004 — complete

**Question:** Compared with retrieving once per input before generating, how does retrieval triggered by uncertainty during long generation differ?

**Original recommended set:** `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s004::generator-bart::c000`, `2305.06983::s000::abstract::c000`, `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`, `2305.06983::s011::confidence-based-active-retrieval::c000`, `2305.06983::s014::multi-time-retrieval-baselines::c000`
**Corrected recommended set:** `2005.11401::s002::rag-sequence-model::c000`, `2305.06983::s000::abstract::c000`, `2305.06983::s011::confidence-based-active-retrieval::c000`

**Removed**

- `2005.11401::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “1).The retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with the input to generate the output.We marginalize the latent documents with a top-K approximation, either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token”
- `2005.11401::s004::generator-bart::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “The generator component p θ (y i |x, z, y 1:i-1 ) could be modelled using any encoder-decoder.We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters.To combine the input x with the retrieved content z when generating from BART, we simply concatenate them.BART was pre-trained using a denoising objective and a variety of different noising functions.It has”
- `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Our intuition is that (1) LMs should only retrieve information when they do not have the necessary knowledge to avoid unnecessary or inappropriate retrieval, and (2) the retrieval queries should reflect the intents of future generations.We propose two forward-looking active retrieval augmented generation (FLARE) methods to implement the active retrieval augmented generation framework.The first method prompts the LM to generate”
- `2305.06983::s014::multi-time-retrieval-baselines::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Existing passive multi-time retrieval augmented LMs can also be formulated using our framework (subsection 2.3).In this section, we formally introduce three baseline categories based on when and what to retrieve.These baselines are not exact reproductions of the corresponding paper because many design choices differ which makes direct comparisons impossible.We implemented them using the same settings, with the only variation being”

**Other candidates reviewed**

- `2305.06983::s014::multi-time-retrieval-baselines::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “2023), which retrieve every few tokens, and KNN-LM (Khandelwal et al., 2020), which retrieves every token. 4We follow Ram et al. (2023) to use a window size of l = 16. Previous-sentence approaches trigger retrieval”

**Answer components and supporting chunks**

- The original generator retrieves a fixed set of documents based on the input and conditions the whole output on them.
  - `2005.11401::s002::rag-sequence-model::c000` — “the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using the retriever, and the generator produces the output”
- Forward-looking active retrieval drafts the next sentence and retrieves only when it contains low-confidence tokens, repeatedly during generation.
  - `2305.06983::s000::abstract::c000` — “generation.We propose Forward-Looking Active REtrieval augmented generation (FLARE), a generic method which iteratively uses a prediction of the upcoming sentence to anticipate future content, which is then utilized as a query to retrieve relevant documents to regenerate the sentence if it contains low-confidence tokens”
- One retrieves up front and once
  - `2005.11401::s002::rag-sequence-model::c000` — “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are”
  - `2305.06983::s000::abstract::c000` — “models (LMs) to comprehend and generate language, they have a tendency to hallucinate and create factually inaccurate output.Augmenting LMs by retrieving information from external knowledge resources is one promising solution.Most existing retrieval augmented LMs employ a retrieve-and-generate setup that only retrieves information once”
- the other retrieves repeatedly and only when the model is uncertain.
  - `2005.11401::s002::rag-sequence-model::c000` — “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are”
  - `2305.06983::s000::abstract::c000` — “large language models (LMs) to comprehend and generate language, they have a tendency to hallucinate and create factually inaccurate output.Augmenting LMs by retrieving information from external knowledge resources is one promising solution.Most existing retrieval augmented LMs employ a retrieve-and-generate setup that only retrieves”

## cross_005 — complete

**Question:** Which benchmark ties knowledge-intensive tasks to a single Wikipedia snapshot with provenance scoring, and how did it treat a retrieve-then-generate baseline?

**Original recommended set:** `2005.11401::s008::experiments::c000`, `2009.02252::s002::knowledge-source::c000`, `2009.02252::s010::evaluation-metrics::c000`, `2009.02252::s011::baselines::c000`, `2009.02252::s019::retrieval-baselines::c001`
**Corrected recommended set:** `2005.11401::s008::experiments::c000`, `2009.02252::s002::knowledge-source::c000`, `2009.02252::s010::evaluation-metrics::c000`, `2009.02252::s019::retrieval-baselines::c001`

**Removed**

- `2009.02252::s011::baselines::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “The KILT tasks provide a dual challenge of retrieving information and conditioning upon that to create an output.Various directions could be applied to these.For example, the Wikipedia knowledge could be represented explicitly, as natural language or in a structured form, or represented implicitly, as knowledge stored in model parameters.Models could be discriminative, extractive, where a specific span is selected as”

**Other candidates reviewed**

- `2009.02252::s019::retrieval-baselines::c001` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “to map all object aliases for the answer.FEVER has the oldest Wikipedia snapshot.We discards on average 17.9% dev and 17.65% test data.For TriviaQA there are a large number of 0 scores”
- `2009.02252::s010::evaluation-metrics::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “17). Retrieval.We adopt a page-level formulation and measure the ability of a model to provide a set of Wikipedia pages as evidence for a prediction. 12For most datasets in KILT a single page is”

**Answer components and supporting chunks**

- The retrieval-augmented generator is a retrieve-then-generate model combining a dense retriever and seq2seq generator.
  - `2005.11401::s008::experiments::c000` — “We experiment with RAG in a wide range of knowledge-intensive tasks.For all experiments, we use a single Wikipedia dump for our non-parametric knowledge source.Following Lee et al. [31] and Karpukhin et al. [26], we use the December 2018 dump.Each Wikipedia article is”
- The benchmark unifies several tasks over one Wikipedia snapshot and scores both downstream performance and provenance, including such retrieval-augmented baselines.
  - `2009.02252::s010::evaluation-metrics::c000` — “Various tasks in the KILT Benchmark need to be evaluated differently, which can make task-wide comparison challenging.Further, there are multiple aspects of each system that we want to assess, namely (1) downstream results, (2) performance in retrieving relevant evidence to corroborate a prediction and”
- A shared knowledge source lets such generators be compared on both answer quality and evidence retrieval.
  - `2005.11401::s008::experiments::c000` — “We experiment with RAG in a wide range of knowledge-intensive tasks.For all experiments, we use a single Wikipedia dump for our non-parametric knowledge source.Following Lee et al. [31] and Karpukhin et al. [26], we use the December 2018 dump.Each Wikipedia article is”
  - `2009.02252::s002::knowledge-source::c000` — “tasks.Defining a unified knowledge source is a challenging problem -although all tasks use Wikipedia, they consider different snapshots.As Wikipedia pages are constantly modified, added, and removed, the knowledge can differ drastically from snapshot to snapshot.Concretely, the KILT knowledge source is based on”

## cross_006 — complete

**Question:** Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?

**Original recommended set:** `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`
**Corrected recommended set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`

**Removed**

- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM M generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens.These reflection tokens (Table”
- `2401.15884::s007::retrieval-evaluator::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “2On the other hand, the negative samples for fine-tuning were all randomly sampled from the retrieval results, which are rather similar to the input query but 2 https://huggingface.co/datasets/akariasai/PopQA not relevant.More details about this fine-tuning step can be referred to in Appendix B.3.For every question, there are generally 10 documents retrieved.The question is concatenated with each single document as the input,”

**Other candidates reviewed**

- `2310.11511::s005::problem-formalization-and-overview::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “is supported by the passage.Finally, a new critique token evaluates the overall utility of the response. 4To generate each segment, SELF-RAG processes multiple passages in parallel and uses its own generated reflection tokens to”
- `2401.15884::s006::overview-of-model-inference::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance”

**Answer components and supporting chunks**

- The self-reflective model is trained to emit reflection tokens that decide when to retrieve and judge relevance, support and usefulness of its own outputs.
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “critique token to evaluate if the information in the response segment is supported by the passage.Finally, a new critique token evaluates the overall utility of the response. 4To generate each segment, SELF-RAG processes multiple passages in parallel and uses its own generated reflection tokens”
- The corrective approach uses a separate lightweight evaluator that scores retrieved documents and triggers refinement or web-search actions, plug-and-play with any generator.
  - `2401.15884::s006::overview-of-model-inference::c000` — “Figure 2 and Algorithm 1 present an overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of”
- Critique is internalized in the trained generator in one case and externalized in a plug-in evaluator in the other.
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “ISSUP x, d, y {fully supported, partially supported, no support} All of the verification-worthy statement in y is supported by d.ISUSE x, y {5, 4, 3, 2, 1} y is a useful response to x. M gen predicts ISUSE given x, y t ▷ Critique”
  - `2401.15884::s008::action-trigger::c000` — “when the accuracy of the retrieval is hard to distinguish and the evaluator gives an intermediate score. Since the retrieval evaluator is not confident in its judgment, both types of processed knowledge in Correct and Incorrect are combined to complement each other.Implementing such a”

## cross_007 — complete

**Question:** How does deciding retrieval need per query before generation, via a complexity classifier, differ from deciding it per segment inside decoding via a learned token?

**Original recommended set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s010::self-rag-inference::c000`, `2310.11511::s018::a-self-rag-details::c000`, `2403.14403::s001::introduction::c000`, `2403.14403::s004::adaptive-rag-adaptive::c000`
**Corrected recommended set:** `2310.11511::s018::a-self-rag-details::c000`, `2403.14403::s004::adaptive-rag-adaptive::c000`

**Removed**

- `2310.11511::s005::problem-formalization-and-overview::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “M gen predicts ISUSE given x, y t ▷ Critique Inference overview.Figure 1 and Algorithm 1 present an overview of SELF-RAG at inference.For every x and preceding generation y <t , the model decodes a retrieval token to evaluate the utility of retrieval.If retrieval is not required, the model predicts the next output segment, as it does in a standard”
- `2310.11511::s010::self-rag-inference::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Tree-decoding with critique tokens.At each segment step t, when retrieval is required, based either on hard or soft conditions, R retrieves K passages, and the generator M processes each passage in parallel and outputs K different continuation candidates.We conduct a segment-level beam search (with the beam size=B) to obtain the top-B segment continuations at each timestamp t, and return the”
- `2403.14403::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this work, considering diverse complexity levels of real-world queries, we argue that previous one-size-fits-all approaches might be inadequate to cover all of them.Instead, we propose to select the most suitable strategy from a range of (retrievalaugmented) LLMs, each of which is tailored to the specific complexity of the input query.Notably, a critical step in this process is pre-defining the”

**Other candidates reviewed**

- `2310.11511::s018::a-self-rag-details::c000` — included_in_corrected_set: Direct evidence and needed for at least one required component. Quote: “segment level, while the final aspect is only given at each output level. • Retrieval-on-demand ( Retrieve ): Given an input and previous-step generation (if applicable), an LM determines whether the continuation requires factual grounding.No”

**Answer components and supporting chunks**

- Retrieval need is predicted by the model's own retrieve token during generation, segment by segment.
  - `2310.11511::s018::a-self-rag-details::c000` — “A.1 REFLECTION TOKENS. Definitions of reflection tokens.Below, we provide a detailed definition of reflection type and output tokens.The first three aspects will be provided at each segment level, while the final aspect is only given at each output level. • Retrieval-on-demand ( Retrieve ): Given”
- A separate small classifier predicts query complexity before generation and routes to no retrieval, single-step or multi-step retrieval.
  - `2403.14403::s004::adaptive-rag-adaptive::c000` — “using a more elaborate multi-step approach LLM(q, d, c) for simple q would be inefficient (Figure 2, B).Therefore, our adaptive framework is designed to dynamically adjust the queryhandling strategy of retrieval-augmented LLMs, which is achieved by determining the complexity of each query before”
- One adapts at the generation-step level inside the model, the other at the query level with an external router.
  - `2310.11511::s018::a-self-rag-details::c000` — “1 REFLECTION TOKENS. Definitions of reflection tokens.Below, we provide a detailed definition of reflection type and output tokens.The first three aspects will be provided at each segment level, while the final aspect is only given at each output level. • Retrieval-on-demand ( Retrieve ): Given an”
  - `2403.14403::s004::adaptive-rag-adaptive::c000` — “the previous section, and which are designed to select the most suitable strategy according to the complexity of queries. Adapting Retrieval-Augmented LLMs Note that in real-world scenarios, not all q from users have the same level of complexity, necessitating tailored strategies for handling each query”

## cross_008 — complete

**Question:** How could support-checking of generated text against passages be both learned inside a model and measured by a reference-free metric?

**Original recommended set:** `2309.15217::s003::automated-evaluation-of-text-generation-systems::c000`, `2309.15217::s004::evaluation-strategies::c000`, `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`
**Corrected recommended set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2309.15217::s004::evaluation-strategies::c000`

**Removed**

- `2309.15217::s003::automated-evaluation-of-text-generation-systems::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “(2021), although they used a smaller fine-tuned LM (i.e.BART) and did not observe a clear benefit from using prompts.Another approach directly asks ChatGPT to evaluate a particular aspect of the given answer by providing a score between 0 and 100, or by providing a rating on a 5-star scale (Wang et al., 2023a).Remarkably, strong results can be obtained in this”
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM M generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens.These reflection tokens (Table”

**Other candidates reviewed**

- `2309.15217::s003::automated-evaluation-of-text-generation-systems::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “use contextualised embeddings, produced by a pre-trained BERT model, to compare the similarity between the generated answer and the reference answers.BARTScore (Yuan et al., 2021) similarly uses reference answers to compute aspects such as”

**Answer components and supporting chunks**

- A support token lets the model judge whether its generation is supported by a retrieved passage.
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “as it does in a standard LM.If retrieval is needed, the model generates: a critique token to evaluate the retrieved passage's relevance, the next response segment, and a critique token to evaluate if the information in the response segment is supported by the passage”
- The faithfulness metric checks whether each claim in the answer can be inferred from the retrieved context, without reference answers.
  - `2309.15217::s004::evaluation-strategies::c000` — “datasets or reference answers.We therefore focus on metrics that are fully self-contained and reference-free.We focus in particular three quality aspects, which we argue are of central importance.First, Faithfulness refers to the idea that the answer should be grounded in the given context”
- Support checking can serve as a training/inference signal and as an evaluation metric.
  - `2310.11511::s005::problem-formalization-and-overview::c000` — “support} All of the verification-worthy statement in y is supported by d.ISUSE x, y {5, 4, 3, 2, 1} y is a useful response to x. M gen predicts ISUSE given x, y t ▷ Critique Inference overview.Figure 1 and Algorithm 1 present an”
  - `2309.15217::s004::evaluation-strategies::c000` — “We consider a standard RAG setting, where given a question q, the system first retrieves some context c(q) and then uses the retrieved context to generate an answer a s (q).When building a RAG system, we usually do not have access to human-annotated”

## cross_009 — complete

**Question:** What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?

**Original recommended set:** `2301.12652::s000::abstract::c000`, `2301.12652::s001::introduction::c000`, `2301.12652::s003::replug::c000`, `2310.11511::s006::self-rag-training::c000`, `2310.11511::s009::training-the-generator-model::c000`
**Corrected recommended set:** `2310.11511::s006::self-rag-training::c000`, `2310.11511::s009::training-the-generator-model::c000`, `2301.12652::s000::abstract::c000`, `2301.12652::s003::replug::c000`

**Removed**

- `2301.12652::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Large language models (LLMs) such as GPT-3 (Brown et al., 2020a) and Codex (Chen et al., 2021a), have demonstrated impressive performance on a wide range of language tasks.These models are typically trained on very large datasets and store a substantial amount of world or domain knowledge implicitly in their parameters.However, they are also prone to hallucination and cannot represent the”

**Answer components and supporting chunks**

- The reflection-token approach requires training the generator on critic-labeled data so it emits and uses special tokens.
  - `2310.11511::s009::training-the-generator-model::c000` — “y T ), C predicts the overall utility token ISUSE , and an augmented output with reflection tokens and the original input pair is added to D gen .See the example training data in Figure 2. Generator learning.We train the generator model M by training on”
- The plug-in approach leaves the black-box LM untouched, prepending each retrieved document and ensembling output probabilities.
  - `2301.12652::s003::replug::c000` — “given an input context, REPLUG first retrieves a small set of relevant documents from an external corpus using a retriever ( §3.1).Then we pass the concatenation of each retrieved document with the input context through the LM in parallel, and ensemble the predicted probabilities”
- One needs weight access and training
  - `2310.11511::s006::self-rag-training::c000` — “Here, we describe the supervised data collection and training of two models, the critic C (Section 3.2.1)and the generator M (Section 3.2.2”
  - `2301.12652::s000::abstract::c000` — “We introduce REPLUG, a retrieval-augmented language modeling framework that treats the language model (LM) as a black box and augments it with a tuneable retrieval model.Unlike prior retrieval-augmented LMs that train language models with special cross attention mechanisms to encode the retrieved text, REPLUG”
- the other works at inference time on a closed model.
  - `2310.11511::s009::training-the-generator-model::c000` — “tokens to control generation (Keskar et al., 2019;Lu et al., 2022;Korbak et al., 2023).Our SELF-RAG learns to generate special tokens to evaluate its own prediction after each generated segment, enabling the use of a soft re-ranking mechanism or hard constraints at inference”
  - `2301.12652::s000::abstract::c000` — “We introduce REPLUG, a retrieval-augmented language modeling framework that treats the language model (LM) as a black box and augments it with a tuneable retrieval model.Unlike prior retrieval-augmented LMs that train language models with special cross attention mechanisms to encode the retrieved text, REPLUG”

## cross_010 — complete

**Question:** Which resource supports building detectors for unsupported generations that a self-critiquing generator tries to avoid?

**Original recommended set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s010::self-rag-inference::c000`, `2401.00396::s000::abstract::c000`, `2401.00396::s005::construction-process-of-ragtruth::c000`, `2401.00396::s006::hallucination-taxonomy::c000`, `2401.00396::s026::conclusion::c000`
**Corrected recommended set:** `2310.11511::s010::self-rag-inference::c000`, `2401.00396::s000::abstract::c000`, `2401.00396::s026::conclusion::c000`

**Removed**

- `2310.11511::s005::problem-formalization-and-overview::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Training overview.SELF-RAG enables an arbitrary LM to generate text with reflection tokens by unifying them as next token predictions from the expanded model vocabulary (i.e., the original vocabulary plus reflection tokens).Specifically, we train the generator model M on a curated corpus with interleaving passages retrieved by a retriever R and reflection tokens predicted by a critic model C (summarized in”
- `2401.00396::s005::construction-process-of-ragtruth::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We established a data generation and annotation pipeline as shown in Figure 1.”
- `2401.00396::s006::hallucination-taxonomy::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Different from open-end generation, under RAG setting, the prompt contains rich context information, and the model is generally required to generate text based on the provided context.The detection and mitigation of inconsistencies between retrieved information and responses emerge as significant sources of hallucination.”

**Other candidates reviewed**

- `2401.00396::s005::construction-process-of-ragtruth::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “We established a data generation and annotation pipeline as shown in Figure 1”
- `2401.00396::s006::hallucination-taxonomy::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “required to generate text based on the provided context.The detection and mitigation of inconsistencies between retrieved information and responses emerge as significant sources of hallucination. As outlined below, we categorize the hallucination in the RAG”

**Answer components and supporting chunks**

- The generator assesses support of its own output relative to retrieved passages during inference.
  - `2310.11511::s010::self-rag-inference::c000` — “Generating reflection tokens to self-evaluate its own output makes SELF-RAG controllable during the inference phase, enabling it to tailor its behavior to diverse task requirements.For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to”
- The corpus provides word-level annotated hallucinations in RAG responses for training and benchmarking detectors.
  - `2401.00396::s000::abstract::c000` — “is important to create benchmark datasets that can measure the extent of hallucination.This paper presents RAGTruth, a corpus tailored for analyzing word-level hallucinations in various domains and tasks within the standard RAG frameworks for LLM applications.RAGTruth comprises nearly 18,000 naturally generated responses”
- Self-assessment inside the generator and externally trained detectors address the same unsupported-content problem.
  - `2310.11511::s010::self-rag-inference::c000` — “Generating reflection tokens to self-evaluate its own output makes SELF-RAG controllable during the inference phase, enabling it to tailor its behavior to diverse task requirements.For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to”
  - `2401.00396::s000::abstract::c000` — “Retrieval-augmented generation (RAG) has become a main technique for alleviating hallucinations in large language models (LLMs).Despite the integration of RAG, LLMs may still present unsupported or contradictory claims to the retrieved contents.In order to develop effective hallucination prevention strategies under RAG, it is”

## cross_011 — complete

**Question:** How do a fixed evaluator-triggered fallback to web search and an LLM that chooses search actions through its own reasoning differ?

**Original recommended set:** `2210.03629::s001::introduction::c000`, `2210.03629::s001::introduction::c001`, `2210.03629::s005::react::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`
**Corrected recommended set:** `2401.15884::s008::action-trigger::c000`, `2210.03629::s004::action-space::c000`, `2210.03629::s005::react::c000`

**Removed**

- `2210.03629::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “A unique feature of human intelligence is the ability to seamlessly combine task-oriented actions with verbal reasoning (or inner speech, Alderson-Day & Fernyhough, 2015), which has been theorized to play an important role in human cognition for enabling self-regulation or strategization (Vygotsky, 1987;Luria, 1965;Fernyhough, 2010) and maintaining a working memory (Baddeley, 1992).Consider the example of cooking up a dish in”
- `2210.03629::s001::introduction::c001` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “we augment the agent's action space to Â = A ∪ L, where L is the space of language.An action ât ∈ L in the language space, which we will refer to as a thought or a reasoning trace, does not affect the external environment, thus leading to no observation feedback.Instead, a thought ât aims to compose useful information by”
- `2401.15884::s006::overview-of-model-inference::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions:”
- `2401.15884::s007::retrieval-evaluator::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “An overview of the proposed CRAG at inference.A retrieval evaluator is constructed to evaluate the relevance of the retrieved documents to the input, and estimate a confidence degree based on which different knowledge retrieval actions of {Correct, Incorrect, Ambiguous} can be triggered.”

**Added**

- `2210.03629::s004::action-space::c000` — supports: The agent interleaves thoughts and actions, deciding by reasoning when to search or look up. Quote: “We design a simple Wikipedia web API with three types of actions to support interactive information retrieval: (1) search[entity], which returns the first 5 sentences from the corresponding entity wiki page if it exists, or else suggests top-5 similar entities from the Wikipedia search”

**Other candidates reviewed**

- `2401.15884::s006::overview-of-model-inference::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence”

**Answer components and supporting chunks**

- A retrieval evaluator's confidence deterministically triggers use, refinement or web-search actions.
  - `2401.15884::s008::action-trigger::c000` — “three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If the confidence score is higher than the upper threshold, the retrieved document is identified as Correct, while identified as Incorrect if below the lower threshold.Otherwise, a”
- The agent interleaves thoughts and actions, deciding by reasoning when to search or look up.
  - `2210.03629::s005::react::c000` — “of thoughts that decompose questions ("I need to search x, find y, then find z"), extract information from Wikipedia observations ("x was started in 1844", "The paragraph does not tell x"), perform commonsense ("x is not y, so z must instead be...") or arithmetic reasoning”
- One is a fixed policy driven by a relevance score
  - `2401.15884::s008::action-trigger::c000` — “three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If the confidence score is higher than the upper threshold, the retrieved document is identified as Correct, while identified as Incorrect if below the lower threshold.Otherwise, a”
  - `2210.03629::s005::react::c000` — “et al., 2022), which removes actions and observations and serve as a reasoning-only baseline.We also build a self-consistency baseline (CoT-SC) (Wang et al., 2022a;b) by sampling 21 CoT trajectories with decoding temperature 0.7 during inference and adopting the majority answer, which is”
- the other is flexible reasoning-driven tool use.
  - `2401.15884::s008::action-trigger::c000` — “documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If the confidence score is”
  - `2210.03629::s004::action-space::c000` — “the page containing string, simulating Ctrl+F functionality on the browser.( 3) finish[answer], which would finish the current task with answer.We note that this action space mostly can only retrieve a small part of a passage based on exact passage name, which is”

## cross_012 — complete

**Question:** How can a retrieval-quality signal be both used operationally to trigger correction and defined as an evaluation metric?

**Original recommended set:** `2309.15217::s005::context-relevance::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`
**Corrected recommended set:** `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`, `2309.15217::s005::context-relevance::c000`

**Removed**

- `2401.15884::s006::overview-of-model-inference::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions:”

**Other candidates reviewed**

- `2401.15884::s006::overview-of-model-inference::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “overview of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance”

**Answer components and supporting chunks**

- The evaluator scores query-document relevance with confidence thresholds that decide corrective actions.
  - `2401.15884::s008::action-trigger::c000` — “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If”
- Context relevance is a reference-free metric of how much of the retrieved context is needed to answer the question.
  - `2309.15217::s005::context-relevance::c000` — “The context c(q) is considered relevant to the extent that it exclusively contains information that is needed to answer the question.In particular, this metric aims to penalise the inclusion of redundant information.To estimate context relevance, given a question q and its context”
- Both formalize retrieval quality, one for action and one for measurement.
  - `2401.15884::s007::retrieval-evaluator::c000` — “retrieval relevance for comparison, but it underperforms as elaborated in Section 5.5.Based on these calculated relevance scores, a final judgment is made as to whether the retrieval is correct or not associated with the action trigger.In our proposed framework, the retrieval quality”
  - `2309.15217::s005::context-relevance::c000` — “The context c(q) is considered relevant to the extent that it exclusively contains information that is needed to answer the question.In particular, this metric aims to penalise the inclusion of redundant information.To estimate context relevance, given a question q and its context”

## cross_013 — complete

**Question:** To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?

**Original recommended set:** `2401.15884::s009::knowledge-refinement::c000`, `2401.15884::s010::web-search::c000`, `2408.08067::s007::ragchecker-metrics::c000`, `2408.08067::s009::retriever-metrics::c000`, `2408.08067::s010::generator-metrics::c000`
**Corrected recommended set:** `2401.15884::s009::knowledge-refinement::c000`, `2401.15884::s010::web-search::c000`, `2408.08067::s009::retriever-metrics::c000`, `2408.08067::s010::generator-metrics::c000`

**Removed**

- `2408.08067::s007::ragchecker-metrics::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “With the annotation and claim-level entailment functions specified, we next define the metrics.For a RAG user, we design metrics to compare the performance among RAG systems, including a single-value F1 score as an overall metric.For a RAG developer, on the other hand, we propose two sets of modular metrics for the retriever and the generator in a RAG system respectively,”

**Other candidates reviewed**

- `2408.08067::s007::ragchecker-metrics::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “With the annotation and claim-level entailment functions specified, we next define the metrics.For a RAG user, we design metrics to compare the performance among RAG systems, including a single-value F1 score as an”

**Answer components and supporting chunks**

- Corrective retrieval improves the retrieved context via filtering and web search, targeting retriever-side errors.
  - `2401.15884::s010::web-search::c000` — “documents in terms of scope and diversity, large-scale web searches (Piktus et al., 2021;Komeili et al., 2022) are integrated as a strategic extension of RAG.Specifically, the inputs are rewritten into queries composed of keywords by ChatGPT to mimic the daily usage of search”
- Claim-level metrics such as claim recall, context precision, noise sensitivity and faithfulness separate retriever from generator faults.
  - `2408.08067::s010::generator-metrics::c000` — “metric is faithfulness, as it describes how faithful the generator is to the provided context, thus the higher the better. Next, we examine three types of incorrect response claims, i.e. {c (m) i |c (m) i / ∈ gt}. 1.The first type includes incorrect claim”
- Corrections address retrieval errors, while claim-level diagnostics reveal whether they were the cause.
  - `2401.15884::s009::knowledge-refinement::c000` — “include an independent piece of information, and the filtering is based on the segments.Then, the retrieval evaluator finetuned in Section 4.2 is employed to calculate the relevance score of each knowledge strip.Based on these scores, irrelevant knowledge strips are filtered out, while”
  - `2408.08067::s009::retriever-metrics::c000` — “claims made in the ground-truth answer are covered by retrieved chunks.With retrieved chunks as the reference text, we compute claim recall as the proportion of {c (gt) i |c (gt) i ∈ {chunk j }}. Differently, we define the retriever precision at chunk-level instead of claim-level”

## cross_014 — complete

**Question:** Improving retrieval at query time versus checking retrieved documents afterwards: how do the two strategies differ?

**Original recommended set:** `2212.10496::s001::introduction::c000`, `2212.10496::s004::methodology::c000`, `2212.10496::s006::hyde::c000`, `2401.15884::s006::overview-of-model-inference::c000`
**Corrected recommended set:** `2401.15884::s008::action-trigger::c000`, `2212.10496::s006::hyde::c000`

**Removed**

- `2212.10496::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “a hypothetical document.We expect the generative process to capture "relevance" by giving an example; the generated document is not real, can contain factual errors but is like a relevant document.In the second step, we use an unsupervised contrastive encoder to encode this document into an embedding vector.Here, we expect the encoder's dense bottleneck to serve a lossy compressor, where the”
- `2212.10496::s004::methodology::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this section, we first formally define the problem of (zero-shot) dense retrieval.Then we will introduce how HyDE is designed to solve it.”
- `2401.15884::s006::overview-of-model-inference::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions:”

**Added**

- `2401.15884::s008::action-trigger::c000` — supports: The method evaluates retrieved documents after retrieval and corrects them. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If”

**Other candidates reviewed**

- `2212.10496::s004::methodology::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “In this section, we first formally define the problem of (zero-shot) dense retrieval.Then we will introduce how HyDE is designed to solve it”

**Answer components and supporting chunks**

- The method evaluates retrieved documents after retrieval and corrects them.
  - `2401.15884::s008::action-trigger::c000` — “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If”
- The method improves the query representation before retrieval by embedding a hypothetical LLM-written document.
  - `2212.10496::s006::hyde::c000` — “the aforementioned learning problem by performing search in documentonly embedding space that captures documentdocument similarity.This can be easily learned using unsupervised contrastive learning (Izacard et al., 2021;Gao et al., 2021;Gao and Callan, 2022).We set document encoder enc d directly as a”
- One acts before retrieval on the query, the other after retrieval on the results.
  - `2401.15884::s008::action-trigger::c000` — “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are set.If”
  - `2212.10496::s006::hyde::c000` — “E[v q ij ] = E[f (g(q ij , INST i ))](5) Formally, g defines a probability distribution based on the chain rule.In this paper, we simply consider the expectation value, assuming the distribution of v q ij is uni-modal, i.e. the query”

## cross_015 — complete

**Question:** Escalating to a costlier resource when a cheap one seems inadequate appears in both RAG and LLM serving. How do the two escalation policies compare?

**Original recommended set:** `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`
**Corrected recommended set:** `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`, `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000`

**Removed**

- `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “E z i=1 cLi,2 f Li (q) + cLi,1 q + cLi,0 ≤ b, z = arg min i g(q, f Li (q)) ≥ τ τ τ i Here, z denotes the LLM API at which the router stops and returns the answer, the first constraint ensures the average cost is bounded by the budget, and the objective measures the”
- `2401.15884::s006::overview-of-model-inference::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions:”

**Added**

- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000` — supports: An LLM cascade queries cheap models first and escalates to more expensive ones when a scorer judges the answer unreliable. Quote: “scoring function.It is important to note that DistilBERT is considerably smaller and therefore less expensive than all LLMs considered here.As depicted in Figure 3 (a), the learned FrugalGPT sequentially calls GPT-J, J1-L, and GPT-4.For any given query, it first extracts an answer”

**Other candidates reviewed**

- `2401.15884::s006::overview-of-model-inference::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “of CRAG at inference, which designs corrective strategies to improve the robustness of generation. Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score”

**Answer components and supporting chunks**

- When retrieval confidence is low, the pipeline escalates from the local corpus to web search.
  - `2401.15884::s008::action-trigger::c000` — “for generation.Once the knowledge from the retrieval results is judged to be inaccurate, it is unwise to still get stuck in it, which is likely to result in fabricated facts.Therefore, we need to seek new sources of knowledge for correction.Here, web search”
- An LLM cascade queries cheap models first and escalates to more expensive ones when a scorer judges the answer unreliable.
  - `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000` — “scoring function.It is important to note that DistilBERT is considerably smaller and therefore less expensive than all LLMs considered here.As depicted in Figure 3 (a), the learned FrugalGPT sequentially calls GPT-J, J1-L, and GPT-4.For any given query, it first extracts an answer”
- Both use a quality score to decide when to pay for a stronger source.
  - `2401.15884::s008::action-trigger::c000` — “Here, a retrieval is assumed Correct when the confidence score of at least one retrieved document is higher than the upper threshold.If so, it means that there are relevant documents in the retrieved results, and the knowledge from the retrieval results is supposed to”
  - `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000` — “to note that DistilBERT is considerably smaller and therefore less expensive than all LLMs considered here.As depicted in Figure 3 (a), the learned FrugalGPT sequentially calls GPT-J, J1-L, and GPT-4.For any given query, it first extracts an answer from GPT-J.If the score”

## cross_016 — complete

**Question:** Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?

**Original recommended set:** `2401.18059::s001::introduction::c000`, `2404.16130::s011::knowledge-graph-graph-communities::c000`, `2404.16130::s012::graph-communities-community-summaries::c000`, `2404.16130::s013::community-summaries-community-answers-global-answer::c000`
**Corrected recommended set:** `2401.18059::s003::methods::c000`, `2404.16130::s011::knowledge-graph-graph-communities::c000`, `2404.16130::s012::graph-communities-community-summaries::c000`

**Removed**

- `2401.18059::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text.As shown in Figure 1, our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from the bottom up.This structure enables RAPTOR to load into an LLM's”
- `2404.16130::s013::community-summaries-community-answers-global-answer::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Given a user query, the community summaries generated in the previous step can be used to generate a final answer in a multi-stage process.The hierarchical nature of the community structure also means that questions can be answered using the community summaries from different levels, raising the question of whether a particular level in the hierarchical community structure offers the best”

**Added**

- `2401.18059::s003::methods::c000` — supports: Recursive clustering and abstractive summarization yield a tree whose layers are all retrievable. Quote: “embeddings form the leaf nodes of our tree structure. To group similar text chunks, we employ a clustering algorithm.Once clustered, a Language Model is used to summarize the grouped texts.These summarized texts are then re-embedded, and the cycle of embedding, clustering, and summarization”

**Answer components and supporting chunks**

- Recursive clustering and abstractive summarization yield a tree whose layers are all retrievable.
  - `2401.18059::s003::methods::c000` — “embeddings form the leaf nodes of our tree structure. To group similar text chunks, we employ a clustering algorithm.Once clustered, a Language Model is used to summarize the grouped texts.These summarized texts are then re-embedded, and the cycle of embedding, clustering, and summarization”
- An LLM-extracted entity graph is partitioned into hierarchical communities with pre-generated summaries and answered via map-reduce.
  - `2404.16130::s011::knowledge-graph-graph-communities::c000` — “each detected community until reaching leaf communities that can no longer be partitioned. Each level of this hierarchy provides a community partition that covers the nodes of the graph in a mutually exclusive, collectively exhaustive way, enabling divide-and-conquer global summarization. An illustration of such hierarchical”
- Tree-of-summaries over text clusters versus community summaries over an entity graph.
  - `2401.18059::s003::methods::c000` — “can belong to multiple clusters without requiring a fixed number of clusters.This flexibility is essential because individual text segments often contain information relevant to various topics, thereby warranting their inclusion in multiple summaries. Our clustering algorithm is based on Gaussian Mixture Models (GMMs), an”
  - `2404.16130::s011::knowledge-graph-graph-communities::c000` — “recursively detecting sub-communities within each detected community until reaching leaf communities that can no longer be partitioned. Each level of this hierarchy provides a community partition that covers the nodes of the graph in a mutually exclusive, collectively exhaustive way, enabling divide-and-conquer global summarization. An”

## cross_017 — complete

**Question:** Tree of summaries versus knowledge graph with Personalized PageRank: how do they integrate knowledge across passages?

**Original recommended set:** `2405.14831::s004::overview::c000`, `2405.14831::s005::detailed-methodology::c000`
**Corrected recommended set:** `2401.18059::s003::methods::c000`, `2405.14831::s000::abstract::c000`, `2405.14831::s004::overview::c000`

**Removed**

- `2405.14831::s005::detailed-methodology::c000` — Removed in favor of the overview chunk, which directly states query-seeded Personalized PageRank and the OpenIE knowledge graph. Quote: “Offline Indexing. Our indexing process involves processing a set of passages P using an instructiontuned LLM L and a retrieval encoder M.”

**Added**

- `2401.18059::s003::methods::c000` — supports: Integration happens by summarizing clusters of related chunks into higher-level nodes. Quote: “in building the RAPTOR tree, organizing text segments into cohesive groups.This step groups related content together, which helps the subsequent retrieval process. One of the unique aspects of our clustering approach is the use of soft clustering, where nodes can belong to multiple clusters”
- `2405.14831::s000::abstract::c000` — supports: Integration happens by linking entities in an OpenIE graph and spreading activation with Personalized PageRank from query entities. Quote: “new experiences after pre-training.In this work, we introduce HippoRAG, a novel retrieval framework inspired by the hippocampal indexing theory of human long-term memory to enable deeper and more efficient knowledge integration over new experiences.HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank”

**Answer components and supporting chunks**

- Integration happens by summarizing clusters of related chunks into higher-level nodes.
  - `2401.18059::s003::methods::c000` — “in building the RAPTOR tree, organizing text segments into cohesive groups.This step groups related content together, which helps the subsequent retrieval process. One of the unique aspects of our clustering approach is the use of soft clustering, where nodes can belong to multiple clusters”
- Integration happens by linking entities in an OpenIE graph and spreading activation with Personalized PageRank from query entities.
  - `2405.14831::s004::overview::c000` — “we leverage the Personalized PageRank (PPR) algorithm [30], a version of PageRank that distributes probability across a graph only through a set of user-defined source nodes”
- One pre-computes abstraction through summaries, the other computes association through graph propagation.
  - `2401.18059::s003::methods::c000` — “our clustering approach is the use of soft clustering, where nodes can belong to multiple clusters without requiring a fixed number of clusters.This flexibility is essential because individual text segments often contain information relevant to various topics, thereby warranting their inclusion in multiple summaries”
  - `2405.14831::s005::detailed-methodology::c000` — “available at each node.Node specificity is used in retrieval by multiplying each query node probability #» n with s i before PPR; this allows us to modulate each of their neighborhood's probability as well as their own.We illustrate node specificity in Figure 2 through”

## cross_018 — complete

**Question:** Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?

**Original recommended set:** `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`
**Corrected recommended set:** `2401.18059::s003::methods::c000`, `2401.18059::s003::methods::c001`, `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Added**

- `2401.18059::s003::methods::c000` — supports: The tree stores abstractive summaries of text at multiple levels, retrieved by embedding similarity. Quote: “repeated until we reach the leaf nodes.Finally, the text from all selected nodes is concatenated to form the retrieved context.The algorithm's steps are outlined below: 1. Start at the root layer of the RAPTOR tree.Compute the cosine similarity between the query embedding”
- `2401.18059::s003::methods::c001` — supports: The tree stores abstractive summaries of text at multiple levels, retrieved by embedding similarity. Quote: “Concatenate sets S 1 through S d to assemble the relevant context to the query. By adjusting the depth d and the number of nodes k selected at each layer, the tree traversal method offers control over the specificity and breadth of the information retrieved”

**Answer components and supporting chunks**

- The tree stores abstractive summaries of text at multiple levels, retrieved by embedding similarity.
  - `2401.18059::s003::methods::c000` — “repeated until we reach the leaf nodes.Finally, the text from all selected nodes is concatenated to form the retrieved context.The algorithm's steps are outlined below: 1. Start at the root layer of the RAPTOR tree.Compute the cosine similarity between the query embedding”
- The memory bank stores cached key-value pairs of past context retrieved by a side-network.
  - `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — “top relevant key-value vector pairs are retrieved as memory augmentations for language modeling.The SideNet module can be viewed as an efficient adaption model that is trained to fuse the current input context and relevant cached previous contexts in the decoupled memory. Formally, for a”
- Text-level hierarchical memory versus representation-level memory.
  - `2401.18059::s003::methods::c000` — “Overview of RAPTOR Building on the idea that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022;Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading by building a recursive tree structure that balances broader thematic comprehension”
  - `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — “the high-level problem setup and defer more component details to later sections.Given its wide adoption for pretrained LLMs, our LONGMEM model is built on the Transformer architecture [VSP + 17].For LONGMEM, there are three key components: the frozen backbone LLM, SideNet, and Cache Memory”

## cross_019 — human review required

**Question:** Searching every node of a multi-layer summary index quickly requires which kind of index?

**Original recommended set:** `1603.09320::s000::abstract::c000`, `1603.09320::s004::motivation::c000`, `1603.09320::s008::search-complexity::c000`
**Corrected recommended set:** `2401.18059::s003::methods::c001`, `1603.09320::s000::abstract::c000`, `1603.09320::s004::motivation::c000`

**Removed**

- `1603.09320::s008::search-complexity::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Indeed, the layers are not correlated with the spatial positions of the data elements and, thus, when we traverse the graph there is a fixed probability p=exp(-m L ) that the next node belongs to the upper layer.However, the search on the layer always terminates before it reaches the element which belongs to the higher layer (otherwise the search on”

**Added**

- `2401.18059::s003::methods::c001` — supports: Retrieval over a collapsed tree compares a query with all node embeddings across layers. Quote: “the entire RAPTOR tree into a single layer.This new set of nodes, denoted as C, contains nodes from every layer of the original tree. 2. Next, calculate the cosine similarity between the query embedding and the embeddings of all nodes present in the collapsed”

**Other candidates reviewed**

- `1603.09320::s008::search-complexity::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “having the exact Delaunay graph violates in Hierarchical NSW due to usage of approximate edge selection heuristic with a fixed number of neighbors per element.Thus, to avoid stucking into a local minimum the greedy search”

**Answer components and supporting chunks**

- Retrieval over a collapsed tree compares a query with all node embeddings across layers.
  - `2401.18059::s003::methods::c001` — “the entire RAPTOR tree into a single layer.This new set of nodes, denoted as C, contains nodes from every layer of the original tree. 2. Next, calculate the cosine similarity between the query embedding and the embeddings of all nodes present in the collapsed”
- A hierarchical navigable small-world graph provides logarithmic-scale approximate nearest-neighbour search over many vectors.
  - `1603.09320::s004::motivation::c000` — “generalize the structure by replacing the linked list with proximity graphs.The Hierarchical NSW approach thus can utilize the same methods for making the distributed approximate search/overlay structures [45]. For the selection of the proximity graph connections during the element insertion we utilize a”
- An ANN graph index makes searching a tree's nodes practical at scale.
  - `2401.18059::s003::methods::c001` — “numbers. The collapsed tree approach consistently performs better.We believe collapsed tree retrieval is better due to offering greater flexibility than tree traversal; i.e., by searching through all the nodes simultaneously, it retrieves information that is at the correct level of granularity for a”
  - `1603.09320::s000::abstract::c000` — “search structures, which are typically used at the coarse search stage of the most proximity graph techniques.Hierarchical NSW incrementally builds a multi-layer structure consisting from hierarchical set of proximity graphs (layers) for nested subsets of the stored elements.The maximum layer in which an”

**QC notes**

- Both papers support collapsed-tree search over node embeddings and HNSW approximate search, but do not report RAPTOR implemented with HNSW; this is a design inference.

## cross_020 — human review required

**Question:** Which design choices (chunk granularity and index structure) in RAG does a survey frame, and where does a tree index fit?

**Original recommended set:** `2312.10997::s008::a-retrieval-source::c001`, `2312.10997::s009::b-indexing-optimization::c000`
**Corrected recommended set:** `2312.10997::s009::b-indexing-optimization::c000`, `2401.18059::s003::methods::c000`

**Removed**

- `2312.10997::s008::a-retrieval-source::c001` — Chunk concerns source/table material, not granularity or hierarchical indexing. Quote: “Structured data, such as knowledge graphs (KGs) [86] , which are typically verified and can provide more precise information.KnowledGPT [15] generates KB search queries and stores knowledge in a personalized base, enhancing the RAG model's knowledge richness.In response to the limitations of LLMs in understanding and answering questions about textual graphs, G-Retriever [84] integrates Graph Neural Networks (GNNs), LLMs and”

**Added**

- `2401.18059::s003::methods::c000` — supports: A summary tree is one instance of structure-aware indexing in the survey's taxonomy. Quote: “text chunks, we employ a clustering algorithm.Once clustered, a Language Model is used to summarize the grouped texts.These summarized texts are then re-embedded, and the cycle of embedding, clustering, and summarization continues until further clustering becomes infeasible, resulting in a structured, multi-layered tree”

**Answer components and supporting chunks**

- The method alters index structure by adding hierarchical summary nodes above chunks.
  - `2401.18059::s003::methods::c000` — “that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022;Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading by building a recursive tree structure that balances broader thematic comprehension with granular details and which allows nodes”
- The survey treats chunking granularity and index structure as indexing optimizations within advanced RAG.
  - `2312.10997::s009::b-indexing-optimization::c000` — “the overall efficiency of the RAG system.To capture the logical relationship between document content and structure, KGP [91] proposed a method of building an index between multiple documents using KG.This KG consists of nodes (representing paragraphs or structures in the documents, such as”
- A summary tree is one instance of structure-aware indexing in the survey's taxonomy.
  - `2312.10997::s009::b-indexing-optimization::c000` — “In the Indexing phase, documents will be processed, segmented, and transformed into Embeddings to be stored in a vector database.The quality of index construction determines whether the correct context can be obtained in the retrieval phase. 1) Chunking Strategy: The most common method is”
  - `2401.18059::s003::methods::c000` — “text chunks, we employ a clustering algorithm.Once clustered, a Language Model is used to summarize the grouped texts.These summarized texts are then re-embedded, and the cycle of embedding, clustering, and summarization continues until further clustering becomes infeasible, resulting in a structured, multi-layered tree”

**QC notes**

- Survey taxonomy plus RAPTOR structure supports classification by synthesis, not an explicit link asserted by either paper.

## cross_021 — complete

**Question:** How do single-vector dense retrieval and learned sparse expansion differ in representation and index?

**Original recommended set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2107.05720::s000::abstract::c000`, `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`, `2107.05720::s006::experimental-setting-and-results::c000`
**Corrected recommended set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2107.05720::s000::abstract::c000`, `2107.05720::s004::sparterm::c000`, `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`

**Removed**

- `2107.05720::s006::experimental-setting-and-results::c000` — Evaluation setup/results do not establish sparse representation or index design. Quote: “By adding a log-saturation effect to the expansion model, SPLADE greatly increases sparsity -reducing the FLOPS to similar levels than BOW approaches -at no cost on performance when compared to the best first-stage rankers.In addition, we observe the advantage of the FLOPS regularization over ℓ 1 in order to decrease the computing cost.Note that in contrast to SparTerm, SPLADE is”

**Added**

- `2107.05720::s004::sparterm::c000` — supports: Text is mapped to a vocabulary-sized sparse vector with learned expansion, searched with an inverted index. Quote: “off a large amount of dimensions in query and document representations, allowing to efficiently retrieve from an inverted index: lexical-only is a BOW masking, i.e. = 1 if token appears in , and 0 otherwise; expansion-aware is a lexical/expansion-aware binary gating mechanism, where is learned”

**Other candidates reviewed**

- `2107.05720::s006::experimental-setting-and-results::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “1.4 GB to store the index on disk.Table 2 shows an example where the model performs term re-weighting by emphasizing on important terms and discarding most of the terms without information content.Expansion”

**Answer components and supporting chunks**

- Questions and passages are embedded into dense 768-d vectors and matched by inner product.
  - `2004.04906::s004::overview::c000` — “layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be precomputed.Most decomposable similarity functions are some transformations of Euclidean distance (L2).For instance, cosine is equivalent to inner product for unit vectors”
- Text is mapped to a vocabulary-sized sparse vector with learned expansion, searched with an inverted index.
  - `2107.05720::s004::sparterm::c000` — “off a large amount of dimensions in query and document representations, allowing to efficiently retrieve from an inverted index: lexical-only is a BOW masking, i.e. = 1 if token appears in , and 0 otherwise; expansion-aware is a lexical/expansion-aware binary gating mechanism, where is learned”
- Dense latent vectors versus interpretable sparse term weights.
  - `2004.04906::s004::overview::c000` — “Our dense passage retriever (DPR) uses a dense encoder E P (•) which maps any text passage to a ddimensional real-valued vectors and builds an index for all the M passages that we will use for retrieval. At run-time, DPR applies a different encoder E Q”
  - `2107.05720::s000::abstract::c000` — “the exact matching of terms and the efficiency of inverted indexes.In this work, we present a new first-stage ranker based on explicit sparsity regularization and a log-saturation effect on term weights, leading to highly sparse representations and competitive results with respect to state-ofthe-art dense”

## cross_022 — complete

**Question:** How did negative sampling for dense retrievers evolve from in-batch plus BM25 negatives to global negatives mined from the model itself?

**Original recommended set:** `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`, `2007.00808::s000::abstract::c000`, `2007.00808::s001::introduction::c000`, `2007.00808::s003::analyses-on-the-convergence-of-dense-retrieval-training::c000`, `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`
**Corrected recommended set:** `2004.04906::s014::in-batch-negative-training::c000`, `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`

**Removed**

- `2004.04906::s005::training::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “positive passages paired with other questions which appear in the training set.We will discuss the impact of different types of negative passages and training schemes in Section 5.2.Our best model uses gold passages from the same mini-batch and one BM25 negative passage.In particular, re-using gold passages from the same batch as negatives can make the computation efficient while achieving great”
- `2007.00808::s000::abstract::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Conducting text retrieval in a dense representation space has many intriguing advantages.Yet the end-to-end learned dense retrieval (DR) often underperforms word-based sparse retrieval.In this paper, we first theoretically show the learning bottleneck of dense retrieval is due to the domination of uninformative negatives sampled locally in batch, which yield diminishing gradient norms, large stochastic gradient variances, and slow learning convergence.We”
- `2007.00808::s001::introduction::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Recent research explored various ways to construct negative training instances for dense retrieval (Huang et al., 2020;Karpukhin et al., 2020)., e.g., using contrastive learning (Faghri et al., 2017;Oord et al., 2018;He et al., 2019;Chen et al., 2020a) to select hard negatives in current or recent mini-batches.However, as observed in recent research (Karpukhin et al., 2020), the in-batch local negatives, though”
- `2007.00808::s003::analyses-on-the-convergence-of-dense-retrieval-training::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “In this section, we provide theoretical analyses on the convergence of representation training in dense retrieval.We first show the connections between learning convergence and gradient norms, then the bounded gradient norms by uninformative negatives, and finally, how in-batch local negatives are ineffective under common conditions in dense retrieval.”

**Other candidates reviewed**

- `2007.00808::s003::analyses-on-the-convergence-of-dense-retrieval-training::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “provide theoretical analyses on the convergence of representation training in dense retrieval.We first show the connections between learning convergence and gradient norms, then the bounded gradient norms by uninformative negatives, and finally, how in-batch”

**Answer components and supporting chunks**

- Training uses in-batch negatives and optionally BM25 hard negatives.
  - `2004.04906::s014::in-batch-negative-training::c000` — “set of n negative passages (Eq.( 2)).We find that the choice of negatives -random, BM25 or gold passages (positive passages from other questions) -does not impact the top-k accuracy much in this setting when k ≥ 20. The middle bock is the in-batch negative training”
- Negatives are mined from an ANN index of the whole corpus built with the current encoder, refreshed asynchronously.
  - `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000` — “Our analyses show the importance, if not necessity, to construct negatives globally from the corpus.In this section, we propose Approximate nearest neighbor Negative Contrastive Estimation, (ANCE), which selects negatives from the entire corpus using an asynchronously updated ANN index. ANCE samples negatives from the”
- Later work replaced static negatives with dynamically mined, model-aware hard negatives.
  - `2004.04906::s014::in-batch-negative-training::c000` — “and summarize the results in Table 3.The top block is the standard 1-of-N training setting, where each question in the batch is paired with a positive passage and its own set of n negative passages (Eq.( 2)).We find that the choice of negatives”
  - `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000` — “Our analyses show the importance, if not necessity, to construct negatives globally from the corpus.In this section, we propose Approximate nearest neighbor Negative Contrastive Estimation, (ANCE), which selects negatives from the entire corpus using an asynchronously updated ANN index. ANCE samples negatives from the”

## cross_023 — complete

**Question:** Single-vector versus token-level multi-vector scoring for passage retrieval: how do they differ?

**Original recommended set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.12832::s001::body::c000`, `2004.12832::s004::architecture::c000`, `2004.12832::s005::ery-document-encoders::c000`, `2004.12832::s006::late-interaction::c000`
**Corrected recommended set:** `2004.04906::s004::overview::c000`, `2004.12832::s004::architecture::c000`, `2004.12832::s006::late-interaction::c000`, `2004.12832::s007::offline-indexing-computing-storing-document-embeddings::c000`

**Removed**

- `2004.04906::s003::dense-passage-retriever-dpr::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passages relevant to the input question for the reader at”
- `2004.12832::s001::body::c000` — OCR-garbled figure spill is not reliable evidence for the scoring comparison. Quote: “ese increasingly expressive architectures are in tension.While interaction-based models (i.e., Figure 2 (b) and (c)) tend to be superior for IR tasks [8,21], a representation-focused model-by isolating the computations among q and d-makes it possible to precompute document representations o ine [41], greatly reducing the computational load per query.In this work, we observe that the fine-grained matching of interaction-based models”
- `2004.12832::s005::ery-document-encoders::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “e result is that the dot-product of any two embeddings becomes equivalent to their cosine similarity, falling in the [-1, 1] range.Document Encoder.Our document encoder has a very similar architecture.We first segment a document d into its constituent tokens d 1 d 2 ...d m , to which we prepend BERT's start token [CLS] followed by our special token [D]”

**Added**

- `2004.12832::s007::offline-indexing-computing-storing-document-embeddings::c000` — supports: Token embeddings are scored by summing each query token's maximum similarity over document tokens. Quote: “pad all documents to the maximum length of a document within the batch. 3To make capping the sequence length on a per-batch basis more effective, our indexer proceeds through documents in groups of B (e.g., B = 100,000) documents.It sorts these documents by”

**Other candidates reviewed**

- `2004.12832::s001::body::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “so.As illustrated, every query embedding interacts with all document embeddings via a MaxSim operator, which computes maximum similarity (e.g., cosine similarity), and the scalar outputs of these operators are summed across query terms.is”

**Answer components and supporting chunks**

- One vector per passage is scored by dot product with a query vector.
  - `2004.04906::s004::overview::c000` — “run-time, DPR applies a different encoder E Q (•) that maps the input question to a d-dimensional vector, and retrieves k passages of which vectors are the closest to the question vector.We define the similarity between the question and the passage using the dot product”
- Token embeddings are scored by summing each query token's maximum similarity over document tokens.
  - `2004.12832::s004::architecture::c000` — “context in the query-against the document's embeddings, quantifying the strength of the "match" via the largest similarity score between t q and a document term t d .Given these term scores, it then estimates the document relevance by summing the matching evidence across all query”
- Pooling into one vector is cheap
  - `2004.04906::s004::overview::c000` — “E P (•) which maps any text passage to a ddimensional real-valued vectors and builds an index for all the M passages that we will use for retrieval. At run-time, DPR applies a different encoder E Q (•) that maps the input question to a d-dimensional vector”
  - `2004.12832::s004::architecture::c000` — “all query terms.While more sophisticated matching is possible with other choices such as deep convolution and a ention layers (i.e., as in typical interaction-focused models), a summation of maximum similarity computations has two distinctive characteristics.First, it stands out as a particularly cheap”
- token-level matching is finer but costs more storage.
  - `2004.04906::s004::overview::c000` — “exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be precomputed.Most decomposable similarity functions are some transformations of Euclidean distance (L2).For instance, cosine is”
  - `2004.12832::s004::architecture::c000` — “embeddings, quantifying the strength of the "match" via the largest similarity score between t q and a document term t d .Given these term scores, it then estimates the document relevance by summing the matching evidence across all query terms.While more sophisticated matching is”

## cross_024 — human review required

**Question:** Which library and index handle search over the Wikipedia passage embeddings of a dual-encoder retriever?

**Original recommended set:** `1702.08734::s013::exact-search::c000`, `1702.08734::s021::billion-scale-approximate-search::c000`, `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.04906::s007::wikipedia-data-pre-processing::c000`, `2004.04906::s017::run-time-efficiency::c000`
**Corrected recommended set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s007::wikipedia-data-pre-processing::c000`, `2004.04906::s017::run-time-efficiency::c000`, `1702.08734::s014::ivfadc-indexing::c000`, `1702.08734::s015::gpu-implementation::c000`

**Removed**

- `1702.08734::s013::exact-search::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “We briefly come back to the exhaustive search method, often referred to as exact brute-force.It is interesting on its own for exact nearest neighbor search in small datasets.It is also a component of many indexes in the literature.In our case, we use it for the IVFADC coarse quantizer q1.”
- `1702.08734::s021::billion-scale-approximate-search::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “There are few studies on GPU-based approximate nearestneighbor search on large datasets (ℓ 10 6 ).We report a few comparison points here on index search, using standard datasets and evaluation protocol in this field.”
- `2004.04906::s004::overview::c000` — Removed because the chunk is redundant or does not establish a required answer component; retained evidence gives more direct support. Quote: “Inference During inference time, we apply the passage encoder E P to all the passages and index them using FAISS (Johnson et al., 2017) offline.FAISS is an extremely efficient, open-source library for similarity search and clustering of dense vectors, which can easily be applied to billions of vectors.Given a question q at run-time, we derive its embedding v q =”

**Added**

- `1702.08734::s014::ivfadc-indexing::c000` — supports: The retriever encodes about 21 million Wikipedia passages into dense vectors and searches them by inner product. Quote: “the distance from a vector to a set of product quantization reproduction values.By developing Equation ( 6) for a database vector y, we obtain: x -q(y) 2 2 = x -q1(y) -q2(y -q1(y)) 2 2 . (7 ) If we decompose the residual vectors”
- `1702.08734::s015::gpu-implementation::c000` — supports: The similarity-search library provides efficient (GPU) brute-force and quantized indexes for large collections of vectors. Quote: “independently.At one extreme, a block is dedicated to each of these, resulting in up to nq × τ × maxi |Ii| partial results being written back to global memory, which is then k-selected to nq × k final results.This yields high parallelism but can exceed available GPU”

**Other candidates reviewed**

- `1702.08734::s013::exact-search::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “come back to the exhaustive search method, often referred to as exact brute-force.It is interesting on its own for exact nearest neighbor search in small datasets.It is also a component of many indexes”
- `1702.08734::s021::billion-scale-approximate-search::c000` — valid_alternative_not_selected: Direct alternative evidence, but redundant with the smaller corrected set; it remains a defensible alternate mapping. Quote: “There are few studies on GPU-based approximate nearestneighbor search on large datasets (ℓ 10 6 ).We report a few comparison points here on index search, using standard datasets and evaluation protocol in this field”

**Answer components and supporting chunks**

- The retriever encodes about 21 million Wikipedia passages into dense vectors and searches them by inner product.
  - `2004.04906::s003::dense-passage-retriever-dpr::c000` — “retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passages relevant to the input question for the reader at run-time.Note that M can be very large (e.g., 21 million”
- The similarity-search library provides efficient (GPU) brute-force and quantized indexes for large collections of vectors.
  - `1702.08734::s014::ivfadc-indexing::c000` — “the distance from a vector to a set of product quantization reproduction values.By developing Equation ( 6) for a database vector y, we obtain: x -q(y) 2 2 = x -q1(y) -q2(y -q1(y)) 2 2 . (7 ) If we decompose the residual vectors”
- Dense retrieval at Wikipedia scale relies on an ANN/MIPS library.
  - `2004.04906::s003::dense-passage-retriever-dpr::c000` — “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it”
  - `1702.08734::s014::ivfadc-indexing::c000` — “PQ lookup tables.At its core, the IVFADC requires computing the distance from a vector to a set of product quantization reproduction values.By developing Equation ( 6) for a database vector y, we obtain: x -q(y) 2 2 = x -q1(y) -q2(y -q1”

**QC notes**

- DPR explicitly uses FAISS; FAISS paper describes GPU and quantized indexes. The precise pairing is not a single reported/evaluated setup.

## cross_025 — complete

**Question:** In-domain open-domain QA results show dense retrieval beating BM25, yet a heterogeneous benchmark shows a different picture. What is the difference?

**Original recommended set:** `2004.04906::s000::abstract::c000`, `2004.04906::s011::main-results::c000`, `2104.08663::s001::introduction::c000`, `2104.08663::s012::conclusions-and-future-work::c000`
**Corrected recommended set:** `2004.04906::s000::abstract::c000`, `2004.04906::s011::main-results::c000`, `2104.08663::s010::results-and-analysis::c000`

**Removed**

- `2104.08663::s001::introduction::c000` — Benchmark motivation does not establish the measured zero-shot comparison. Quote: “Recently, deep learning and in particular pre-trained Transformer models like BERT [12] have become popular in information retrieval [37].These neural retrieval systems can be used in many fundamentally different ways to improve retrieval performance.We provide an brief overview of the systems in Section 2.1.Many prior work train neural retrieval systems on large datasets like Natural Questions (NQ) [34] (133k training”
- `2104.08663::s012::conclusions-and-future-work::c000` — Broad conclusion is redundant with the direct results chunk. Quote: “By open-sourcing BEIR, with a standardized data format and easy-to-adapt code examples for many different retrieval strategies, we take an important steps towards a unified benchmark to evaluate the zero-shot capabilities of retrieval systems.It hopefully steers innovation towards more robust retrieval systems and to new insights which retrieval architectures perform well across tasks and domains.”

**Added**

- `2104.08663::s010::results-and-analysis::c000` — supports: Zero-shot across diverse domains, BM25 is a strong baseline that dense retrievers like DPR often fail to beat. Quote: “certain datasets, while on many other datasets perform significantly worse than BM25.For example, dense retrievers are observed to underperform on datasets with a large domain shift compared from what they have been trained on, like in BioASQ, or task-shifts like in Touché-2020.DPR”

**Answer components and supporting chunks**

- Trained on QA data, it outperforms BM25 on open-domain QA benchmarks.
  - `2004.04906::s000::abstract::c000` — “open-domain QA datasets, our dense retriever outperforms a strong Lucene-BM25 system greatly by 9%-19% absolute in terms of top-20 passage retrieval accuracy, and helps our end-to-end QA system establish new state-of-the-art on multiple open-domain QA benchmarks. 1 * Equal contribution 1 The code and trained”
- Zero-shot across diverse domains, BM25 is a strong baseline that dense retrievers like DPR often fail to beat.
  - `2104.08663::s010::results-and-analysis::c000` — “certain datasets, while on many other datasets perform significantly worse than BM25.For example, dense retrievers are observed to underperform on datasets with a large domain shift compared from what they have been trained on, like in BioASQ, or task-shifts like in Touché-2020.DPR”
- Dense retrieval wins in-domain but generalizes less robustly out of domain.
  - `2004.04906::s000::abstract::c000` — “retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method.In this work, we show that retrieval can be practically implemented using dense representations alone, where embeddings are learned from a small number of”
  - `2104.08663::s010::results-and-analysis::c000` — “Table 2 reports the results of all evaluated systems on the selected benchmark datasets.As a baseline, we compare our retrieval systems against BM25. Figure 3 shows, on how many datasets a respective model is able to perform better or worse than BM25. 1. In-domain”

## Coverage

- Complete: 44
- Incomplete: 0
- Human review required: 6
- Not reviewed: 0

## Human review questions

- `single_011` — Available chunks describe frozen backbone and memory fusion, but do not clearly establish the stated rationale that freezing prevents memory staleness.
- `single_017` — Several neighboring chunks supply scale and mechanism; confirm the exact chunked cross-attention formulation and two-trillion-token scope against source PDF if strict wording matters.
- `cross_001` — The FiD model chunk includes table spill; inspect source PDF to confirm passage-wise encoding and joint decoder attention despite the readable chunk wording.
- `cross_019` — Both papers support collapsed-tree search over node embeddings and HNSW approximate search, but do not report RAPTOR implemented with HNSW; this is a design inference.
- `cross_020` — Survey taxonomy plus RAPTOR structure supports classification by synthesis, not an explicit link asserted by either paper.
- `cross_024` — DPR explicitly uses FAISS; FAISS paper describes GPU and quantized indexes. The precise pairing is not a single reported/evaluated setup.
