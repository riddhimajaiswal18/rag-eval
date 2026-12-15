# Independent v3 Golden Chunk Mapping Audit

## Scope

Independent review from original v3 JSONL and current corpus chunk text. For each question, searched the full local chunk inventory restricted only by relevant document IDs; inspected every existing mapped chunk and strongest question/answer-relevant candidates in context. Previously generated audit/checkpoint files were not used to choose or validate evidence. Quotations are extracted directly from current chunk text. Distinguishes complete answer evidence from partial context and merely topical overlap. No claims are made about PDF layout beyond available extracted chunk artifacts.

**Local corpus scanned:** 1707 chunks across 33 relevant papers. Original datasets were left unchanged.

## Exact question IDs

**Single-paper (first 25 rows):** single_001, single_002, single_003, single_004, single_005, single_007, single_008, single_009, single_010, single_011, single_012, single_014, single_015, single_016, single_017, single_018, single_020, single_022, single_023, single_024, single_027, single_028, single_029, single_030, single_032

**Cross-paper (first 25 rows):** cross_001, cross_002, cross_003, cross_004, cross_005, cross_006, cross_007, cross_008, cross_009, cross_010, cross_011, cross_012, cross_013, cross_014, cross_015, cross_016, cross_017, cross_018, cross_019, cross_020, cross_021, cross_022, cross_023, cross_024, cross_025

## Coverage summary

- Fully audited: 43
- Partially audited: 7
- Not audited: 0

## Questions requiring human review

- **single_005** — Evaluator annotation is affected by OCR/figure spill; rely on clearer overview/action chunks.
- **cross_001** — FiD model passage has table spill; whether it directly establishes all-passage decoder fusion needs human inspection of source PDF.
- **cross_011** — ReAct intro is context; two existing mapped decision-making passages do not support retrieval-policy contrast.
- **cross_014** — CRAG evaluator passage is figure/OCR-heavy; overview supports after-retrieval stage.
- **cross_019** — Question claims all-node collapsed-tree search but local RAPTOR text only establishes node-embedding similarity; exact indexing method is not evidenced by these chunks.
- **cross_023** — Storage-cost clause is not clearly established in the selected passages.
- **cross_024** — FAISS is directly evidenced, but the GPU paper text does not make the exact production index for the DPR Wikipedia corpus certain.

## Single-paper questions

### single_001

**Question:** In the retrieval-augmented generator that pairs a pre-trained seq2seq model with a dense Wikipedia index, how do the two formulations differ in how they use retrieved documents?

**Expected answer:** One formulation conditions the whole output sequence on the same retrieved document and marginalizes over documents per sequence; the other lets each generated token draw on a different document and marginalizes at every token.

**Relevant papers:** 2005.11401

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s002::rag-sequence-model::c000` — **supports** (RAG-Sequence Model). Direct answer-bearing evidence in this chunk. Quote: “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using”
- `2005.11401::s007::rag-token::c000` — **supports** (RAG-Token). Direct answer-bearing evidence in this chunk. Quote: “RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional pertoken likelihood, hence we cannot solve it with a single beam search.Instead, we run beam search for each document z, scoring each hypothesis using p θ (y i |x, z, y 1:i-1 ).This yields a set of hypotheses Y ,”
- `2005.11401::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”
- `2005.11401::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.We propose two models that marginalize over the latent documents in different ways to produce a distribution over generated text.In one approach, RAG-Sequence, the model uses the same document to pr”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_002

**Question:** Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?

**Expected answer:** Parametric-only models cannot easily expand or revise their knowledge, give no provenance for predictions and can hallucinate; a retrievable index is updatable and lets the model cite or inspect its evidence.

**Relevant papers:** 2005.11401

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s001::introduction::c000` — **supports** (Introduction). Direct answer-bearing evidence in this chunk. Quote: “Pre-trained neural language models have been shown to learn a substantial amount of in-depth knowledge from data [47].They can do so without any access to an external memory, as a parameterized implicit knowledge base [51,52].While this development is exciting, such models do have downsides: They ca”
- `2005.11401::s000::abstract::c000` — **partially supports** (Abstract). Supports context or one component, but not the full answer/comparison. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”

**Additional valid candidates found independently:**

- `2005.11401::s017::additional-results::c000` — **supports** (Additional Results): “Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time.Parametric-only models like T5 or BART need further training to update their behavior as the world changes.To demonstrate, we build an index using the DrQA [5] Wikipedia dump” Supports: Parametric-only models cannot easily expand or revise their knowledge, give no provenance for predictions and can hallucinate; a retrievable index is updatable and lets the model cite or inspect its evidence.
- `2005.11401::s009::open-domain-question-answering::c000` — **supports** (Open-domain Question Answering): “Open-domain question answering (QA) is an important real-world application and common testbed for knowledge-intensive tasks [20].We treat questions and answers as input-output text pairs (x, y) and train RAG by directly minimizing the negative log-likelihood of answers.We compare RAG to the popular ” Supports: Parametric-only models cannot easily expand or revise their knowledge, give no provenance for predictions and can hallucinate; a retrievable index is updatable and lets the model cite or inspect its evidence.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s009::open-domain-question-answering::c000`, `2005.11401::s017::additional-results::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_003

**Question:** Which special reflection tokens does the self-reflective retrieval model emit, and what does each one judge?

**Expected answer:** A retrieve token decides whether retrieval is needed; relevance, support and utility tokens judge whether a passage is relevant, whether the generation is supported by it, and how useful the response is.

**Relevant papers:** 2310.11511

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — **partially supports** (SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE). Supports context or one component, but not the full answer/comparison. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM”
- `2310.11511::s005::problem-formalization-and-overview::c000` — **supports** (PROBLEM FORMALIZATION AND OVERVIEW). Direct answer-bearing evidence in this chunk. Quote: “M gen predicts ISUSE given x, y t ▷ Critique Inference overview.Figure 1 and Algorithm 1 present an overview of SELF-RAG at inference.For every x and preceding generation y <t , the model decodes a retrieval token to evaluate the utility of retrieval.If retrieval is not required, the model predicts ”

**Additional valid candidates found independently:**

- `2310.11511::s018::a-self-rag-details::c000` — **supports** (A SELF-RAG DETAILS): “• Retrieval-on-demand ( Retrieve ): Given an input and previous-step generation (if applicable), an LM determines whether the continuation requires factual grounding.No indicates retrieval is unnecessary as the sequence does not require factual grounding or may not be enhanced by knowledge retrieval” Supports: A retrieve token decides whether retrieval is needed; relevance, support and utility tokens judge whether a passage is relevant, whether the generation is supported by it, and how useful the response is.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s018::a-self-rag-details::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_004

**Question:** What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output?

**Expected answer:** Indiscriminate retrieval can inject irrelevant passages and reduce versatility, and generations are not guaranteed to be grounded in the passages, so the model learns to retrieve only when useful and to critique itself.

**Relevant papers:** 2310.11511

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Despite their remarkable capabilities, large language models (LLMs) often produce responses containing factual inaccuracies due to their sole reliance on the parametric knowledge they encapsulate.Retrieval-Augmented Generation (RAG), an ad hoc approach that augments LMs with retrieval of relevant kn”
- `2310.11511::s001::introduction::c000` — **supports** (INTRODUCTION). Direct answer-bearing evidence in this chunk. Quote: “2020) augment the input of LLMs with relevant retrieved passages, reducing factual errors in knowledge-intensive tasks (Ram et al., 2023;Asai et al., 2023a).However, these methods may hinder the versatility of LLMs or introduce unnecessary or off-topic passages that lead to low-quality generations (”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2310.11511::s000::abstract::c000`, `2310.11511::s001::introduction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_005

**Question:** In the corrective retrieval approach, what does the lightweight retrieval evaluator do, and which actions can its output trigger?

**Expected answer:** It scores the relevance of retrieved documents to the query and assigns a confidence that triggers one of three actions: use and refine the documents, discard them and fall back to web search, or combine both; refinement uses a decompose-then-recompose filter.

**Relevant papers:** 2401.15884

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s007::retrieval-evaluator::c000` — **partially supports** (Retrieval Evaluator). Supports context or one component, but not the full answer/comparison. Quote: “Ambiguous Incorrect Knowledge Refinement d 1 d 2 strip 1 strip 2 strip k Decompose … Filter strip 1 strip k Recompose k in Knowledge Searching x Rewrite q: Death of a Batman; screenwriter; Wikipedia Web Search k ex k 1 k n k 2 … Select Knowledge Correction Generation Correct Ambiguous Incorrect x k ”
- `2401.15884::s008::action-trigger::c000` — **supports** (Action Trigger). Direct answer-bearing evidence in this chunk. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are se”
- `2401.15884::s009::knowledge-refinement::c000` — **supports** (Knowledge Refinement). Direct answer-bearing evidence in this chunk. Quote: “Given a retrieved relevant document, a decomposethen-recompose knowledge refinement method is designed to further extract the most critical knowledge strips in it.To obtain fine-grained retrieval results, we segmented the retrieved results into internal strips.If a retrieved result is as short as on”

**Additional valid candidates found independently:**

- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference): “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ” Supports: It scores the relevance of retrieved documents to the query and assigns a confidence that triggers one of three actions: use and refine the documents, discard them and fall back to web search, or combine both; refinement uses a decompose-then-recompose filter.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s009::knowledge-refinement::c000`

**Review note:** Evaluator annotation is affected by OCR/figure spill; rely on clearer overview/action chunks.

**Coverage status:** partially audited

### single_007

**Question:** How does the tree-organized retrieval method build its hierarchy from a document's chunks?

**Expected answer:** It embeds chunks, clusters them (Gaussian mixture models after dimensionality reduction), summarizes each cluster with an LLM, and repeats recursively on the summaries to build a tree whose layers can all be retrieved from.

**Relevant papers:** 2401.18059

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s003::methods::c000` — **supports** (METHODS). Direct answer-bearing evidence in this chunk. Quote: “Model-Based Summarization After clustering the nodes using Gaussian Mixture Models, the nodes in each cluster are sent to a language model for summarization.This step allows the model to transform large chunks of text into concise, coherent summaries of the selected nodes.For our experiments, we use”

**Additional valid candidates found independently:**

- `2401.18059::s003::methods::c001` — **supports** (METHODS): “By adjusting the depth d and the number of nodes k selected at each layer, the tree traversal method offers control over the specificity and breadth of the information retrieved.The algorithm starts with a broad outlook by considering the top layers of the tree and progressively focuses on finer det” Supports: It embeds chunks, clusters them (Gaussian mixture models after dimensionality reduction), summarizes each cluster with an LLM, and repeats recursively on the summaries to build a tree whose layers can all be retrieved from.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2401.18059::s003::methods::c000`, `2401.18059::s003::methods::c001`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_008

**Question:** What limitation of retrieving short contiguous chunks does recursive summarization address?

**Expected answer:** Flat chunk retrieval misses holistic, high-level understanding of long documents; multi-level summaries let retrieval pick the right level of abstraction for the question.

**Relevant papers:** 2401.18059

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s001::introduction::c000` — **supports** (INTRODUCTION). Direct answer-bearing evidence in this chunk. Quote: “To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text.As shown in Figure 1, our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from”
- `2401.18059::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Retrieval-augmented language models can better adapt to changes in world state and incorporate long-tail knowledge.However, most existing methods retrieve only short contiguous chunks from a retrieval corpus, limiting holistic understanding of the overall document context.We introduce the novel appr”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2401.18059::s000::abstract::c000`, `2401.18059::s001::introduction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_009

**Question:** What training objective and negative-sampling choices does the dense passage retriever's dual encoder use?

**Expected answer:** It optimizes the negative log-likelihood of the positive passage against negatives; in-batch negatives (optionally with one BM25 hard negative) give the best practical setup.

**Relevant papers:** 2004.04906

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s005::training::c000` — **supports** (Training). Direct answer-bearing evidence in this chunk. Quote: “For instance, passages relevant to a question may be given in a QA dataset, or can be found using the answer.All other passages in the collection, while not specified explicitly, can be viewed as irrelevant by default.In practice, how to select negative examples is often overlooked but could be deci”
- `2004.04906::s004::overview::c000` — **partially supports** (Overview). Supports context or one component, but not the full answer/comparison. Quote: “Inference During inference time, we apply the passage encoder E P to all the passages and index them using FAISS (Johnson et al., 2017) offline.FAISS is an extremely efficient, open-source library for similarity search and clustering of dense vectors, which can easily be applied to billions of vecto”
- `2004.04906::s014::in-batch-negative-training::c000` — **supports** (In-batch negative training). Direct answer-bearing evidence in this chunk. Quote: “We test different training schemes on the development set of Natural Questions and summarize the results in Table 3.The top block is the standard 1-of-N training setting, where each question in the batch is paired with a positive passage and its own set of n negative passages (Eq.( 2)).We find that ”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.04906::s004::overview::c000`, `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_010

**Question:** Why can learned dense representations beat sparse term matching for open-domain QA retrieval?

**Expected answer:** Dense embeddings capture semantic similarity beyond exact lexical overlap and can be learned from a modest number of question-passage pairs, and they outperformed BM25 in top-k retrieval accuracy.

**Relevant papers:** 2004.04906

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Open-domain question answering relies on efficient passage retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method.In this work, we show that retrieval can be practically implemented using dense representations alone, wher”
- `2004.04906::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “However, it is generally believed that learning a good dense vector representation needs a large number of labeled pairs of question and contexts.Dense retrieval methods have thus never be shown to outperform TF-IDF/BM25 for opendomain QA before ORQA (Lee et al., 2019), which proposes a sophisticate”
- `2004.04906::s011::main-results::c000` — **supports** (Main Results). Direct answer-bearing evidence in this chunk. Quote: “We conjecture that the lower performance on SQuAD is due to two reasons.First, the annotators wrote questions after seeing the passage.As a result, there is a high lexical overlap between passages and questions, which gives BM25 a clear advantage.Second, the data was collected from only 500+ Wikiped”

**Additional valid candidates found independently:**

- `2004.04906::s024::c-qualitative-analysis::c000` — **supports** (C Qualitative Analysis): “Although DPR performs better than BM25 in general, the retrieved passages of these two retrievers actually differ qualitatively.Methods like BM25 are sensitive to highly selective keywords and phrases, but cannot capture lexical variations or semantic relationships well.In contrast, DPR excels at se” Supports: Dense embeddings capture semantic similarity beyond exact lexical overlap and can be learned from a modest number of question-passage pairs, and they outperformed BM25 in top-k retrieval accuracy.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.04906::s000::abstract::c000`, `2004.04906::s001::introduction::c000`, `2004.04906::s011::main-results::c000`, `2004.04906::s024::c-qualitative-analysis::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_011

**Question:** How does the long-term-memory language model separate memory encoding from memory retrieval and fusion, and why is the backbone frozen?

**Expected answer:** A frozen backbone LLM encodes and caches past key-value pairs; a trainable residual side-network retrieves from the memory bank and fuses it. Freezing the backbone avoids memory staleness as the encoder would otherwise change.

**Relevant papers:** 2306.07174

**Existing mappings — independent chunk-level verdicts:**

- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — **supports** (Language Models Augmented with Long-Term Memory). Direct answer-bearing evidence in this chunk. Quote: “Formally, for a fix-sized input text sequence {x i } |x| i=1 (the current input), LONGMEM first performs a forward pass using the backbone LLM (marked in Blue in Figure 2) without any gradient calculation.The embedding layer of the backbone LLM first encodes the input {x i } |x| i=1 into embedding s”
- `2306.07174::s004::residual-sidenet::c000` — **partially supports** (Residual SideNet). Supports context or one component, but not the full answer/comparison. Quote: “Cross-Network Residual Connections.To tap into knowledge from the pretrained backbone LLM, we resort to proposed cross-network residual connections for fusing representations from the backbone LLM into SideNet.Specifically, we add the difference between output hidden states at 2l-th and (2l -2)-th l”
- `2306.07174::s005::memory-retrieval-and-fusion::c000` — **supports** (Memory Retrieval and Fusion). Direct answer-bearing evidence in this chunk. Quote: “Token-to-Chunk Memory Retrieval.Instead of performing token-to-token retrieval, we focus on token-to-chunk retrieval for acceleration and integrity.A text-chunk refers to an n-gram structure of chunk-size csz number of contiguous tokens.The memory bank stores cached key-value pairs at the level of t”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s004::residual-sidenet::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_012

**Question:** What limitation of fixed-length context motivates adding a cached memory bank to an LLM?

**Expected answer:** Input length limits prevent the model from using long histories or many demonstrations; a retrievable long-term memory extends usable context without retraining the backbone.

**Relevant papers:** 2306.07174

**Existing mappings — independent chunk-level verdicts:**

- `2306.07174::s001::introduction::c000` — **supports** (Introduction). Direct answer-bearing evidence in this chunk. Quote: “To address the length limit issue, the most straightforward method is to simply scale up the input context length.For instance, GPT-3 [BMR + 20] increases the input length from 1k of GPT-2 [RWC + 19] to 2k tokens for capturing better long-range dependencies.However, this approach typically incurs co”
- `2306.07174::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Existing large language models (LLMs) can only afford fix-sized inputs due to the input length limit, preventing them from utilizing rich long-context information from past inputs.To address this, we propose a framework, Language Models Augmented with Long-Term Memory (LONGMEM), which enables LLMs t”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2306.07174::s000::abstract::c000`, `2306.07174::s001::introduction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_014

**Question:** Why train a retriever with a language-modeling signal rather than only supervised labels?

**Expected answer:** The unsupervised signal rewards retrieving documents that improve predictions, making the knowledge access explicit, modular and interpretable without labeled retrieval data.

**Relevant papers:** 2002.08909

**Existing mappings — independent chunk-level verdicts:**

- `2002.08909::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Language model pre-training has been shown to capture a surprising amount of world knowledge, crucial for NLP tasks such as question answering.However, this knowledge is stored implicitly in the parameters of a neural network, requiring ever-larger networks to cover more facts.To capture knowledge i”
- `2002.08909::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “To capture knowledge in a more interpretable and modular way, we propose a novel framework, Retrieval-Augmented Language Model (REALM) pre-training, which augments language model pre-training algorithms with a learned textual knowledge retriever.In contrast to models that store knowledge in their pa”
- `2002.08909::s003::approach::c000` — **partially supports** (Approach). Supports context or one component, but not the full answer/comparison. Quote: “We start by formalizing REALM's pre-training and finetuning tasks as a retrieve-then-predict generative process in Section 3.1.Then in Section 3.2, we describe the model architectures for each component of that process.In Section 3.3, we show how to implement REALM pre-training and fine-tuning by ma”

**Additional valid candidates found independently:**

- `2002.08909::s007::training::c000` — **supports** (Training): “Our solution is to "refresh" the index by asynchronously re-embedding and re-indexing all documents every several hundred training steps.The MIPS index is slightly stale between refreshes, but note that it is only used to select the top k documents.We recompute p(z | x) and its gradient, using the f” Supports: The unsupervised signal rewards retrieving documents that improve predictions, making the knowledge access explicit, modular and interpretable without labeled retrieval data.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2002.08909::s000::abstract::c000`, `2002.08909::s001::introduction::c000`, `2002.08909::s003::approach::c000`, `2002.08909::s007::training::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_015

**Question:** Which retriever-augmented models were evaluated for reasoning over retrieved statements, and what did they find about the retriever's similarity measure?

**Expected answer:** kNN-LM, REALM, DPR+FiD, Contriever+Atlas and Contriever+Flan-T5; simple similarity-based retrieval was insufficient to retrieve all statements needed for reasoning.

**Relevant papers:** 2212.09146

**Existing mappings — independent chunk-level verdicts:**

- `2212.09146::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Augmenting pretrained language models with retrievers has shown promise in effectively solving common NLP problems, such as language modeling and question answering.In this paper, we evaluate the strengths and weaknesses of popular retriever-augmented language models, namely kNN-LM, REALM, DPR + FiD”
- `2212.09146::s024::conclusion::c000` — **supports** (Conclusion). Direct answer-bearing evidence in this chunk. Quote: “This paper analyzes the reasoning abilities of retriever-augmented language models.We first evaluate popular retrieve-then-read models, including kNN-LM, REALM, DPR + FiD, Contriever + ATLAS, and Contriever + Flan-T5, through language modeling and question answering tasks.”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2212.09146::s000::abstract::c000`, `2212.09146::s024::conclusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_016

**Question:** When retrieval-augmented models fail at reasoning, is the retriever or the language model to blame?

**Expected answer:** Both: retrievers miss necessary statements, language models reason weakly even when given exactly the needed statements, and imperfect retrieval degrades performance further.

**Relevant papers:** 2212.09146

**Existing mappings — independent chunk-level verdicts:**

- `2212.09146::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Augmenting pretrained language models with retrievers has shown promise in effectively solving common NLP problems, such as language modeling and question answering.In this paper, we evaluate the strengths and weaknesses of popular retriever-augmented language models, namely kNN-LM, REALM, DPR + FiD”
- `2212.09146::s005::moons-orbit-planets-atlas::c000` — **partially supports** (Moons orbit planets. ATLAS). Supports context or one component, but not the full answer/comparison. Quote: “Concretely, we analyze the performance of kNN-LM, REALM, DPR + FiD, Contriever + ATLAS, and Contriever + Flan-T5.As illustrated in Figure 1, these models exhibit shortcomings rooted in both parts of their design: 1) Retrievers struggle to select all the necessary statements for reasoning when using ”
- `2212.09146::s024::conclusion::c000` — **supports** (Conclusion). Direct answer-bearing evidence in this chunk. Quote: “Our experimental results indicate that retrievers fail to select all essential statements for reasoning when relying on the similarity between the query and statements.Moreover, we observe that language models also struggle to reason over statements even when distracting information is absent.The pe”

**Additional valid candidates found independently:**

- `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000` — **supports** (The Blame Game: The Impact of Combining Imperfect Retrievers and Language Models): “This section explores how the combination of language models and imperfect retrievers exacerbates the performance of retriever-then-read models, a setting closer to reality.An incorrect final answer could be blamed on the retriever's inability to fetch relevant statements or the failure of the langu” Supports: Both: retrievers miss necessary statements, language models reason weakly even when given exactly the needed statements, and imperfect retrieval degrades performance further.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2212.09146::s000::abstract::c000`, `2212.09146::s005::moons-orbit-planets-atlas::c000`, `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000`, `2212.09146::s024::conclusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_017

**Question:** How does the retrieval-enhanced transformer incorporate retrieved neighbours, and over what database?

**Expected answer:** The input is split into chunks, neighbours for each chunk are retrieved by frozen BERT embeddings from a database of about two trillion tokens, and a chunked cross-attention mechanism lets the decoder attend to them.

**Relevant papers:** 2112.04426

**Existing mappings — independent chunk-level verdicts:**

- `2112.04426::s002::method::c000` — **supports** (Method). Direct answer-bearing evidence in this chunk. Quote: “We design our retrieval-enhanced architecture to be capable of retrieving from a database with trillions of tokens.For this purpose, we retrieve at the level of contiguous token chunks instead of individual tokens which reduces storage and computation requirements by a large linear factor.Our method”
- `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000` — **supports** (Retrieval-enhanced autoregressive token models). Direct answer-bearing evidence in this chunk. Quote: “(1) We set Re t( 1 ) = ∅, namely the likelihood of tokens from the first chunk does not depend on any retrieval data.This likelihood definition preserves autoregressivity: the probability of the -th token of the -th chunk, (-1)+ , only depends on previously seen tokens ( ) 1 < (-1)+ and on the data ”
- `2112.04426::s005::nearest-neighbour-retrieval::c000` — **supports** (Nearest neighbour retrieval). Direct answer-bearing evidence in this chunk. Quote: “Retrieval neighbours.Our database consists of a key-value memory.Each value consists of two contiguous chunks of tokens which we denote [𝑁, 𝐹] where is the neighbour chunk which is used to compute the key, and is its continuation in the original document.The corresponding key is the Be rt embedding ”
- `2112.04426::s006::encoding-retrieval-neighbours::c000` — **supports** (Encoding retrieval neighbours.). Direct answer-bearing evidence in this chunk. Quote: “Algorithm 1: Overview of Re t ro model architecture.Hyperparam: and enc , indices of layers with cross-attention in the decoder and encoder respectively Hyperparam: and enc , number of decoder layers and number of encoder layers.Input: ∈ : sequence of tokens.(Re t ( )) 1 : the retrieved neighbours O”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2112.04426::s002::method::c000`, `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`, `2112.04426::s005::nearest-neighbour-retrieval::c000`, `2112.04426::s006::encoding-retrieval-neighbours::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_018

**Question:** What does the retrieval-enhanced transformer suggest about scaling language models?

**Expected answer:** Retrieval from a trillion-token database lets a much smaller model match far larger ones on language modeling, so explicit memory is an additional scaling axis besides parameters.

**Relevant papers:** 2112.04426

**Existing mappings — independent chunk-level verdicts:**

- `2112.04426::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “We enhance auto-regressive language models by conditioning on document chunks retrieved from a large corpus, based on local similarity with preceding tokens.With a 2 trillion token database, our Retrieval-Enhanced Transformer (Re t ro) obtains comparable performance to GPT-3 and Jurassic-1 on the Pi”
- `2112.04426::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “In this work, we endeavor to decouple these, by exploring efficient means of augmenting language models with a massive-scale memory without significantly increasing computations.Specifically, we suggest retrieval from a large text database as a complementary path to scaling language models.Instead o”
- `2112.04426::s013::results::c000` — **topical only** (Results). General background or related topic; no answer-specific evidence was identified in context. Quote: “We first report results on language modelling benchmarks.Second, we show how to Re t rofit pre-trained Transformer language models into retrieval models with few additional FLOPs.Next, we report Ret ro results on question answering.Finally, we report evaluation metrics with leakage filtering, to bet”

**Additional valid candidates found independently:**

- `2112.04426::s014::language-modelling::c000` — **supports** (Language modelling): “3 we show the language modelling performance as we scale models from 150 million to 7 billion (non-embedding) parameters.We see that on all datasets, Retro outperforms the baseline at all model sizes.Furthermore, we observe that improvements do not diminish as we scale the models.The performance is ” Supports: Retrieval from a trillion-token database lets a much smaller model match far larger ones on language modeling, so explicit memory is an additional scaling axis besides parameters.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2112.04426::s000::abstract::c000`, `2112.04426::s001::introduction::c000`, `2112.04426::s014::language-modelling::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_020

**Question:** Why can retrieval augmentation let a comparatively small model do well on few-shot knowledge tasks?

**Expected answer:** Factual knowledge lives in the updatable index rather than the parameters, so a much smaller model can match or exceed far larger parametric-only models given few examples.

**Relevant papers:** 2208.03299

**Existing mappings — independent chunk-level verdicts:**

- `2208.03299::s000::abstract::c000` — **partially supports** (Abstract). Supports context or one component, but not the full answer/comparison. Quote: “Large language models have shown impressive few-shot results on a wide range of tasks.However, when knowledge is key for such results, as is the case for tasks such as question answering and fact checking, massive parameter counts to store knowledge seem to be needed.Retrieval augmented models are k”
- `2208.03299::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “Large language models (LLMs) are impressive few-shot learners (Brown et al., 2020;Rae et al., 2021;Hoffmann et al., 2022;Chowdhery et al., 2022).They are able to learn new tasks with very few examples or even from instructions alone.For this generalisation ability to emerge, the key ingredients are ”
- `2208.03299::s026::open-domain-question-answering-results::c000` — **supports** (Open-domain Question Answering Results). Direct answer-bearing evidence in this chunk. Quote: “Next we evaluate Atlas on two open-domain question answering benchmarks: NaturalQuestions and TriviaQA.We compare to prior work, both in a few-shot setting using 64 examples, and using the full training set, and report results in Table 8.On these benchmarks, which require high-degree of memorisation”

**Additional valid candidates found independently:**

- `2208.03299::s025::performance-vs-parameters::c000` — **supports** (Performance vs Parameters.): “Across these settings, Atlas outperforms the closed-book baselines by between 6.6 and 15.6 points, demonstrating consistent utility of retrieval for few-shot language understanding across 57 domains.The closed-book T5 struggles to perform significantly better than random (25%) in few-shot settings w” Supports: Factual knowledge lives in the updatable index rather than the parameters, so a much smaller model can match or exceed far larger parametric-only models given few examples.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2208.03299::s000::abstract::c000`, `2208.03299::s001::introduction::c000`, `2208.03299::s025::performance-vs-parameters::c000`, `2208.03299::s026::open-domain-question-answering-results::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_022

**Question:** Why does the reader keep improving as more passages are retrieved?

**Expected answer:** Evidence is aggregated in the decoder, so more passages add more evidence and performance grows with the number of retrieved passages, showing generative models are good at combining evidence.

**Relevant papers:** 2007.01282

**Existing mappings — independent chunk-level verdicts:**

- `2007.01282::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “In this paper, we explore a simple approach having the best of both worlds, by building on the exciting developments in generative modeling and retrieval for open domain question answering.This method proceeds in two steps, by first retrieving supporting passages using either sparse or dense represe”
- `2007.01282::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Generative models for open domain question answering have proven to be competitive, without resorting to external knowledge.While promising, this approach requires to use models with billions of parameters, which are expensive to train and query.In this paper, we investigate how much these models ca”
- `2007.01282::s005::experiments::c000` — **partially supports** (Experiments). Supports context or one component, but not the full answer/comparison. Quote: “In particular, generative models seem to perform well when evidence from multiple passages need to be aggregated, compared to extractive approaches.Our method also performs better than other generative models, showing that scaling to large number of passages and processing them jointly leads to impr”

**Additional valid candidates found independently:**

- `2007.01282::s006::conclusion::c000` — **supports** (Conclusion): “In this paper, we study a simple approach to open domain question answering, which relies on retrieving support passages before processing them with a generative model.We show that while conceptually simple, this approach is competitive with existing methods, and that it scales well with the number ” Supports: Evidence is aggregated in the decoder, so more passages add more evidence and performance grows with the number of retrieved passages, showing generative models are good at combining evidence.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2007.01282::s000::abstract::c000`, `2007.01282::s001::introduction::c000`, `2007.01282::s005::experiments::c000`, `2007.01282::s006::conclusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_023

**Question:** What is the late interaction scoring mechanism?

**Expected answer:** Queries and documents are encoded independently into token-level embeddings; relevance is the sum, over query tokens, of the maximum similarity to any document token (MaxSim), so document embeddings can be precomputed.

**Relevant papers:** 2004.12832

**Existing mappings — independent chunk-level verdicts:**

- `2004.12832::s006::late-interaction::c000` — **supports** (Late Interaction). Direct answer-bearing evidence in this chunk. Quote: “Given the representation of a query q and a document d, the relevance score of d to q, denoted as S q,d , is estimated via late interaction between their bags of contextualized embeddings.As mentioned before, this is conducted as a sum of maximum similarity computations, namely cosine similarity (im”
- `2004.12832::s004::architecture::c000` — **supports** (Architecture). Direct answer-bearing evidence in this chunk. Quote: “Using E q and E d , ColBERT computes the relevance score between q and d via late interaction, which we define as a summation of maximum similarity (MaxSim) operators.In particular, we find the maximum cosine similarity of each ∈ E q with vectors in E d , and combine the outputs via summation.Beside”
- `2004.12832::s005::ery-document-encoders::c000` — **partially supports** (ery & Document Encoders). Supports context or one component, but not the full answer/comparison. Quote: “e result is that the dot-product of any two embeddings becomes equivalent to their cosine similarity, falling in the [-1, 1] range.Document Encoder.Our document encoder has a very similar architecture.We first segment a document d into its constituent tokens d 1 d 2 ...d m , to which we prepend BERT”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.12832::s004::architecture::c000`, `2004.12832::s005::ery-document-encoders::c000`, `2004.12832::s006::late-interaction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_024

**Question:** How does late interaction trade off the effectiveness of cross-encoders against their cost?

**Expected answer:** It keeps much of BERT-based ranking effectiveness while being orders of magnitude faster than cross-encoders because document representations are computed offline.

**Relevant papers:** 2004.12832

**Existing mappings — independent chunk-level verdicts:**

- `2004.12832::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Recent progress in Natural Language Understanding (NLU) is driving fast-paced advances in Information Retrieval (IR), largely owed to fine-tuning deep language models (LMs) for document ranking.While remarkably effective, the ranking models based on these LMs increase computational cost by orders of”
- `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000` — **supports** (ality-Cost Tradeoff: Top-k Re-ranking). Direct answer-bearing evidence in this chunk. Quote: “Studying the results in Figure 4, we notice that not only is Col-BERT much cheaper than BERT for the same model size (i.e., 12layer "base" transformer encoder), it also scales be er with the number of ranked documents.In part, this is because ColBERT only needs to process the query once, irrespectiv”
- `2004.12832::s006::late-interaction::c000` — **supports** (Late Interaction). Direct answer-bearing evidence in this chunk. Quote: “S q,d := i ∈[ |E q |] max j ∈[ |E d |] E q i • E T d j(3) ColBERT is differentiable end-to-end.We fine-tune the BERT encoders and train from scratch the additional parameters (i.e., the linear layer and the [Q] and [D] markers' embeddings) using the Adam [16] optimizer.Notice that our interaction me”

**Additional valid candidates found independently:**

- `2004.12832::s001::body::c000` — **supports** (Body): “As Figure 1 illustrates, ColBERT can serve queries in tens or few hundreds of milliseconds.For instance, when used for reranking as in "ColBERT (re-rank)", it delivers over 170× speedup (and requires 14,000× fewer FLOPs) relative to existing BERT-based models, while being more effective than every n” Supports: It keeps much of BERT-based ranking effectiveness while being orders of magnitude faster than cross-encoders because document representations are computed offline.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.12832::s000::abstract::c000`, `2004.12832::s001::body::c000`, `2004.12832::s006::late-interaction::c000`, `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_027

**Question:** What architecture and pooling does the sentence-embedding model use, and with which training objectives?

**Expected answer:** A siamese (or triplet) network with shared BERT encoders and mean pooling, trained with a classification objective on sentence pairs, a regression (cosine) objective, or a triplet loss.

**Relevant papers:** 1908.10084

**Existing mappings — independent chunk-level verdicts:**

- `1908.10084::s003::model::c000` — **supports** (Model). Direct answer-bearing evidence in this chunk. Quote: “Triplet Objective Function.Given an anchor sentence a, a positive sentence p, and a negative sentence n, triplet loss tunes the network such that the distance between a and p is smaller than the distance between a and n.Mathematically, we minimize the following loss function: max(||s a -s p || -||s ”
- `1908.10084::s004::training-details::c000` — **supports** (Training Details). Direct answer-bearing evidence in this chunk. Quote: “We train SBERT on the combination of the SNLI (Bowman et al., 2015) and the Multi-Genre NLI”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `1908.10084::s003::model::c000`, `1908.10084::s004::training-details::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_028

**Question:** Why is plain BERT cross-encoding impractical for large-scale semantic similarity search?

**Expected answer:** Pairs must be fed through the network together, so finding the most similar pair among thousands of sentences needs tens of millions of inferences (tens of hours), whereas precomputed embeddings take seconds.

**Relevant papers:** 1908.10084

**Existing mappings — independent chunk-level verdicts:**

- `1908.10084::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “and RoBERTa (Liu et al., 2019) has set a new state-of-the-art performance on sentence-pair regression tasks like semantic textual similarity (STS).However, it requires that both sentences are fed into the network, which causes a massive computational overhead: Finding the most similar pair in a coll”
- `1908.10084::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “To alleviate this issue, we developed SBERT.The siamese network architecture enables that fixed-sized vectors for input sentences can be derived.Using a similarity measure like cosinesimilarity or Manhatten / Euclidean distance, semantically similar sentences can be found.These similarity measures c”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `1908.10084::s000::abstract::c000`, `1908.10084::s001::introduction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_029

**Question:** How is the nested-dimension embedding training objective formulated?

**Expected answer:** The loss is applied to several nested prefixes of the same embedding vector (e.g. 8, 16, ..., full size) and summed, so each prefix is itself a usable representation.

**Relevant papers:** 2205.13147

**Existing mappings — independent chunk-level verdicts:**

- `2205.13147::s002::we-introduce::c000` — **partially supports** (We introduce). Supports context or one component, but not the full answer/comparison. Quote: “Matryoshka Representation Learning (MRL) to induce flexibility in the learned representation.MRL learns representations of varying capacities within the same high-dimensional vector through explicit optimization of O(log(d)) lower-dimensional vectors in a nested fashion, hence the name Matryoshka.MR”
- `2205.13147::s004::related-work::c000` — **topical only** (Related Work). General background or related topic; no answer-specific evidence was identified in context. Quote: “MRL tackles the linear dependence on embedding size, d, by learning multifidelity Matryoshka Representations.Lower-dimensional Matryoshka Representations are as accurate as independently trained counterparts without the multiple expensive forward passes.Matryoshka Representations provide an intermed”
- `2205.13147::s004::related-work::c001` — **topical only** (Related Work). General background or related topic; no answer-specific evidence was identified in context. Quote: “Adaptation to Learning Frameworks.MRL can be adapted seamlessly to most representation learning frameworks at web-scale with minimal modifications (Section 4.1).For example, MRL's adaptation to masked language modelling reduces to MRL-E due to the weight-tying between the input embedding matrix and ”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2205.13147::s002::we-introduce::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_030

**Question:** What practical benefit does nested representation learning give retrieval systems?

**Expected answer:** A single model supports flexible embedding sizes: one can truncate to a smaller dimension for cheaper storage and search with limited accuracy loss, e.g. coarse-to-fine retrieval.

**Relevant papers:** 2205.13147

**Existing mappings — independent chunk-level verdicts:**

- `2205.13147::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Learned representations are a central component in modern ML systems, serving a multitude of downstream tasks.When training such representations, it is often the case that computational and statistical constraints for each downstream task are unknown.In this context, rigid fixed-capacity representat”
- `2205.13147::s001::introduction::c000` — **supports** (Introduction). Direct answer-bearing evidence in this chunk. Quote: “Human perception of the natural world has a naturally coarse-to-fine granularity [28,32].However, perhaps due to the inductive bias of gradient-based training [84], deep learning models tend to diffuse "information" across the entire representation vector.The desired elasticity is usually enabled in”
- `2205.13147::s009::retrieval::c000` — **supports** (Retrieval). Direct answer-bearing evidence in this chunk. Quote: “ImageNet-1K has a database size of ∼1.3M and a query set of 50K samples uniformly spanning 1000 classes.We also introduce ImageNet-4K which has a database size of ∼4.2M and query set of ∼200K samples uniformly spanning 4202 classes (see Appendix B for details).A single forward pass on ResNet50 costs”
- `2205.13147::s010::adaptive-retrieval::c000` — **supports** (Adaptive Retrieval). Direct answer-bearing evidence in this chunk. Quote: “We benchmark MRL in the adaptive retrieval setting (AR) [50].For a given query image, we obtained a shortlist, K = 200, of images from the database using a lower-dimensional representation, e.g.D s = 16 followed by reranking with a higher capacity representation, e.g.D r = 2048.In real-world scenari”

**Additional valid candidates found independently:**

- `2205.13147::s002::we-introduce::c000` — **supports** (We introduce): “Matryoshka Representation Learning (MRL) to induce flexibility in the learned representation.MRL learns representations of varying capacities within the same high-dimensional vector through explicit optimization of O(log(d)) lower-dimensional vectors in a nested fashion, hence the name Matryoshka.MR” Supports: A single model supports flexible embedding sizes: one can truncate to a smaller dimension for cheaper storage and search with limited accuracy loss, e.g. coarse-to-fine retrieval.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2205.13147::s000::abstract::c000`, `2205.13147::s001::introduction::c000`, `2205.13147::s002::we-introduce::c000`, `2205.13147::s009::retrieval::c000`, `2205.13147::s010::adaptive-retrieval::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### single_032

**Question:** What notable zero-shot result do these embeddings achieve on BEIR?

**Expected answer:** They are the first embeddings reported to beat BM25 on BEIR in the zero-shot setting without using any labeled data.

**Relevant papers:** 2212.03533

**Existing mappings — independent chunk-level verdicts:**

- `2212.03533::s000::abstract::c000` — **partially supports** (Abstract). Supports context or one component, but not the full answer/comparison. Quote: “This paper presents E5 1 , a family of state-of-the-art text embeddings that transfer well to a wide range of tasks.The model is trained in a contrastive manner with weak supervision signals from our curated large-scale text pair dataset (called CCPairs).E5 can be readily used as a general-purpose e”
- `2212.03533::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “In this work, we learn a high-quality general-purpose text embedding termed E5, EmbEddings from bidirEctional Encoder rEpresentations.E5 aims to provide strong off-the-shelf text embeddings suitable for any tasks requiring single-vector representations in both zero-shot or fine-tuned settings.To ach”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2212.03533::s000::abstract::c000`, `2212.03533::s001::introduction::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited


## Cross-paper questions

### cross_001

**Question:** Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?

**Expected answer:** The retrieval-augmented generator conditions generation on documents and marginalizes over them, at sequence or token level, with one document in view at a time. The fusion-in-decoder reader encodes every passage separately and lets the decoder attend over all concatenated encodings jointly. The first aggregates by probability marginalization over per-document generations; the second aggregates evidence inside the decoder.

**Relevant papers:** 2005.11401, 2007.01282

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s002::rag-sequence-model::c000` — **supports** (RAG-Sequence Model). Direct answer-bearing evidence in this chunk. Quote: “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using”
- `2005.11401::s007::rag-token::c000` — **supports** (RAG-Token). Direct answer-bearing evidence in this chunk. Quote: “RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional pertoken likelihood, hence we cannot solve it with a single beam search.Instead, we run beam search for each document z, scoring each hypothesis using p θ (y i |x, z, y 1:i-1 ).This yields a set of hypotheses Y ,”
- `2005.11401::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “1).The retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with the input to generate the output.We marginalize the latent documents with a top-K approximatio”
- `2005.11401::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”
- `2007.01282::s004::model::c000` — **does not support** (Model). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “3 Reading.Our generative model for open domain QA is based on a sequence-to-sequence network, pretrained on unsupervised data, such as T5 or BART (Raffel et al., 2019;Lewis et al., 2019).The model takes as input the question, as well as the support passages, and generates the answer.More precisely, ”
- `2007.01282::s003::method::c000` — **partially supports** (Method). Supports context or one component, but not the full answer/comparison. Quote: “In this section, we describe our approach to open domain question answering.It proceeds in two steps, first retrieving support passages before processing them with a sequence to sequence model.”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- `2007.01282::s004::model::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s007::rag-token::c000`, `2007.01282::s003::method::c000`

**Review note:** FiD model passage has table spill; whether it directly establishes all-passage decoder fusion needs human inspection of source PDF.

**Coverage status:** partially audited

### cross_002

**Question:** How did the idea of training a retriever together with a language model develop from masked-LM pre-training with a latent retriever to fine-tuned generative models with a dense index?

**Expected answer:** The retrieval-augmented generator applies a latent-document formulation to seq2seq generation, using a pre-trained dense retriever and fine-tuning end to end. Retrieval-augmented pre-training introduced the latent-document formulation for masked language modeling, training the retriever from the LM signal with an asynchronously refreshed MIPS index. Generative retrieval-augmented models extend the earlier latent-retrieval pre-training idea from extractive reading to free-form generation.

**Relevant papers:** 2005.11401, 2002.08909

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s001::introduction::c000` — **topical only** (Introduction). General background or related topic; no answer-specific evidence was identified in context. Quote: “Pre-trained neural language models have been shown to learn a substantial amount of in-depth knowledge from data [47].They can do so without any access to an external memory, as a parameterized implicit knowledge base [51,52].While this development is exciting, such models do have downsides: They ca”
- `2005.11401::s005::training::c000` — **supports** (Training). Direct answer-bearing evidence in this chunk. Quote: “We jointly train the retriever and generator components without any direct supervision on what document should be retrieved.Given a fine-tuning training corpus of input/output pairs (x j , y j ), we minimize the negative marginal log-likelihood of each target, j -log p(y j |x j ) using stochastic gr”
- `2005.11401::s000::abstract::c000` — **partially supports** (Abstract). Supports context or one component, but not the full answer/comparison. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”
- `2002.08909::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “To capture knowledge in a more interpretable and modular way, we propose a novel framework, Retrieval-Augmented Language Model (REALM) pre-training, which augments language model pre-training algorithms with a learned textual knowledge retriever.In contrast to models that store knowledge in their pa”
- `2002.08909::s007::training::c000` — **supports** (Training). Direct answer-bearing evidence in this chunk. Quote: “For both pre-training and fine-tuning, we train by maximizing the log-likelihood log p(y | x) of the correct output y.Since both the knowledge retriever and knowledgeaugmented encoder are differentiable neural networks, we can compute the gradient of log p(y | x) (defined in Equation 1) with respect”
- `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000` — **supports** (Implementing asynchronous MIPS refreshes). Direct answer-bearing evidence in this chunk. Quote: “While asynchronous refreshes can be used for both pretraining and fine-tuning, in our experiments we only use it for pre-training.For fine-tuning, we just build the MIPS index once (using the pre-trained θ) for simplicity and do not update Embed doc .foot_2Note that we still fine-tune Embed input , ”
- `2002.08909::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Language model pre-training has been shown to capture a surprising amount of world knowledge, crucial for NLP tasks such as question answering.However, this knowledge is stored implicitly in the parameters of a neural network, requiring ever-larger networks to cover more facts.To capture knowledge i”

**Additional valid candidates found independently:**

- `2005.11401::s002::rag-sequence-model::c000` — **supports** (RAG-Sequence Model): “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using” Supports: The retrieval-augmented generator applies a latent-document formulation to seq2seq generation, using a pre-trained dense retriever and fine-tuning end to end. Retrieval-augmented pre-training introduced the latent-document formulation for masked language modeling, training the retriever from the LM signal with an asynchronously refreshed MIPS index. Generative retrieval-augmented models extend the earlier latent-retrieval pre-training idea from extractive reading to free-form generation.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2002.08909::s000::abstract::c000`, `2002.08909::s001::introduction::c000`, `2002.08909::s007::training::c000`, `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000`, `2005.11401::s000::abstract::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s005::training::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_003

**Question:** Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?

**Expected answer:** The generator uses a bi-encoder retriever with a maximum-inner-product index over Wikipedia passages. That bi-encoder consists of separate BERT question and passage encoders trained with a negative log-likelihood loss using in-batch and hard negatives. The generator's retriever is a dual-encoder trained on question-passage pairs with contrastive-style negatives.

**Relevant papers:** 2005.11401, 2004.04906

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s003::retriever-dpr::c000` — **supports** (Retriever: DPR). Direct answer-bearing evidence in this chunk. Quote: “The retrieval component p η (z|x) is based on DPR [26].DPR follows a bi-encoder architecture: p η (z|x) ∝ exp d(z) q(x) d(z) = BERT d (z), q(x) = BERT q (x) where d(z) is a dense representation of a document produced by a BERT BASE document encoder [8], and q(x) a query representation produced by a ”
- `2005.11401::s000::abstract::c000` — **does not support** (Abstract). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”
- `2005.11401::s001::introduction::c000` — **does not support** (Introduction). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “We endow pre-trained, parametric-memory generation models with a non-parametric memory through a general-purpose fine-tuning approach which we refer to as retrieval-augmented generation (RAG).We build RAG models where the parametric memory is a pre-trained seq2seq transformer, and the non-parametric”
- `2004.04906::s005::training::c000` — **supports** (Training). Direct answer-bearing evidence in this chunk. Quote: “Let D = { q i , p + i , p - i,1 , • • • , p - i,n } m i=1 be the training data that consists of m instances.Each instance contains one question q i and one relevant (positive) passage p + i , along with n irrelevant (negative) passages p - i,j .We optimize the loss function as the negative log likel”
- `2004.04906::s003::dense-passage-retriever-dpr::c000` — **partially supports** (Dense Passage Retriever (DPR)). Supports context or one component, but not the full answer/comparison. Quote: “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passa”
- `2004.04906::s004::overview::c000` — **partially supports** (Overview). Supports context or one component, but not the full answer/comparison. Quote: “(1) Although more expressive model forms for measuring the similarity between a question and a passage do exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be preco”

**Additional valid candidates found independently:**

- `2005.11401::s005::training::c000` — **supports** (Training): “We jointly train the retriever and generator components without any direct supervision on what document should be retrieved.Given a fine-tuning training corpus of input/output pairs (x j , y j ), we minimize the negative marginal log-likelihood of each target, j -log p(y j |x j ) using stochastic gr” Supports: The generator uses a bi-encoder retriever with a maximum-inner-product index over Wikipedia passages. That bi-encoder consists of separate BERT question and passage encoders trained with a negative log-likelihood loss using in-batch and hard negatives. The generator's retriever is a dual-encoder trained on question-passage pairs with contrastive-style negatives.

**Invalid mappings:**

- `2005.11401::s000::abstract::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.
- `2005.11401::s001::introduction::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.04906::s005::training::c000`, `2005.11401::s003::retriever-dpr::c000`, `2005.11401::s005::training::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_004

**Question:** Compared with retrieving once per input before generating, how does retrieval triggered by uncertainty during long generation differ?

**Expected answer:** The original generator retrieves a fixed set of documents based on the input and conditions the whole output on them. Forward-looking active retrieval drafts the next sentence and retrieves only when it contains low-confidence tokens, repeatedly during generation. One retrieves up front and once; the other retrieves repeatedly and only when the model is uncertain.

**Relevant papers:** 2005.11401, 2305.06983

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “1).The retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with the input to generate the output.We marginalize the latent documents with a top-K approximatio”
- `2005.11401::s002::rag-sequence-model::c000` — **supports** (RAG-Sequence Model). Direct answer-bearing evidence in this chunk. Quote: “The RAG-Sequence model uses the same retrieved document to generate the complete sequence.Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation.Concretely, the top K documents are retrieved using”
- `2005.11401::s004::generator-bart::c000` — **partially supports** (Generator: BART). Supports context or one component, but not the full answer/comparison. Quote: “The generator component p θ (y i |x, z, y 1:i-1 ) could be modelled using any encoder-decoder.We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters.To combine the input x with the retrieved content z when generating from BART, we simply concatenate them.BART was pre-tra”
- `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000` — **supports** (FLARE: Forward-Looking Active REtrieval Augmented Generation). Direct answer-bearing evidence in this chunk. Quote: “Our intuition is that (1) LMs should only retrieve information when they do not have the necessary knowledge to avoid unnecessary or inappropriate retrieval, and (2) the retrieval queries should reflect the intents of future generations.We propose two forward-looking active retrieval augmented gener”
- `2305.06983::s011::confidence-based-active-retrieval::c000` — **supports** (Confidence-based Active Retrieval). Direct answer-bearing evidence in this chunk. Quote: “As shown in Figure 1, at step t, we first generate a temporary next sentence ŝt = LM([x, y <t ]) without conditioning on retrieved documents.Then we decide whether to trigger retrieval and formulate queries based on ŝt .If the LM is confident about ŝt , we accept it without retrieving additional inf”
- `2305.06983::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Despite the remarkable ability of large language models (LMs) to comprehend and generate language, they have a tendency to hallucinate and create factually inaccurate output.Augmenting LMs by retrieving information from external knowledge resources is one promising solution.Most existing retrieval a”

**Additional valid candidates found independently:**

- `2305.06983::s014::multi-time-retrieval-baselines::c000` — **supports** (Multi-time Retrieval Baselines): “Existing passive multi-time retrieval augmented LMs can also be formulated using our framework (subsection 2.3).In this section, we formally introduce three baseline categories based on when and what to retrieve.These baselines are not exact reproductions of the corresponding paper because many desi” Supports: The original generator retrieves a fixed set of documents based on the input and conditions the whole output on them. Forward-looking active retrieval drafts the next sentence and retrieves only when it contains low-confidence tokens, repeatedly during generation. One retrieves up front and once; the other retrieves repeatedly and only when the model is uncertain.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s004::generator-bart::c000`, `2305.06983::s000::abstract::c000`, `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`, `2305.06983::s011::confidence-based-active-retrieval::c000`, `2305.06983::s014::multi-time-retrieval-baselines::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_005

**Question:** Which benchmark ties knowledge-intensive tasks to a single Wikipedia snapshot with provenance scoring, and how did it treat a retrieve-then-generate baseline?

**Expected answer:** The retrieval-augmented generator is a retrieve-then-generate model combining a dense retriever and seq2seq generator. The benchmark unifies several tasks over one Wikipedia snapshot and scores both downstream performance and provenance, including such retrieval-augmented baselines. A shared knowledge source lets such generators be compared on both answer quality and evidence retrieval.

**Relevant papers:** 2005.11401, 2009.02252

**Existing mappings — independent chunk-level verdicts:**

- `2005.11401::s000::abstract::c000` — **does not support** (Abstract). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks.However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks,”
- `2005.11401::s001::introduction::c000` — **does not support** (Introduction). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “Our results highlight the benefits of combining parametric and non-parametric memory with generation for knowledge-intensive tasks-tasks that humans could not reasonably be expected to perform without access to an external knowledge source.Our RAG models achieve state-of-the-art results on open Natu”
- `2005.11401::s008::experiments::c000` — **supports** (Experiments). Direct answer-bearing evidence in this chunk. Quote: “[26], we use the December 2018 dump.Each Wikipedia article is split into disjoint 100-word chunks, to make a total of 21M documents.We use the document encoder to compute an embedding for each document, and build a single MIPS index using FAISS [23] with a Hierarchical Navigable Small World approxim”
- `2009.02252::s000::abstract::c000` — **topical only** (Abstract). General background or related topic; no answer-specific evidence was identified in context. Quote: “Challenging problems such as open-domain question answering, fact checking, slot filling and entity linking require access to large, external knowledge sources.While some models do well on individual tasks, developing general models is difficult as each task might require computationally expensive i”
- `2009.02252::s001::introduction::c000` — **topical only** (Introduction). General background or related topic; no answer-specific evidence was identified in context. Quote: “To facilitate research on models that must access specific information in a knowledge source, we introduce KILT, a benchmark and library for Knowledge Intensive Language Tasks.KILT aims to lower the entry barrier for such research by formulating several knowledge-intensive NLP tasks with respect to ”
- `2009.02252::s002::knowledge-source::c000` — **supports** (Knowledge Source). Direct answer-bearing evidence in this chunk. Quote: “In addition, tasks provide provenance, defined as a set of textual spans in Wikipedia that contain evidence for producing an output given a specific input.These provenance spans range from single entities, short answers, sentences, paragraphs, to whole articles.The idea of our mapping strategy is to”
- `2009.02252::s011::baselines::c000` — **partially supports** (Baselines). Supports context or one component, but not the full answer/comparison. Quote: “The KILT tasks provide a dual challenge of retrieving information and conditioning upon that to create an output.Various directions could be applied to these.For example, the Wikipedia knowledge could be represented explicitly, as natural language or in a structured form, or represented implicitly, ”

**Additional valid candidates found independently:**

- `2009.02252::s019::retrieval-baselines::c001` — **supports** (Retrieval Baselines): “Dataset Label Multi-hop Average Provenance Size (APS) Average Provenance Number (APN) Average Provenance Pages (APP) Average Answers Number (AAN) Train Size Dev Size Test Size FEV x 1.12 1.35 1.13 1 104,966 10,444 10,100 AY2 1 1 1 1 18,395 4,784 4,463 WnWi 1 1 1 1 -3,396 3,376 WnCw 1 1 1 1 -5,599 5,” Supports: The retrieval-augmented generator is a retrieve-then-generate model combining a dense retriever and seq2seq generator. The benchmark unifies several tasks over one Wikipedia snapshot and scores both downstream performance and provenance, including such retrieval-augmented baselines. A shared knowledge source lets such generators be compared on both answer quality and evidence retrieval.
- `2009.02252::s010::evaluation-metrics::c000` — **supports** (Evaluation Metrics): “Various tasks in the KILT Benchmark need to be evaluated differently, which can make task-wide comparison challenging.Further, there are multiple aspects of each system that we want to assess, namely (1) downstream results, (2) performance in retrieving relevant evidence to corroborate a prediction ” Supports: The retrieval-augmented generator is a retrieve-then-generate model combining a dense retriever and seq2seq generator. The benchmark unifies several tasks over one Wikipedia snapshot and scores both downstream performance and provenance, including such retrieval-augmented baselines. A shared knowledge source lets such generators be compared on both answer quality and evidence retrieval.

**Invalid mappings:**

- `2005.11401::s000::abstract::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.
- `2005.11401::s001::introduction::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2005.11401::s008::experiments::c000`, `2009.02252::s002::knowledge-source::c000`, `2009.02252::s010::evaluation-metrics::c000`, `2009.02252::s011::baselines::c000`, `2009.02252::s019::retrieval-baselines::c001`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_006

**Question:** Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?

**Expected answer:** The self-reflective model is trained to emit reflection tokens that decide when to retrieve and judge relevance, support and usefulness of its own outputs. The corrective approach uses a separate lightweight evaluator that scores retrieved documents and triggers refinement or web-search actions, plug-and-play with any generator. Critique is internalized in the trained generator in one case and externalized in a plug-in evaluator in the other.

**Relevant papers:** 2310.11511, 2401.15884

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — **supports** (SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE). Direct answer-bearing evidence in this chunk. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM”
- `2310.11511::s001::introduction::c000` — **does not support** (INTRODUCTION). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “2020) augment the input of LLMs with relevant retrieved passages, reducing factual errors in knowledge-intensive tasks (Ram et al., 2023;Asai et al., 2023a).However, these methods may hinder the versatility of LLMs or introduce unnecessary or off-topic passages that lead to low-quality generations (”
- `2401.15884::s007::retrieval-evaluator::c000` — **partially supports** (Retrieval Evaluator). Supports context or one component, but not the full answer/comparison. Quote: “2On the other hand, the negative samples for fine-tuning were all randomly sampled from the retrieval results, which are rather similar to the input query but 2 https://huggingface.co/datasets/akariasai/PopQA not relevant.More details about this fine-tuning step can be referred to in Appendix B.3.Fo”
- `2401.15884::s008::action-trigger::c000` — **supports** (Action Trigger). Direct answer-bearing evidence in this chunk. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are se”
- `2401.15884::s010::web-search::c000` — **supports** (Web Search). Direct answer-bearing evidence in this chunk. Quote: “Therefore, it is extremely important to seek complementary external knowledge if the retrieved results are all assumed irrelevant, and we consider a system that knows what it doesn't know and what it cannot answer to be more intelligent than one that clings to limited knowledge and is incapable of s”

**Additional valid candidates found independently:**

- `2310.11511::s005::problem-formalization-and-overview::c000` — **supports** (PROBLEM FORMALIZATION AND OVERVIEW): “Training overview.SELF-RAG enables an arbitrary LM to generate text with reflection tokens by unifying them as next token predictions from the expanded model vocabulary (i.e., the original vocabulary plus reflection tokens).Specifically, we train the generator model M on a curated corpus with interl” Supports: The self-reflective model is trained to emit reflection tokens that decide when to retrieve and judge relevance, support and usefulness of its own outputs. The corrective approach uses a separate lightweight evaluator that scores retrieved documents and triggers refinement or web-search actions, plug-and-play with any generator. Critique is internalized in the trained generator in one case and externalized in a plug-in evaluator in the other.
- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference): “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ” Supports: The self-reflective model is trained to emit reflection tokens that decide when to retrieve and judge relevance, support and usefulness of its own outputs. The corrective approach uses a separate lightweight evaluator that scores retrieved documents and triggers refinement or web-search actions, plug-and-play with any generator. Critique is internalized in the trained generator in one case and externalized in a plug-in evaluator in the other.

**Invalid mappings:**

- `2310.11511::s001::introduction::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_007

**Question:** How does deciding retrieval need per query before generation, via a complexity classifier, differ from deciding it per segment inside decoding via a learned token?

**Expected answer:** Retrieval need is predicted by the model's own retrieve token during generation, segment by segment. A separate small classifier predicts query complexity before generation and routes to no retrieval, single-step or multi-step retrieval. One adapts at the generation-step level inside the model, the other at the query level with an external router.

**Relevant papers:** 2310.11511, 2403.14403

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s010::self-rag-inference::c000` — **supports** (SELF-RAG INFERENCE). Direct answer-bearing evidence in this chunk. Quote: “Tree-decoding with critique tokens.At each segment step t, when retrieval is required, based either on hard or soft conditions, R retrieves K passages, and the generator M processes each passage in parallel and outputs K different continuation candidates.We conduct a segment-level beam search (with ”
- `2310.11511::s005::problem-formalization-and-overview::c000` — **supports** (PROBLEM FORMALIZATION AND OVERVIEW). Direct answer-bearing evidence in this chunk. Quote: “M gen predicts ISUSE given x, y t ▷ Critique Inference overview.Figure 1 and Algorithm 1 present an overview of SELF-RAG at inference.For every x and preceding generation y <t , the model decodes a retrieval token to evaluate the utility of retrieval.If retrieval is not required, the model predicts ”
- `2403.14403::s004::adaptive-rag-adaptive::c000` — **supports** (Adaptive-RAG: Adaptive). Direct answer-bearing evidence in this chunk. Quote: “Adapting Retrieval-Augmented LLMs Note that in real-world scenarios, not all q from users have the same level of complexity, necessitating tailored strategies for handling each query.In other words, employing the most basic, non-retrievalbased approach LLM(q) to respond to the complex query q would ”
- `2403.14403::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “In this work, considering diverse complexity levels of real-world queries, we argue that previous one-size-fits-all approaches might be inadequate to cover all of them.Instead, we propose to select the most suitable strategy from a range of (retrievalaugmented) LLMs, each of which is tailored to the”

**Additional valid candidates found independently:**

- `2310.11511::s018::a-self-rag-details::c000` — **supports** (A SELF-RAG DETAILS): “• Retrieval-on-demand ( Retrieve ): Given an input and previous-step generation (if applicable), an LM determines whether the continuation requires factual grounding.No indicates retrieval is unnecessary as the sequence does not require factual grounding or may not be enhanced by knowledge retrieval” Supports: Retrieval need is predicted by the model's own retrieve token during generation, segment by segment. A separate small classifier predicts query complexity before generation and routes to no retrieval, single-step or multi-step retrieval. One adapts at the generation-step level inside the model, the other at the query level with an external router.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s010::self-rag-inference::c000`, `2310.11511::s018::a-self-rag-details::c000`, `2403.14403::s001::introduction::c000`, `2403.14403::s004::adaptive-rag-adaptive::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_008

**Question:** How could support-checking of generated text against passages be both learned inside a model and measured by a reference-free metric?

**Expected answer:** A support token lets the model judge whether its generation is supported by a retrieved passage. The faithfulness metric checks whether each claim in the answer can be inferred from the retrieved context, without reference answers. Support checking can serve as a training/inference signal and as an evaluation metric.

**Relevant papers:** 2310.11511, 2309.15217

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s005::problem-formalization-and-overview::c000` — **supports** (PROBLEM FORMALIZATION AND OVERVIEW). Direct answer-bearing evidence in this chunk. Quote: “Training overview.SELF-RAG enables an arbitrary LM to generate text with reflection tokens by unifying them as next token predictions from the expanded model vocabulary (i.e., the original vocabulary plus reflection tokens).Specifically, we train the generator model M on a curated corpus with interl”
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` — **partially supports** (SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE). Supports context or one component, but not the full answer/comparison. Quote: “We introduce Self-Reflective Retrieval-Augmented Generation (SELF-RAG), shown in Figure 1.SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility.Our end-to-end training lets an LM”
- `2309.15217::s004::evaluation-strategies::c000` — **supports** (Evaluation Strategies). Direct answer-bearing evidence in this chunk. Quote: “Faithfulness We say that the answer a s (q) is faithful to the context c(q) if the claims that are made in the answer can be inferred from the context.To estimate faithfulness, we first use an LLM to extract a set of statements, S(a s (q)).The aim of this step is to decompose longer sentences into s”

**Additional valid candidates found independently:**

- `2309.15217::s003::automated-evaluation-of-text-generation-systems::c000` — **supports** (Automated evaluation of text generation systems): “In terms of how ground truth answers or, more generally, generations, have been typically used in the literature, most approaches have relied on the availability of one or more reference answers.For instance, BERTScore (Zhang et al., 2020) and MoverScore (Zhao et al., 2019) use contextualised embedd” Supports: A support token lets the model judge whether its generation is supported by a retrieved passage. The faithfulness metric checks whether each claim in the answer can be inferred from the retrieved context, without reference answers. Support checking can serve as a training/inference signal and as an evaluation metric.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2309.15217::s003::automated-evaluation-of-text-generation-systems::c000`, `2309.15217::s004::evaluation-strategies::c000`, `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_009

**Question:** What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?

**Expected answer:** The reflection-token approach requires training the generator on critic-labeled data so it emits and uses special tokens. The plug-in approach leaves the black-box LM untouched, prepending each retrieved document and ensembling output probabilities. One needs weight access and training; the other works at inference time on a closed model.

**Relevant papers:** 2310.11511, 2301.12652

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s009::training-the-generator-model::c000` — **supports** (TRAINING THE GENERATOR MODEL). Direct answer-bearing evidence in this chunk. Quote: “For each passage, C further evaluates whether the passage is relevant and predicts ISREL .If a passage is relevant, C further evaluates whether the passage supports the model generation and predicts ISSUP .Critique tokens ISREL and ISSUP are appended after the retrieved passage or generations.At the”
- `2310.11511::s006::self-rag-training::c000` — **supports** (SELF-RAG TRAINING). Direct answer-bearing evidence in this chunk. Quote: “Here, we describe the supervised data collection and training of two models, the critic C (Section 3.2.1)and the generator M (Section 3.2.2).”
- `2301.12652::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “We introduce REPLUG, a retrieval-augmented language modeling framework that treats the language model (LM) as a black box and augments it with a tuneable retrieval model.Unlike prior retrieval-augmented LMs that train language models with special cross attention mechanisms to encode the retrieved te”
- `2301.12652::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “Large language models (LLMs) such as GPT-3 (Brown et al., 2020a) and Codex (Chen et al., 2021a), have demonstrated impressive performance on a wide range of language tasks.These models are typically trained on very large datasets and store a substantial amount of world or domain knowledge implicitly”
- `2301.12652::s003::replug::c000` — **supports** (REPLUG). Direct answer-bearing evidence in this chunk. Quote: “We introduce REPLUG (Retrieve and Plug), a new retrievalaugmented LM paradigm where the language model is treated as black box and the retrieval component is added as a potentially tuneable module.”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2301.12652::s000::abstract::c000`, `2301.12652::s001::introduction::c000`, `2301.12652::s003::replug::c000`, `2310.11511::s006::self-rag-training::c000`, `2310.11511::s009::training-the-generator-model::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_010

**Question:** Which resource supports building detectors for unsupported generations that a self-critiquing generator tries to avoid?

**Expected answer:** The generator assesses support of its own output relative to retrieved passages during inference. The corpus provides word-level annotated hallucinations in RAG responses for training and benchmarking detectors. Self-assessment inside the generator and externally trained detectors address the same unsupported-content problem.

**Relevant papers:** 2310.11511, 2401.00396

**Existing mappings — independent chunk-level verdicts:**

- `2310.11511::s005::problem-formalization-and-overview::c000` — **supports** (PROBLEM FORMALIZATION AND OVERVIEW). Direct answer-bearing evidence in this chunk. Quote: “Training overview.SELF-RAG enables an arbitrary LM to generate text with reflection tokens by unifying them as next token predictions from the expanded model vocabulary (i.e., the original vocabulary plus reflection tokens).Specifically, we train the generator model M on a curated corpus with interl”
- `2310.11511::s010::self-rag-inference::c000` — **supports** (SELF-RAG INFERENCE). Direct answer-bearing evidence in this chunk. Quote: “Generating reflection tokens to self-evaluate its own output makes SELF-RAG controllable during the inference phase, enabling it to tailor its behavior to diverse task requirements.For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to e”
- `2401.00396::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Retrieval-augmented generation (RAG) has become a main technique for alleviating hallucinations in large language models (LLMs).Despite the integration of RAG, LLMs may still present unsupported or contradictory claims to the retrieved contents.In order to develop effective hallucination prevention ”
- `2401.00396::s026::conclusion::c000` — **supports** (Conclusion). Direct answer-bearing evidence in this chunk. Quote: “In this paper, we introduce RAGTruth, a large-scale corpus of naturally generated hallucinations, featuring detailed word-level annotations tailored for RAG scenarios.Our work includes an in-depth analysis of the interplay between hallucinations and various factors, such as task types, models being ”

**Additional valid candidates found independently:**

- `2401.00396::s005::construction-process-of-ragtruth::c000` — **supports** (Construction Process of RAGTruth): “We established a data generation and annotation pipeline as shown in Figure 1.” Supports: The generator assesses support of its own output relative to retrieved passages during inference. The corpus provides word-level annotated hallucinations in RAG responses for training and benchmarking detectors. Self-assessment inside the generator and externally trained detectors address the same unsupported-content problem.
- `2401.00396::s006::hallucination-taxonomy::c000` — **supports** (Hallucination Taxonomy): “Different from open-end generation, under RAG setting, the prompt contains rich context information, and the model is generally required to generate text based on the provided context.The detection and mitigation of inconsistencies between retrieved information and responses emerge as significant so” Supports: The generator assesses support of its own output relative to retrieved passages during inference. The corpus provides word-level annotated hallucinations in RAG responses for training and benchmarking detectors. Self-assessment inside the generator and externally trained detectors address the same unsupported-content problem.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2310.11511::s005::problem-formalization-and-overview::c000`, `2310.11511::s010::self-rag-inference::c000`, `2401.00396::s000::abstract::c000`, `2401.00396::s005::construction-process-of-ragtruth::c000`, `2401.00396::s006::hallucination-taxonomy::c000`, `2401.00396::s026::conclusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_011

**Question:** How do a fixed evaluator-triggered fallback to web search and an LLM that chooses search actions through its own reasoning differ?

**Expected answer:** A retrieval evaluator's confidence deterministically triggers use, refinement or web-search actions. The agent interleaves thoughts and actions, deciding by reasoning when to search or look up. One is a fixed policy driven by a relevance score; the other is flexible reasoning-driven tool use.

**Relevant papers:** 2401.15884, 2210.03629

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s008::action-trigger::c000` — **supports** (Action Trigger). Direct answer-bearing evidence in this chunk. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are se”
- `2401.15884::s007::retrieval-evaluator::c000` — **partially supports** (Retrieval Evaluator). Supports context or one component, but not the full answer/comparison. Quote: “Ambiguous Incorrect Knowledge Refinement d 1 d 2 strip 1 strip 2 strip k Decompose … Filter strip 1 strip k Recompose k in Knowledge Searching x Rewrite q: Death of a Batman; screenwriter; Wikipedia Web Search k ex k 1 k n k 2 … Select Knowledge Correction Generation Correct Ambiguous Incorrect x k ”
- `2210.03629::s005::react::c000` — **supports** (ReAct). Direct answer-bearing evidence in this chunk. Quote: “Prompting For HotpotQA and Fever, we randomly select 6 and 3 casesfoot_2 from the training set and manually compose ReAct-format trajectories to use as few-shot exemplars in the prompts.Similar to Figure 1(d), each trajectory consists of multiple thought-action-observation steps (i.e.dense thought),”
- `2210.03629::s001::introduction::c000` — **partially supports** (INTRODUCTION). Supports context or one component, but not the full answer/comparison. Quote: “answers from questions in arithmetic, commonsense, and symbolic reasoning tasks (Wei et al., 2022).However, this "chain-of-thought" reasoning is a static black box, in that the model uses its own internal representations to generate thoughts and is not grounded in the external world, which limits it”
- `2210.03629::s001::introduction::c001` — **partially supports** (INTRODUCTION). Supports context or one component, but not the full answer/comparison. Quote: “B) General and flexible: Due to the flexible thought space and thought-action occurrence format, ReAct works for diverse tasks with distinct action spaces and reasoning needs, including but not limited to QA, fact verification, text game, and web navigation.C) Performant and robust: ReAct shows stro”
- `2210.03629::s007::decision-making-tasks::c000` — **does not support** (DECISION MAKING TASKS). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “WebShop Can ReAct also interact with noisy real-world language environments for practical applications?We investigate WebShop (Yao et al., 2022), a recently proposed online shopping website environment with 1.18M real-world products and 12k human instructions.Unlike ALFWorld, Webshop contains a high”
- `2210.03629::s007::decision-making-tasks::c001` — **does not support** (DECISION MAKING TASKS). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “53 overall success rate), with consistent advantages on five out of six tasks.Qualitatively, we observed that ReAct-IM often made mistakes in identifying when subgoals were finished, or what the next subgoal should be, due to a lack of highlevel goal decomposition.Additionally, many ReAct-IM traject”

**Additional valid candidates found independently:**

- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference): “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ” Supports: A retrieval evaluator's confidence deterministically triggers use, refinement or web-search actions. The agent interleaves thoughts and actions, deciding by reasoning when to search or look up. One is a fixed policy driven by a relevance score; the other is flexible reasoning-driven tool use.

**Invalid mappings:**

- `2210.03629::s007::decision-making-tasks::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.
- `2210.03629::s007::decision-making-tasks::c001` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2210.03629::s001::introduction::c000`, `2210.03629::s001::introduction::c001`, `2210.03629::s005::react::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`

**Review note:** ReAct intro is context; two existing mapped decision-making passages do not support retrieval-policy contrast.

**Coverage status:** partially audited

### cross_012

**Question:** How can a retrieval-quality signal be both used operationally to trigger correction and defined as an evaluation metric?

**Expected answer:** The evaluator scores query-document relevance with confidence thresholds that decide corrective actions. Context relevance is a reference-free metric of how much of the retrieved context is needed to answer the question. Both formalize retrieval quality, one for action and one for measurement.

**Relevant papers:** 2401.15884, 2309.15217

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s007::retrieval-evaluator::c000` — **partially supports** (Retrieval Evaluator). Supports context or one component, but not the full answer/comparison. Quote: “2On the other hand, the negative samples for fine-tuning were all randomly sampled from the retrieval results, which are rather similar to the input query but 2 https://huggingface.co/datasets/akariasai/PopQA not relevant.More details about this fine-tuning step can be referred to in Appendix B.3.Fo”
- `2401.15884::s008::action-trigger::c000` — **supports** (Action Trigger). Direct answer-bearing evidence in this chunk. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are se”
- `2309.15217::s005::context-relevance::c000` — **supports** (Context relevance). Direct answer-bearing evidence in this chunk. Quote: “The context c(q) is considered relevant to the extent that it exclusively contains information that is needed to answer the question.In particular, this metric aims to penalise the inclusion of redundant information.To estimate context relevance, given a question q and its context c(q), the LLM extr”

**Additional valid candidates found independently:**

- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference): “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ” Supports: The evaluator scores query-document relevance with confidence thresholds that decide corrective actions. Context relevance is a reference-free metric of how much of the retrieved context is needed to answer the question. Both formalize retrieval quality, one for action and one for measurement.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2309.15217::s005::context-relevance::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s007::retrieval-evaluator::c000`, `2401.15884::s008::action-trigger::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_013

**Question:** To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?

**Expected answer:** Corrective retrieval improves the retrieved context via filtering and web search, targeting retriever-side errors. Claim-level metrics such as claim recall, context precision, noise sensitivity and faithfulness separate retriever from generator faults. Corrections address retrieval errors, while claim-level diagnostics reveal whether they were the cause.

**Relevant papers:** 2401.15884, 2408.08067

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s009::knowledge-refinement::c000` — **supports** (Knowledge Refinement). Direct answer-bearing evidence in this chunk. Quote: “Given a retrieved relevant document, a decomposethen-recompose knowledge refinement method is designed to further extract the most critical knowledge strips in it.To obtain fine-grained retrieval results, we segmented the retrieved results into internal strips.If a retrieved result is as short as on”
- `2401.15884::s010::web-search::c000` — **supports** (Web Search). Direct answer-bearing evidence in this chunk. Quote: “Therefore, it is extremely important to seek complementary external knowledge if the retrieved results are all assumed irrelevant, and we consider a system that knows what it doesn't know and what it cannot answer to be more intelligent than one that clings to limited knowledge and is incapable of s”
- `2408.08067::s009::retriever-metrics::c000` — **supports** (Retriever Metrics). Direct answer-bearing evidence in this chunk. Quote: “Differently, we define the retriever precision at chunk-level instead of claim-level.A retrieved chunk is called relevant chunk (r-chunk), if any ground-truth claim is entailed in it.In other words, chunk j is a relevant chunk if ∃i, s.t.c (gt) i ∈ chunk j .The rest retrieved chunks are called irrel”
- `2408.08067::s010::generator-metrics::c000` — **supports** (Generator Metrics). Direct answer-bearing evidence in this chunk. Quote: “1, but later in Sec.4.3 we can see that generators generally has different sensitivity to relevant and irrelevant noise.Finally, we characterize how a generator uses information sources to produce correct claims.A correct claim not entailed by any chunk can only be based on generator's self-knowledg”
- `2408.08067::s016::suggestions-to-rag-builders::c000` — **does not support** (Suggestions to RAG Builders). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “When tuning the generator, the trilemma of context utilization, noise sensitivity, and faithfulness makes it difficult to improve all aspects simultaneously.RAG builders should prioritize certain aspects in the prompt based on their targets, user preferences and the generator's capability.”

**Additional valid candidates found independently:**

- `2408.08067::s007::ragchecker-metrics::c000` — **supports** (RAGCHECKER Metrics): “With the annotation and claim-level entailment functions specified, we next define the metrics.For a RAG user, we design metrics to compare the performance among RAG systems, including a single-value F1 score as an overall metric.For a RAG developer, on the other hand, we propose two sets of modular” Supports: Corrective retrieval improves the retrieved context via filtering and web search, targeting retriever-side errors. Claim-level metrics such as claim recall, context precision, noise sensitivity and faithfulness separate retriever from generator faults. Corrections address retrieval errors, while claim-level diagnostics reveal whether they were the cause.

**Invalid mappings:**

- `2408.08067::s016::suggestions-to-rag-builders::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2401.15884::s009::knowledge-refinement::c000`, `2401.15884::s010::web-search::c000`, `2408.08067::s007::ragchecker-metrics::c000`, `2408.08067::s009::retriever-metrics::c000`, `2408.08067::s010::generator-metrics::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_014

**Question:** Improving retrieval at query time versus checking retrieved documents afterwards: how do the two strategies differ?

**Expected answer:** The method evaluates retrieved documents after retrieval and corrects them. The method improves the query representation before retrieval by embedding a hypothetical LLM-written document. One acts before retrieval on the query, the other after retrieval on the results.

**Relevant papers:** 2401.15884, 2212.10496

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference). Direct answer-bearing evidence in this chunk. Quote: “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ”
- `2401.15884::s007::retrieval-evaluator::c000` — **does not support** (Retrieval Evaluator). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “2On the other hand, the negative samples for fine-tuning were all randomly sampled from the retrieval results, which are rather similar to the input query but 2 https://huggingface.co/datasets/akariasai/PopQA not relevant.More details about this fine-tuning step can be referred to in Appendix B.3.Fo”
- `2212.10496::s006::hyde::c000` — **supports** (HyDE). Direct answer-bearing evidence in this chunk. Quote: “∪ D L(3) To build the query vector, we consider in addition an instruction following LM, InstructLM.It takes a query q and a textual instruction INST and follows them to perform the task specified by INST.For simplicity, denote, g(q, INST) = InstructLM(q, INST)(4) Now we can use g to map queries to ”
- `2212.10496::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “a hypothetical document.We expect the generative process to capture "relevance" by giving an example; the generated document is not real, can contain factual errors but is like a relevant document.In the second step, we use an unsupervised contrastive encoder to encode this document into an embeddin”

**Additional valid candidates found independently:**

- `2212.10496::s004::methodology::c000` — **supports** (Methodology): “In this section, we first formally define the problem of (zero-shot) dense retrieval.Then we will introduce how HyDE is designed to solve it.” Supports: The method evaluates retrieved documents after retrieval and corrects them. The method improves the query representation before retrieval by embedding a hypothetical LLM-written document. One acts before retrieval on the query, the other after retrieval on the results.

**Invalid mappings:**

- `2401.15884::s007::retrieval-evaluator::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2212.10496::s001::introduction::c000`, `2212.10496::s004::methodology::c000`, `2212.10496::s006::hyde::c000`, `2401.15884::s006::overview-of-model-inference::c000`

**Review note:** CRAG evaluator passage is figure/OCR-heavy; overview supports after-retrieval stage.

**Coverage status:** partially audited

### cross_015

**Question:** Escalating to a costlier resource when a cheap one seems inadequate appears in both RAG and LLM serving. How do the two escalation policies compare?

**Expected answer:** When retrieval confidence is low, the pipeline escalates from the local corpus to web search. An LLM cascade queries cheap models first and escalates to more expensive ones when a scorer judges the answer unreliable. Both use a quality score to decide when to pay for a stronger source.

**Relevant papers:** 2401.15884, 2305.05176

**Existing mappings — independent chunk-level verdicts:**

- `2401.15884::s008::action-trigger::c000` — **supports** (Action Trigger). Direct answer-bearing evidence in this chunk. Quote: “To correct the irrelevant documents and refine the target documents as needed, actions should be executed discriminately.Based on the aforementioned confidence score for each retrieved document, three types of actions are designed and triggered accordingly where the upper and lower thresholds are se”
- `2401.15884::s010::web-search::c000` — **supports** (Web Search). Direct answer-bearing evidence in this chunk. Quote: “Therefore, it is extremely important to seek complementary external knowledge if the retrieved results are all assumed irrelevant, and we consider a system that knows what it doesn't know and what it cannot answer to be more intelligent than one that clings to limited knowledge and is incapable of s”
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000` — **topical only** (LLM Cascade Reduces Cost and Improves Accuracy). General background or related topic; no answer-specific evidence was identified in context. Quote: “GDP data" from NASDAQ, FrugalGPT accurately predicts that the price is going down, while GPT-4 Table 1: Summary of commercial LLM APIs.We use 12 LLM APIs from 5 providers.The cost was retrieved in March 2023.The cost can have three additive components: input (proportional to the number of input toke”
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c001` — **topical only** (LLM Cascade Reduces Cost and Improves Accuracy). General background or related topic; no answer-specific evidence was identified in context. Quote: “First, the cost ranking of different LLM APIs is not fixed.For instance, J1 is the second most expensive LLM on the HEADLINES dataset, while GPT-3 holds that position on the OVERRULING and COQA datasets.This is primarily due to the heterogeneous pricing mechanism: J1 incurs a high cost for each gene”
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c002` — **topical only** (LLM Cascade Reduces Cost and Improves Accuracy). General background or related topic; no answer-specific evidence was identified in context. Quote: “The example queries shown in Figure 5 further aid in understanding why FrugalGPT can simultaneously improve performance and reduce costs.GPT-4 makes mistakes on some queries (e.g., the first example in part (a)), but some low-cost APIs provide correct predictions.FrugalGPT accurately identifies thos”
- `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000` — **supports** (How to Use LLMs Affordably and Accurately). Direct answer-bearing evidence in this chunk. Quote: “Strategy 2: LLM approximation.The concept of LLM approximation is quite simple: if an LLM API is too costly to utilize, one can approximate it using more affordable models or infrastructures.One example is the completion cache: as depicted in Figure 2 (c), the fundamental idea involves storing the r”

**Additional valid candidates found independently:**

- `2401.15884::s006::overview-of-model-inference::c000` — **supports** (Overview of Model Inference): “Given an input query and the retrieved documents from any retriever, a lightweight retrieval evaluator is constructed to estimate the relevance score of retrieved documents to the input query (Section 4.2).The relevance score is quantified into a total of three confidence degrees and then triggered ” Supports: When retrieval confidence is low, the pipeline escalates from the local corpus to web search. An LLM cascade queries cheap models first and escalates to more expensive ones when a scorer judges the answer unreliable. Both use a quality score to decide when to pay for a stronger source.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000`, `2401.15884::s006::overview-of-model-inference::c000`, `2401.15884::s008::action-trigger::c000`, `2401.15884::s010::web-search::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_016

**Question:** Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?

**Expected answer:** Recursive clustering and abstractive summarization yield a tree whose layers are all retrievable. An LLM-extracted entity graph is partitioned into hierarchical communities with pre-generated summaries and answered via map-reduce. Tree-of-summaries over text clusters versus community summaries over an entity graph.

**Relevant papers:** 2401.18059, 2404.16130

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s003::methods::c000` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “Querying In this section, we elaborate on the two querying mechanisms employed by RAPTOR: tree traversal and collapsed tree.These methods offer unique ways of traversing the multi-layered RAPTOR tree to retrieve relevant information, each with its own advantages and trade-offs.We provide the pseudoc”
- `2401.18059::s001::introduction::c000` — **partially supports** (INTRODUCTION). Supports context or one component, but not the full answer/comparison. Quote: “To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text.As shown in Figure 1, our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from”
- `2404.16130::s011::knowledge-graph-graph-communities::c000` — **supports** (Knowledge Graph → Graph Communities). Direct answer-bearing evidence in this chunk. Quote: “Given the graph index created in the previous step, a variety of community detection algorithms may be used to partition the graph into communities of strongly connected nodes (e.g., see the surveys by Fortunato (2010) and Jin et al.”
- `2404.16130::s012::graph-communities-community-summaries::c000` — **supports** (Graph Communities → Community Summaries). Direct answer-bearing evidence in this chunk. Quote: “GraphRAG generates community summaries by adding various element summaries (for nodes, edges, and related claims) to a community summary template.Community summaries from lowerlevel communities are used to generate summaries for higher-level communities as follows: • Leaf-level communities.The eleme”
- `2404.16130::s013::community-summaries-community-answers-global-answer::c000` — **supports** (Community Summaries → Community Answers → Global Answer). Direct answer-bearing evidence in this chunk. Quote: “For a given community level, the global answer to any user query is generated as follows: • Prepare community summaries.Community summaries are randomly shuffled and divided into chunks of pre-specified token size.This ensures relevant information is distributed across chunks, rather than concentrat”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2401.18059::s001::introduction::c000`, `2404.16130::s011::knowledge-graph-graph-communities::c000`, `2404.16130::s012::graph-communities-community-summaries::c000`, `2404.16130::s013::community-summaries-community-answers-global-answer::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_017

**Question:** Tree of summaries versus knowledge graph with Personalized PageRank: how do they integrate knowledge across passages?

**Expected answer:** Integration happens by summarizing clusters of related chunks into higher-level nodes. Integration happens by linking entities in an OpenIE graph and spreading activation with Personalized PageRank from query entities. One pre-computes abstraction through summaries, the other computes association through graph propagation.

**Relevant papers:** 2401.18059, 2405.14831

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s003::methods::c000` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “Querying In this section, we elaborate on the two querying mechanisms employed by RAPTOR: tree traversal and collapsed tree.These methods offer unique ways of traversing the multi-layered RAPTOR tree to retrieve relevant information, each with its own advantages and trade-offs.We provide the pseudoc”
- `2405.14831::s004::overview::c000` — **supports** (Overview). Direct answer-bearing evidence in this chunk. Quote: “Online Retrieval.These same three components are then leveraged to perform online retrieval by mirroring the human brain's memory retrieval process.Just as the hippocampus receives input processed through the neocortex and PHR, our LLM-based neocortex extracts a set of salient named entities from a ”
- `2405.14831::s005::detailed-methodology::c000` — **supports** (Detailed Methodology). Direct answer-bearing evidence in this chunk. Quote: “Online Retrieval.During the retrieval process, we prompt L using a 1-shot prompt to extract a set of named entities from a query q, our previously defined query named entities C q = {c 1 , ..., c n } (Stanford and Alzheimer's in our Figure 2 example).These named entities C q from the query are then ”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2405.14831::s004::overview::c000`, `2405.14831::s005::detailed-methodology::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_018

**Question:** Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?

**Expected answer:** The tree stores abstractive summaries of text at multiple levels, retrieved by embedding similarity. The memory bank stores cached key-value pairs of past context retrieved by a side-network. Text-level hierarchical memory versus representation-level memory.

**Relevant papers:** 2401.18059, 2306.07174

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s003::methods::c000` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “The tree traversal method first selects the top-k most relevant root nodes based on their cosine similarity to the query embedding.The children of these selected nodes are considered at the next layer and the top-k nodes are selected from this pool again based on their cosine similarity to the query”
- `2401.18059::s003::methods::c001` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “Overall, given the collapsed tree approach's greater flexibility and its superior performance on the subset of the QASPER dataset, this is the querying approach with which we proceed.Specifically, we use the collapsed tree with 2000 maximum tokens, which approximately equates to retrieving the top-2”
- `2306.07174::s005::memory-retrieval-and-fusion::c000` — **supports** (Memory Retrieval and Fusion). Direct answer-bearing evidence in this chunk. Quote: “Token-to-Chunk Memory Retrieval.Instead of performing token-to-token retrieval, we focus on token-to-chunk retrieval for acceleration and integrity.A text-chunk refers to an n-gram structure of chunk-size csz number of contiguous tokens.The memory bank stores cached key-value pairs at the level of t”
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000` — **supports** (Language Models Augmented with Long-Term Memory). Direct answer-bearing evidence in this chunk. Quote: “Here, we focus on the high-level problem setup and defer more component details to later sections.Given its wide adoption for pretrained LLMs, our LONGMEM model is built on the Transformer architecture [VSP + 17].For LONGMEM, there are three key components: the frozen backbone LLM, SideNet, and Cach”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`, `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_019

**Question:** Searching every node of a multi-layer summary index quickly requires which kind of index?

**Expected answer:** Retrieval over a collapsed tree compares a query with all node embeddings across layers. A hierarchical navigable small-world graph provides logarithmic-scale approximate nearest-neighbour search over many vectors. An ANN graph index makes searching a tree's nodes practical at scale.

**Relevant papers:** 2401.18059, 1603.09320

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s003::methods::c001` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “Instead of going layer-by-layer, this method flattens the multi-layered tree into a single layer, essentially bringing all the nodes onto the same level for comparison.The steps for this method are outlined below: 1.”
- `1603.09320::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “We present a new approach for the approximate K-nearest neighbor search based on navigable small world graphs with controllable hierarchy (Hierarchical NSW, HNSW).The proposed solution is fully graph-based, without any need for additional search structures, which are typically used at the coarse sea”
- `1603.09320::s004::motivation::c000` — **supports** (MOTIVATION). Direct answer-bearing evidence in this chunk. Quote: “One way to form such a layered structure is to explicitly set links with different length scales by introducing layers.For every element we select an integer level l which defines the maximum layer for which the element belongs to.For all elements in a layer a proximity graph (i.e.graph containing o”
- `1603.09320::s006::algorithm-description::c000` — **does not support** (ALGORITHM DESCRIPTION). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “The heuristic has two additional parameters: extendCandidates (set to false by default) which extends the candidate set and useful only for extremely clustered data, and keepPrunedConnections which allows getting fixed number of connection per element.The maximum number of connections that an elemen”

**Additional valid candidates found independently:**

- `1603.09320::s008::search-complexity::c000` — **supports** (Search complexity): “The inital assumption of having the exact Delaunay graph violates in Hierarchical NSW due to usage of approximate edge selection heuristic with a fixed number of neighbors per element.Thus, to avoid stucking into a local minimum the greedy search algorithm employs a backtracking procedure on the zer” Supports: Retrieval over a collapsed tree compares a query with all node embeddings across layers. A hierarchical navigable small-world graph provides logarithmic-scale approximate nearest-neighbour search over many vectors. An ANN graph index makes searching a tree's nodes practical at scale.

**Invalid mappings:**

- `1603.09320::s006::algorithm-description::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `1603.09320::s000::abstract::c000`, `1603.09320::s004::motivation::c000`, `1603.09320::s008::search-complexity::c000`

**Review note:** Question claims all-node collapsed-tree search but local RAPTOR text only establishes node-embedding similarity; exact indexing method is not evidenced by these chunks.

**Coverage status:** partially audited

### cross_020

**Question:** Which design choices (chunk granularity and index structure) in RAG does a survey frame, and where does a tree index fit?

**Expected answer:** The method alters index structure by adding hierarchical summary nodes above chunks. The survey treats chunking granularity and index structure as indexing optimizations within advanced RAG. A summary tree is one instance of structure-aware indexing in the survey's taxonomy.

**Relevant papers:** 2401.18059, 2312.10997

**Existing mappings — independent chunk-level verdicts:**

- `2401.18059::s001::introduction::c000` — **does not support** (INTRODUCTION). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text.As shown in Figure 1, our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from”
- `2401.18059::s003::methods::c000` — **topical only** (METHODS). General background or related topic; no answer-specific evidence was identified in context. Quote: “Overview of RAPTOR Building on the idea that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022;Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading by building a recursive tree structure that balances broader thematic comprehensio”
- `2312.10997::s009::b-indexing-optimization::c000` — **supports** (B. Indexing Optimization). Direct answer-bearing evidence in this chunk. Quote: “Knowledge Graph index.Utilize KG in constructing the hierarchical structure of documents contributes to maintaining consistency.It delineates the connections between different concepts and entities, markedly reducing the potential for illusions.Another advantage is the transformation of the informat”
- `2312.10997::s008::a-retrieval-source::c001` — **partially supports** (A. Retrieval Source). Supports context or one component, but not the full answer/comparison. Quote: “Structured data, such as knowledge graphs (KGs) [86] , which are typically verified and can provide more precise information.KnowledGPT [15] generates KB search queries and stores knowledge in a personalized base, enhancing the RAG model's knowledge richness.In response to the limitations of LLMs in”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- `2401.18059::s001::introduction::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2312.10997::s008::a-retrieval-source::c001`, `2312.10997::s009::b-indexing-optimization::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_021

**Question:** How do single-vector dense retrieval and learned sparse expansion differ in representation and index?

**Expected answer:** Questions and passages are embedded into dense 768-d vectors and matched by inner product. Text is mapped to a vocabulary-sized sparse vector with learned expansion, searched with an inverted index. Dense latent vectors versus interpretable sparse term weights.

**Relevant papers:** 2004.04906, 2107.05720

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s004::overview::c000` — **supports** (Overview). Direct answer-bearing evidence in this chunk. Quote: “(1) Although more expressive model forms for measuring the similarity between a question and a passage do exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the representations of the collection of passages can be preco”
- `2004.04906::s003::dense-passage-retriever-dpr::c000` — **partially supports** (Dense Passage Retriever (DPR)). Supports context or one component, but not the full answer/comparison. Quote: “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passa”
- `2004.04906::s000::abstract::c000` — **does not support** (Abstract). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “Open-domain question answering relies on efficient passage retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method.In this work, we show that retrieval can be practically implemented using dense representations alone, wher”
- `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000` — **supports** (SPLADE: SParse Lexical AnD Expansion model). Direct answer-bearing evidence in this chunk. Quote: “the term has a non zero weight) probability for token , and estimated for documents in a batch of size by ā = 1 =1 ( ) .This gives the following regularization loss ℓ FLOPS = ∑︁ ∈ ā2 = ∑︁ ∈ 1 ∑︁ =1 ( ) 2 This differs from the ℓ 1 regularization used in SNRM [28] where the ā are not squared: using ℓ ”
- `2107.05720::s001::introduction::c000` — **topical only** (INTRODUCTION). General background or related topic; no answer-specific evidence was identified in context. Quote: “The release of large pre-trained language models like BERT [7] has shaken-up Natural Language Processing and Information Retrieval.These models have shown a strong ability to adapt to various tasks by simple fine-tuning.At the beginning of 2019, Nogueira and Cho [17] achieved state-of-the-art result”
- `2107.05720::s000::abstract::c000` — **partially supports** (Abstract). Supports context or one component, but not the full answer/comparison. Quote: “In neural Information Retrieval, ongoing research is directed towards improving the first retriever in ranking pipelines.Learning dense embeddings to conduct retrieval using efficient approximate nearest neighbors methods has proven to work well.Meanwhile, there has been a growing interest in learni”

**Additional valid candidates found independently:**

- `2107.05720::s006::experimental-setting-and-results::c000` — **supports** (EXPERIMENTAL SETTING AND RESULTS): “to the purely lexical approach by increasing recall.Additionally, representations obtained from expansionregularized models are sparser: the models learn how to balance expansion and compression, by both turning-off irrelevant dimensions and activating useful ones.On a set of 10k documents, the SPLA” Supports: Questions and passages are embedded into dense 768-d vectors and matched by inner product. Text is mapped to a vocabulary-sized sparse vector with learned expansion, searched with an inverted index. Dense latent vectors versus interpretable sparse term weights.

**Invalid mappings:**

- `2004.04906::s000::abstract::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2107.05720::s000::abstract::c000`, `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`, `2107.05720::s006::experimental-setting-and-results::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_022

**Question:** How did negative sampling for dense retrievers evolve from in-batch plus BM25 negatives to global negatives mined from the model itself?

**Expected answer:** Training uses in-batch negatives and optionally BM25 hard negatives. Negatives are mined from an ANN index of the whole corpus built with the current encoder, refreshed asynchronously. Later work replaced static negatives with dynamically mined, model-aware hard negatives.

**Relevant papers:** 2004.04906, 2007.00808

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s005::training::c000` — **supports** (Training). Direct answer-bearing evidence in this chunk. Quote: “For instance, passages relevant to a question may be given in a QA dataset, or can be found using the answer.All other passages in the collection, while not specified explicitly, can be viewed as irrelevant by default.In practice, how to select negative examples is often overlooked but could be deci”
- `2004.04906::s014::in-batch-negative-training::c000` — **supports** (In-batch negative training). Direct answer-bearing evidence in this chunk. Quote: “We test different training schemes on the development set of Natural Questions and summarize the results in Table 3.The top block is the standard 1-of-N training setting, where each question in the batch is paired with a positive passage and its own set of n negative passages (Eq.( 2)).We find that ”
- `2004.04906::s012::ablation-study-on-model-training::c000` — **does not support** (Ablation Study on Model Training). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “To understand further how different model training options affect the results, we conduct several additional experiments and discuss our findings below.”
- `2007.00808::s001::introduction::c000` — **partially supports** (INTRODUCTION). Supports context or one component, but not the full answer/comparison. Quote: “Recent research explored various ways to construct negative training instances for dense retrieval (Huang et al., 2020;Karpukhin et al., 2020)., e.g., using contrastive learning (Faghri et al., 2017;Oord et al., 2018;He et al., 2019;Chen et al., 2020a) to select hard negatives in current or recent m”
- `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000` — **supports** (APPROXIMATE NEAREST NEIGHBOR NOISE CONTRASTIVE ESTIMATION). Direct answer-bearing evidence in this chunk. Quote: “ANCE samples negatives from the top retrieved documents via the DR model from the ANN index: θ * = argmin θ q d + ∈D + d -∈D - ANCE l(f (q, d + ), f (q, d -)),(13) with D - ANCE = ANN f (q,d) \ D + and ANN f (q,d) the top retrieved documents by f () from the ANN index.By definition, D - ANCE are the”
- `2007.00808::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Conducting text retrieval in a dense representation space has many intriguing advantages.Yet the end-to-end learned dense retrieval (DR) often underperforms word-based sparse retrieval.In this paper, we first theoretically show the learning bottleneck of dense retrieval is due to the domination of u”

**Additional valid candidates found independently:**

- `2007.00808::s003::analyses-on-the-convergence-of-dense-retrieval-training::c000` — **supports** (ANALYSES ON THE CONVERGENCE OF DENSE RETRIEVAL TRAINING): “"# " … Inferencing Index & Search Training Positives ANCE Negatives Index & Search ||∇ φ L l(d + , d -)|| 2 ( For common learning to rank loss functions, for example, BCE loss and pairwise hinge loss, we can verified that (Katharopoulos & Fleuret, 2018): l(d + , d -) → 0 ⇒ ||∇ φ L l(d + , d -)|| 2 →” Supports: Training uses in-batch negatives and optionally BM25 hard negatives. Negatives are mined from an ANN index of the whole corpus built with the current encoder, refreshed asynchronously. Later work replaced static negatives with dynamically mined, model-aware hard negatives.

**Invalid mappings:**

- `2004.04906::s012::ablation-study-on-model-training::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `2004.04906::s005::training::c000`, `2004.04906::s014::in-batch-negative-training::c000`, `2007.00808::s000::abstract::c000`, `2007.00808::s001::introduction::c000`, `2007.00808::s003::analyses-on-the-convergence-of-dense-retrieval-training::c000`, `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

### cross_023

**Question:** Single-vector versus token-level multi-vector scoring for passage retrieval: how do they differ?

**Expected answer:** One vector per passage is scored by dot product with a query vector. Token embeddings are scored by summing each query token's maximum similarity over document tokens. Pooling into one vector is cheap; token-level matching is finer but costs more storage.

**Relevant papers:** 2004.04906, 2004.12832

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s004::overview::c000` — **supports** (Overview). Direct answer-bearing evidence in this chunk. Quote: “At run-time, DPR applies a different encoder E Q (•) that maps the input question to a d-dimensional vector, and retrieves k passages of which vectors are the closest to the question vector.We define the similarity between the question and the passage using the dot product of their vectors: sim(q, p”
- `2004.04906::s003::dense-passage-retriever-dpr::c000` — **partially supports** (Dense Passage Retriever (DPR)). Supports context or one component, but not the full answer/comparison. Quote: “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passa”
- `2004.12832::s006::late-interaction::c000` — **supports** (Late Interaction). Direct answer-bearing evidence in this chunk. Quote: “S q,d := i ∈[ |E q |] max j ∈[ |E d |] E q i • E T d j(3) ColBERT is differentiable end-to-end.We fine-tune the BERT encoders and train from scratch the additional parameters (i.e., the linear layer and the [Q] and [D] markers' embeddings) using the Adam [16] optimizer.Notice that our interaction me”
- `2004.12832::s004::architecture::c000` — **supports** (Architecture). Direct answer-bearing evidence in this chunk. Quote: “Using E q and E d , ColBERT computes the relevance score between q and d via late interaction, which we define as a summation of maximum similarity (MaxSim) operators.In particular, we find the maximum cosine similarity of each ∈ E q with vectors in E d , and combine the outputs via summation.Beside”
- `2004.12832::s005::ery-document-encoders::c000` — **partially supports** (ery & Document Encoders). Supports context or one component, but not the full answer/comparison. Quote: “Prior to late interaction, ColBERT encodes each query or document into a bag of embeddings, employing BERT-based encoders.We share a single BERT model among our query and document encoders but distinguish input sequences that correspond to queries and documents by prepending a special token [Q] to q”

**Additional valid candidates found independently:**

- `2004.12832::s001::body::c000` — **supports** (Body): “ese increasingly expressive architectures are in tension.While interaction-based models (i.e., Figure 2 (b) and (c)) tend to be superior for IR tasks [8,21], a representation-focused model-by isolating the computations among q and d-makes it possible to precompute document representations o ine [41]” Supports: One vector per passage is scored by dot product with a query vector. Token embeddings are scored by summing each query token's maximum similarity over document tokens. Pooling into one vector is cheap; token-level matching is finer but costs more storage.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.12832::s001::body::c000`, `2004.12832::s004::architecture::c000`, `2004.12832::s005::ery-document-encoders::c000`, `2004.12832::s006::late-interaction::c000`

**Review note:** Storage-cost clause is not clearly established in the selected passages.

**Coverage status:** partially audited

### cross_024

**Question:** Which library and index handle search over the Wikipedia passage embeddings of a dual-encoder retriever?

**Expected answer:** The retriever encodes about 21 million Wikipedia passages into dense vectors and searches them by inner product. The similarity-search library provides efficient (GPU) brute-force and quantized indexes for large collections of vectors. Dense retrieval at Wikipedia scale relies on an ANN/MIPS library.

**Relevant papers:** 2004.04906, 1702.08734

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s017::run-time-efficiency::c000` — **supports** (Run-time Efficiency). Direct answer-bearing evidence in this chunk. Quote: “On the other hand, the time required for building an index for dense vectors is much longer.Computing dense embeddings on 21-million passages is resource intensive, but can be easily parallelized, taking roughly 8.8 hours on 8 GPUs.However, building the FAISS index on 21-million vectors on a single ”
- `2004.04906::s004::overview::c000` — **supports** (Overview). Direct answer-bearing evidence in this chunk. Quote: “Inference During inference time, we apply the passage encoder E P to all the passages and index them using FAISS (Johnson et al., 2017) offline.FAISS is an extremely efficient, open-source library for similarity search and clustering of dense vectors, which can easily be applied to billions of vecto”
- `2004.04906::s007::wikipedia-data-pre-processing::c000` — **supports** (Wikipedia Data Pre-processing). Direct answer-bearing evidence in this chunk. Quote: “20, 2018 as the source documents for answering questions.We first apply the pre-processing code released in DrQA (Chen et al., 2017) to extract the clean, text-portion of articles from the Wikipedia dump.This step removes semi-structured data, such as tables, infoboxes, lists, as well as the disambi”
- `2004.04906::s003::dense-passage-retriever-dpr::c000` — **partially supports** (Dense Passage Retriever (DPR)). Supports context or one component, but not the full answer/comparison. Quote: “We focus our research in this work on improving the retrieval component in open-domain QA.Given a collection of M text passages, the goal of our dense passage retriever (DPR) is to index all the passages in a low-dimensional and continuous space, such that it can retrieve efficiently the top k passa”
- `1702.08734::s000::abstract::c000` — **topical only** (Abstract). General background or related topic; no answer-specific evidence was identified in context. Quote: “Similarity search finds application in specialized database systems handling complex data such as images or videos, which are typically represented by high-dimensional features and require specific indexing structures.This paper tackles the problem of better utilizing GPUs for this task.While GPUs e”
- `1702.08734::s001::introduction::c000` — **does not support** (INTRODUCTION). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “[47] appears suitable for billion-scale datasets with quantization codes.This is the prior state of the art on GPUs, which we compare against in Section 6.4.This paper makes the following contributions: • a GPU k-selection algorithm, operating in fast register memory and flexible enough to be fusabl”
- `1702.08734::s014::ivfadc-indexing::c000` — **topical only** (IVFADC indexing). General background or related topic; no answer-specific evidence was identified in context. Quote: “IVFADC lookup tables.When scanning over the elements of the inverted list IL (where by definition q1(y) is constant), the look-up table method can be applied, as the query x and q1(y) are known.”
- `1702.08734::s015::gpu-implementation::c000` — **topical only** (GPU implementation). General background or related topic; no answer-specific evidence was identified in context. Quote: “Fused kernel.As with exact search, we experimented with a kernel that dedicates a single block to scanning all τ lists for a single query, with k-selection fused with distance computation.This is possible as WarpSelect does not fight for the shared memory resource which is severely limited.This redu”
- `1702.08734::s025::conclusion::c000` — **does not support** (CONCLUSION). Context inspection found only unrelated/background/extraction-spill content for the requested claim. Quote: “The arithmetic throughput and memory bandwidth of GPUs are well into the teraflops and hundreds of gigabytes per second.However, implementing algorithms that approach these performance levels is complex and counterintuitive.In this paper, we presented the algorithmic structure of similarity search m”

**Additional valid candidates found independently:**

- `1702.08734::s013::exact-search::c000` — **supports** (Exact search): “We briefly come back to the exhaustive search method, often referred to as exact brute-force.It is interesting on its own for exact nearest neighbor search in small datasets.It is also a component of many indexes in the literature.In our case, we use it for the IVFADC coarse quantizer q1.” Supports: The retriever encodes about 21 million Wikipedia passages into dense vectors and searches them by inner product. The similarity-search library provides efficient (GPU) brute-force and quantized indexes for large collections of vectors. Dense retrieval at Wikipedia scale relies on an ANN/MIPS library.
- `1702.08734::s021::billion-scale-approximate-search::c000` — **supports** (Billion-scale approximate search): “There are few studies on GPU-based approximate nearestneighbor search on large datasets (ℓ 10 6 ).We report a few comparison points here on index search, using standard datasets and evaluation protocol in this field.” Supports: The retriever encodes about 21 million Wikipedia passages into dense vectors and searches them by inner product. The similarity-search library provides efficient (GPU) brute-force and quantized indexes for large collections of vectors. Dense retrieval at Wikipedia scale relies on an ANN/MIPS library.

**Invalid mappings:**

- `1702.08734::s001::introduction::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.
- `1702.08734::s025::conclusion::c000` — Context inspection found only unrelated/background/extraction-spill content for the requested claim.

**Recommended final gold set:** `1702.08734::s013::exact-search::c000`, `1702.08734::s021::billion-scale-approximate-search::c000`, `2004.04906::s003::dense-passage-retriever-dpr::c000`, `2004.04906::s004::overview::c000`, `2004.04906::s007::wikipedia-data-pre-processing::c000`, `2004.04906::s017::run-time-efficiency::c000`

**Review note:** FAISS is directly evidenced, but the GPU paper text does not make the exact production index for the DPR Wikipedia corpus certain.

**Coverage status:** partially audited

### cross_025

**Question:** In-domain open-domain QA results show dense retrieval beating BM25, yet a heterogeneous benchmark shows a different picture. What is the difference?

**Expected answer:** Trained on QA data, it outperforms BM25 on open-domain QA benchmarks. Zero-shot across diverse domains, BM25 is a strong baseline that dense retrievers like DPR often fail to beat. Dense retrieval wins in-domain but generalizes less robustly out of domain.

**Relevant papers:** 2004.04906, 2104.08663

**Existing mappings — independent chunk-level verdicts:**

- `2004.04906::s000::abstract::c000` — **supports** (Abstract). Direct answer-bearing evidence in this chunk. Quote: “Open-domain question answering relies on efficient passage retrieval to select candidate contexts, where traditional sparse vector space models, such as TF-IDF or BM25, are the de facto method.In this work, we show that retrieval can be practically implemented using dense representations alone, wher”
- `2004.04906::s001::introduction::c000` — **topical only** (Introduction). General background or related topic; no answer-specific evidence was identified in context. Quote: “Retrieval in open-domain QA is usually implemented using TF-IDF or BM25 (Robertson and Zaragoza, 2009), which matches keywords efficiently with an inverted index and can be seen as representing the question and context in highdimensional, sparse vectors (with weighting).Conversely, the dense, latent”
- `2004.04906::s011::main-results::c000` — **supports** (Main Results). Direct answer-bearing evidence in this chunk. Quote: “We conjecture that the lower performance on SQuAD is due to two reasons.First, the annotators wrote questions after seeing the passage.As a result, there is a high lexical overlap between passages and questions, which gives BM25 a clear advantage.Second, the data was collected from only 500+ Wikiped”
- `2004.04906::s021::conclusion::c000` — **topical only** (Conclusion). General background or related topic; no answer-specific evidence was identified in context. Quote: “In this work, we demonstrated that dense retrieval can outperform and potentially replace the traditional sparse retrieval component in open-domain question answering.While a simple dual-encoder approach can be made to work surprisingly well, we showed that there are some critical ingredients to tra”
- `2104.08663::s001::introduction::c000` — **partially supports** (Introduction). Supports context or one component, but not the full answer/comparison. Quote: “Recently, deep learning and in particular pre-trained Transformer models like BERT [12] have become popular in information retrieval [37].These neural retrieval systems can be used in many fundamentally different ways to improve retrieval performance.We provide an brief overview of the systems in Se”
- `2104.08663::s010::results-and-analysis::c000` — **topical only** (Results and Analysis). General background or related topic; no answer-specific evidence was identified in context. Quote: “Dense retrieval models with issues for out-of-distribution data.Dense retrieval models (esp.ANCE and TAS-B), that map queries and documents independently to vector spaces, perform strongly on certain datasets, while on many other datasets perform significantly worse than BM25.For example, dense retr”
- `2104.08663::s010::results-and-analysis::c001` — **topical only** (Results and Analysis). General background or related topic; no answer-specific evidence was identified in context. Quote: “Does domain adaptation help improve generalization of dense-retrievers?We evaluated GenQ, which further fine-tunes the TAS-B model on synthetic query data.It outperforms the TAS-B model on specialized domains like scientific publications, finance or StackExchange.On broader and more generic domains,”
- `2104.08663::s012::conclusions-and-future-work::c000` — **partially supports** (Conclusions and Future Work). Supports context or one component, but not the full answer/comparison. Quote: “We studied the effectiveness of ten different retrieval models and demonstrate, that in-domain performance cannot predict how well an approach will generalize in a zero-shot setup.Many approaches that outperform BM25 on an in-domain evaluation, perform poorly on the BEIR datasets.Cross-attentional r”

**Additional valid candidates found independently:**

- None established.

**Invalid mappings:**

- None.

**Recommended final gold set:** `2004.04906::s000::abstract::c000`, `2004.04906::s011::main-results::c000`, `2104.08663::s001::introduction::c000`, `2104.08663::s012::conclusions-and-future-work::c000`

**Review note:** Relevant paper chunks were searched; listed direct mappings and candidates were assessed against the question and answer requirements.

**Coverage status:** fully audited

## Provenance

- Sources: `evals/datasets/golden_single_paper_v3.jsonl`, `evals/datasets/golden_cross_paper_v3.jsonl`, and `preprocessing/data/chunks/*_chunks.json`.
- Previous audit reports/checkpoints were not used to choose or verify evidence.
- Source PDFs/extracted-text records and both golden JSONL datasets were left untouched.
- Machine-readable report: `golden_chunk_mapping_audit_v3_independent_50.json`.
