# Q1 retrieved chunk contents

**Question**

When retrieved evidence changes midway through generating an answer, how would the two original RAG formulations differ in their ability to account for that change?

## 1. `2005.11401::s000::abstract::c000`

Section: Abstract

Section: Abstract
Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures. Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems. Pretrained models with a differentiable access mechanism to explicit non-parametric memory have so far been only investigated for extractive downstream tasks. We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG) -models which combine pre-trained parametric and non-parametric memory for language generation. We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever. We compare two RAG formulations, one which conditions on the same retrieved passages across the whole generated sequence, and another which can use different passages per token. We fine-tune and evaluate our models on a wide range of knowledgeintensive NLP tasks and set the state of the art on three open domain QA tasks, outperforming parametric seq2seq models and task-specific retrieve-and-extract architectures. For language generation tasks, we find that RAG models generate more specific, diverse and factual language than a state-of-the-art parametric-only seq2seq baseline.

## 2. `2504.14891::s003::2-background-2-2-retrieval-augmented-generation-rag::c000`

Section: 2 Background > 2.2 Retrieval Augmented Generation (RAG)

Section: 2 Background > 2.2 Retrieval Augmented Generation (RAG)
RAG is a technical framework that enhances NLP systems by integrating external knowledge retrieval, whose core innovation enables extra non-parametric optimization of parameterfixed neural language models after training, effectively expanding their operational domains while maintaining architectural stability [22]. Prior to the widespread adoption of LLM, scholarly investigations had already established methods for enhancing NLP tasks through external knowledge infusion [23]. Initial researches on RAG adhered to an elementary indexing and reading paradigm [24,25]. Later formulations delineated two core components: (1) the retriever, which identifies, indexes, filters, and structures relevant knowledge fragments from external data sources; (2) the generator, which synthesizes the curated segments through analysis and logical reasoning to produce outputs [9]. Figure 1 shows the workflow of an RAG system with recommendations of components implementation using LLMs at present. We provide a concise description of each module's process below.

The retrieval component of RAG systems is inspired by the retrieval technologies in multiple domains, such as information retrieval [26], open-domain question answering [27], and recommender systems [28,29]. Before the retrieval, it is necessary to construct a suitable corpus for the retrieval component at the beginning. The sources of data are diverse, such as domain-specific datasets like Wikipedia, specialized corpora (e.g., scientific articles, financial reports) [30], or realtime data gathered from web scraping or search engines [31]. The corpus is subsequently filtered and preprocessed to conform to the retrieval-friendly structure via offline chunking and embedding. Chunking involves segmenting large documents into smaller, more manageable units guided by the original structure or context information [32][33][34]. Embedding (or text vectorization) aims to represent the textual con-

## 3. `2005.11401::s001::1-introduction::c001`

Section: 1 Introduction

Section: 1 Introduction
Like T5 [51] or BART, RAG can be fine-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.
There has been extensive previous work proposing architectures to enrich systems with non-parametric memory which are trained from scratch for specific tasks, e.g. memory networks [64,55], stackaugmented networks [25] and memory layers [30]. In contrast, we explore a setting where both parametric and non-parametric memory components are pre-trained and pre-loaded with extensive knowledge. Crucially, by using pre-trained access mechanisms, the ability to access knowledge is present without additional training.

Our results highlight the benefits of combining parametric and non-parametric memory with generation for knowledge-intensive tasks-tasks that humans could not reasonably be expected to perform without access to an external knowledge source. Our RAG models achieve state-of-the-art results on open Natural Questions [29], WebQuestions [3] and CuratedTrec [2] and strongly outperform recent approaches that use specialised pre-training objectives on TriviaQA [24]. Despite these being extractive tasks, we find that unconstrained generation outperforms previous extractive approaches. For knowledge-intensive generation, we experiment with MS-MARCO [1] and Jeopardy question generation, and we find that our models generate responses that are more factual, specific, and diverse than a BART baseline. For FEVER [56] fact verification, we achieve results within 4.3% of state-of-the-art pipeline models which use strong retrieval supervision. Finally, we demonstrate that the non-parametric memory can be replaced to update the models' knowledge as the world changes. 1 y θ that generates a current token based on a context of the previous i -1 tokens y 1:i-1 , the original input x and a retrieved passage z.

To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable. We propose two models that marginalize over the latent documents in different ways to produce a distribution over generated text. In one approach, RAG-Sequence, the model uses the same document to predict each target token. The second approach, RAG-Token, can predict each target token based on a different document. In the following, we formally introduce both models and then describe the p η and p θ components, as well as the training and decoding procedure.

## 4. `2405.07437::s001::1-introduction::c000`

Section: 1 Introduction

Section: 1 Introduction
Retrieval-Augmented Generation (RAG) [34] efficiently enhances the performance of generative language models through integrating information retrieval techniques. It addresses a critical challenge faced by standalone generative language models: the tendency to produce responses that, while plausible, may not be grounded in facts. By retrieving relevant information from external sources, RAG significantly reduces the incidence of hallucinations [23] or factually incorrect outputs, thereby improving the content's reliability and richness. [73] This fusion of retrieval and generation capabilities enables the creation of responses that are not only contextually appropriate but also informed by the most current and accurate information available, making RAG a development in the pursuit of more intelligent and versatile language models [73,64].

Numerous studies of RAG systems have emerged from various perspectives since the advent of Large Language Models (LLMs) [55,45,59,42,41,69,16]. The RAG system comprises two primary components: Retrieval and Generation. The retrieval component aims to extract relevant information from various external knowledge sources. It involves two main phases, indexing and searching. Indexing organizes documents to facilitate efficient retrieval, using either inverted indexes for sparse retrieval or dense vector encoding for dense retrieval [16,12,28]. The searching component utilizes these indexes to fetch relevant documents on the user's query, often incorporating the optional rerankers [4,39,6,52] to refine the ranking of the retrieved documents. The generation component utilizes the retrieved content and question query to formulate coherent and contextually relevant responses with the prompting and inferencing phases. As the "Emerging" ability [59] of LLMs and the breakthrough in aligning human commands [42], LLMs are the best performance choices model for the generation stage. Prompting methods like Chain of Thought (CoT) [60], Tree of Thgouht [65], Rephrase and Respond (RaR) [8] guide better generation results. In the inferencing step, LLMs interpret the prompted input to generate accurate and in-depth responses that align with the query's intent and integrate the extracted information [35,9] without further finetuning, such as fully finetuning [16,1,67,68] or LoRA [21]. Appendix A details the complete RAG structure. Figure 1 illustrates the structure of the RAG systems as mentioned.

## 5. `2404.10981::s014::4-retrieval-4-2-retrieval-strategy::c000`

Section: 4 Retrieval > 4.2 Retrieval Strategy

Section: 4 Retrieval > 4.2 Retrieval Strategy
The retrieval strategies within RAG are vital for customizing the retrieval process to specific application needs, with each strategy offering distinct advantages and addressing particular challenges. In RAG, it is mostly the utilization of retrieval techniques rather than the exploration of retrieval algorithms that is involved, so it is the strategy of retrieval that is usually considered in searching and ranking. While basic RAGs are usually single-hop searches, i.e., they are retrieved only once as generated supplementary material, today's RAGs are mostly multi-hop searches, i.e., they are searched several times through different search strategies until they are satisfied. In terms of practical applications these strategies belong to the design on the engineering pipeline. Figure 4 shows a typical case of the RAG framework with iterative retrieval strategy. There are five main retrieval strategies in RAG: Basic Retrieval Strategy. Basic retrieval strategies typically follow a linear workflow, moving sequentially through pre-retrieval, retrieval, post-retrieval, and generation phases. The Atlas [94] framework exemplifies this straightforward approach, guiding the retrieval process efficiently from start to finish without iterations or complex conditional modifications. REPLUG [122] similarly follows this basic strategy, augmenting black-box language models with retrieval in a simple manner, where the retrieved information is directly used to enhance the generation process.

Iterative Retrieval Strategy. For more complex scenarios, iterative retrieval strategies (Algorithm 1) are employed, where information is retrieved in multiple steps, each informed by previous results. IRCOT [131] exemplifies this by integrating retrieval with chain-of-thought reasoning, where the retrieval process is sequential and closely tied to reasoning steps. This method is particularly effective in scenarios requiring multi-step problem-solving, such as research assistance or complex queries that benefit from detailed exploration. ITER-RETGEN [121] also employs iterative retrieval, refining the process based on generated responses, allowing for continuous improvement and closer alignment between retrieval and generation. RQ-RAG [12] advances this approach by using techniques like query rewriting, decomposition, and disambiguation, refining the retrieval step-bystep to enhance the final output. PlanRAG [81] also fits within this strategy, iteratively refining the retrieval process based on generated content and feedback, ensuring that each step is better informed than the last.

Recursive Retrieval Strategy. Recursive retrieval (Algorithm 2) involves retrieval that can call itself, creating a hierarchy or tree of retrievals. This method effectively handles hierarchical or layered information by breaking down complex queries into simpler sub-queries. It is particularly useful for hierarchical data exploration, knowledge base construction, and detailed information

## 6. `2401.15884::s003::2-related-work::c001`

Section: 2 Related Work

Section: 2 Related Work
Despite this, the methods above usually ignore a question, what if the retrieval goes wrong? Since the purpose of introducing a retrieval is to secure that generative LMs can obtain relevant and accurate knowledge. If retrieved documents are irrelevant, the retrieval system can even exacerbate the factual error that LMs make.
Advanced RAG Many advanced approaches have been developed from the original RAG in recent years (Zhang et al., 2024;Kim et al., 2024;Wang et al., 2024;Liu et al., 2024). Considering that retrieval is sometimes unnecessary for some queries, conversely, responses without retrieval are even more accurate in many situations. Self-RAG (Asai et al., 2024) is proposed to selectively retrieve knowledge and introduce a critic model to decide whether to retrieve. Yoran et al. ( 2024) designed an NLI model to identify the irrelevant context and improve robustness. SAIL (Luo et al., 2023) is tuned on instructions to insert retrieved documents before instructions. While Toolformer (Schick et al., 2023) is pre-trained for calling APIs such as Wikipedia. In addition, in some long-text generation tasks, external knowledge is needed more than once, and when to retrieve should be concerned. Jiang et al. (2023) actively anticipate future content and decide when and what to retrieve in long-form generation.

Compared with recent studies (Schick et al., 2023;Luo et al., 2023;Asai et al., 2024) that are the most relevant to our work, a main difference should be highlighted. These approaches target on exploiting retrieval as a useful tool to augment generation or whether retrieval is necessary, while this study particularly studies the scenarios where the retriever returns inaccurate results. To the best of our knowledge, this paper makes the first attempt to explore and design corrective strategies for RAG to improve its robustness of generation.

## 7. `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000`

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.1 PROBLEM FORMALIZATION AND OVERVIEW

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.1 PROBLEM FORMALIZATION AND OVERVIEW
Formally, given input x, we train M to sequentially generate textual outputs y consisting of multiple segments y = [y 1 , . . . , y T ], where y t indicates a sequence of tokens for the t-th segment.foot_2 Generated tokens in y t include text from the original vocabulary as well as the reflection tokens (Table 1). Preprint. Type Input Output Definitions Retrieve x / x, y {yes, no, continue} Decides when to retrieve with R ISREL x, d {relevant, irrelevant} d provides useful information to solve x. ISSUP x, d, y {fully supported, partially supported, no support} All of the verification-worthy statement in y is supported by d. ISUSE x, y {5, 4, 3, 2, 1} y is a useful response to x. M gen predicts ISUSE given x, y t ▷ Critique

Inference overview. Figure 1 and Algorithm 1 present an overview of SELF-RAG at inference. For every x and preceding generation y <t , the model decodes a retrieval token to evaluate the utility of retrieval. If retrieval is not required, the model predicts the next output segment, as it does in a standard LM. If retrieval is needed, the model generates: a critique token to evaluate the retrieved passage's relevance, the next response segment, and a critique token to evaluate if the information in the response segment is supported by the passage. Finally, a new critique token evaluates the overall utility of the response. 4 To generate each segment, SELF-RAG processes multiple passages in parallel and uses its own generated reflection tokens to enforce soft constraints (Section 3.3) or hard control (Algorithm 1) over the generated task output. For instance, in Figure 1 (right), the retrieved passages d 1 is selected at the first time step since d 2 does not provide direct evidence ( ISREL is Irrelevant) and d 3 output is only partially supported while d 1 are fully supported.

## 8. `2005.11401::s016::4-results-4-5-additional-results::c000`

Section: 4 Results > 4.5 Additional Results

Section: 4 Results > 4.5 Additional Results
Generation Diversity Section 4.3 shows that RAG models are more factual and specific than BART for Jeopardy question generation. Following recent work on diversity-promoting decoding [33,59,39], we also investigate generation diversity by calculating the ratio of distinct ngrams to total ngrams generated by different models. Table 5 shows that RAG-Sequence's generations are more diverse than RAG-Token's, and both are significantly more diverse than BART without needing any diversity-promoting decoding.

Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.

To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever during training. As shown in Table 6, learned retrieval improves results for all tasks.

We compare RAG's dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace RAG's retriever with a fixed BM25 system, and use BM25 retrieval scores as logits when calculating p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval improves results on all other tasks, especially for Open-Domain QA, where it is crucial.

Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time. Parametric-only models like T5 or BART need further training to update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5] Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer index from our main results (December 2018). We prepare a list of 82 world leaders who had changed Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent documents, and we do not observe significant differences in performance between them. We have the flexibility to adjust the number of retrieved documents at test time, which can affect performance and runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves Open-domain QA results for RAG-Sequence, but performance peaks for RAG-Token at 10 retrieved documents. Figure 3 (right) shows that retrieving more documents leads to higher Rouge-L for RAG-Token at the expense of Bleu-1, but the effect is less pronounced for RAG-Sequence.

## 9. `2404.10981::s014::4-retrieval-4-2-retrieval-strategy::c005`

Section: 4 Retrieval > 4.2 Retrieval Strategy

Section: 4 Retrieval > 4.2 Retrieval Strategy
DRAGIN [124] discusses a real-time dynamic retrieval mechanism that adapts to the evolving needs of the language model, ensuring that the retrieval strategy remains responsive and aligned with the immediate task requirements, thus optimizing the relevance and precision of the retrieved information.
In summary, the choice of retrieval strategy within RAG depends on the specific requirements of the application at hand. While basic retrieval strategies offer simplicity and efficiency, iterative retrieval is well-suited for tasks requiring detailed exploration and refinement. Recursive retrieval excels in managing hierarchical information, while adaptive retrieval provides flexibility in dynamic environments. Conditional retrieval ensures strict adherence to predefined criteria, making it indispensable in applications where compliance and specific constraints are critical. By carefully

Algorithm 4 Adaptive Retrieval Strategy in RAG Require: Query , Documents , Maximum Iterations , Retriever , Generator , Pre-retrieval Function , Post-retrieval Function , Adaptive Adjustment Function , Feedback Function Ensure: Final Output 1: Initialize ← 1 // Start iteration counter 2: ′ , ← , ∅ // Initialize query and context 3: while ≤ do 4: Pre-retrieval Phase 5: ′ , ← ( ′ , ) // Query Manipulation, Indexing, Data Modification, and Context Setup 6: Dynamic Retrieval Phase 7: ← ( ′ , , ) // Retrieve documents based on the current query and context 8: Adaptive Post-retrieval Phase 9: ′ ← ( ′ , , ) // Re-ranking and filtering based on adaptive criteria 10: Generation Phase 11: ← ( ′ , ′ , ) // Generate output using the refined documents 12: Adaptive Adjustment 13: if ( , ′ ) is negative then 14: ′ , ← ( ′ , , , ′ ) // Dynamically adjust the query and context 15: end if 16: Feedback Integration 17: if ( ) is positive then 18: BREAK // Stop iterations if output is satisfactory 19: end if 20: ← + 1 // Increment iteration counter 21: end while 22: Final Synthesis 23: ← SynthesizeResults({ 1 , 2 , . . . , }) // Merge results 24: return

## 10. `2005.11401::s001::1-introduction::c000`

Section: 1 Introduction

Section: 1 Introduction
Pre-trained neural language models have been shown to learn a substantial amount of in-depth knowledge from data [47]. They can do so without any access to an external memory, as a parameterized implicit knowledge base [51,52]. While this development is exciting, such models do have downsides: They cannot easily expand or revise their memory, can't straightforwardly provide insight into their predictions, and may produce "hallucinations" [38]. Hybrid models that combine parametric memory with non-parametric (i.e., retrieval-based) memories [20,26,48] can address some of these issues because knowledge can be directly revised and expanded, and accessed knowledge can be inspected and interpreted. REALM [20] and ORQA [31], two recently introduced models that combine masked language models [8] with a differentiable retriever, have shown promising results, Figure 1: Overview of our approach. We combine a pre-trained retriever (Query Encoder + Document Index) with a pre-trained seq2seq model (Generator) and fine-tune end-to-end. For query x, we use Maximum Inner Product Search (MIPS) to find the top-K documents z i . For final prediction y, we treat z as a latent variable and marginalize over seq2seq predictions given different documents.

but have only explored open-domain extractive question answering. Here, we bring hybrid parametric and non-parametric memory to the "workhorse of NLP," i.e. sequence-to-sequence (seq2seq) models.

We endow pre-trained, parametric-memory generation models with a non-parametric memory through a general-purpose fine-tuning approach which we refer to as retrieval-augmented generation (RAG). We build RAG models where the parametric memory is a pre-trained seq2seq transformer, and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever. We combine these components in a probabilistic model trained end-to-end (Fig. 1). The retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with the input to generate the output. We marginalize the latent documents with a top-K approximation, either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token basis (where different documents are responsible for different tokens). Like T5 [51] or BART, RAG can be fine-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.

## 11. `2310.11511::s009::3-self-rag-learning-to-retrieve-generate-and-critique-3-3-self-rag-inference::c000`

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.3 SELF-RAG INFERENCE

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.3 SELF-RAG INFERENCE
Generating reflection tokens to self-evaluate its own output makes SELF-RAG controllable during the inference phase, enabling it to tailor its behavior to diverse task requirements. For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to ensure that the output aligns closely with the available evidence. Conversely, in more open-ended tasks, like composing a personal experience essay, the emphasis shifts towards retrieving less and prioritizing the overall creativity or utility score. In this section, we describe approaches to enforce control to meet these distinct objectives during the inference process.

Adaptive retrieval with threshold. SELF-RAG dynamically decides when to retrieve text passages by predicting Retrieve . Alternatively, our framework allows a threshold to be set. Specifically, if the probability of generating the Retrieve =Yes token normalized over all output tokens in Retrieve surpasses a designated threshold, we trigger retrieval (details in Appendix Section A.3).

Tree-decoding with critique tokens. At each segment step t, when retrieval is required, based either on hard or soft conditions, R retrieves K passages, and the generator M processes each passage in parallel and outputs K different continuation candidates. We conduct a segment-level beam search (with the beam size=B) to obtain the top-B segment continuations at each timestamp t, and return the best sequence at the end of generation. The score of each segment y t with respect to passage d is updated with a critic score S that is the linear weighted sum of the normalized probability of each Critique token type. For each critique token group G (e.g., ISREL ), we denote its score at timestamp t as s G t , and we compute a segment score as follows:

f (y t , d, Critique ) = p(y t |x, d, y <t )) + S( Critique ), where(3)

S( Critique ) = G∈G w G s G t for G = { ISREL , ISSUP , ISUSE },(4)

where

s G t = pt(r) N G i=1 pt(ri)

## 12. `2312.10997::s005::c-modular-rag::c001`

Section: C. Modular RAG

Section: C. Modular RAG
This goes beyond the fixed structures of Naive and Advanced RAG, characterized by a simple "Retrieve" and "Read" mechanism. Moreover, Modular RAG expands this flexibility by integrating new modules or adjusting interaction flow among existing ones, enhancing its applicability across different tasks.
Innovations such as the Rewrite-Retrieve-Read [7]model leverage the LLM's capabilities to refine retrieval queries through a rewriting module and a LM-feedback mechanism to update rewriting model., improving task performance. Similarly, approaches like Generate-Read [13] replace traditional retrieval with LLM-generated content, while Recite-Read [22] emphasizes retrieval from model weights, enhancing the model's ability to handle knowledge-intensive tasks. Hybrid retrieval strategies integrate keyword, semantic, and vector searches to cater to diverse queries. Additionally, employing sub-queries and hypothetical document embeddings (HyDE) [11] seeks to improve retrieval relevance by focusing on embedding similarities between generated answers and real documents.

Adjustments in module arrangement and interaction, such as the Demonstrate-Search-Predict (DSP) [23] framework and the iterative Retrieve-Read-Retrieve-Read flow of ITER-RETGEN [14], showcase the dynamic use of module outputs to bolster another module's functionality, illustrating a sophisticated understanding of enhancing module synergy. The flexible orchestration of Modular RAG Flow showcases the benefits of adaptive retrieval through techniques such as FLARE [24] and Self-RAG [25]. This approach transcends the fixed RAG retrieval process by evaluating the necessity of retrieval based on different scenarios. Another benefit of a flexible architecture is that the RAG system can more easily integrate with other technologies (such as fine-tuning or reinforcement learning) [26]. For example, this can involve fine-tuning the retriever for better retrieval results, fine-tuning the generator for more personalized outputs, or engaging in collaborative fine-tuning [27].

## 13. `2312.10997::s015::a-iterative-retrieval::c000`

Section: A. Iterative Retrieval

Section: A. Iterative Retrieval
Iterative retrieval is a process where the knowledge base is repeatedly searched based on the initial query and the text generated so far, providing a more comprehensive knowledge Fig. 5. In addition to the most common once retrieval, RAG also includes three types of retrieval augmentation processes. (left) Iterative retrieval involves alternating between retrieval and generation, allowing for richer and more targeted context from the knowledge base at each step. (Middle) Recursive retrieval involves gradually refining the user query and breaking down the problem into sub-problems, then continuously solving complex problems through retrieval and generation. (Right) Adaptive retrieval focuses on enabling the RAG system to autonomously determine whether external knowledge retrieval is necessary and when to stop retrieval and generation, often utilizing LLM-generated special tokens for control. base for LLMs. This approach has been shown to enhance the robustness of subsequent answer generation by offering additional contextual references through multiple retrieval iterations. However, it may be affected by semantic discontinuity and the accumulation of irrelevant information. ITER-RETGEN [14] employs a synergistic approach that leverages "retrieval-enhanced generation" alongside "generationenhanced retrieval" for tasks that necessitate the reproduction of specific information. The model harnesses the content required to address the input task as a contextual basis for retrieving pertinent knowledge, which in turn facilitates the generation of improved responses subsequent iterations.

## 14. `2404.10981::s002::2-rag-framework::c000`

Section: 2 RAG Framework

Section: 2 RAG Framework
The hallucinations are largely attributed to LLMs' inability to access up-to-date information. This limitation stems from the models' reliance on their training datasets. RAG proposes a solution to this issue by supplementing the LLM's training data with current information from external sources through a retrieval model, thereby enabling the generation of accurate responses. RAG presents a more cost-effective alternative to the extensive training and fine-tuning processes typically required for LLMs. It allows for the dynamic incorporation of fresh information via traditional retrieval methods or pre-trained LMs, without the need to directly integrate this new data into the LLM. This feature makes RAG both flexible and scalable, facilitating its application across different LLMs for various purposes. The information retrieved through RAG is derived from real-world data, authored by humans, which not only simplifies the generation process but also increases the reliability of the generated responses.

Research by Khandelwal et al. [72] demonstrates that accessing relevant information from the training dataset itself can significantly improve LLM performance, highlighting the effectiveness of RAG. Over time, RAG has evolved from a means of providing supplementary information to enabling multiple interactions between the retrieval and generation components. This involves conducting several rounds of retrieval to refine the accuracy of the information retrieved and iteratively improve the quality of the generated output. Toolkits such as LangChainfoot_1 and LlamaIndexfoot_2 have modularized the RAG approach, enhancing its adaptability and expanding its range of applications. Despite these toolkits employing diverse methodologies to tackle different aspects of RAG-from multiple search iterations to iterative generation-they maintain adherence to the fundamental RAG workflow. This consistency is crucial for understanding their operation and pinpointing opportunities for further development.

## 15. `2005.11401::s002::2-1-models-rag-sequence-model::c000`

Section: 2.1 Models > RAG-Sequence Model

Section: 2.1 Models > RAG-Sequence Model
The RAG-Sequence model uses the same retrieved document to generate the complete sequence. Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the top K documents are retrieved using the retriever, and the generator produces the output sequence probability for each document, which are then marginalized,

p RAG-Sequence (y|x) ≈ z∈top-k(p(•|x)) p η (z|x)p θ (y|x, z) = z∈top-k(p(•|x)) p η (z|x) N i p θ (y i |x, z, y 1:i-1 )

RAG-Token Model In the RAG-Token model we can draw a different latent document for each target token and marginalize accordingly. This allows the generator to choose content from several documents when producing an answer. Concretely, the top K documents are retrieved using the retriever, and then the generator produces a distribution for the next output token for each document, before marginalizing, and repeating the process with the following output token, Formally, we define:

p RAG-Token (y|x) ≈ N i z∈top-k(p(•|x)) p η (z|x)p θ (y i |x, z, y 1:i-1 )

Finally, we note that RAG can be used for sequence classification tasks by considering the target class as a target sequence of length one, in which case RAG-Sequence and RAG-Token are equivalent.

## 16. `2005.11401::s012::4-results-4-1-open-domain-question-answering::c000`

Section: 4 Results > 4.1 Open-domain Question Answering

Section: 4 Results > 4.1 Open-domain Question Answering
Table 1 shows results for RAG along with state-of-the-art models. On all four open-domain QA tasks, RAG sets a new state of the art (only on the T5-comparable split for TQA). RAG combines the generation flexibility of the "closed-book" (parametric only) approaches and the performance of "open-book" retrieval-based approaches. Unlike REALM and T5+SSM, RAG enjoys strong results without expensive, specialized "salient span masking" pre-training [20]. It is worth noting that RAG's retriever is initialized using DPR's retriever, which uses retrieval supervision on Natural Questions and TriviaQA. RAG compares favourably to the DPR QA system, which uses a BERT-based "crossencoder" to re-rank documents, along with an extractive reader. RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance.

There are several advantages to generating answers even when it is possible to extract them. Documents with clues about the answer but do not contain the answer verbatim can still contribute towards a correct answer being generated, which is not possible with standard extractive approaches, leading to more effective marginalization over documents. Furthermore, RAG can generate correct answers even when the correct answer is not in any retrieved document, achieving 11.8% accuracy in such cases for NQ, where an extractive model would score 0%.

## 17. `2311.09476::s001::1-introduction::c000`

Section: 1 Introduction

Section: 1 Introduction
Retrieval-augmented generation (RAG) has become a prominent approach for building userfacing NLP applications, such as systems for question answering (QA), fact-checking, and customer support (Petroni et al., 2021;Wang et al., 2019). Typically, a RAG system consists of a retriever and a downstream language model (LM). Given a user question, the retriever finds relevant passages from a corpus and the LM uses these passages to generate a response. This formulation admits a multitude of choices: what retrieval model to use, how to divide the documents into retrieval chunks, and how to prompt or finetune the LM to use the retrieved information, to name only a few of the simplest design decisions.

## 18. `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c001`

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.1 PROBLEM FORMALIZATION AND OVERVIEW

Section: 3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.1 PROBLEM FORMALIZATION AND OVERVIEW
For instance, in Figure 1 (right), the retrieved passages d 1 is selected at the first time step since d 2 does not provide direct evidence ( ISREL is Irrelevant) and d 3 output is only partially supported while d 1 are fully supported.
Training overview. SELF-RAG enables an arbitrary LM to generate text with reflection tokens by unifying them as next token predictions from the expanded model vocabulary (i.e., the original vocabulary plus reflection tokens). Specifically, we train the generator model M on a curated corpus with interleaving passages retrieved by a retriever R and reflection tokens predicted by a critic model C (summarized in Appendix Algorithm 2). We train C to generate reflection tokens for evaluating retrieved passages and the quality of a given task output (Section 3.2.1). Using the critic model, we update the training corpus by inserting reflection tokens into task outputs offline. Subsequently, we train the final generator model (M) using the conventional LM objective (Section 3.2.2) to enable M to generate reflection tokens by itself without relying on the critic at inference time.

## 19. `2005.11401::s015::4-results-4-4-fact-verification::c000`

Section: 4 Results > 4.4 Fact Verification

Section: 4 Results > 4.4 Fact Verification
Table 2 shows our results on FEVER. For 3-way classification, RAG scores are within 4.3% of state-of-the-art models, which are complex pipeline systems with domain-specific architectures and substantial engineering, trained using intermediate retrieval supervision, which RAG does not require. Figure 2: RAG-Token document posterior p(z i |x, y i , y -i ) for each generated token for input "Hemingway" for Jeopardy generation with 5 retrieved documents. The posterior for document 1 is high when generating "A Farewell to Arms" and for document 2 when generating "The Sun Also Rises". For 2-way classification, we compare against Thorne and Vlachos [57], who train RoBERTa [35] to classify the claim as true or false given the gold evidence sentence. RAG achieves an accuracy within 2.7% of this model, despite being supplied with only the claim and retrieving its own evidence.

We also analyze whether documents retrieved by RAG correspond to documents annotated as gold evidence in FEVER. We calculate the overlap in article titles between the top k documents retrieved by RAG and gold evidence annotations. We find that the top retrieved document is from a gold article in 71% of cases, and a gold article is present in the top 10 retrieved articles in 90% of cases.

## 20. `2404.10981::s019::7-evaluation-in-rag::c000`

Section: 7 Evaluation in RAG

Section: 7 Evaluation in RAG
To assess how effectively language models can generate more accurate, relevant, and robust responses by leveraging external knowledge, the evaluation of RAG systems has emerged as a crucial research focus. Given the rising popularity of dialogue-based interactions, much recent work has concentrated on evaluating RAG models' performance on such downstream tasks using established metrics like Exact Match (EM) and F1 scores. These metrics have been applied across a

Evaluation Framework Aspects Methods Metrics Datasets RAGAS [33] Quality of RAG Systems Context Relevance Extracted Sentences / Total Sentences WikiEval 7 Answer Relevance Average Cosine Similarity Faithfulness Supported Statements / Total Statements ARES [117] Improving RAGAS Context Relevance Confidence Intervals KILT [109] SuperGLUE [134] Answer Relevance Answer Faithfulness RECALL [91] Counterfactual Robustness Response Quality Accuracy (QA) BLEU, ROUGE-L (Generation) EventKG [41] UJ [50] Robustness Misleading Rate (QA) Mistake Reappearance Rate (Generation) RGB [14] Impact of RAG on LLMs Noise Robustness Accuracy Synthetic Negative Rejection Rejection Rate Information Integration Accuracy Counterfactual Robustness Error Detection Rate Error Correction Rate MIRAGE [144] RAG in Medical QA Zero-Shot Learning Accuracy MMLU-Med [45] MedQA-US [66] MedMCQA [105] PubMedQA [67] BioASQ-Y/N [132] Multi-Choice Evaluation Retrieval-Augmented Generation Question-Only Retrieval eRAG [119] Retrieval Quality in RAG Downstream Task Accuracy, ROUGE KILT Set-based Precision, Recall, Hit Rate Ranking MAP, MRR, NDCG BERGEN [114] Standardizing RAG Experiments Surface-Based EM, F1, Precision, Recall QA Datasets [69, 76] Semantic BEM [11], LLMeval [114] Table 1. The Comparison of Different RAG Evaluation Frameworks.

## 21. `2312.10997::s014::v-augmentation-process-in-rag::c000`

Section: V. AUGMENTATION PROCESS IN RAG

Section: V. AUGMENTATION PROCESS IN RAG
In the domain of RAG, the standard practice often involves a singular (once) retrieval step followed by generation, which can lead to inefficiencies and sometimes is typically insufficient for complex problems demanding multi-step reasoning, as it provides a limited scope of information [105]. Many studies have optimized the retrieval process in response to this issue, and we have summarised them in Figure 5.

## 22. `2005.11401::s013::4-results-4-2-abstractive-question-answering::c000`

Section: 4 Results > 4.2 Abstractive Question Answering

Section: 4 Results > 4.2 Abstractive Question Answering
As shown in Table 2, RAG-Sequence outperforms BART on Open MS-MARCO NLG by 2.6 Bleu points and 2.6 Rouge-L points. RAG approaches state-of-the-art model performance, which is impressive given that (i) those models access gold passages with specific information required to generate the reference answer , (ii) many questions are unanswerable without the gold passages, and (iii) not all questions are answerable from Wikipedia alone. Table 3 shows some generated answers from our models. Qualitatively, we find that RAG models hallucinate less and generate factually correct text more often than BART. Later, we also show that RAG generations are more diverse than BART generations (see §4.5).

## 23. `2404.10981::s004::2-rag-framework-2-1-basic-rag-workflow-2-1-3-generation::c000`

Section: 2 RAG Framework > 2.1 Basic RAG Workflow > 2.1.3 Generation.

Section: 2 RAG Framework > 2.1 Basic RAG Workflow > 2.1.3 Generation.
The generation phase is tasked with producing text that is both relevant to the query and reflective of the information found in the retrieved documents. The usual method involves concatenating the query with the retrieved information, which is then fed into an LLM for text generation [85]. Although ensuring the generated text's alignment and accuracy with the retrieved content presents challenges, it is also essential to strike a balance between adhering closely to the source material and infusing the output with creativity. The generated text should accurately convey the information from the retrieved documents and align with the query's intent, while also offering the flexibility to introduce new insights or perspectives not explicitly contained within the retrieved data.

## 24. `2005.11401::s014::4-results-4-3-jeopardy-question-generation::c000`

Section: 4 Results > 4.3 Jeopardy Question Generation

Section: 4 Results > 4.3 Jeopardy Question Generation
Table 2 shows that RAG-Token performs better than RAG-Sequence on Jeopardy question generation, with both models outperforming BART on Q-BLEU-1. 4 shows human evaluation results, over 452 pairs of generations from BART and RAG-Token. Evaluators indicated that BART was more factual than RAG in only 7.1% of cases, while RAG was more factual in 42.7% of cases, and both RAG and BART were factual in a further 17% of cases, clearly demonstrating the effectiveness of RAG on the task over a state-of-the-art generation model. Evaluators also find RAG generations to be more specific by a large margin. Table 3 shows typical generations from each model.

Jeopardy questions often contain two separate pieces of information, and RAG-Token may perform best because it can generate responses that combine content from several documents. Figure 2 shows an example. When generating "Sun", the posterior is high for document 2 which mentions "The Sun Also Rises". Similarly, document 1 dominates the posterior when "A Farewell to Arms" is generated. Intriguingly, after the first token of each book is generated, the document posterior flattens. This observation suggests that the generator can complete the titles without depending on specific documents. In other words, the model's parametric knowledge is sufficient to complete the titles. We find evidence for this hypothesis by feeding the BART-only baseline with the partial decoding "The Sun. BART completes the generation "The Sun Also Rises" is a novel by this author of "The Sun Also Rises" indicating the title "The Sun Also Rises" is stored in BART's parameters. Similarly, BART will complete the partial decoding "The Sun Also Rises" is a novel by this author of "A with "The Sun Also Rises" is a novel by this author of "A Farewell to Arms". This example shows how parametric and non-parametric memories work together-the non-parametric component helps to guide the generation, drawing out specific knowledge stored in the parametric memory.

## 25. `2005.11401::s020::6-discussion-a-implementation-details::c000`

Section: 6 Discussion > A Implementation Details

Section: 6 Discussion > A Implementation Details
For Open-domain QA we report test numbers using 15 retrieved documents for RAG-Token models.

For RAG-Sequence models, we report test results using 50 retrieved documents, and we use the Thorough Decoding approach since answers are generally short. We use greedy decoding for QA as we did not find beam search improved results. For Open-MSMarco and Jeopardy question generation, we report test numbers using ten retrieved documents for both RAG-Token and RAG-Sequence, and we also train a BART-large model as a baseline. We use a beam size of four, and use the Fast Decoding approach for RAG-Sequence models, as Thorough Decoding did not improve performance. Figure 4 shows the user interface for human evaluation. To avoid any biases for screen position, which model corresponded to sentence A and sentence B was randomly selected for each example. Annotators were encouraged to research the topic using the internet, and were given detailed instructions and worked examples in a full instructions tab. We included some gold sentences in order to assess the accuracy of the annotators. Two annotators did not perform well on these examples and their annotations were removed from the results.
