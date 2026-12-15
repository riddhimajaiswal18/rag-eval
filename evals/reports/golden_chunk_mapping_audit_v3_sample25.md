# v3 Golden Chunk Mapping Audit

## Scope and limits

Selection: first 25 rows in file order from each v3 dataset. Audited 25 single-paper and 25 cross-paper questions against current local chunk text. Original JSONL datasets were left untouched. Current chunk cache: 1707 records.

Existing claim-level evidence-audit checkpoints were inspected, then every cited exact quote was checked against current local chunk text. Only exact-quote-verified supports are marked verified. Other mappings are not called invalid solely because the existing screen did not support them. Additional candidates are only chunks with a supports verdict and an exact matching quote in the checkpoint; topically similar or lexical-overlap-only chunks are excluded. This is a conservative evidence cross-check, not a fresh exhaustive human reread of every chunk in every relevant paper.

This is a conservative evidence cross-check, not a fully independent exhaustive reread. Existing claim-level checkpoint coverage is only 5/25 selected single-paper questions; cross-paper selected questions have checkpoint coverage. Therefore this deliverable does **not** represent a complete direct semantic audit of every requested mapping. Unreviewed statuses remain explicit and should not be interpreted as invalid.

## Single-paper

### single_001

**Question:** In the retrieval-augmented generator that pairs a pre-trained seq2seq model with a dense Wikipedia index, how do the two formulations differ in how they use retrieved documents?

**Existing mappings:**
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s007::rag-token::c000`
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s007::rag-token::c000`

**Status:** partial

### single_002

**Question:** Why combine a parametric language model with an external non-parametric index for knowledge-intensive tasks instead of relying on model weights alone?

**Existing mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s000::abstract::c000`

**Verified mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s000::abstract::c000`

**Additional candidates:**
- `2005.11401::s019::discussion::c000` (Discussion): “We illustrated how the retrieval index can be hot-swapped to update the model without requiring any retraining”
- `2005.11401::s018::related-work::c000` (Related Work): “A key feature of our memory is that it is comprised of raw text rather distributed representations, which makes the memory both (i) human-readable, lending a form of interpretability to our model, and (ii) human-writable, enabling us to dynamically update the model's memory by editing the document index.”
- `2208.03299::s001::introduction::c000` (Introduction): “memory can be outsourced and replaced by an external non-parametric knowledge source”
- `2504.14891::s003::retrieval-augmented-generation-rag::c000` (Retrieval Augmented Generation (RAG)): “whose core innovation enables extra non-parametric optimization of parameterfixed neural language models after training, effectively expanding their operational domains”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s018::related-work::c000`
- `2005.11401::s019::discussion::c000`
- `2208.03299::s001::introduction::c000`
- `2504.14891::s003::retrieval-augmented-generation-rag::c000`

**Status:** quote-checked screen; human semantic confirmation still advised

### single_003

**Question:** Which special reflection tokens does the self-reflective retrieval model emit, and what does each one judge?

**Existing mappings:**
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`

**Verified mappings:**
- `2310.11511::s005::problem-formalization-and-overview::c000`

**Additional candidates:**
- `2310.11511::s018::a-self-rag-details::c000` (A SELF-RAG DETAILS): “No indicates retrieval is unnecessary as the sequence does not require factual grounding or may not be enhanced by knowledge retrieval, Yes indicates retrieval is necessary.”
- `2310.11511::s016::conclusion::c000` (CONCLUSION): “SELF-RAG trains an LM to learn to retrieve, generate, and critique text passages and its own generation by predicting the next tokens from its original vocabulary as well as newly added special tokens, called reflection tokens.”
- `2310.11511::s009::training-the-generator-model::c000` (TRAINING THE GENERATOR MODEL): “If retrieval is required, the retrieval special token Retrieve =Yes is added”
- `2310.11511::s000::abstract::c000` (Abstract): “Our framework trains a single arbitrary LM that adaptively retrieves passages on-demand, and generates and reflects on retrieved passages and its own generations using special tokens, called reflection tokens.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2310.11511::s000::abstract::c000`
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s009::training-the-generator-model::c000`
- `2310.11511::s016::conclusion::c000`
- `2310.11511::s018::a-self-rag-details::c000`

**Status:** partial

### single_004

**Question:** What problem with retrieving a fixed number of passages for every input motivates retrieving on demand and critiquing the output?

**Existing mappings:**
- `2310.11511::s000::abstract::c000`
- `2310.11511::s001::introduction::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2310.11511::s000::abstract::c000`
- `2310.11511::s001::introduction::c000`

**Status:** partial

### single_005

**Question:** In the corrective retrieval approach, what does the lightweight retrieval evaluator do, and which actions can its output trigger?

**Existing mappings:**
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s009::knowledge-refinement::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s009::knowledge-refinement::c000`

**Status:** partial

### single_007

**Question:** How does the tree-organized retrieval method build its hierarchy from a document's chunks?

**Existing mappings:**
- `2401.18059::s003::methods::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.18059::s003::methods::c000`

**Status:** partial

**Still requiring direct review:**
- `2401.18059::s003::methods::c000`

### single_008

**Question:** What limitation of retrieving short contiguous chunks does recursive summarization address?

**Existing mappings:**
- `2401.18059::s001::introduction::c000`
- `2401.18059::s000::abstract::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.18059::s000::abstract::c000`
- `2401.18059::s001::introduction::c000`

**Status:** partial

**Still requiring direct review:**
- `2401.18059::s001::introduction::c000`
- `2401.18059::s000::abstract::c000`

### single_009

**Question:** What training objective and negative-sampling choices does the dense passage retriever's dual encoder use?

**Existing mappings:**
- `2004.04906::s005::training::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s014::in-batch-negative-training::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s004::overview::c000`
- `2004.04906::s005::training::c000`
- `2004.04906::s014::in-batch-negative-training::c000`

**Status:** partial

**Still requiring direct review:**
- `2004.04906::s005::training::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s014::in-batch-negative-training::c000`

### single_010

**Question:** Why can learned dense representations beat sparse term matching for open-domain QA retrieval?

**Existing mappings:**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`

**Status:** partial

**Still requiring direct review:**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`

### single_011

**Question:** How does the long-term-memory language model separate memory encoding from memory retrieval and fusion, and why is the backbone frozen?

**Existing mappings:**
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`
- `2306.07174::s004::residual-sidenet::c000`
- `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`
- `2306.07174::s004::residual-sidenet::c000`
- `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Status:** partial

**Still requiring direct review:**
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`
- `2306.07174::s004::residual-sidenet::c000`
- `2306.07174::s005::memory-retrieval-and-fusion::c000`

### single_012

**Question:** What limitation of fixed-length context motivates adding a cached memory bank to an LLM?

**Existing mappings:**
- `2306.07174::s001::introduction::c000`
- `2306.07174::s000::abstract::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2306.07174::s000::abstract::c000`
- `2306.07174::s001::introduction::c000`

**Status:** partial

**Still requiring direct review:**
- `2306.07174::s001::introduction::c000`
- `2306.07174::s000::abstract::c000`

### single_014

**Question:** Why train a retriever with a language-modeling signal rather than only supervised labels?

**Existing mappings:**
- `2002.08909::s000::abstract::c000`
- `2002.08909::s001::introduction::c000`
- `2002.08909::s003::approach::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2002.08909::s000::abstract::c000`
- `2002.08909::s001::introduction::c000`
- `2002.08909::s003::approach::c000`

**Status:** partial

**Still requiring direct review:**
- `2002.08909::s000::abstract::c000`
- `2002.08909::s001::introduction::c000`
- `2002.08909::s003::approach::c000`

### single_015

**Question:** Which retriever-augmented models were evaluated for reasoning over retrieved statements, and what did they find about the retriever's similarity measure?

**Existing mappings:**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s024::conclusion::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s024::conclusion::c000`

**Status:** partial

**Still requiring direct review:**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s024::conclusion::c000`

### single_016

**Question:** When retrieval-augmented models fail at reasoning, is the retriever or the language model to blame?

**Existing mappings:**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s005::moons-orbit-planets-atlas::c000`
- `2212.09146::s024::conclusion::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s005::moons-orbit-planets-atlas::c000`
- `2212.09146::s024::conclusion::c000`

**Status:** partial

**Still requiring direct review:**
- `2212.09146::s000::abstract::c000`
- `2212.09146::s005::moons-orbit-planets-atlas::c000`
- `2212.09146::s024::conclusion::c000`

### single_017

**Question:** How does the retrieval-enhanced transformer incorporate retrieved neighbours, and over what database?

**Existing mappings:**
- `2112.04426::s002::method::c000`
- `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`
- `2112.04426::s005::nearest-neighbour-retrieval::c000`
- `2112.04426::s006::encoding-retrieval-neighbours::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2112.04426::s002::method::c000`
- `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`
- `2112.04426::s005::nearest-neighbour-retrieval::c000`
- `2112.04426::s006::encoding-retrieval-neighbours::c000`

**Status:** partial

**Still requiring direct review:**
- `2112.04426::s002::method::c000`
- `2112.04426::s004::retrieval-enhanced-autoregressive-token-models::c000`
- `2112.04426::s005::nearest-neighbour-retrieval::c000`
- `2112.04426::s006::encoding-retrieval-neighbours::c000`

### single_018

**Question:** What does the retrieval-enhanced transformer suggest about scaling language models?

**Existing mappings:**
- `2112.04426::s000::abstract::c000`
- `2112.04426::s001::introduction::c000`
- `2112.04426::s013::results::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2112.04426::s000::abstract::c000`
- `2112.04426::s001::introduction::c000`
- `2112.04426::s013::results::c000`

**Status:** partial

**Still requiring direct review:**
- `2112.04426::s000::abstract::c000`
- `2112.04426::s001::introduction::c000`
- `2112.04426::s013::results::c000`

### single_020

**Question:** Why can retrieval augmentation let a comparatively small model do well on few-shot knowledge tasks?

**Existing mappings:**
- `2208.03299::s000::abstract::c000`
- `2208.03299::s001::introduction::c000`
- `2208.03299::s026::open-domain-question-answering-results::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2208.03299::s000::abstract::c000`
- `2208.03299::s001::introduction::c000`
- `2208.03299::s026::open-domain-question-answering-results::c000`

**Status:** partial

**Still requiring direct review:**
- `2208.03299::s000::abstract::c000`
- `2208.03299::s001::introduction::c000`
- `2208.03299::s026::open-domain-question-answering-results::c000`

### single_022

**Question:** Why does the reader keep improving as more passages are retrieved?

**Existing mappings:**
- `2007.01282::s001::introduction::c000`
- `2007.01282::s000::abstract::c000`
- `2007.01282::s005::experiments::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2007.01282::s000::abstract::c000`
- `2007.01282::s001::introduction::c000`
- `2007.01282::s005::experiments::c000`

**Status:** partial

**Still requiring direct review:**
- `2007.01282::s001::introduction::c000`
- `2007.01282::s000::abstract::c000`
- `2007.01282::s005::experiments::c000`

### single_023

**Question:** What is the late interaction scoring mechanism?

**Existing mappings:**
- `2004.12832::s006::late-interaction::c000`
- `2004.12832::s004::architecture::c000`
- `2004.12832::s005::ery-document-encoders::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.12832::s004::architecture::c000`
- `2004.12832::s005::ery-document-encoders::c000`
- `2004.12832::s006::late-interaction::c000`

**Status:** partial

**Still requiring direct review:**
- `2004.12832::s006::late-interaction::c000`
- `2004.12832::s004::architecture::c000`
- `2004.12832::s005::ery-document-encoders::c000`

### single_024

**Question:** How does late interaction trade off the effectiveness of cross-encoders against their cost?

**Existing mappings:**
- `2004.12832::s000::abstract::c000`
- `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`
- `2004.12832::s006::late-interaction::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.12832::s000::abstract::c000`
- `2004.12832::s006::late-interaction::c000`
- `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`

**Status:** partial

**Still requiring direct review:**
- `2004.12832::s000::abstract::c000`
- `2004.12832::s013::ality-cost-tradeoff-top-k-re-ranking::c000`
- `2004.12832::s006::late-interaction::c000`

### single_027

**Question:** What architecture and pooling does the sentence-embedding model use, and with which training objectives?

**Existing mappings:**
- `1908.10084::s003::model::c000`
- `1908.10084::s004::training-details::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `1908.10084::s003::model::c000`
- `1908.10084::s004::training-details::c000`

**Status:** partial

**Still requiring direct review:**
- `1908.10084::s003::model::c000`
- `1908.10084::s004::training-details::c000`

### single_028

**Question:** Why is plain BERT cross-encoding impractical for large-scale semantic similarity search?

**Existing mappings:**
- `1908.10084::s000::abstract::c000`
- `1908.10084::s001::introduction::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `1908.10084::s000::abstract::c000`
- `1908.10084::s001::introduction::c000`

**Status:** partial

**Still requiring direct review:**
- `1908.10084::s000::abstract::c000`
- `1908.10084::s001::introduction::c000`

### single_029

**Question:** How is the nested-dimension embedding training objective formulated?

**Existing mappings:**
- `2205.13147::s002::we-introduce::c000`
- `2205.13147::s004::related-work::c000`
- `2205.13147::s004::related-work::c001`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2205.13147::s002::we-introduce::c000`
- `2205.13147::s004::related-work::c000`
- `2205.13147::s004::related-work::c001`

**Status:** partial

**Still requiring direct review:**
- `2205.13147::s002::we-introduce::c000`
- `2205.13147::s004::related-work::c000`
- `2205.13147::s004::related-work::c001`

### single_030

**Question:** What practical benefit does nested representation learning give retrieval systems?

**Existing mappings:**
- `2205.13147::s000::abstract::c000`
- `2205.13147::s001::introduction::c000`
- `2205.13147::s009::retrieval::c000`
- `2205.13147::s010::adaptive-retrieval::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2205.13147::s000::abstract::c000`
- `2205.13147::s001::introduction::c000`
- `2205.13147::s009::retrieval::c000`
- `2205.13147::s010::adaptive-retrieval::c000`

**Status:** partial

**Still requiring direct review:**
- `2205.13147::s000::abstract::c000`
- `2205.13147::s001::introduction::c000`
- `2205.13147::s009::retrieval::c000`
- `2205.13147::s010::adaptive-retrieval::c000`

### single_032

**Question:** What notable zero-shot result do these embeddings achieve on BEIR?

**Existing mappings:**
- `2212.03533::s000::abstract::c000`
- `2212.03533::s001::introduction::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2212.03533::s000::abstract::c000`
- `2212.03533::s001::introduction::c000`

**Status:** partial

**Still requiring direct review:**
- `2212.03533::s000::abstract::c000`
- `2212.03533::s001::introduction::c000`

## Cross-paper

### cross_001

**Question:** Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?

**Existing mappings:**
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s007::rag-token::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s000::abstract::c000`
- `2007.01282::s004::model::c000`
- `2007.01282::s003::method::c000`

**Verified mappings:**
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s001::introduction::c000`
- `2007.01282::s004::model::c000`

**Additional candidates:**
- `2005.11401::s005::training::c000` (Training): “we minimize the negative marginal log-likelihood of each target, j -log p(y j |x j )”
- `2007.01282::s005::experiments::c000` (Experiments): “Our method also performs better than other generative models, showing that scaling to large number of passages and processing them jointly leads to improvement in accuracy.”
- `2005.11401::s013::open-domain-question-answering::c000` (Open-domain Question Answering): “leading to more effective marginalization over documents.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s005::training::c000`
- `2005.11401::s007::rag-token::c000`
- `2005.11401::s013::open-domain-question-answering::c000`
- `2007.01282::s003::method::c000`
- `2007.01282::s004::model::c000`
- `2007.01282::s005::experiments::c000`

**Status:** partial

### cross_002

**Question:** How did the idea of training a retriever together with a language model develop from masked-LM pre-training with a latent retriever to fine-tuned generative models with a dense index?

**Existing mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s005::training::c000`
- `2005.11401::s000::abstract::c000`
- `2002.08909::s001::introduction::c000`
- `2002.08909::s007::training::c000`
- `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000`
- `2002.08909::s000::abstract::c000`

**Verified mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s000::abstract::c000`
- `2002.08909::s007::training::c000`

**Additional candidates:**
- `2002.08909::s004::realm-s-generative-process::c000` (REALM's generative process): “For pre-training, the task is masked language modeling: x is a sentence from a pre-training corpus X with some tokens masked out”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2002.08909::s000::abstract::c000`
- `2002.08909::s001::introduction::c000`
- `2002.08909::s004::realm-s-generative-process::c000`
- `2002.08909::s007::training::c000`
- `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000`
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s005::training::c000`

**Status:** partial

### cross_003

**Question:** Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?

**Existing mappings:**
- `2005.11401::s003::retriever-dpr::c000`
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2004.04906::s005::training::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s004::overview::c000`

**Verified mappings:**
- `2005.11401::s003::retriever-dpr::c000`
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`

**Additional candidates:**
- `2005.11401::s005::training::c000` (Training): “only fine-tuning the query encoder BERT q and the BART generator.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s005::training::c000`
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s003::retriever-dpr::c000`
- `2005.11401::s005::training::c000`

**Status:** partial

### cross_004

**Question:** Compared with retrieving once per input before generating, how does retrieval triggered by uncertainty during long generation differ?

**Existing mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s004::generator-bart::c000`
- `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`
- `2305.06983::s011::confidence-based-active-retrieval::c000`
- `2305.06983::s000::abstract::c000`

**Verified mappings:**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s002::rag-sequence-model::c000`
- `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`

**Additional candidates:**
- `2305.06983::s001::introduction::c000` (Introduction): “retrieve documents based on the user's input, and then generate a complete answer conditioning on the retrieved documents”
- `2305.06983::s007::active-retrieval-augmented-generation::c000` (Active Retrieval Augmented Generation): “It is a generic framework that actively decides when and what to retrieve through the generation process”
- `2305.06983::s012::confidence-based-query-formulation::c000` (Confidence-based Query Formulation): “The first method masks out low-confidence tokens in ŝt with probabilities below a threshold β ∈ [0, 1]”
- `2312.10997::s016::v-augmentation-process-in-rag::c000` (V. AUGMENTATION PROCESS IN RAG): “In the domain of RAG, the standard practice often involves a singular (once) retrieval step followed by generation”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2005.11401::s001::introduction::c000`
- `2005.11401::s002::rag-sequence-model::c000`
- `2005.11401::s004::generator-bart::c000`
- `2305.06983::s000::abstract::c000`
- `2305.06983::s001::introduction::c000`
- `2305.06983::s007::active-retrieval-augmented-generation::c000`
- `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`
- `2305.06983::s011::confidence-based-active-retrieval::c000`
- `2305.06983::s012::confidence-based-query-formulation::c000`
- `2312.10997::s016::v-augmentation-process-in-rag::c000`

**Status:** partial

### cross_005

**Question:** Which benchmark ties knowledge-intensive tasks to a single Wikipedia snapshot with provenance scoring, and how did it treat a retrieve-then-generate baseline?

**Existing mappings:**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s008::experiments::c000`
- `2009.02252::s000::abstract::c000`
- `2009.02252::s001::introduction::c000`
- `2009.02252::s002::knowledge-source::c000`
- `2009.02252::s011::baselines::c000`

**Verified mappings:**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s008::experiments::c000`
- `2009.02252::s000::abstract::c000`
- `2009.02252::s002::knowledge-source::c000`

**Additional candidates:**
- `2005.11401::s009::open-domain-question-answering::c000` (Open-domain Question Answering): “We treat questions and answers as input-output text pairs (x, y) and train RAG by directly minimizing the negative log-likelihood of answers.”
- `2009.02252::s010::evaluation-metrics::c000` (Evaluation Metrics): “Further, there are multiple aspects of each system that we want to assess, namely (1) downstream results, (2) performance in retrieving relevant evidence to corroborate a prediction and (3) a combination of the two.”
- `2009.02252::s012::results::c000` (Results): “Finally, the KILT scores formulation allows us to systematically assesses the performance for output and provenance jointly (Table 5).”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2005.11401::s000::abstract::c000`
- `2005.11401::s001::introduction::c000`
- `2005.11401::s008::experiments::c000`
- `2005.11401::s009::open-domain-question-answering::c000`
- `2009.02252::s000::abstract::c000`
- `2009.02252::s001::introduction::c000`
- `2009.02252::s002::knowledge-source::c000`
- `2009.02252::s010::evaluation-metrics::c000`
- `2009.02252::s011::baselines::c000`
- `2009.02252::s012::results::c000`

**Status:** partial

### cross_006

**Question:** Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?

**Existing mappings:**
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s001::introduction::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s010::web-search::c000`

**Verified mappings:**
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s001::introduction::c000`

**Additional candidates:**
- `2310.11511::s005::problem-formalization-and-overview::c000` (PROBLEM FORMALIZATION AND OVERVIEW): “SELF-RAG enables an arbitrary LM to generate text with reflection tokens”
- `2401.15884::s000::abstract::c000` (Abstract): “CRAG is plug-and-play and can be seamlessly coupled with various RAG-based approaches.”
- `2401.15884::s003::generator::c000` (Generator): “A method named Corrective Retrieval-Augmented Generation (CRAG) is proposed to self-correct the results of retriever”
- `2312.10997::s019::c-adaptive-retrieval::c000` (C. Adaptive Retrieval): “Self-RAG [25] introduces "reflection tokens" that allow the model to introspect its outputs.”
- `2310.11511::s010::self-rag-inference::c000` (SELF-RAG INFERENCE): “Generating reflection tokens to self-evaluate its own output makes SELF-RAG controllable during the inference phase”
- `2310.11511::s009::training-the-generator-model::c000` (TRAINING THE GENERATOR MODEL): “Our SELF-RAG learns to generate special tokens to evaluate its own prediction after each generated segment”
- `2310.11511::s003::concurrent-rag-work::c000` (Concurrent RAG work.): “SELF-RAG enables retrieval on demand and selection of the best possible model output via fine-grained self-reflection”
- `2401.15884::s020::conclusion-limitation::c000` (Conclusion & Limitation): “a lightweight retrieval evaluator is to estimate and trigger three knowledge retrieval actions discriminately.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2310.11511::s001::introduction::c000`
- `2310.11511::s003::concurrent-rag-work::c000`
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s009::training-the-generator-model::c000`
- `2310.11511::s010::self-rag-inference::c000`
- `2312.10997::s019::c-adaptive-retrieval::c000`
- `2401.15884::s000::abstract::c000`
- `2401.15884::s003::generator::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s010::web-search::c000`
- `2401.15884::s020::conclusion-limitation::c000`

**Status:** partial

### cross_007

**Question:** How does deciding retrieval need per query before generation, via a complexity classifier, differ from deciding it per segment inside decoding via a learned token?

**Existing mappings:**
- `2310.11511::s010::self-rag-inference::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2403.14403::s004::adaptive-rag-adaptive::c000`
- `2403.14403::s001::introduction::c000`

**Verified mappings:**
- `2310.11511::s010::self-rag-inference::c000`
- `2403.14403::s004::adaptive-rag-adaptive::c000`
- `2403.14403::s001::introduction::c000`

**Additional candidates:**
- `2310.11511::s001::introduction::c000` (INTRODUCTION): “Reflection tokens are categorized into retrieval and critique tokens to indicate the need for retrieval”
- `2305.06983::s003::joe-biden-announced-his-candidacy-for-the-2020-presidential-election-on::c000` (Joe Biden announced his candidacy for the 2020 presidential election on): “we adopt an active retrieval strategy that only retrieves when LMs generate lowprobability tokens.”
- `2403.14403::s015::conclusion::c000` (Conclusion): “we trained a smaller Language Model with querycomplexity pairs”
- `2403.14403::s013::main-results::c000` (Main Results): “These results support the validity and significance of our proposal for adapting retrieval-augmented LLM strategies based on query complexity”
- `2403.14403::s016::limitations::c000` (Limitations): “While our Adaptive-RAG shows clear advantages in effectiveness and efficiency by determining the query complexity”
- `2403.14403::s002::related-work::c000` (Related Work): “Adaptive Retrieval To handle queries of varying complexities, the adaptive retrieval strategy aims to dynamically decide whether to retrieve documents or not, based on each query's complexity.”
- `2305.06983::s022::conclusion::c000` (Conclusion): “we propose an active retrieval augmented generation framework that decides when and what to retrieve during generation.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2305.06983::s003::joe-biden-announced-his-candidacy-for-the-2020-presidential-election-on::c000`
- `2305.06983::s022::conclusion::c000`
- `2310.11511::s001::introduction::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s010::self-rag-inference::c000`
- `2403.14403::s001::introduction::c000`
- `2403.14403::s002::related-work::c000`
- `2403.14403::s004::adaptive-rag-adaptive::c000`
- `2403.14403::s013::main-results::c000`
- `2403.14403::s015::conclusion::c000`
- `2403.14403::s016::limitations::c000`

**Status:** partial

### cross_008

**Question:** How could support-checking of generated text against passages be both learned inside a model and measured by a reference-free metric?

**Existing mappings:**
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2309.15217::s004::evaluation-strategies::c000`

**Verified mappings:**
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2309.15217::s004::evaluation-strategies::c000`

**Additional candidates:**
- `2310.11511::s009::training-the-generator-model::c000` (TRAINING THE GENERATOR MODEL): “Our SELF-RAG learns to generate special tokens to evaluate its own prediction after each generated segment”
- `2309.15217::s008::conclusions::c000` (Conclusions): “we have argued the need for an evaluation framework that can assess faithfulness (i.e. is the answer grounded in the retrieved context)”
- `2310.11511::s010::self-rag-inference::c000` (SELF-RAG INFERENCE): “For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to ensure that the output aligns closely with the available evidence.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2309.15217::s004::evaluation-strategies::c000`
- `2309.15217::s008::conclusions::c000`
- `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s009::training-the-generator-model::c000`
- `2310.11511::s010::self-rag-inference::c000`

**Status:** quote-checked screen; human semantic confirmation still advised

### cross_009

**Question:** What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?

**Existing mappings:**
- `2310.11511::s009::training-the-generator-model::c000`
- `2310.11511::s006::self-rag-training::c000`
- `2301.12652::s000::abstract::c000`
- `2301.12652::s001::introduction::c000`
- `2301.12652::s003::replug::c000`

**Verified mappings:**
- `2310.11511::s009::training-the-generator-model::c000`
- `2301.12652::s000::abstract::c000`
- `2301.12652::s001::introduction::c000`

**Additional candidates:**
- `2310.11511::s007::training-the-critic-model::c000` (TRAINING THE CRITIC MODEL): “Manual annotation of reflection tokens for each segment is expensive (Wu et al., 2023).”
- `2310.11511::s008::critic-lm::c000` (Critic LM): “We create supervised data by prompting GPT-4 to generate reflection tokens and then distill their knowledge into an in-house C.”
- `2301.12652::s009::loss-function::c000` (Loss Function): “The LM parameters are fixed due to our black-box assumption.”
- `2112.04426::s001::introduction::c000` (Introduction): “We show that retrieving based on a pre-trained frozen Bert model ( §2.3) works at scale, removing the need for training and updating a retriever network.”
- `2309.15217::s001::introduction::c000` (Introduction): “recent work has suggested that simply adding retrieved documents to the input of a standard LM can also work well”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2112.04426::s001::introduction::c000`
- `2301.12652::s000::abstract::c000`
- `2301.12652::s001::introduction::c000`
- `2301.12652::s003::replug::c000`
- `2301.12652::s009::loss-function::c000`
- `2309.15217::s001::introduction::c000`
- `2310.11511::s006::self-rag-training::c000`
- `2310.11511::s007::training-the-critic-model::c000`
- `2310.11511::s008::critic-lm::c000`
- `2310.11511::s009::training-the-generator-model::c000`

**Status:** partial

### cross_010

**Question:** Which resource supports building detectors for unsupported generations that a self-critiquing generator tries to avoid?

**Existing mappings:**
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s010::self-rag-inference::c000`
- `2401.00396::s000::abstract::c000`
- `2401.00396::s026::conclusion::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2310.11511::s005::problem-formalization-and-overview::c000`
- `2310.11511::s010::self-rag-inference::c000`
- `2401.00396::s000::abstract::c000`
- `2401.00396::s026::conclusion::c000`

**Status:** partial

### cross_011

**Question:** How do a fixed evaluator-triggered fallback to web search and an LLM that chooses search actions through its own reasoning differ?

**Existing mappings:**
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2210.03629::s005::react::c000`
- `2210.03629::s001::introduction::c000`
- `2210.03629::s001::introduction::c001`
- `2210.03629::s007::decision-making-tasks::c000`
- `2210.03629::s007::decision-making-tasks::c001`

**Verified mappings:**
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2210.03629::s005::react::c000`
- `2210.03629::s001::introduction::c000`
- `2210.03629::s001::introduction::c001`
- `2210.03629::s007::decision-making-tasks::c000`

**Additional candidates:**
- `2401.15884::s010::web-search::c000` (Web Search): “Therefore, it is extremely important to seek complementary external knowledge if the retrieved results are all assumed irrelevant”
- `2210.03629::s004::action-space::c000` (Action Space): “The purpose is to simulate how humans would interact with Wikipedia, and force models to retrieve via explicit reasoning in language.”
- `2401.15884::s000::abstract::c000` (Abstract): “Specifically, a lightweight retrieval evaluator is designed to assess the overall quality of retrieved documents for a query, returning a confidence degree based on which different knowledge retrieval actions can be triggered.”
- `2401.15884::s015::ablation-study::c000` (Ablation Study): “when the action Correct or Incorrect was removed, it was merged with Ambiguous so that the proportion that originally triggered Correct or Incorrect would trigger Ambiguous.”
- `2401.15884::s006::overview-of-model-inference::c000` (Overview of Model Inference): “The relevance score is quantified into a total of three confidence degrees and then triggered the corresponding actions: {Correct, Incorrect, Ambiguous}”
- `2401.15884::s020::conclusion-limitation::c000` (Conclusion & Limitation): “Essentially, a lightweight retrieval evaluator is to estimate and trigger three knowledge retrieval actions discriminately.”
- `2312.10997::s019::c-adaptive-retrieval::c000` (C. Adaptive Retrieval): “The model autonomously decides when to activate retrieval, or alternatively, a predefined threshold may trigger the process.”
- `2212.10509::s002::related-work::c000` (Related Work): “This motivates our interleaving strategy, discussed next.”
- `2305.10601::s010::related-work::c000` (Related Work): “The integration between thought sampling and value feedback organically integrates planning and decision-making mechanisms”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2210.03629::s001::introduction::c000`
- `2210.03629::s001::introduction::c001`
- `2210.03629::s004::action-space::c000`
- `2210.03629::s005::react::c000`
- `2210.03629::s007::decision-making-tasks::c000`
- `2210.03629::s007::decision-making-tasks::c001`
- `2212.10509::s002::related-work::c000`
- `2305.10601::s010::related-work::c000`
- `2312.10997::s019::c-adaptive-retrieval::c000`
- `2401.15884::s000::abstract::c000`
- `2401.15884::s006::overview-of-model-inference::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s010::web-search::c000`
- `2401.15884::s015::ablation-study::c000`
- `2401.15884::s020::conclusion-limitation::c000`

**Status:** partial

### cross_012

**Question:** How can a retrieval-quality signal be both used operationally to trigger correction and defined as an evaluation metric?

**Existing mappings:**
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2309.15217::s005::context-relevance::c000`

**Verified mappings:**
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2309.15217::s005::context-relevance::c000`

**Additional candidates:**
- `2401.15884::s016::accuracy-of-the-retrieval-evaluator::c000` (Accuracy of the Retrieval Evaluator): “The quality of the retrieval evaluator significantly determined the performance of the entire system.”
- `2401.15884::s011::experiments::c000` (Experiments): “The difference lies in that our motivation is to improve the retrieval quality by correcting the retrieval results that the system judges to be of low quality.”
- `2312.10997::s028::c-hybrid-approaches::c000` (C. Hybrid Approaches): “For example, CRAG [67] trains a lightweight retrieval evaluator to assess the overall quality of the retrieved documents for a query and triggers different knowledge retrieval actions based on confidence levels.”
- `2404.10981::s020::retrieval-based-aspect::c000` (Retrieval-based Aspect): “Another important consideration is Context Relevance, which assesses the alignment of retrieved documents with the specific query”
- `2401.15884::s015::ablation-study::c000` (Ablation Study): “Specifically, when the action Correct or Incorrect was removed, it was merged with Ambiguous”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2309.15217::s005::context-relevance::c000`
- `2312.10997::s028::c-hybrid-approaches::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s011::experiments::c000`
- `2401.15884::s015::ablation-study::c000`
- `2401.15884::s016::accuracy-of-the-retrieval-evaluator::c000`
- `2404.10981::s020::retrieval-based-aspect::c000`

**Status:** quote-checked screen; human semantic confirmation still advised

### cross_013

**Question:** To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?

**Existing mappings:**
- `2401.15884::s009::knowledge-refinement::c000`
- `2401.15884::s010::web-search::c000`
- `2408.08067::s009::retriever-metrics::c000`
- `2408.08067::s010::generator-metrics::c000`
- `2408.08067::s016::suggestions-to-rag-builders::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- `2408.08067::s001::introduction::c000` (Introduction): “Diagnostic Generator Metrics to assess the performance of the generator, diagnosing how well the generator utilizes the retrieved context”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.15884::s009::knowledge-refinement::c000`
- `2401.15884::s010::web-search::c000`
- `2408.08067::s001::introduction::c000`
- `2408.08067::s009::retriever-metrics::c000`
- `2408.08067::s010::generator-metrics::c000`
- `2408.08067::s016::suggestions-to-rag-builders::c000`

**Status:** partial

### cross_014

**Question:** Improving retrieval at query time versus checking retrieved documents afterwards: how do the two strategies differ?

**Existing mappings:**
- `2401.15884::s006::overview-of-model-inference::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2212.10496::s006::hyde::c000`
- `2212.10496::s001::introduction::c000`

**Verified mappings:**
- `2401.15884::s006::overview-of-model-inference::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2212.10496::s006::hyde::c000`
- `2212.10496::s001::introduction::c000`

**Additional candidates:**
- `2401.15884::s000::abstract::c000` (Abstract): “a lightweight retrieval evaluator is designed to assess the overall quality of retrieved documents for a query”
- `2401.15884::s004::related-work::c000` (Related Work): “this study particularly studies the scenarios where the retriever returns inaccurate results.”
- `2404.10981::s008::2-2-3::c000` (2.2.3): “The post-retrieval phase serves to refine the initially retrieved documents to improve the quality of text generation.”
- `2312.10997::s004::b-advanced-rag::c000` (B. Advanced RAG): “While the goal of query optimization is to make the user's original question clearer and more suitable for the retrieval task.”
- `2404.10981::s014::retrieval-strategy::c001` (Retrieval Strategy): “incorporating a retrieval evaluator that assesses the quality of retrieved documents and triggers different actions based on confidence thresholds”
- `2404.10981::s015::re-ranking::c000` (Re-Ranking): “re-ranking methods are employed to reorder these documents, prioritizing those most likely to contribute meaningfully”
- `2104.08663::s004::re-ranking-based::c000` (Re-ranking-based): “Neural re-ranking approaches use the output of a first-stage retrieval system”
- `2404.10981::s016::filtering::c000` (Filtering): “Self-RAG [4] employs a self-reflection mechanism, utilizing special "reflection tokens" generated by the model to evaluate the relevance and quality of retrieved passages”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2104.08663::s004::re-ranking-based::c000`
- `2212.10496::s001::introduction::c000`
- `2212.10496::s006::hyde::c000`
- `2312.10997::s004::b-advanced-rag::c000`
- `2401.15884::s000::abstract::c000`
- `2401.15884::s004::related-work::c000`
- `2401.15884::s006::overview-of-model-inference::c000`
- `2401.15884::s007::retrieval-evaluator::c000`
- `2404.10981::s008::2-2-3::c000`
- `2404.10981::s014::retrieval-strategy::c001`
- `2404.10981::s015::re-ranking::c000`
- `2404.10981::s016::filtering::c000`

**Status:** quote-checked screen; human semantic confirmation still advised

### cross_015

**Question:** Escalating to a costlier resource when a cheap one seems inadequate appears in both RAG and LLM serving. How do the two escalation policies compare?

**Existing mappings:**
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s010::web-search::c000`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c001`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c002`
- `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000`

**Verified mappings:**
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c002`

**Additional candidates:**
- None established by available exact-quote checkpoint

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2305.05176::s004::how-to-use-llms-affordably-and-accurately::c000`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c000`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c001`
- `2305.05176::s005::llm-cascade-reduces-cost-and-improves-accuracy::c002`
- `2401.15884::s008::action-trigger::c000`
- `2401.15884::s010::web-search::c000`

**Status:** partial

### cross_016

**Question:** Two methods use LLM-generated summaries to answer questions needing whole-document understanding; one clusters chunks into a tree, the other builds an entity graph with communities. How do they differ?

**Existing mappings:**
- `2401.18059::s003::methods::c000`
- `2401.18059::s001::introduction::c000`
- `2404.16130::s011::knowledge-graph-graph-communities::c000`
- `2404.16130::s012::graph-communities-community-summaries::c000`
- `2404.16130::s013::community-summaries-community-answers-global-answer::c000`

**Verified mappings:**
- `2401.18059::s003::methods::c000`
- `2401.18059::s001::introduction::c000`

**Additional candidates:**
- `2401.18059::s000::abstract::c000` (Abstract): “We introduce the novel approach of recursively embedding, clustering, and summarizing chunks of text, constructing a tree with differing levels of summarization from the bottom up.”
- `2404.16130::s001::introduction::c000` (Introduction): “Next, it partitions the graph into a hierarchy of communities of closely related entities, before using an LLM to generate community-level summaries.”
- `2404.16130::s000::abstract::c000` (Abstract): “then to pregenerate community summaries for all groups of closely related entities.”
- `2404.16130::s006::indexing-time-query-time-pipeline-stage::c000` (Indexing Time Query Time Pipeline Stage): “Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements”
- `2404.16130::s010::entities-relationships-knowledge-graph::c000` (Entities & Relationships → Knowledge Graph): “GraphRAG is generally resilient to duplicate entities since duplicates are typically clustered together for summarization in subsequent steps.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.18059::s000::abstract::c000`
- `2401.18059::s001::introduction::c000`
- `2401.18059::s003::methods::c000`
- `2404.16130::s000::abstract::c000`
- `2404.16130::s001::introduction::c000`
- `2404.16130::s006::indexing-time-query-time-pipeline-stage::c000`
- `2404.16130::s010::entities-relationships-knowledge-graph::c000`
- `2404.16130::s011::knowledge-graph-graph-communities::c000`
- `2404.16130::s012::graph-communities-community-summaries::c000`
- `2404.16130::s013::community-summaries-community-answers-global-answer::c000`

**Status:** partial

### cross_017

**Question:** Tree of summaries versus knowledge graph with Personalized PageRank: how do they integrate knowledge across passages?

**Existing mappings:**
- `2401.18059::s003::methods::c000`
- `2405.14831::s004::overview::c000`
- `2405.14831::s005::detailed-methodology::c000`

**Verified mappings:**
- `2401.18059::s003::methods::c000`

**Additional candidates:**
- `2401.18059::s001::introduction::c000` (INTRODUCTION): “our system, RAPTOR, clusters chunks of text, generates text summaries of those clusters, and then repeats, generating a tree from the bottom up.”
- `2401.18059::s007::contribution-of-the-tree-structure::c000` (CONTRIBUTION OF THE TREE STRUCTURE): “By providing both the original text and higher-level summaries for retrieval, RAPTOR can effectively handle a wider range of questions”
- `2401.18059::s000::abstract::c000` (Abstract): “We introduce the novel approach of recursively embedding, clustering, and summarizing chunks of text, constructing a tree with differing levels of summarization from the bottom up.”
- `2405.14831::s000::abstract::c000` (Abstract): “HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank algorithm to mimic the different roles of neocortex and hippocampus in human memory.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2401.18059::s000::abstract::c000`
- `2401.18059::s001::introduction::c000`
- `2401.18059::s003::methods::c000`
- `2401.18059::s007::contribution-of-the-tree-structure::c000`
- `2405.14831::s000::abstract::c000`
- `2405.14831::s004::overview::c000`
- `2405.14831::s005::detailed-methodology::c000`

**Status:** partial

### cross_018

**Question:** Extending effective context of an LLM with an external structure: how does retrieving from a summary tree compare with a cached key-value memory?

**Existing mappings:**
- `2401.18059::s003::methods::c000`
- `2401.18059::s003::methods::c001`
- `2306.07174::s005::memory-retrieval-and-fusion::c000`
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`

**Verified mappings:**
- `2306.07174::s005::memory-retrieval-and-fusion::c000`

**Additional candidates:**
- `2306.07174::s011::conclusion::c000` (Conclusion): “The designed decoupled memory module can cache attention key and value pairs of past inputs for future retrieval and fusion.”
- `2306.07174::s000::abstract::c000` (Abstract): “We design a novel decoupled network architecture with the original backbone LLM frozen as a memory encoder and an adaptive residual side-network as a memory retriever and reader.”
- `2306.07174::s001::introduction::c000` (Introduction): “the attention key and value vectors of m-th layer are cached into the long-term memory bank.”
- `2306.07174::s002::methods::c000` (Methods): “we propose to augment the frozen backbone LLM with a decoupled memory module.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2306.07174::s000::abstract::c000`
- `2306.07174::s001::introduction::c000`
- `2306.07174::s002::methods::c000`
- `2306.07174::s003::language-models-augmented-with-long-term-memory::c000`
- `2306.07174::s005::memory-retrieval-and-fusion::c000`
- `2306.07174::s011::conclusion::c000`
- `2401.18059::s003::methods::c000`
- `2401.18059::s003::methods::c001`

**Status:** partial

### cross_019

**Question:** Searching every node of a multi-layer summary index quickly requires which kind of index?

**Existing mappings:**
- `2401.18059::s003::methods::c001`
- `1603.09320::s000::abstract::c000`
- `1603.09320::s004::motivation::c000`
- `1603.09320::s006::algorithm-description::c000`

**Verified mappings:**
- `1603.09320::s006::algorithm-description::c000`

**Additional candidates:**
- `2401.18059::s014::b-1-methodology::c000` (B.1 METHODOLOGY): “The collapsed tree approach was applied for retrieval in both models.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `1603.09320::s000::abstract::c000`
- `1603.09320::s004::motivation::c000`
- `1603.09320::s006::algorithm-description::c000`
- `2401.18059::s003::methods::c001`
- `2401.18059::s014::b-1-methodology::c000`

**Status:** partial

### cross_020

**Question:** Which design choices (chunk granularity and index structure) in RAG does a survey frame, and where does a tree index fit?

**Existing mappings:**
- `2401.18059::s001::introduction::c000`
- `2401.18059::s003::methods::c000`
- `2312.10997::s009::b-indexing-optimization::c000`
- `2312.10997::s008::a-retrieval-source::c001`

**Verified mappings:**
- `2401.18059::s001::introduction::c000`
- `2312.10997::s008::a-retrieval-source::c001`

**Additional candidates:**
- `2404.16130::s002::background-2-1-rag-approaches-and-systems::c000` (Background 2.1 RAG Approaches and Systems): “In particular, GraphRAG is similar to other approaches that use hierarchical indexing to create summaries”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2312.10997::s008::a-retrieval-source::c001`
- `2312.10997::s009::b-indexing-optimization::c000`
- `2401.18059::s001::introduction::c000`
- `2401.18059::s003::methods::c000`
- `2404.16130::s002::background-2-1-rag-approaches-and-systems::c000`

**Status:** partial

### cross_021

**Question:** How do single-vector dense retrieval and learned sparse expansion differ in representation and index?

**Existing mappings:**
- `2004.04906::s004::overview::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s000::abstract::c000`
- `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`
- `2107.05720::s001::introduction::c000`
- `2107.05720::s000::abstract::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- `2402.03216::s005::hybrid-retrieval::c000` (Hybrid Retrieval): “Based on the estimation term weights, the relevance score between query and passage is computed by the joint importance of the co-existed terms (denoted as q ∩ p) within the query and passage: s lex ← t∈q∩p (w qt * w pt ).”
- `2107.05720::s002::related-works::c000` (RELATED WORKS): “Based on BERT, DeepCT [4][5][6] focused on learning contextualized term weights in the full vocabulary space -akin to BOW term weights.”
- `2104.08663::s003::neural-retrieval::c000` (Neural Retrieval): “Similarly, SPARTA [79] learned token-level contextualized representations with BERT and converted the document into an efficient inverse index.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s004::overview::c000`
- `2104.08663::s003::neural-retrieval::c000`
- `2107.05720::s000::abstract::c000`
- `2107.05720::s001::introduction::c000`
- `2107.05720::s002::related-works::c000`
- `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`
- `2402.03216::s005::hybrid-retrieval::c000`

**Status:** partial

### cross_022

**Question:** How did negative sampling for dense retrievers evolve from in-batch plus BM25 negatives to global negatives mined from the model itself?

**Existing mappings:**
- `2004.04906::s005::training::c000`
- `2004.04906::s014::in-batch-negative-training::c000`
- `2004.04906::s012::ablation-study-on-model-training::c000`
- `2007.00808::s001::introduction::c000`
- `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`
- `2007.00808::s000::abstract::c000`

**Verified mappings:**
- `2004.04906::s005::training::c000`
- `2004.04906::s014::in-batch-negative-training::c000`
- `2007.00808::s000::abstract::c000`

**Additional candidates:**
- `2004.04906::s010::experiments-passage-retrieval::c000` (Experiments: Passage Retrieval): “The DPR model used in our main experiments is trained using the in-batch negative setting (Section 3.2) with a batch size of 128 and one additional BM25 negative passage per question.”
- `2007.00808::s012::related-work::c000` (RELATED WORK): “ANCE goes all the way along this trajectory and constructs negatives globally from the entire corpus, using an asynchronously updated ANN index.”
- `2112.01488::s008::supervision::c000` (Supervision): “For each query, a positive d + is human-annotated, and each negative d -is sampled from unannotated BM25-retrieved passages.”
- `2112.09118::s006::building-large-set-of-negative-pairs::c000` (Building large set of negative pairs): “A first solution is to generate the negatives by using the other examples from the same batch: each example in a batch is transformed twice to generate positive pairs, and we generate negatives by using the views from the other examples in the batch.”
- `2303.07678::s004::llm-output::c000` (LLM Output): “The first setting is training DPR (Karpukhin et al., 2020) models initialized from BERT base with BM25 hard negatives only.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s005::training::c000`
- `2004.04906::s010::experiments-passage-retrieval::c000`
- `2004.04906::s012::ablation-study-on-model-training::c000`
- `2004.04906::s014::in-batch-negative-training::c000`
- `2007.00808::s000::abstract::c000`
- `2007.00808::s001::introduction::c000`
- `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`
- `2007.00808::s012::related-work::c000`
- `2112.01488::s008::supervision::c000`
- `2112.09118::s006::building-large-set-of-negative-pairs::c000`
- `2303.07678::s004::llm-output::c000`

**Status:** partial

### cross_023

**Question:** Single-vector versus token-level multi-vector scoring for passage retrieval: how do they differ?

**Existing mappings:**
- `2004.04906::s004::overview::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.12832::s006::late-interaction::c000`
- `2004.12832::s004::architecture::c000`
- `2004.12832::s005::ery-document-encoders::c000`

**Verified mappings:**
- None quote-verified in available checkpoint

**Additional candidates:**
- `2004.04906::s023::b-alternative-similarity-functions-triplet-loss::c000` (B Alternative Similarity Functions & Triplet Loss): “In addition to dot product (DP) and negative loglikelihood based on softmax (NLL), we also experiment with Euclidean distance (L2) and the triplet loss.”
- `2112.01488::s001::introduction::c000` (Introduction): “existing late interaction systems impose an order-of-magnitude larger space footprint than single-vector models”
- `2004.13969::s001::introduction::c000` (Introduction): “query words are mapped into a single vector query representation to search against document vectors.”
- `2402.03216::s009::multi-lingual-retrieval::c000` (Multi-Lingual Retrieval): “We can also observe the additional improvement from multi-vector retrieval, which relies on finegrained interactions between query and passage's embeddings to compute the relevance score.”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s023::b-alternative-similarity-functions-triplet-loss::c000`
- `2004.12832::s004::architecture::c000`
- `2004.12832::s005::ery-document-encoders::c000`
- `2004.12832::s006::late-interaction::c000`
- `2004.13969::s001::introduction::c000`
- `2112.01488::s001::introduction::c000`
- `2402.03216::s009::multi-lingual-retrieval::c000`

**Status:** partial

### cross_024

**Question:** Which library and index handle search over the Wikipedia passage embeddings of a dual-encoder retriever?

**Existing mappings:**
- `2004.04906::s017::run-time-efficiency::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s007::wikipedia-data-pre-processing::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `1702.08734::s000::abstract::c000`
- `1702.08734::s001::introduction::c000`
- `1702.08734::s014::ivfadc-indexing::c000`
- `1702.08734::s015::gpu-implementation::c000`
- `1702.08734::s025::conclusion::c000`

**Verified mappings:**
- `1702.08734::s000::abstract::c000`

**Additional candidates:**
- `2301.12652::s004::document-retrieval::c000` (Document Retrieval): “construct FAISS index (Johnson et al., 2019) over these embeddings”
- `2004.04906::s000::abstract::c000` (Abstract): “where embeddings are learned from a small number of questions and passages by a simple dualencoder framework.”
- `2002.08909::s007::training::c000` (Training): “Thus, we can employ Maximum Inner Product Search (MIPS) algorithms to find the approximate top k documents”
- `2004.12832::s009::end-to-end-top-k-retrieval-with-colbert::c000` (End-to-end Top-k Retrieval with ColBERT): “we can use fast vector-similarity data structures to efficiently conduct this search”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `1702.08734::s000::abstract::c000`
- `1702.08734::s001::introduction::c000`
- `1702.08734::s014::ivfadc-indexing::c000`
- `1702.08734::s015::gpu-implementation::c000`
- `1702.08734::s025::conclusion::c000`
- `2002.08909::s007::training::c000`
- `2004.04906::s000::abstract::c000`
- `2004.04906::s003::dense-passage-retriever-dpr::c000`
- `2004.04906::s004::overview::c000`
- `2004.04906::s007::wikipedia-data-pre-processing::c000`
- `2004.04906::s017::run-time-efficiency::c000`
- `2004.12832::s009::end-to-end-top-k-retrieval-with-colbert::c000`
- `2301.12652::s004::document-retrieval::c000`

**Status:** partial

### cross_025

**Question:** In-domain open-domain QA results show dense retrieval beating BM25, yet a heterogeneous benchmark shows a different picture. What is the difference?

**Existing mappings:**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`
- `2004.04906::s021::conclusion::c000`
- `2104.08663::s001::introduction::c000`
- `2104.08663::s010::results-and-analysis::c000`
- `2104.08663::s010::results-and-analysis::c001`
- `2104.08663::s012::conclusions-and-future-work::c000`

**Verified mappings:**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`
- `2004.04906::s021::conclusion::c000`
- `2104.08663::s010::results-and-analysis::c000`
- `2104.08663::s010::results-and-analysis::c001`
- `2104.08663::s012::conclusions-and-future-work::c000`

**Additional candidates:**
- `2004.04906::s013::sample-efficiency::c000` (Sample efficiency): “a dense passage retriever trained using only 1,000 examples already outperforms BM25.”
- `2104.08663::s000::abstract::c000` (Abstract): “Our results show BM25 is a robust baseline and re-ranking and late-interaction based models on average achieve the best zeroshot performances”

**Invalid mappings:**
- None established

**Recommended final gold set (provisional):**
- `2004.04906::s000::abstract::c000`
- `2004.04906::s001::introduction::c000`
- `2004.04906::s011::main-results::c000`
- `2004.04906::s013::sample-efficiency::c000`
- `2004.04906::s021::conclusion::c000`
- `2104.08663::s000::abstract::c000`
- `2104.08663::s001::introduction::c000`
- `2104.08663::s010::results-and-analysis::c000`
- `2104.08663::s010::results-and-analysis::c001`
- `2104.08663::s012::conclusions-and-future-work::c000`

**Status:** partial

## Files and provenance

- Single dataset: `evals/datasets/golden_single_paper_v3.jsonl`
- Cross dataset: `evals/datasets/golden_cross_paper_v3.jsonl`
- Chunk source: `preprocessing/data/chunks/*_chunks.json`
- Available prior screens: `evals/reports/golden_evidence_audit_sample.json.checkpoint.json` and `evals/reports/golden_cross_paper_v3_evidence_audit.json.checkpoint.json`
- Machine-readable detail: `evals/reports/golden_chunk_mapping_audit_v3_sample25.json`
