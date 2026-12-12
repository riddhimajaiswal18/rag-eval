# Recalled Candidate Chunks for the Low-Recall Queries

Candidate union means the unique chunks returned across the decomposed subqueries’ BM25 and dense lists. **GOLD** marks a chunk in that query’s reviewed `gold_chunk_ids`; all other listed chunks were retrieved but are not golden for that query.

## `cross_003` — 43 unique candidates; 5 golden chunks

Which dense retriever feeds a generator that conditions on Wikipedia passages, and how is that retriever trained?

| Chunk ID | Label |
|---|---|
| `1706.03762::s013::training::c000` | — |
| `2002.08909::s008::implementing-asynchronous-mips-refreshes::c000` | — |
| `2004.04906::s000::abstract::c000` | — |
| `2004.04906::s001::introduction::c000` | — |
| `2004.04906::s003::dense-passage-retriever-dpr::c000` | **GOLD** |
| `2004.04906::s004::overview::c000` | **GOLD** |
| `2004.04906::s007::wikipedia-data-pre-processing::c000` | — |
| `2004.04906::s010::experiments-passage-retrieval::c000` | — |
| `2004.04906::s013::sample-efficiency::c000` | — |
| `2004.04906::s018::experiments-question-answering::c000` | — |
| `2004.04906::s021::conclusion::c000` | — |
| `2005.11401::s000::abstract::c000` | **GOLD** |
| `2005.11401::s001::introduction::c000` | **GOLD** |
| `2005.11401::s003::retriever-dpr::c000` | **GOLD** |
| `2005.11401::s005::training::c000` | — |
| `2009.02252::s019::retrieval-baselines::c000` | — |
| `2112.01488::s008::supervision::c000` | — |
| `2112.04426::s015::retro-fitting-baseline-models::c000` | — |
| `2112.09118::s002::method::c000` | — |
| `2112.09118::s007::experiments::c000` | — |
| `2208.03299::s006::architecture::c000` | — |
| `2208.03299::s007::training-objectives-for-the-retriever::c000` | — |
| `2208.03299::s008::attention-distillation-adist::c000` | — |
| `2208.03299::s013::retrieval-in-natural-language-processing::c000` | — |
| `2210.03629::s004::action-space::c000` | — |
| `2212.09146::s011::role-of-retriever::c000` | — |
| `2212.09146::s018::the-shortcomings-of-retrievers::c000` | — |
| `2212.10496::s008::compared::c000` | — |
| `2212.10509::s014::b-special-handling-of-models-for-iirc::c000` | — |
| `2301.12652::s004::document-retrieval::c000` | — |
| `2301.12652::s009::loss-function::c000` | — |
| `2301.12652::s010::asynchronous-update-of-the-datastore-index::c000` | — |
| `2301.12652::s011::training-setup::c000` | — |
| `2301.12652::s012::replug::c000` | — |
| `2301.12652::s013::replug-lsr::c000` | — |
| `2305.06983::s013::implementation-details::c000` | — |
| `2310.11511::s021::4::c000` | — |
| `2312.10997::s011::d-embedding::c000` | — |
| `2401.15884::s005::task-formulation::c000` | — |
| `2404.10981::s007::retrieval::c000` | — |
| `2404.10981::s023::retriever-and-generator::c000` | — |
| `2405.07437::s012::a-structure-of-rag-system::c000` | — |
| `2408.08067::s009::retriever-metrics::c000` | — |

## `cross_032` — 63 unique candidates; 5 golden chunks

Unsupervised versus supervised training of dense retrievers: how does learning from a masked-LM signal differ from learning from question-passage pairs?

| Chunk ID | Label |
|---|---|
| `1611.09268::s000::abstract::c000` | — |
| `1611.09268::s003::the-ms-marco-dataset::c000` | — |
| `1611.09268::s005::document::c000` | — |
| `1611.09268::s006::field-description::c000` | — |
| `1611.09268::s007::the-passage-ranking-dataset::c000` | — |
| `1611.09268::s008::the-challenges::c000` | — |
| `1910.10683::s003::model::c000` | — |
| `1910.10683::s012::unsupervised-objective::c000` | — |
| `1910.10683::s015::model-structures::c000` | — |
| `1910.10683::s017::language-model::c000` | — |
| `1910.10683::s018::prefix-lm::c000` | — |
| `1910.10683::s020::objectives::c000` | — |
| `1910.10683::s022::unsupervised-objectives::c000` | — |
| `1910.10683::s023::disparate-high-level-approaches::c000` | — |
| `1910.10683::s024::simplifying-the-bert-objective::c000` | — |
| `2002.08909::s000::abstract::c000` | **GOLD** |
| `2002.08909::s001::introduction::c000` | **GOLD** |
| `2002.08909::s002::background::c000` | — |
| `2002.08909::s004::realm-s-generative-process::c000` | — |
| `2002.08909::s009::injecting-inductive-biases-into-pre-training::c000` | **GOLD** |
| `2002.08909::s012::webquestions::c000` | — |
| `2002.08909::s017::analysis::c000` | — |
| `2004.04906::s001::introduction::c000` | **GOLD** |
| `2004.04906::s002::background::c000` | — |
| `2004.04906::s003::dense-passage-retriever-dpr::c000` | — |
| `2004.04906::s005::training::c000` | **GOLD** |
| `2004.04906::s007::wikipedia-data-pre-processing::c000` | — |
| `2004.04906::s009::selection-of-positive-passages::c000` | — |
| `2004.04906::s013::sample-efficiency::c000` | — |
| `2004.04906::s018::experiments-question-answering::c000` | — |
| `2004.04906::s019::end-to-end-qa-system::c000` | — |
| `2004.04906::s020::results::c000` | — |
| `2004.04906::s021::conclusion::c000` | — |
| `2004.04906::s022::a-distant-supervision::c000` | — |
| `2005.11401::s005::training::c000` | — |
| `2007.00808::s002::preliminaries::c000` | — |
| `2007.01282::s000::abstract::c000` | — |
| `2007.01282::s003::method::c000` | — |
| `2007.01282::s006::conclusion::c000` | — |
| `2104.08663::s014::d-2-open-domain-question-answering-qa::c000` | — |
| `2104.08691::s000::abstract::c000` | — |
| `2112.01488::s008::supervision::c000` | — |
| `2112.09118::s000::abstract::c000` | — |
| `2112.09118::s001::introduction::c000` | — |
| `2112.09118::s002::method::c000` | — |
| `2112.09118::s009::baselines::c000` | — |
| `2112.09118::s010::results::c000` | — |
| `2112.09118::s011::multilingual-retrieval::c000` | — |
| `2112.09118::s019::discussion::c000` | — |
| `2208.03299::s007::training-objectives-for-the-retriever::c000` | — |
| `2208.03299::s009::pretext-tasks::c000` | — |
| `2208.03299::s013::retrieval-in-natural-language-processing::c000` | — |
| `2212.03533::s003::ccpairs-a-large-collection-of-text-pair-dataset::c000` | — |
| `2212.09146::s031::c-model-and-task-specific-query-format::c000` | — |
| `2212.10496::s001::introduction::c000` | — |
| `2212.10496::s002::related-works::c000` | — |
| `2212.10496::s003::instructions-following-language-models::c000` | — |
| `2301.12652::s006::replug-lsr-training-the-dense-retriever::c000` | — |
| `2301.12652::s009::loss-function::c000` | — |
| `2303.07678::s004::llm-output::c000` | — |
| `2312.10997::s011::d-embedding::c000` | — |
| `2402.01613::s003::background::c000` | — |
| `2402.01613::s004::masked-language-modeling::c000` | — |

## `cross_108` — 46 unique candidates; 7 golden chunks

Sparse learned retrievers on out-of-domain benchmarks: what do zero-shot evaluations reveal?

| Chunk ID | Label |
|---|---|
| `2004.04906::s000::abstract::c000` | — |
| `2004.04906::s001::introduction::c000` | — |
| `2004.04906::s013::sample-efficiency::c000` | — |
| `2004.04906::s020::results::c000` | — |
| `2004.04906::s021::conclusion::c000` | — |
| `2104.08663::s000::abstract::c000` | **GOLD** |
| `2104.08663::s001::introduction::c000` | **GOLD** |
| `2104.08663::s002::related-work-and-background::c000` | — |
| `2104.08663::s003::neural-retrieval::c000` | — |
| `2104.08663::s005::the-beir-benchmark::c000` | **GOLD** |
| `2104.08663::s010::results-and-analysis::c000` | **GOLD** |
| `2104.08663::s010::results-and-analysis::c001` | **GOLD** |
| `2104.08663::s012::conclusions-and-future-work::c000` | — |
| `2107.05720::s000::abstract::c000` | — |
| `2107.05720::s001::introduction::c000` | **GOLD** |
| `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000` | — |
| `2107.05720::s007::conclusion::c000` | **GOLD** |
| `2112.01488::s005::out-of-domain-evaluation-in-ir::c000` | — |
| `2112.01488::s012::evaluation::c000` | — |
| `2112.09118::s000::abstract::c000` | — |
| `2112.09118::s001::introduction::c000` | — |
| `2112.09118::s009::baselines::c000` | — |
| `2112.09118::s010::results::c001` | — |
| `2201.10005::s009::zero-shot-and-k-nn-classification::c000` | — |
| `2205.13147::s024::h-robustness-experiments::c000` | — |
| `2208.03299::s015::experiments::c000` | — |
| `2208.03299::s024::mmlu-results::c000` | — |
| `2208.03299::s025::performance-vs-parameters::c000` | — |
| `2210.11416::s003::multi-task-instruction-finetuning-1-8k-tasks::c000` | — |
| `2210.11416::s013::finetuning-with-chain-of-thought-annotations::c000` | — |
| `2210.11416::s016::unlocking-zero-shot-reasoning::c000` | — |
| `2210.11416::s025::usability-evaluation-of-open-ended-generation::c000` | — |
| `2210.11416::s036::input-text::c000` | — |
| `2210.11416::s044::c-representational-bias-and-toxicity::c000` | — |
| `2212.03533::s000::abstract::c000` | — |
| `2212.03533::s014::results-on-mteb-benchmark::c000` | — |
| `2212.08073::s030::b-identifying-and-classifying-harmful-conversations::c000` | — |
| `2212.10496::s003::instructions-following-language-models::c000` | — |
| `2212.10496::s005::preliminaries::c000` | — |
| `2301.12652::s014::experiments::c000` | — |
| `2303.07678::s000::abstract::c000` | — |
| `2303.07678::s006::main-results::c000` | — |
| `2310.11511::s011::tasks-and-datasets::c000` | — |
| `2312.10997::s011::d-embedding::c000` | — |
| `2401.18059::s016::h-narrativeqa-evaluation-script::c000` | — |
| `2404.10981::s023::retriever-and-generator::c000` | — |

## `cross_006` — 52 unique candidates; 4 golden chunks

Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?

| Chunk ID | Label |
|---|---|
| `2005.11401::s002::rag-sequence-model::c000` | — |
| `2005.11401::s006::decoding::c000` | — |
| `2309.15217::s008::conclusions::c000` | — |
| `2310.11511::s001::introduction::c000` | **GOLD** |
| `2310.11511::s002::related-work::c000` | — |
| `2310.11511::s003::concurrent-rag-work::c000` | — |
| `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000` | **GOLD** |
| `2310.11511::s005::problem-formalization-and-overview::c000` | — |
| `2310.11511::s009::training-the-generator-model::c000` | — |
| `2310.11511::s010::self-rag-inference::c000` | — |
| `2312.10997::s005::c-modular-rag::c000` | — |
| `2312.10997::s017::a-iterative-retrieval::c000` | — |
| `2312.10997::s019::c-adaptive-retrieval::c000` | — |
| `2312.10997::s022::b-evaluation-target::c000` | — |
| `2312.10997::s023::c-evaluation-aspects::c000` | — |
| `2312.10997::s024::d-evaluation-benchmarks-and-tools::c000` | — |
| `2312.10997::s028::c-hybrid-approaches::c000` | — |
| `2401.15884::s000::abstract::c000` | — |
| `2401.15884::s003::generator::c000` | — |
| `2401.15884::s006::overview-of-model-inference::c000` | — |
| `2401.15884::s007::retrieval-evaluator::c000` | **GOLD** |
| `2401.15884::s008::action-trigger::c000` | **GOLD** |
| `2401.15884::s014::results::c000` | — |
| `2401.15884::s015::ablation-study::c000` | — |
| `2401.15884::s017::robustness-to-retrieval-performance::c000` | — |
| `2401.15884::s020::conclusion-limitation::c000` | — |
| `2404.10981::s002::rag-framework::c000` | — |
| `2404.10981::s005::rag-paradigm::c000` | — |
| `2404.10981::s014::retrieval-strategy::c000` | — |
| `2404.10981::s019::evaluation-in-rag::c000` | — |
| `2404.16130::s025::limitations-of-evaluation-approach::c000` | — |
| `2405.07437::s001::introduction::c000` | — |
| `2405.07437::s004::a-unified-evaluation-process-of-rag-auepora::c001` | — |
| `2405.07437::s009::generation-metrics::c000` | — |
| `2408.08067::s000::abstract::c000` | — |
| `2408.08067::s001::introduction::c000` | — |
| `2408.08067::s003::evaluation-of-rag::c000` | — |
| `2408.08067::s004::ragchecker-framework::c000` | — |
| `2408.08067::s006::fine-grained-evaluation-with-claim-entailment::c000` | — |
| `2408.08067::s007::ragchecker-metrics::c000` | — |
| `2408.08067::s010::generator-metrics::c000` | — |
| `2408.08067::s017::conclusion::c000` | — |
| `2504.14891::s001::introduction::c000` | — |
| `2504.14891::s004::related-surveys::c000` | — |
| `2504.14891::s005::internal-evaluation::c000` | — |
| `2504.14891::s006::evaluation-target::c000` | — |
| `2504.14891::s007::conventional-evaluation-methods::c000` | — |
| `2504.14891::s015::llm-output-based-methods::c000` | — |
| `2504.14891::s017::external-evaluation::c000` | — |
| `2504.14891::s018::safety-evaluation::c000` | — |
| `2504.14891::s022::challenges-and-future-directions::c000` | — |
| `2504.14891::s023::conclusion::c000` | — |
