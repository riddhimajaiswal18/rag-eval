# Held-Out Test-30 Chunk Relevance & Mapping Audit (`recursive_grobid` 633/75)

## Overview & Experimental Protocol

- **Purpose:** Frozen held-out evaluation benchmark (`n = 30`: `15` single-paper + `15` cross-paper) drawn from the 333 untouched, answerable, reviewed `golden_*_v3.jsonl` queries after excluding all **64** previously touched queries (all 44 **Verified Dev-44 / QC44** queries, the 6 pruned 50-query audit items, all visual-only/visual-focused items, and all historical `audit_golden_evidence` / `debugging` queries).
- **Deterministic Stratified Sample:** `seed = 20261221` — Single-paper: `8 conceptual` + `7 focused` across 15 distinct papers; Cross-paper: `8 combine` + `5 compare` + `1 contrast` + `1 trace`.
- **Target Corpus:** `preprocessing/data/chunks_grobid_633_recursive/` (`633`-token budget, `75`-token overlap, tag-aware recursive GROBID chunking with `<div type="annex">` recovery).
- **Blind Ground-Truth Protocol:** Annotated purely by inspecting query text, gold answers, v3 (`1900/100`) -> `633/75` 4-gram overlap mappings, and full target-paper `633/75` chunk TOCs/texts. **Zero live Qdrant retrieval scores or `(alpha, k)` RRF outputs were inspected during construction.**

## Aggregate Audit Summary

| Metric | Count / Value |
| --- | --- |
| Sampled untouched queries (`single` / `cross`) | `30` (`15` / `15`) |
| Original `v3` (`1900/100`) baseline `gold_chunk_ids` | `132` |
| `633/75` chunks mapped from `v3` gold (`>=12%` 4-gram coverage) | `239` |
| **Kept** as relevant `gold_chunk_ids` from `v3`-mapped candidates | `124` |
| **Demoted** from `v3`-mapped gold to `supporting_chunk_ids` | `50` |
| **Pruned** irrelevant split halves / overlap spillovers from `v3`-mapped gold | `65` |
| **Added (Promoted)** from `v3` `supporting_chunk_ids` into `gold_chunk_ids` | `16` |
| **Added (Newly Discovered)** unmapped `633/75` chunks across target papers | `13` |
| **Final `633/75` `gold_chunk_ids` total** (`mean` overall / single / cross) | **`153`** (`5.10` / `3.73` / `6.47`) |
| Final `633/75` `supporting_chunk_ids` total | `79` |
| Queries where >=1 `v3`-mapped chunk was pruned or demoted | `26 / 30` |
| Queries where >=1 additional relevant `633/75` chunk was added | `20 / 30` |
| Verbatim `exact_quote` verification against `chunks_grobid_633_recursive` | `100% (all final gold chunks verified character-for-character)` |

## Per-Query Overview Table

| # | Query ID | Split / Stratum | Papers | v3 Gold (1900) | Mapped 633 | Kept | Demoted / Pruned | Added (Supp / New) | Final Gold (633) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `single_036` | single_paper (`conceptual`) | `2402.01613` | 2 | 3 | 2 | 0D / 1P | +0S / +0N | **2** |
| 2 | `single_037` | single_paper (`focused`) | `2402.03216` | 3 | 6 | 3 | 2D / 1P | +0S / +0N | **3** |
| 3 | `single_043` | single_paper (`focused`) | `2107.05720` | 2 | 5 | 4 | 1D / 0P | +0S / +0N | **4** |
| 4 | `single_052` | single_paper (`conceptual`) | `2212.10496` | 3 | 7 | 2 | 2D / 3P | +2S / +0N | **4** |
| 5 | `single_073` | single_paper (`focused`) | `2401.00396` | 4 | 3 | 3 | 0D / 0P | +1S / +0N | **4** |
| 6 | `single_084` | single_paper (`conceptual`) | `2312.10997` | 1 | 1 | 1 | 0D / 0P | +1S / +0N | **2** |
| 7 | `single_086` | single_paper (`conceptual`) | `2104.08663` | 3 | 6 | 2 | 3D / 1P | +1S / +1N | **4** |
| 8 | `single_090` | single_paper (`conceptual`) | `1809.09600` | 3 | 5 | 3 | 1D / 1P | +1S / +0N | **4** |
| 9 | `single_091` | single_paper (`focused`) | `2009.02252` | 4 | 7 | 5 | 0D / 2P | +0S / +0N | **5** |
| 10 | `single_095` | single_paper (`focused`) | `1702.08734` | 3 | 4 | 2 | 1D / 1P | +2S / +0N | **4** |
| 11 | `single_100` | single_paper (`conceptual`) | `2210.10634` | 3 | 9 | 5 | 1D / 3P | +0S / +0N | **5** |
| 12 | `single_103` | single_paper (`focused`) | `1706.03762` | 1 | 1 | 1 | 0D / 0P | +0S / +0N | **1** |
| 13 | `single_116` | single_paper (`conceptual`) | `2212.08073` | 3 | 4 | 3 | 1D / 0P | +0S / +1N | **4** |
| 14 | `single_124` | single_paper (`conceptual`) | `2205.14135` | 3 | 7 | 5 | 1D / 1P | +0S / +0N | **5** |
| 15 | `single_127` | single_paper (`focused`) | `2405.14831` | 2 | 4 | 4 | 0D / 0P | +1S / +0N | **5** |
| 16 | `cross_038` | cross_paper (`combine`) | `2212.09146`, `2210.11416` | 6 | 10 | 7 | 1D / 2P | +0S / +0N | **7** |
| 17 | `cross_049` | cross_paper (`combine`) | `2208.03299`, `2009.02252` | 6 | 9 | 5 | 2D / 2P | +2S / +0N | **7** |
| 18 | `cross_065` | cross_paper (`combine`) | `2112.01488`, `2402.03216` | 6 | 6 | 3 | 3D / 0P | +2S / +0N | **5** |
| 19 | `cross_070` | cross_paper (`trace`) | `1908.10084`, `2201.10005` | 5 | 5 | 3 | 2D / 0P | +0S / +1N | **4** |
| 20 | `cross_074` | cross_paper (`combine`) | `2205.13147`, `1702.08734` | 8 | 17 | 6 | 5D / 6P | +0S / +1N | **7** |
| 21 | `cross_112` | cross_paper (`compare`) | `2004.13969`, `2107.05720` | 7 | 12 | 6 | 3D / 3P | +0S / +1N | **7** |
| 22 | `cross_118` | cross_paper (`compare`) | `2007.00808`, `2112.09118` | 6 | 10 | 6 | 3D / 1P | +1S / +0N | **7** |
| 23 | `cross_130` | cross_paper (`combine`) | `2212.10496`, `2104.08663` | 8 | 11 | 7 | 3D / 1P | +0S / +0N | **7** |
| 24 | `cross_160` | cross_paper (`combine`) | `2403.14403`, `2305.06983` | 5 | 9 | 5 | 1D / 3P | +0S / +1N | **6** |
| 25 | `cross_169` | cross_paper (`contrast`) | `2301.12652`, `2104.08691` | 6 | 10 | 4 | 3D / 3P | +1S / +1N | **6** |
| 26 | `cross_206` | cross_paper (`combine`) | `2312.10997`, `2005.11401` | 6 | 8 | 4 | 3D / 1P | +0S / +0N | **4** |
| 27 | `cross_221` | cross_paper (`combine`) | `1809.09600`, `2405.14831` | 5 | 7 | 4 | 2D / 1P | +1S / +1N | **6** |
| 28 | `cross_278` | cross_paper (`compare`) | `2305.10601`, `2310.11511` | 6 | 12 | 5 | 4D / 3P | +0S / +1N | **6** |
| 29 | `cross_284` | cross_paper (`compare`) | `2205.10625`, `2201.11903` | 6 | 33 | 8 | 1D / 24P | +0S / +2N | **10** |
| 30 | `cross_287` | cross_paper (`compare`) | `2212.08073`, `2311.09476` | 6 | 8 | 6 | 1D / 1P | +0S / +2N | **8** |

## Detailed Per-Query Audit Findings

### 1. `single_036` (single_paper — `conceptual`)
- **Query:** What does 'reproducible' mean for this embedding model?
- **Target Paper(s):** `2402.01613`
- **Original v3 Gold Chunks (`1900/100`):** `2402.01613::s000::abstract::c000`, `2402.01613::s001::introduction::c000`
- **Audit Rationale:** Kept `abstract::c000` and `1-introduction::c001` (which explicitly defines reproducibility via open weights, full training data, and training code for end-to-end replication). Pruned `1-introduction::c000` (context-length background split half) and added `2-related-work::c000` as supporting context contrasting closed training data/code in prior models.
- **Final `633/75` Gold Chunks (2):** `2402.01613::s000::abstract::c000`, `2402.01613::s001::1-introduction::c001`
- **Final `633/75` Supporting Chunks (1):** `2402.01613::s002::2-related-work::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2402.01613::s001::1-introduction::c000` (`pruned_irrelevant_split`, 487 tok): First split half of 1. Introduction discusses sequence-length limits in prior models (E5, GTE, Jina, E5-Mistral) and never defines Nomic Embed's reproducibility claim.
- **Verified Verbatim Evidence Quotes:**
  - `2402.01613::s000::abstract::c000` — *States that Nomic Embed is open-source, open-data, and open-weights with full training code and data released for reproducibility.*
    > "We release the training code and model weights under an Apache 2.0 license. In contrast with other open-source models, we release the full curated training data and code that allows for full replication of nomic-embed-text-v1."
  - `2402.01613::s001::1-introduction::c001` — *Defines reproducible and auditable open-access release as providing model weights, full training data, and training code for end-to-end independent replication.*
    > "Further, we are the first to release all training artifacts needed to train a high-performing text embedding model. We release the model weights, training code, and training data to enable end-to-end auditability and replication of the model"

### 2. `single_037` (single_paper — `focused`)
- **Query:** Which three retrieval functionalities does the multi-lingual embedding model unify?
- **Target Paper(s):** `2402.03216`
- **Original v3 Gold Chunks (`1900/100`):** `2402.03216::s000::abstract::c000`, `2402.03216::s001::introduction::c000`, `2402.03216::s005::hybrid-retrieval::c000`
- **Audit Rationale:** Kept `abstract::c000`, `1-introduction::c000`, and `3-2-hybrid-retrieval::c000`, each of which directly specifies the three unified retrieval functionalities (dense, sparse/lexical, multi-vector) and/or 100+ language and 8,192-token scope. Pruned `1-introduction::c002` and demoted `1-introduction::c001` and `3-2-hybrid-retrieval::c001` to supporting.
- **Final `633/75` Gold Chunks (3):** `2402.03216::s000::abstract::c000`, `2402.03216::s001::1-introduction::c000`, `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c000`
- **Final `633/75` Supporting Chunks (3):** `2402.03216::s001::1-introduction::c001`, `2402.03216::s003::3-m3-embedding::c000`, `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2402.03216::s001::1-introduction::c001` (`demoted_to_supporting`, 511 tok): Focuses on self-knowledge distillation training mechanics rather than defining the three retrieval functionalities (demoted to supporting).
  - `2402.03216::s001::1-introduction::c002` (`pruned_irrelevant_split`, 192 tok): High-level contribution bullet list that does not name all three unified retrieval modes.
  - `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c001` (`demoted_to_supporting`, 202 tok): Short continuation equation combining candidate scores with weights w1, w2, w3 (demoted to supporting).
- **Verified Verbatim Evidence Quotes:**
  - `2402.03216::s000::abstract::c000` — *Summarizes M3-Embedding's unification of dense, multi-vector, and sparse retrieval across 100+ languages and inputs up to 8,192 tokens.*
    > "It can simultaneously accomplish the three common retrieval functionalities: dense retrieval, multi-vector retrieval, and sparse retrieval. Besides, it is also capable of processing inputs of different granularities, spanning from short sentences to long documents of up to 8,192 tokens."
  - `2402.03216::s001::1-introduction::c000` — *Defines Multi-Functionality (dense, lexical/sparse, and multi-vector retrieval simultaneously), Multi-Linguality (100+ languages), and Multi-Granularity (up to 8,192 tokens).*
    > "Besides, the embedding model can also be applied to other IR tasks, such as multi-vector retrieval where the fine-grained relevance between query and document is computed based on the interaction score of multiple embeddings (Khattab and Zaharia, 2020), and sparse or lexical retrieval where the importance of each term is estimated by its output embedding (Gao et al., 2021a;Lin and Ma, 2021;Dai and Callan, 2020)."
  - `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c000` — *Formally specifies dense retrieval via normalized `[CLS]`, lexical retrieval via ReLU-projected token weights, and multi-vector retrieval via late-interaction fine-grained matching.*
    > "M3-Embedding unifies the common retrieval functionalities of the embedding model, i.e. dense retrieval, lexical (sparse) retrieval, and multi-vector retrieval."

### 3. `single_043` (single_paper — `focused`)
- **Query:** How does the sparse model derive its term weights and expansion, and how is sparsity enforced?
- **Target Paper(s):** `2107.05720`
- **Original v3 Gold Chunks (`1900/100`):** `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`, `2107.05720::s004::sparterm::c000`
- **Audit Rationale:** Kept `s003::c000` (MLM vocabulary logit projection) and all three `3.2 SPLADE` chunks (`s004::c000`, `c001`, `c002`) covering `log(1 + ReLU(w_ij))` term weighting/expansion and `l_1` / `l_FLOPS` sparsity regularization. Demoted `s003::c001` (SparTerm's binary gate baseline) to supporting.
- **Final `633/75` Gold Chunks (4):** `2107.05720::s003::3-sparse-lexical-representations-for-first-stage-ranking::c000`, `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c000`, `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c001`, `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c002`
- **Final `633/75` Supporting Chunks (2):** `2107.05720::s000::abstract::c000`, `2107.05720::s003::3-sparse-lexical-representations-for-first-stage-ranking::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2107.05720::s003::3-sparse-lexical-representations-for-first-stage-ranking::c001` (`demoted_to_supporting`, 511 tok): Describes SparTerm's suboptimal binary lexical gating g_j that SPLADE drops (demoted to supporting).
- **Verified Verbatim Evidence Quotes:**
  - `2107.05720::s003::3-sparse-lexical-representations-for-first-stage-ranking::c000` — *Defines predicting token-level importance weights w_ij over the full BERT WordPiece vocabulary (|V| = 30522) using the Masked Language Model transformation.*
    > "3 SPARSE LEXICAL REPRESENTATIONS FOR FIRST-STAGE RANKING > 3.1 SparTerm  SparTerm predicts term importance -in BERT WordPiece vocabulary (| | = 30522) -based on the logits of the Masked Language Model (MLM) layer."
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c000` — *Introduces SPLADE's log-saturated ReLU pooling over the sequence to obtain vocabulary-wide term expansion and importance weights.*
    > "𝑤 𝑗 = ∑︁ 𝑖 ∈𝑡 log 1 + ReLU(𝑤 𝑖 𝑗 )(4)  While it is intuitive that using a log-saturation prevents some terms from dominating -drawing a parallel with axiomatic approaches in IR and log(tf) models [9] -the implied sparsity can seem surprising at first, but, according to our experiments, it obtains better experimental results and allows already to obtain sparse solutions without any regularization."
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c001` — *Explains enforcing sparsity and balanced index postings via the FLOPS continuous relaxation regularizer alongside contrastive ranking loss.*
    > "To obtain a well-balanced index, Paria et al. [20] introduce the FLOPS regularizer, a smooth relaxation of the average number of floating-point operations necessary to compute the score of a document, and hence directly related to the retrieval time."
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c002` — *Defines the overall joint ranking + sparse regularization objective L = L_rank-IBN + lambda_q L_reg^q + lambda_d L_reg^d where L_reg is either l_1 or l_FLOPS.*
    > "L = L 𝑟𝑎𝑛𝑘-𝐼 𝐵𝑁 + 𝜆 𝑞 L 𝑞 reg + 𝜆 𝑑 L 𝑑 reg (6) where L reg is a sparse regularization (ℓ 1 or ℓ FLOPS ). We use two distinct regularization weights ( and ) for queries and documents -allowing to put more pressure on the sparsity for queries, which is critical for fast retrieval."

### 4. `single_052` (single_paper — `conceptual`)
- **Query:** How can zero-shot dense retrieval work without any relevance labels?
- **Target Paper(s):** `2212.10496`
- **Original v3 Gold Chunks (`1900/100`):** `2212.10496::s000::abstract::c000`, `2212.10496::s001::introduction::c000`, `2212.10496::s005::preliminaries::c000`
- **Audit Rationale:** Kept `abstract::c000` and `1-introduction::c002`, and promoted `3-methodology-3-2-hyde::c000` and `c001` from v3 supporting to primary gold because v3's baseline `s004::methodology` chunk had merged 3.1 Preliminaries with 3.2 HyDE whereas `recursive_grobid` split 3.1 (`s004`) cleanly from 3.2 (`s005`). Pruned non-mechanism intro/related-work split halves and demoted `s004::3-methodology::c000` (Preliminaries only) to supporting.
- **Final `633/75` Gold Chunks (4):** `2212.10496::s000::abstract::c000`, `2212.10496::s001::1-introduction::c002`, `2212.10496::s005::3-methodology-3-2-hyde::c000`, `2212.10496::s005::3-methodology-3-2-hyde::c001`
- **Final `633/75` Supporting Chunks (2):** `2212.10496::s001::1-introduction::c001`, `2212.10496::s004::3-methodology::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2212.10496::s001::1-introduction::c000` (`pruned_irrelevant_split`, 370 tok): General MS-MARCO supervised dense retrieval background before zero-shot or HyDE is introduced.
  - `2212.10496::s001::1-introduction::c001` (`demoted_to_supporting`, 556 tok): Motivates zero-shot difficulty and introduces foundation models right before the HyDE mechanism (demoted to supporting).
  - `2212.10496::s001::1-introduction::c003` (`pruned_irrelevant_split`, 179 tok): Downstream benchmark summary paragraph rather than explaining how HyDE performs zero-shot retrieval.
  - `2212.10496::s002::2-related-works::c000` (`pruned_irrelevant_split`, 288 tok): Overlap spillover into Related Works on supervised dense retrieval.
  - `2212.10496::s004::3-methodology::c000` (`demoted_to_supporting`, 316 tok): Section 3.1 Preliminaries only defines standard inner-product retrieval and why zero-shot g(q)/f(d) is difficult, stopping right before Section 3.2 HyDE (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2212.10496::s005::3-methodology-3-2-hyde::c000` (`promoted_from_v3_supporting`, 627 tok, section `3 Methodology > 3.2 HyDE`)
  - `2212.10496::s005::3-methodology-3-2-hyde::c001` (`promoted_from_v3_supporting`, 202 tok, section `3 Methodology > 3.2 HyDE`)
- **Verified Verbatim Evidence Quotes:**
  - `2212.10496::s000::abstract::c000` — *Describes HyDE's two-step zero-shot pipeline: instruction-following LM generates a hypothetical document, and an unsupervised contrastive encoder embeds it to retrieve similar real documents without relevance labels.*
    > "Instead, we propose to pivot through Hypothetical Document Embeddings (HyDE). Given a query, HyDE first zero-shot instructs an instruction-following language model (e.g."
  - `2212.10496::s001::1-introduction::c002` — *Explains decomposing dense retrieval into generative hypothetical document creation and unsupervised document-document similarity where the encoder acts as a lossy bottleneck filtering hallucinated details.*
    > "In the second step, we use an unsupervised contrastive encoder to encode this document into an embedding vector. Here, we expect the encoder's dense bottleneck to serve a lossy compressor, where the extra (hallucinated) details are filtered out from the embedding."
  - `2212.10496::s005::3-methodology-3-2-hyde::c000` — *Formally defines HyDE offloading query-document relevance modeling from standard supervised retrievers onto an NLG model while using only a document-space unsupervised contrastive encoder.*
    > "This function is also denoted as f for simplicity. This unsupervised contrastive encoder will be shared by all incoming document corpus."
  - `2212.10496::s005::3-methodology-3-2-hyde::c001` — *Explains grounding the generated hypothetical pattern to the actual corpus via the contrastive encoder's inner-product search without any human relevance judgments.*
    > "Here the encoder function f serves as a lossy compressor that outputs dense vectors, where the extra details are filtered and left out from the vector. It further grounds the hypothetical vector to the actual corpus and the real documents."

### 5. `single_073` (single_paper — `focused`)
- **Query:** What does the hallucination corpus contain and how are hallucinations categorized?
- **Target Paper(s):** `2401.00396`
- **Original v3 Gold Chunks (`1900/100`):** `2401.00396::s000::abstract::c000`, `2401.00396::s006::hallucination-taxonomy::c000`, `2401.00396::s007::evident-introduction-of-baseless-information::c000`, `2401.00396::s008::subtle-introduction-of-baseless-information::c000`
- **Audit Rationale:** Kept all three mapped v3 gold chunks (`abstract::c000`, `s005::c000`, `s006::c000`) and promoted `4-1-basic-statistics::c000` (`s012::c000`) from v3 supporting to primary gold because it explicitly enumerates the three benchmark tasks (QA, data-to-text writing, news summarization) that are omitted from the abstract.
- **Final `633/75` Gold Chunks (4):** `2401.00396::s000::abstract::c000`, `2401.00396::s012::4-hallucination-benchmark-analysis-4-1-basic-statistics::c000`, `2401.00396::s005::3-construction-process-of-ragtruth::c000`, `2401.00396::s006::3-construction-process-of-ragtruth-3-1-hallucination-taxonomy::c000`
- **Final `633/75` Supporting Chunks (2):** `2401.00396::s001::1-introduction::c002`, `2401.00396::s009::3-construction-process-of-ragtruth-3-3-human-annotation::c000`
- **Additional Relevant Chunks Added:**
  - `2401.00396::s012::4-hallucination-benchmark-analysis-4-1-basic-statistics::c000` (`promoted_from_v3_supporting`, 185 tok, section `4 Hallucination Benchmark Analysis > 4.1 Basic Statistics`)
- **Verified Verbatim Evidence Quotes:**
  - `2401.00396::s000::abstract::c000` — *States that RAGTruth comprises nearly 18,000 naturally generated responses from diverse LLMs using RAG, with manual annotations at both case and word levels including hallucination intensity.*
    > "RAGTruth comprises nearly 18,000 naturally generated responses from diverse LLMs using RAG. These responses have undergone meticulous manual annotations at both the individual case and word levels, incorporating evaluations of hallucination intensity."
  - `2401.00396::s012::4-hallucination-benchmark-analysis-4-1-basic-statistics::c000` — *Specifies the 2,965 source prompts across three task domains (question answering, data-to-text writing, and news summarization) answered by 6 LLMs (~17,790 responses).*
    > "The corpus contains a total of 2,965 instances of data, which include 989 instances for question answering, 1,033 instances for date-to-text writing, and 943 instances for news summarization. Each instance comprises responses from 6 different models."
  - `2401.00396::s005::3-construction-process-of-ragtruth::c000` — *Introduces the four-category RAG hallucination taxonomy and defines Category 1 (Evident Conflict) and Category 2 (Subtle Conflict).*
    > "Evident Conflict: for when generative content presents direct contraction or opposition to the pro-vided information. These conflicts are easily verifiable without extensive context, often involving clear factual errors, misspelled names, incorrect numbers, etc."
  - `2401.00396::s006::3-construction-process-of-ragtruth-3-1-hallucination-taxonomy::c000` — *Completes the four-category taxonomy by defining Category 3 (Evident Introduction of Baseless Information) and Category 4 (Subtle Introduction of Baseless Information).*
    > "3 Construction Process of RAGTruth > 3.1 Hallucination Taxonomy > Evident Introduction of Baseless Information:  for when generated content includes information not substantiated in the provided information."

### 6. `single_084` (single_paper — `conceptual`)
- **Query:** How does the survey position RAG relative to fine-tuning?
- **Target Paper(s):** `2312.10997`
- **Original v3 Gold Chunks (`1900/100`):** `2312.10997::s006::d-rag-vs-fine-tuning::c000`
- **Audit Rationale:** Kept `s006::d-rag-vs-fine-tuning::c000` (1:1 self-contained comparison of RAG vs. fine-tuning) and promoted `s024::c-hybrid-approaches::c000` from v3 supporting to gold because it directly addresses how RAG and fine-tuning complement one another when combined.
- **Final `633/75` Gold Chunks (2):** `2312.10997::s006::d-rag-vs-fine-tuning::c000`, `2312.10997::s024::c-hybrid-approaches::c000`
- **Final `633/75` Supporting Chunks (1):** `2312.10997::s013::b-llm-fine-tuning::c000`
- **Additional Relevant Chunks Added:**
  - `2312.10997::s024::c-hybrid-approaches::c000` (`promoted_from_v3_supporting`, 417 tok, section `C. Hybrid Approaches`)
- **Verified Verbatim Evidence Quotes:**
  - `2312.10997::s006::d-rag-vs-fine-tuning::c000` — *Contrasts RAG (ideal for dynamic real-time knowledge updates and interpretability) with fine-tuning (internalizing static domain knowledge, style, and output behavior), noting they are not mutually exclusive and can be combined.*
    > "In contrast, FT is comparable to a student internalizing knowledge over time, suitable for scenarios requiring replication of specific structures, styles, or formats.  RAG excels in dynamic environments by offering realtime knowledge updates and effective utilization of external knowledge sources with high interpretability."
  - `2312.10997::s024::c-hybrid-approaches::c000` — *Details combining RAG and fine-tuning in hybrid pipelines to leverage both parameterized adaptation and external retrieval.*
    > "Combining RAG with fine-tuning is emerging as a leading strategy. Determining the optimal integration of RAG and fine-tuning whether sequential, alternating, or through end-toend joint training-and how to harness both parameterized"

### 7. `single_086` (single_paper — `conceptual`)
- **Query:** Why evaluate retrieval models zero-shot on heterogeneous data?
- **Target Paper(s):** `2104.08663`
- **Original v3 Gold Chunks (`1900/100`):** `2104.08663::s001::introduction::c000`, `2104.08663::s002::related-work-and-background::c000`, `2104.08663::s005::the-beir-benchmark::c000`
- **Audit Rationale:** Kept `1-introduction::c000` and `c001`, added `abstract::c000` (which concisely states the OOD generalization motivation), and promoted `5-results-and-analysis::c000` from v3 supporting to gold. Pruned `1-introduction::c002` and demoted dataset-construction/related-work chunks (`s002::c000`, `s005::c000`, `s005::c001`) to supporting.
- **Final `633/75` Gold Chunks (4):** `2104.08663::s000::abstract::c000`, `2104.08663::s001::1-introduction::c000`, `2104.08663::s001::1-introduction::c001`, `2104.08663::s010::5-results-and-analysis::c000`
- **Final `633/75` Supporting Chunks (3):** `2104.08663::s002::2-related-work-and-background::c000`, `2104.08663::s005::3-the-beir-benchmark::c000`, `2104.08663::s005::3-the-beir-benchmark::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2104.08663::s001::1-introduction::c002` (`pruned_irrelevant_split`, 203 tok): Discusses TREC-COVID annotation biases and repository URL rather than the motivation for heterogeneous zero-shot evaluation.
  - `2104.08663::s002::2-related-work-and-background::c000` (`demoted_to_supporting`, 236 tok): Compares BEIR against prior benchmarks like MultiReQA and KILT (demoted to supporting).
  - `2104.08663::s005::3-the-beir-benchmark::c000` (`demoted_to_supporting`, 505 tok): Describes dataset selection criteria and formatting logistics rather than why zero-shot evaluation is necessary (demoted to supporting).
  - `2104.08663::s005::3-the-beir-benchmark::c001` (`demoted_to_supporting`, 370 tok): Lists dataset statistics and task taxonomy table description (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2104.08663::s010::5-results-and-analysis::c000` (`promoted_from_v3_supporting`, 180 tok, section `5 Results and Analysis`)
  - `2104.08663::s000::abstract::c000` (`newly_discovered_unmapped`, 302 tok, section `Abstract`)
- **Verified Verbatim Evidence Quotes:**
  - `2104.08663::s000::abstract::c000` — *Explains that evaluating neural IR models in narrow, homogeneous settings limits insight into their out-of-distribution generalization capabilities, motivating BEIR's zero-shot benchmark across 18 diverse datasets.*
    > "Existing neural information retrieval (IR) models have often been studied in homogeneous and narrow settings, which has considerably limited insights into their out-of-distribution (OOD) generalization capabilities. To address this, and to facilitate researchers to broadly evaluate the effectiveness of their models, we introduce Benchmarking-IR (BEIR), a robust and heterogeneous evaluation benchmark for information retrieval."
  - `2104.08663::s001::1-introduction::c000` — *Explains why training and testing on a single dataset like MS MARCO or Natural Questions hides whether retrieval approaches generalize to specialized domains and tasks lacking large labeled datasets.*
    > "Many prior work train neural retrieval systems on large datasets like Natural Questions (NQ) [34] (133k training examples) or MS MARCO [45] (533k training examples), which both focus on passage retrieval given a question or short keyword-based query. In most prior work, approaches are afterward evaluated on the same dataset, where significant performance gains over lexical approaches like BM25 are demonstrated [15,31,46]."
  - `2104.08663::s001::1-introduction::c001` — *States that zero-shot evaluation across heterogeneous tasks and domains reveals trade-offs between lexical, sparse, dense, late-interaction, and re-ranking architectures because in-domain scores poorly predict OOD performance.*
    > "In terms of efficiency, we find a trade-off between the performances and the computational cost: computationally expensive models, like re-ranking models and late interaction model perform the best. More efficient approaches e.g. based on dense or sparse embeddings can substantially underperform traditional lexical models like BM25."
  - `2104.08663::s010::5-results-and-analysis::c000` — *Empirically demonstrates Finding 1: in-domain MS MARCO performance is not a reliable indicator of zero-shot out-of-domain generalization across heterogeneous retrieval tasks.*
    > "In-domain performance is not a good indicator for out-of-domain generalization. We observe BM25 heavily underperforms neural approaches by 7-18 points on in-domain MS MARCO."

### 8. `single_090` (single_paper — `conceptual`)
- **Query:** Why annotate supporting facts?
- **Target Paper(s):** `1809.09600`
- **Original v3 Gold Chunks (`1900/100`):** `1809.09600::s000::abstract::c000`, `1809.09600::s001::introduction::c000`, `1809.09600::s006::supporting-facts-as-strong-supervision::c000`
- **Audit Rationale:** Kept `abstract::c000`, `1-introduction::c001`, and `5-1-...supporting-facts-as-strong-sup::c000`, and promoted `2-data-collection::c002` ('Collecting Supporting Facts') from v3 supporting to gold because it most explicitly states both strong-supervision training and test-time explainability evaluation. Pruned `1-introduction::c000` (example-only figure text) and demoted `1-introduction::c002` to supporting.
- **Final `633/75` Gold Chunks (4):** `1809.09600::s000::abstract::c000`, `1809.09600::s001::1-introduction::c001`, `1809.09600::s002::2-data-collection::c002`, `1809.09600::s006::5-experiments-5-1-model-architecture-and-training-supporting-facts-as-strong-sup::c000`
- **Final `633/75` Supporting Chunks (1):** `1809.09600::s001::1-introduction::c002`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `1809.09600::s001::1-introduction::c000` (`pruned_irrelevant_split`, 478 tok): Contains only the Figure 1 'Return to Olympus' example text without discussing supporting-fact supervision or explainability.
  - `1809.09600::s001::1-introduction::c002` (`demoted_to_supporting`, 322 tok): Summarizes crowdsourcing diversity and comparison questions rather than supporting-fact annotation purpose (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `1809.09600::s002::2-data-collection::c002` (`promoted_from_v3_supporting`, 585 tok, section `2 Data Collection`)
- **Verified Verbatim Evidence Quotes:**
  - `1809.09600::s000::abstract::c000` — *States that HotpotQA provides sentence-level supporting facts required for reasoning, allowing QA systems to reason with strong supervision and explain predictions.*
    > "We introduce HOTPOTQA, a new dataset with 113k Wikipedia-based question-answer pairs with four key features: (1) the questions require finding and reasoning over multiple supporting documents to answer; (2) the questions are diverse and not constrained to any pre-existing knowledge bases or knowledge schemas; (3) we provide sentence-level supporting facts required for reasoning, allowing QA systems to reason with"
  - `1809.09600::s001::1-introduction::c001` — *Explains that existing multi-hop datasets offer only distant supervision, making it difficult to guide and evaluate multi-step explainable reasoning without annotated supporting sentences.*
    > "Third, all of the above datasets only provide distant supervision; i.e., the systems only know what the answer is, but do not know what supporting facts lead to it. This makes it difficult for models to learn about the underlying reasoning process, as well as to make explainable predictions."
  - `1809.09600::s002::2-data-collection::c002` — *Explicitly states under 'Collecting Supporting Facts' that sentence-level supporting-fact annotations both supervise models to enhance explainability and evaluate explainability by comparing predicted facts to ground truth.*
    > "These supporting facts can serve as strong supervision for what sentences to pay attention to. Moreover, we can now test the explainability of a model by comparing the predicted supporting facts to the ground truth ones."
  - `1809.09600::s006::5-experiments-5-1-model-architecture-and-training-supporting-facts-as-strong-sup::c000` — *Shows that training with supporting-fact strong supervision improves QA performance while jointly predicting supporting facts gauges model explainability.*
    > "To evaluate the baseline model's performance in predicting explainable supporting facts, as well as how much they improve QA performance, we additionally design a component to incorporate such strong supervision into our model. For each sentence, we concatenate the output of the selfattention layer at the first and last positions, and use a binary linear classifier to predict the probability that the current sentence is a supporting fact."

### 9. `single_091` (single_paper — `focused`)
- **Query:** Which tasks does the benchmark cover and what shared resource do they use?
- **Target Paper(s):** `2009.02252`
- **Original v3 Gold Chunks (`1900/100`):** `2009.02252::s000::abstract::c000`, `2009.02252::s001::introduction::c000`, `2009.02252::s003::tasks::c000`, `2009.02252::s002::knowledge-source::c000`
- **Audit Rationale:** Kept `abstract::c000`, `1-introduction::c002` & `c003`, `2-knowledge-source::c000`, and `3-tasks::c000` (which together specify all five task categories, the unified Aug 2019 Wikipedia snapshot, and joint downstream+provenance evaluation). Pruned pre-KILT background split halves `1-introduction::c000` and `c001`.
- **Final `633/75` Gold Chunks (5):** `2009.02252::s000::abstract::c000`, `2009.02252::s001::1-introduction::c002`, `2009.02252::s001::1-introduction::c003`, `2009.02252::s002::2-knowledge-source::c000`, `2009.02252::s003::3-tasks::c000`
- **Final `633/75` Supporting Chunks (1):** `2009.02252::s010::5-evaluation-metrics::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2009.02252::s001::1-introduction::c000` (`pruned_irrelevant_split`, 510 tok): General background on knowledge-intensive NLP tasks prior to introducing KILT.
  - `2009.02252::s001::1-introduction::c001` (`pruned_irrelevant_split`, 384 tok): Discusses limitations of fragmented knowledge sources in prior datasets before KILT is defined.
- **Verified Verbatim Evidence Quotes:**
  - `2009.02252::s000::abstract::c000` — *Summarizes KILT grounding five knowledge-intensive task families in the same Wikipedia snapshot to evaluate task-agnostic representations alongside provenance.*
    > "To catalyze research on models that condition on specific information in large textual resources, we present a benchmark for knowledge-intensive language tasks (KILT). All tasks in KILT are grounded in the same snapshot of Wikipedia, reducing engineering turnaround through the reuse of components, as well as accelerating research into task-agnostic memory architectures."
  - `2009.02252::s001::1-introduction::c002` — *States that KILT collects eleven datasets spanning five distinct tasks aligned to a single Wikipedia snapshot.*
    > "KILT aims to lower the entry barrier for such research by formulating several knowledge-intensive NLP tasks with respect to a common interface and the same unified knowledge source-a single Wikipedia snapshot. The KILT benchmark consists of eleven datasets spanning five distinct tasks, and includes the test set for all datasets considered.foot_1 An important aim of KILT is to cover many different ways of seeking knowledge."
  - `2009.02252::s001::1-introduction::c003` — *Explains unified input/output interface, provenance evidence evaluation, and KILT metrics jointly requiring right provenance and right prediction.*
    > "We additionally perform an annotation campaign via Amazon Mechanical Turk to increase the provenance coverage. Lastly, in addition to evaluating downstream performance with popular metrics we formulate novel KILT variants for those that award points only if systems find provenance Wikipedia pages for the output given the input."
  - `2009.02252::s002::2-knowledge-source::c000` — *Specifies the unified 2019/08/01 Wikipedia snapshot knowledge source (~5.9M articles) with aligned paragraph/character provenance spans.*
    > "These provenance spans range from single entities, short answers, sentences, paragraphs, to whole articles. The idea of our mapping strategy is to identify provenance spans in the KILT knowledge source-if we find all the provenance spans for an input-output pair, the knowledge needed to produce the output is available in our snapshot."
  - `2009.02252::s003::3-tasks::c000` — *Enumerates all five KILT task families: Fact Checking, Open Domain Question Answering, Slot Filling, Entity Linking, and Dialogue.*
    > "We consider five tasks that use Wikipedia as a knowledge source for KILT: fact checking, open domain question answering, slot filling, entity linking, and dialogue."

### 10. `single_095` (single_paper — `focused`)
- **Query:** What does the GPU similarity-search work contribute for billion-scale search?
- **Target Paper(s):** `1702.08734`
- **Original v3 Gold Chunks (`1900/100`):** `1702.08734::s000::abstract::c000`, `1702.08734::s001::introduction::c000`, `1702.08734::s025::conclusion::c000`
- **Audit Rationale:** Kept `abstract::c000` and `1-introduction::c001`, and promoted `6-4-billion-scale-approximate-search::c000` and `6-5-the-k-nn-graph::c001` from v3 supporting to gold. Pruned pre-contribution intro `1-introduction::c000` and demoted `7-conclusion::c000` to supporting.
- **Final `633/75` Gold Chunks (4):** `1702.08734::s000::abstract::c000`, `1702.08734::s001::1-introduction::c001`, `1702.08734::s018::6-experiments-applications-6-4-billion-scale-approximate-search::c000`, `1702.08734::s019::6-experiments-applications-6-5-the-k-nn-graph::c001`
- **Final `633/75` Supporting Chunks (3):** `1702.08734::s011::5-computation-layout::c000`, `1702.08734::s012::5-computation-layout-5-2-ivfadc-indexing::c000`, `1702.08734::s021::7-conclusion::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `1702.08734::s001::1-introduction::c000` (`pruned_irrelevant_split`, 582 tok): General background on large image/video collections and CPU vs. GPU bottlenecks prior to stating the paper's contributions.
  - `1702.08734::s021::7-conclusion::c000` (`demoted_to_supporting`, 225 tok): Brief conclusion summary lacking IVF/PQ compressed-domain and billion-scale details (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `1702.08734::s018::6-experiments-applications-6-4-billion-scale-approximate-search::c000` (`promoted_from_v3_supporting`, 609 tok, section `6 EXPERIMENTS & APPLICATIONS > 6.4 Billion-scale approximate search`)
  - `1702.08734::s019::6-experiments-applications-6-5-the-k-nn-graph::c001` (`promoted_from_v3_supporting`, 609 tok, section `6 EXPERIMENTS & APPLICATIONS > 6.5 The k-NN graph`)
- **Verified Verbatim Evidence Quotes:**
  - `1702.08734::s000::abstract::c000` — *Summarizes GPU k-selection running at up to 55% of theoretical peak performance, compressed-domain product-quantization search, and constructing a 1B-vector k-NN graph in under 12 hours on 4 Maxwell Titan X GPUs.*
    > "We propose a design for k-selection that operates at up to 55% of theoretical peak performance, enabling a nearest neighbor implementation that is 8.5× faster than prior GPU state of the art. We apply it in different similarity search scenarios, by proposing optimized design for brute-force, approximate and compressed-domain search based on product quantization."
  - `1702.08734::s001::1-introduction::c001` — *Lists the core technical contributions: GPU IVFADC/product-quantization search, register-memory GPU k-selection (WarpSelect), and memory-hierarchy-optimized computation layout for exact and approximate search.*
    > "• a GPU k-selection algorithm, operating in fast register memory and flexible enough to be fusable with other kernels, for which we provide a complexity analysis;  • a near-optimal algorithmic layout for exact and approximate k-nearest neighbor search on GPU;"
  - `1702.08734::s018::6-experiments-applications-6-4-billion-scale-approximate-search::c000` — *Demonstrates multi-GPU billion-scale approximate IVFADC/PQ search on SIFT1B and DEEP1B.*
    > "SIFT1B. We compare again with Wieschollek et al., on the Sift1B dataset [26] of 1 billion SIFT image features at nq = 10 4 . We compare the search performance in terms of same memory usage for similar accuracy (more accurate methods may involve greater search time or memory usage). On a single GPU, with m = 8 bytes per vector, R@10 = 0.376 in 17.7 µs per query vector, versus their reported R@10 = 0.35 in 150 µs per query vector."
  - `1702.08734::s019::6-experiments-applications-6-5-the-k-nn-graph::c001` — *Demonstrates end-to-end billion-vector k-NN graph construction on Deep1B in under 12 hours on 4 Titan X GPUs.*
    > "For Yfcc100M we used S = 1, R = 4. An accuracy of more than 0.8 is obtained in 35 minutes. For Deep1B, a lower-quality graph can be built in 6 hours, with higher quality in about half a day."

### 11. `single_100` (single_paper — `conceptual`)
- **Query:** Why do ranking losses help T5 rerankers compared with classification losses?
- **Target Paper(s):** `2210.10634`
- **Original v3 Gold Chunks (`1900/100`):** `2210.10634::s000::abstract::c000`, `2210.10634::s004::training::c000`, `2210.10634::s007::results::c000`
- **Audit Rationale:** Kept `abstract::c000`, `4-2-training::c000`, and `6-results::c000`, `c002`, `c003` (which contrast pointwise classification loss vs. pairwise/listwise relative-order optimization and explain the in-domain and OOD zero-shot gains). Pruned dataset-setup chunks (`4-2-training::c001`, `c002`), demoted `6-results::c001` to supporting, and added newly recovered `<div type="annex">` `appendix-e-additional-zero-shot-experiments::c000` as supporting.
- **Final `633/75` Gold Chunks (5):** `2210.10634::s000::abstract::c000`, `2210.10634::s004::4-rankt5-modeling-4-2-training::c000`, `2210.10634::s007::6-results::c000`, `2210.10634::s007::6-results::c002`, `2210.10634::s007::6-results::c003`
- **Final `633/75` Supporting Chunks (3):** `2210.10634::s001::1-introduction::c001`, `2210.10634::s007::6-results::c001`, `2210.10634::s013::appendix-e-additional-zero-shot-experiments::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2210.10634::s004::4-rankt5-modeling-4-2-training::c001` (`pruned_irrelevant_split`, 619 tok): Covers Poly1 loss equation details and MS MARCO dataset preprocessing rather than ranking-vs-classification mechanism.
  - `2210.10634::s004::4-rankt5-modeling-4-2-training::c002` (`pruned_irrelevant_split`, 355 tok): Covers Natural Questions dataset construction and positive upsampling.
  - `2210.10634::s007::6-results::c001` (`demoted_to_supporting`, 583 tok): Ablates T5 model sizes and training candidate list sizes rather than ranking vs. classification loss (demoted to supporting).
  - `2210.10634::s012::appendix-d-additional-experiments-on-model-size-comparison::c000` (`pruned_irrelevant_split`, 133 tok): Minor n-gram overlap spillover without primary answer evidence.
- **Verified Verbatim Evidence Quotes:**
  - `2210.10634::s000::abstract::c000` — *Summarizes RankT5 directly outputting ranking scores and fine-tuning with pairwise/listwise ranking losses to yield substantial in-domain and zero-shot BEIR gains over classification-based rerankers.*
    > "Our experiments show that the proposed models with ranking losses can achieve substantial ranking performance gains on different public text ranking data sets. Moreover, when fine-tuned with listwise ranking losses, the ranking model appears to have better zero-shot ranking performance on out-of-domain data sets compared to the model fine-tuned with classification losses."
  - `2210.10634::s004::4-rankt5-modeling-4-2-training::c000` — *Contrasts PointCE independent binary classification loss with pairwise and listwise ranking losses (PairSoftmax, ListSoftmax, ListPoly1) that directly optimize relative ordering over the candidate list.*
    > "where the ranking problem is converted into a binary classification problem on the order of each candidate document pair in the same list with different relevance labels.  Listwise softmax cross entropy (Softmax)."
  - `2210.10634::s007::6-results::c000` — *Reports that pairwise and listwise ranking losses consistently outperform PointCE and classification-based monoT5 on MS MARCO and NQ.*
    > "We can also observe that some ranking losses consistently outperform others. For example, listwise losses like Softmax and Poly1 consistently outperform PointCE and Pair on both data sets."
  - `2210.10634::s007::6-results::c002` — *Reports RankT5 listwise ranking losses improving zero-shot BEIR out-of-domain generalization by +2.1% average NDCG@10 over pointwise cross-entropy.*
    > "On average, the Softmax loss achieves more than +2.1% NDCG@10 (statistically significant with p ≤ 0.05). These results indicate that using the Softmax loss produces ranking models that generalize better to out-of-domain data."
  - `2210.10634::s007::6-results::c003` — *Explains why ranking losses generalize better out of domain than pointwise classification loss: optimizing relative preferences puts less emphasis on memorizing training-set label thresholds and better captures abstract relevance.*
    > "The average improvement on these corpora reaches +4.6%. This might imply that fine-tuning the model with appropriate ranking losses can enforce the model to put less emphasis on memorization, and thus to better learn the abstract concept of "relevance" (Lafferty and Zhai, 2003), regardless of what the underlying corpus is."

### 12. `single_103` (single_paper — `focused`)
- **Query:** What is scaled dot-product attention and why is the scaling applied?
- **Target Paper(s):** `1706.03762`
- **Original v3 Gold Chunks (`1900/100`):** `1706.03762::s006::scaled-dot-product-attention::c000`
- **Audit Rationale:** Exact 1:1 self-contained match on `3-model-architecture-3-2-attention::c000`, which contains both the Scaled Dot-Product Attention formula and the large-`d_k` softmax gradient saturation rationale.
- **Final `633/75` Gold Chunks (1):** `1706.03762::s005::3-model-architecture-3-2-attention::c000`
- **Final `633/75` Supporting Chunks (1):** `1706.03762::s006::3-model-architecture-3-2-attention-3-2-2-multi-head-attention::c000`
- **Verified Verbatim Evidence Quotes:**
  - `1706.03762::s005::3-model-architecture-3-2-attention::c000` — *Defines Scaled Dot-Product Attention Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V and explains scaling by 1/sqrt(d_k) to prevent large dot products from pushing softmax into tiny-gradient regions.*
    > "While for small values of d k the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of d k [3]. We suspect that for large values of d k , the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradientsfoot_0 ."

### 13. `single_116` (single_paper — `conceptual`)
- **Query:** Why replace human harm labels with principle-guided AI feedback?
- **Target Paper(s):** `2212.08073`
- **Original v3 Gold Chunks (`1900/100`):** `2212.08073::s002::motivations-scaling-supervision::c000`, `2212.08073::s003::a-harmless-but-non-evasive-still-helpful-assistant::c000`, `2212.08073::s004::simplicity-and-transparency::c000`
- **Audit Rationale:** Kept the three mapped Section 1.1 motivation chunks (`s002::c000`, `s003::c000`, `s004::c000`), added unmapped `s001::body::c000` (which explicitly summarizes all four motivations in a single paragraph!), and demoted `s002::c001` to supporting.
- **Final `633/75` Gold Chunks (4):** `2212.08073::s001::body::c000`, `2212.08073::s002::1-1-motivations-scaling-supervision::c000`, `2212.08073::s003::1-1-motivations-scaling-supervision-a-harmless-but-non-evasive-still-helpful-ass::c000`, `2212.08073::s004::1-1-motivations-scaling-supervision-simplicity-and-transparency::c000`
- **Final `633/75` Supporting Chunks (2):** `2212.08073::s000::abstract::c000`, `2212.08073::s002::1-1-motivations-scaling-supervision::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2212.08073::s002::1-1-motivations-scaling-supervision::c001` (`demoted_to_supporting`, 306 tok): Short transition/elaboration tail on scaling supervision (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2212.08073::s001::body::c000` (`newly_discovered_unmapped`, 610 tok, section `Body`)
- **Verified Verbatim Evidence Quotes:**
  - `2212.08073::s001::body::c000` — *Enumerates all motivations for replacing human harmfulness labels with principle-guided AI feedback: scaling supervision, eliminating evasive responses, making principles transparent, and speeding iteration.*
    > "We also aim to develop methods that encode desirable AI behavior in a simple and transparent form, and that make it easier to understand and evaluate AI decision making.  In this paper we develop a method we refer to as Constitutional AI (CAI), depicted in Figure 1, and use it to train a non-evasive and relatively harmless AI assistant, without any human feedback labels for harms."
  - `2212.08073::s002::1-1-motivations-scaling-supervision::c000` — *Explains 'Scaling Supervision': using AI feedback with a small list of human-understandable principles increases efficiency and scales oversight beyond manual human data collection.*
    > "• AI supervision may be more efficient than collecting human feedback. It allows us to focus more on providing a small amount of legible, focused, high-quality oversight."
  - `2212.08073::s003::1-1-motivations-scaling-supervision-a-harmless-but-non-evasive-still-helpful-ass::c000` — *Explains avoiding evasive refusals from standard RLHF harmlessness training by guiding the assistant via principles to explain objections non-evasively while remaining helpful.*
    > "One of our goals in this work is to train a helpful and harmless assistant that is never evasive, in order to reduce the tension between helpfulness and harmlessness. So while the assistant must still refrain from helping users with unethical requests, and from expressing offensive language and sentiment, it should always engage and explain why it refuses such requests."
  - `2212.08073::s004::1-1-motivations-scaling-supervision-simplicity-and-transparency::c000` — *Explains simplicity, transparency, and rapid iteration when encoding harmlessness goals in natural-language instructions rather than tens of thousands of opaque human preference labels.*
    > "We hope to improve this situation in three ways: (1) by literally encoding the training goals in a simple list of natural language instructions or principles, (2) by using chain-of-thought reasoning [Nye et al., 2021, Wei et al., 2022] to make AI decision making explicit during training, and (3) by training AI assistants that explain why they are declining to engage with harmful requests."

### 14. `single_124` (single_paper — `conceptual`)
- **Query:** What does IO-awareness mean and why does it matter for attention?
- **Target Paper(s):** `2205.14135`
- **Original v3 Gold Chunks (`1900/100`):** `2205.14135::s000::abstract::c000`, `2205.14135::s001::introduction::c000`, `2205.14135::s011::analysis-io-complexity-of-flashattention::c000`
- **Audit Rationale:** Kept `abstract::c000`, `1-introduction::c000` & `c001`, and `3-2-analysis-io-complexity-of-flashattention::c000` & `c001` (which together define IO-awareness across SRAM/HBM and prove why HBM accesses rather than FLOPs govern exact attention speed and memory). Demoted `1-introduction::c002` to supporting and pruned appendix spillover `s041::appendix::c000`.
- **Final `633/75` Gold Chunks (5):** `2205.14135::s000::abstract::c000`, `2205.14135::s001::1-introduction::c000`, `2205.14135::s001::1-introduction::c001`, `2205.14135::s009::3-2-analysis-io-complexity-of-flashattention::c000`, `2205.14135::s009::3-2-analysis-io-complexity-of-flashattention::c001`
- **Final `633/75` Supporting Chunks (3):** `2205.14135::s001::1-introduction::c002`, `2205.14135::s002::2-2-standard-attention-implementation::c000`, `2205.14135::s004::3-1-an-efficient-attention-algorithm-with-tiling-and-recomputation::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2205.14135::s001::1-introduction::c002` (`demoted_to_supporting`, 245 tok): Focuses on the block-sparse FlashAttention extension and downstream task evaluations (demoted to supporting).
  - `2205.14135::s041::appendix::c000` (`pruned_irrelevant_split`, 289 tok): Spurious n-gram overlap on IO-complexity notation in appendix.
- **Verified Verbatim Evidence Quotes:**
  - `2205.14135::s000::abstract::c000` — *Defines IO-awareness as accounting for reads and writes between levels of GPU memory (fast on-chip SRAM and slow HBM) and states tiling avoids materializing the large N x N attention matrix in HBM.*
    > "We argue that a missing principle is making attention algorithms IOaware-accounting for reads and writes between levels of GPU memory. We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM."
  - `2205.14135::s001::1-introduction::c000` — *Explains why approximate FLOP-reducing attention methods often fail to achieve wall-clock speedups: they ignore memory-access overhead even though attention operations are memory-bound.*
    > "Although these methods reduce the compute requirements to linear or near-linear in sequence length, many of them do not display wall-clock speedup against standard attention and have not gained wide adoption. One main reason is that they focus on FLOP reduction (which may not correlate with wall-clock speed) and tend to ignore overheads from memory access (IO)."
  - `2205.14135::s001::1-introduction::c001` — *Explains how IO-aware tiling and backward-pass recomputation yield exact attention with linear memory and large wall-clock speedups by minimizing HBM accesses.*
    > "Even with the increased FLOPs due to recomputation, our algorithm both runs faster (up to 7.6x on GPT-2 [67], Figure 1 right) and uses less memory-linear in sequence length-than standard attention, thanks to the massively reduced amount of HBM access.  We analyze the IO complexity [1] of FlashAttention, proving that it requires ( 2 2 -1 ) HBM accesses where is the head dimension and is the size of SRAM, as compared to Ω( + 2 ) of standard attention."
  - `2205.14135::s009::3-2-analysis-io-complexity-of-flashattention::c000` — *Proves Theorem 2 showing FlashAttention reduces HBM accesses from Theta(Nd + N^2) to Theta(N^2 d^2 M^-1).*
    > "We analyze the IO complexity of FlashAttention, showing significant reduction in HBM accesses compared to standard attention. We also provide a lower bound, proving that no exact attention algorithm can"
  - `2205.14135::s009::3-2-analysis-io-complexity-of-flashattention::c001` — *Empirically validates that wall-clock runtime correlates directly with HBM memory accesses rather than FLOPs (FlashAttention runs faster despite slightly more FLOPs from recomputation).*
    > "We validate that the number of HBM accesses is the main determining factor of attention run-time. In Fig. 2 (left), we see that even though FlashAttention has higher FLOP count compared to standard attention (due to recomputation in the backward pass), it has much fewer HBM accesses, resulting in much faster runtime."

### 15. `single_127` (single_paper — `focused`)
- **Query:** How does the neurobiologically-inspired retrieval method use a knowledge graph?
- **Target Paper(s):** `2405.14831`
- **Original v3 Gold Chunks (`1900/100`):** `2405.14831::s004::overview::c000`, `2405.14831::s005::detailed-methodology::c000`
- **Audit Rationale:** Kept all four mapped Section 2.2/2.3 HippoRAG chunks (`s003::c000`, `c001` and `s004::c000`, `c001`) and promoted `1-introduction::c001` from v3 supporting to gold because it explicitly connects the schemaless KG + PPR pipeline to single-step multi-hop retrieval.
- **Final `633/75` Gold Chunks (5):** `2405.14831::s001::1-introduction::c001`, `2405.14831::s003::2-hipporag-2-2-overview::c000`, `2405.14831::s003::2-hipporag-2-2-overview::c001`, `2405.14831::s004::2-hipporag-2-3-detailed-methodology::c000`, `2405.14831::s004::2-hipporag-2-3-detailed-methodology::c001`
- **Final `633/75` Supporting Chunks (2):** `2405.14831::s002::2-hipporag::c000`, `2405.14831::s014::5-discussions-5-2-hipporag-s-advantage-single-step-multi-hop-retrieval::c000`
- **Additional Relevant Chunks Added:**
  - `2405.14831::s001::1-introduction::c001` (`promoted_from_v3_supporting`, 605 tok, section `1 Introduction`)
- **Verified Verbatim Evidence Quotes:**
  - `2405.14831::s001::1-introduction::c001` — *Summarizes HippoRAG turning corpus passages into a schemaless KG via an instruction-tuned LLM, seeding Personalized PageRank on query concepts, and performing multi-hop reasoning in a single retrieval step.*
    > "Given a new query, HippoRAG identifies the key concepts in the query and runs the Personalized PageRank (PPR) algorithm [30] on the KG, using the query concepts as the seeds, to integrate information across passages for retrieval. PPR enables HippoRAG to explore KG paths and identify relevant subgraphs, essentially performing multi-hop reasoning in a single retrieval step."
  - `2405.14831::s003::2-hipporag-2-2-overview::c000` — *Describes offline OpenIE knowledge-graph indexing (neocortex + parahippocampal synonymy encoder) and online query entity extraction linked to KG query nodes for Personalized PageRank.*
    > "Our offline indexing phase, analogous to memory encoding, starts by leveraging a strong instruction-tuned LLM, our artificial neocortex, to extract knowledge graph (KG) triples. The KG is schemaless and this process is known as open information extraction (OpenIE) [3,5,60,98]."
  - `2405.14831::s003::2-hipporag-2-2-overview::c001` — *Explains aggregating Personalized PageRank node probabilities back onto indexed passages to rank them for RAG.*
    > "inally, as is done when the hippocampal signal is sent upstream, we aggregate the output PPR node probability over the previously indexed passages and use that to rank them for retrieval."
  - `2405.14831::s004::2-hipporag-2-3-detailed-methodology::c000` — *Formally specifies OpenIE triple extraction, retrieval-encoder synonymy edges E', and online query named-entity linking to query seed nodes R_q.*
    > "Our indexing process involves processing a set of passages P using an instructiontuned LLM L and a retrieval encoder M . As seen in Figure 2 we first use L to extract a set of noun phrase nodes N and relation edges E from each passage in P via OpenIE."
  - `2405.14831::s004::2-hipporag-2-3-detailed-methodology::c001` — *Formally specifies running Personalized PageRank seeded on query nodes (weighted by node specificity) and multiplying the stationary KG distribution n' by passage-containment matrix P to rank passages.*
    > "After the query nodes R q are found, we run the PPR algorithm over the hippocampal index, i.e., a KG with |N | nodes and |E| + |E ′ | edges (triple-based and synonymy-based), using a personalized probability distribution #» n defined over N , in which each query node has equal probability and all other nodes have a probability of zero."

### 16. `cross_038` (cross_paper — `combine`)
- **Query:** Strong instruction-tuned LMs degrade when combined with imperfect retrievers. What was the effect and what does instruction tuning add?
- **Target Paper(s):** `2212.09146`, `2210.11416`
- **Original v3 Gold Chunks (`1900/100`):** `2212.09146::s021::the-blame-game-the-impact-of-combining-imperfect-retrievers-and-language-models::c000`, `2212.09146::s035::d-1-language-modeling::c000`, `2212.09146::s000::abstract::c000`, `2210.11416::s000::abstract::c000`, `2210.11416::s004::introduction::c000`, `2210.11416::s013::finetuning-with-chain-of-thought-annotations::c000`
- **Audit Rationale:** Kept three chunks from `2212.09146` establishing instruction-tuned Flan-T5's 28.6% QA drop under imperfect Contriever retrieval (demoting the 340-sample error-breakdown continuation `s015::c001` to supporting) and four chunks from `2210.11416` establishing what scaled instruction + CoT finetuning adds.
- **Final `633/75` Gold Chunks (7):** `2212.09146::s000::abstract::c000`, `2212.09146::s015::4-3-evaluation-and-discussion-4-3-3-the-blame-game-the-impact-of-combining-imper::c000`, `2212.09146::s024::d-1-language-modeling::c000`, `2210.11416::s000::abstract::c000`, `2210.11416::s004::1-introduction::c000`, `2210.11416::s004::1-introduction::c001`, `2210.11416::s012::4-finetuning-with-chain-of-thought-annotations::c000`
- **Final `633/75` Supporting Chunks (3):** `2212.09146::s014::4-3-evaluation-and-discussion-4-3-2-the-shortcomings-of-language-models::c002`, `2212.09146::s015::4-3-evaluation-and-discussion-4-3-3-the-blame-game-the-impact-of-combining-imper::c001`, `2210.11416::s025::9-conclusions::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2212.09146::s015::4-3-evaluation-and-discussion-4-3-3-the-blame-game-the-impact-of-combining-imper::c001` (`demoted_to_supporting`, 364 tok): Manual 340-sample error-attribution breakdown between retriever and LM (demoted to supporting).
  - `2212.09146::s018::5-conclusion::c000` (`pruned_irrelevant_split`, 298 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2212.09146::s025::d-2-question-answering::c000` (`pruned_irrelevant_split`, 133 tok): Minor n-gram overlap spillover without primary answer evidence.
- **Verified Verbatim Evidence Quotes:**
  - `2212.09146::s000::abstract::c000` — *Reports that instruction-tuned Flan-T5's QA accuracy drops by 28.6% when paired with 5 statements retrieved by an imperfect retriever (Contriever).*
    > "Additionally, the language models do not exhibit strong reasoning even when provided with only the required statements. Furthermore, when combined with imperfect retrievers, the performance of the language models becomes even worse, e.g., Flan-T5's performance drops by 28.6% when retrieving 5 statements using Contriever."
  - `2212.09146::s015::4-3-evaluation-and-discussion-4-3-3-the-blame-game-the-impact-of-combining-imper::c000` — *Analyzes the degradation when combining strong LMs with imperfect retrievers, highlighting Flan-T5's 28.6% drop under noisy retrieved statements.*
    > "This section explores how the combination of language models and imperfect retrievers exacerbates the performance of retriever-then-read models, a setting closer to reality. An incorrect final answer could be blamed on the retriever's inability to fetch relevant statements or the failure of the language model to reason on the retrieved statements."
  - `2212.09146::s024::d-1-language-modeling::c000` — *Notes Flan-T5's strong standalone language-modeling capability alongside its sensitivity to distracting/imperfect retrieved context.*
    > "Results indicate that similar to QA experiments, in LM task, providing the language model with additional distracting information as well as all the required statements generally leads in performance degradation.  Furthermore, we illustrate the impact of the imperfect retrievers on language models in Figure 14."
  - `2210.11416::s000::abstract::c000` — *States that scaling instruction finetuning tasks, model sizes, and chain-of-thought data dramatically improves zero-shot, few-shot, and CoT performance across unseen tasks.*
    > "We find that instruction finetuning with the above aspects dramatically improves performance on a variety of model classes (PaLM, T5, U-PaLM), prompting setups (zero-shot, few-shot, CoT), and evaluation benchmarks (MMLU, BBH, TyDiQA, MGSM, open-ended generation, RealToxicityPrompts). For instance, Flan-PaLM 540B instruction-finetuned on 1.8K tasks outperforms PaLM 540B by a large margin (+9.4% on average)."
  - `2210.11416::s004::1-introduction::c000` — *Details scaling instruction finetuning to 1,836 tasks and incorporating nine chain-of-thought finetuning datasets.*
    > "Second, we study the effect of finetuning on the ability of the models to perform reasoning tasks. Our experiments show that whereas prior instruction finetuning methods that do not include chain-of-thought (CoT; Wei et al., 2022b) severely degrade performance on CoT evaluations, adding just nine CoT datasets into the finetuning mixture enables better performance on all evaluations."
  - `2210.11416::s004::1-introduction::c001` — *Highlights Flan-T5 achieving strong zero-shot, few-shot, and chain-of-thought generalization across benchmarks.*
    > "In addition, we also instruction-finetune Flan-T5 models (80M to 11B). These checkpoints have strong zeroshot, few-shot, and CoT abilities, outperforming prior public checkpoints such as T5 (Raffel et al., 2020)."
  - `2210.11416::s012::4-finetuning-with-chain-of-thought-annotations::c000` — *Shows finetuning with chain-of-thought annotations unlocks zero-shot CoT reasoning and strengthens multi-step reasoning.*
    > "Then, we ablate CoT finetuning data and show that whereas instruction finetuning without CoT actually degrades reasoning ability, including just nine CoT datasets improves performance on all evaluations. Finally, we show that CoT finetuning unlocks zero-shot reasoning via "let's think step-by-step" on challenging BIG-Bench tasks."

### 17. `cross_049` (cross_paper — `combine`)
- **Query:** Which benchmark with provenance covers several knowledge-intensive tasks used to test retrieval-augmented models?
- **Target Paper(s):** `2208.03299`, `2009.02252`
- **Original v3 Gold Chunks (`1900/100`):** `2208.03299::s017::knowledge-intensive-language-tasks-kilt::c000`, `2208.03299::s000::abstract::c000`, `2208.03299::s032::discussion::c000`, `2009.02252::s000::abstract::c000`, `2009.02252::s001::introduction::c000`, `2009.02252::s014::conclusion::c000`
- **Audit Rationale:** Kept `abstract::c000` and `4-1-benchmarks-...-kilt::c000` plus promoted `4-5-4-kilt-results::c000` in Atlas (`2208.03299`), and kept `abstract::c000`, `1-introduction::c002` & `c003` plus promoted `5-evaluation-metrics::c001` in KILT (`2009.02252`). Pruned pre-KILT intro background chunks and demoted discussion/conclusion wrap-ups to supporting.
- **Final `633/75` Gold Chunks (7):** `2208.03299::s000::abstract::c000`, `2208.03299::s014::4-experiments-4-1-benchmarks-knowledge-intensive-language-tasks-kilt::c000`, `2208.03299::s024::4-experiments-4-5-training-and-evaluating-atlas-4-5-4-kilt-results::c000`, `2009.02252::s000::abstract::c000`, `2009.02252::s001::1-introduction::c002`, `2009.02252::s001::1-introduction::c003`, `2009.02252::s010::5-evaluation-metrics::c001`
- **Final `633/75` Supporting Chunks (3):** `2208.03299::s028::6-discussion::c000`, `2009.02252::s003::3-tasks::c000`, `2009.02252::s014::10-conclusion::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2009.02252::s001::1-introduction::c000` (`pruned_irrelevant_split`, 510 tok): General background on knowledge-intensive NLP prior to introducing KILT.
  - `2009.02252::s001::1-introduction::c001` (`pruned_irrelevant_split`, 384 tok): Background on fragmented knowledge sources before KILT is defined.
  - `2009.02252::s014::10-conclusion::c000` (`demoted_to_supporting`, 276 tok): Conclusion + JSON schema appendix tail redundant with Sections 1 and 5 (demoted to supporting).
  - `2208.03299::s028::6-discussion::c000` (`demoted_to_supporting`, 283 tok): General discussion wrap-up merged with A.1 MMLU appendix start (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2208.03299::s024::4-experiments-4-5-training-and-evaluating-atlas-4-5-4-kilt-results::c000` (`promoted_from_v3_supporting`, 425 tok, section `4 Experiments > 4.5 Training and evaluating Atlas > 4.5.4 KILT Results`)
  - `2009.02252::s010::5-evaluation-metrics::c001` (`promoted_from_v3_supporting`, 555 tok, section `5 Evaluation Metrics`)
- **Verified Verbatim Evidence Quotes:**
  - `2208.03299::s000::abstract::c000` — *States that Atlas retrieval-augmented language models are evaluated across knowledge-intensive tasks including QA, fact checking, and the KILT benchmark.*
    > "In this work we present Atlas, a carefully designed and pre-trained retrieval augmented language model able to learn knowledge intensive tasks with very few training examples. We perform evaluations on a wide range of tasks, including MMLU, KILT and NaturalQuestions, and study the impact of the content of the document index, showing that it can easily be updated."
  - `2208.03299::s014::4-experiments-4-1-benchmarks-knowledge-intensive-language-tasks-kilt::c000` — *Describes evaluating Atlas on KILT's 11 datasets spanning 5 knowledge-intensive task families grounded in the August 2019 Wikipedia dump.*
    > "The KILT versions of these datasets differ from their original versions, as instances requiring knowledge not present in the August 2019 Wikipedia dump have been removed."
  - `2208.03299::s024::4-experiments-4-5-training-and-evaluating-atlas-4-5-4-kilt-results::c000` — *Reports Atlas's few-shot (64-shot) and full-dataset evaluation results across the KILT benchmark.*
    > "Finally we evaluate Atlas on KILT, a benchmark composed of several different knowledge intensive tasks, which was described in section 4.1. We report results on test sets in Table 10 for which evaluation is available onlinefoot_4 ."
  - `2009.02252::s000::abstract::c000` — *Introduces KILT grounding knowledge-intensive tasks in a single Wikipedia snapshot to evaluate both task predictions and provenance.*
    > "To catalyze research on models that condition on specific information in large textual resources, we present a benchmark for knowledge-intensive language tasks (KILT). All tasks in KILT are grounded in the same snapshot of Wikipedia, reducing engineering turnaround through the reuse of components, as well as accelerating research into task-agnostic memory architectures."
  - `2009.02252::s001::1-introduction::c002` — *Defines KILT as eleven datasets across five distinct tasks grounded in a single Wikipedia snapshot.*
    > "KILT aims to lower the entry barrier for such research by formulating several knowledge-intensive NLP tasks with respect to a common interface and the same unified knowledge source-a single Wikipedia snapshot. The KILT benchmark consists of eleven datasets spanning five distinct tasks, and includes the test set for all datasets considered.foot_1 An important aim of KILT is to cover many different ways of seeking knowledge."
  - `2009.02252::s001::1-introduction::c003` — *Explains KILT's provenance annotations and joint provenance + downstream metrics.*
    > "We additionally perform an annotation campaign via Amazon Mechanical Turk to increase the provenance coverage. Lastly, in addition to evaluating downstream performance with popular metrics we formulate novel KILT variants for those that award points only if systems find provenance Wikipedia pages for the output given the input."
  - `2009.02252::s010::5-evaluation-metrics::c001` — *Formally defines KILT provenance metrics (R-precision, Recall@k) and provenance-conditioned KILT-scores (KILT-AC, KILT-EM, KILT-RL, KILT-F1).*
    > "We consider the following retrieval metrics in KILT: R-precision, calculated as r R , where R is the number of Wikipedia pages inside each provenance set and r is the number of relevant pages among the top-R retrieved pages."

### 18. `cross_065` (cross_paper — `combine`)
- **Query:** A unified model supporting dense, sparse and multi-vector retrieval relies on which multi-vector formulation?
- **Target Paper(s):** `2112.01488`, `2402.03216`
- **Original v3 Gold Chunks (`1900/100`):** `2112.01488::s006::colbertv2::c000`, `2112.01488::s007::modeling::c000`, `2112.01488::s003::vector-compression-for-neural-ir::c000`, `2112.01488::s009::representation::c000`, `2402.03216::s003::m3-embedding::c000`, `2402.03216::s005::hybrid-retrieval::c000`
- **Audit Rationale:** Kept `3-colbertv2::c000` and `3-3-representation::c000` plus promoted `abstract::c000` in ColBERTv2 (`2112.01488`), and kept `3-2-hybrid-retrieval::c000` (which explicitly cites ColBERT late interaction!) plus `abstract::c000` in M3-Embedding (`2402.03216`). Demoted prior-work and generic notation chunks to supporting.
- **Final `633/75` Gold Chunks (5):** `2112.01488::s000::abstract::c000`, `2112.01488::s006::3-colbertv2::c000`, `2112.01488::s008::3-colbertv2-3-3-representation::c000`, `2402.03216::s000::abstract::c000`, `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c000`
- **Final `633/75` Supporting Chunks (3):** `2112.01488::s003::2-2-vector-compression-for-neural-ir::c000`, `2402.03216::s003::3-m3-embedding::c000`, `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2112.01488::s003::2-2-vector-compression-for-neural-ir::c000` (`demoted_to_supporting`, 602 tok): Reviews prior compression works (BPR, JPQ, DensePhrases) rather than ColBERT/ColBERTv2's multi-vector late-interaction formulation (demoted to supporting).
  - `2402.03216::s003::3-m3-embedding::c000` (`demoted_to_supporting`, 144 tok): High-level task notation fn*(q_x, D_y) before the multi-vector formulation is introduced (demoted to supporting).
  - `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c001` (`demoted_to_supporting`, 202 tok): Short hybrid reranking weight combination tail (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2112.01488::s000::abstract::c000` (`promoted_from_v3_supporting`, 194 tok, section `Abstract`)
  - `2402.03216::s000::abstract::c000` (`promoted_from_v3_supporting`, 269 tok, section `Abstract`)
- **Verified Verbatim Evidence Quotes:**
  - `2112.01488::s000::abstract::c000` — *Summarizes ColBERTv2 coupling aggressive residual compression of token-level multi-vector representations with denoised late-interaction supervision.*
    > "In this work, we introduce ColBERTv2, a retriever that couples an aggressive residual compression mechanism with a denoised supervision strategy to simultaneously improve the quality and space footprint of late interaction."
  - `2112.01488::s006::3-colbertv2::c000` — *Defines ColBERT/ColBERTv2 encoding every query and passage into a bag of token-level embeddings scored via the MaxSim late-interaction operator.*
    > "ColBERTv2 adopts the late interaction architecture of ColBERT, depicted in Figure 1. Queries and passages are independently encoded with BERT (Devlin et al., 2019), and the output embeddings encoding each token are projected to a lower dimension."
  - `2112.01488::s008::3-colbertv2-3-3-representation::c000` — *Describes ColBERTv2's centroid + b-bit quantized residual compression for compact multi-vector token representations.*
    > "While many alternatives can be explored for compression, we find that this simple encoding largely preserves model quality, while considerably lowering storage costs against typical 32-or 16-bit precision used by existing late interaction systems.  This centroid-based encoding can be considered a natural extension of product quantization to multi-vector representations."
  - `2402.03216::s000::abstract::c000` — *States that M3-Embedding unifies dense, multi-vector, and sparse retrieval in a single embedding model.*
    > "It provides a uniform support for the semantic retrieval of more than 100 working languages. It can simultaneously accomplish the three common retrieval functionalities: dense retrieval, multi-vector retrieval, and sparse retrieval."
  - `2402.03216::s005::3-m3-embedding-3-2-hybrid-retrieval::c000` — *Explicitly cites ColBERT's late-interaction fine-grained max-similarity over all token output embeddings as M3-Embedding's multi-vector formulation alongside dense and lexical retrieval.*
    > "M3-Embedding unifies the common retrieval functionalities of the embedding model, i.e. dense retrieval, lexical (sparse) retrieval, and multi-vector retrieval. The formulation is presented as follows. • Dense retrieval."

### 19. `cross_070` (cross_paper — `trace`)
- **Query:** How did contrastive training batch sizes and objectives change from siamese triplet/classification training to large-batch in-batch negative training?
- **Target Paper(s):** `1908.10084`, `2201.10005`
- **Original v3 Gold Chunks (`1900/100`):** `1908.10084::s003::model::c000`, `1908.10084::s004::training-details::c000`, `2201.10005::s005::training-objective::c000`, `2201.10005::s015::effect-of-batch-size::c000`, `2201.10005::s003::approach::c000`
- **Audit Rationale:** Kept `1908.10084::s003::3-model::c000` (SBERT siamese/triplet classification, regression, and triplet objectives) while demoting `2-related-work::c001` (prior work overlap). In `2201.10005`, kept `2-2-training-objective::c000` and `3-4-analysis::c000` (Effect of Batch Size), added unmapped `1-introduction...::c000`, and demoted architecture-only `2-approach::c000` to supporting.
- **Final `633/75` Gold Chunks (4):** `1908.10084::s003::3-model::c000`, `2201.10005::s002::1-introduction-arxiv-2201-10005v1-cs-cl-24-jan-2022::c000`, `2201.10005::s004::2-approach-2-2-training-objective::c000`, `2201.10005::s013::3-results-3-4-analysis::c000`
- **Final `633/75` Supporting Chunks (4):** `1908.10084::s001::1-introduction::c000`, `1908.10084::s002::2-related-work::c001`, `2201.10005::s003::2-approach::c000`, `2201.10005::s005::3-results::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `1908.10084::s002::2-related-work::c001` (`demoted_to_supporting`, 546 tok): Describes prior sentence-embedding methods (Skip-Thought, InferSent, Universal Sentence Encoder) rather than SBERT's siamese/triplet training objectives (demoted to supporting).
  - `2201.10005::s003::2-approach::c000` (`demoted_to_supporting`, 425 tok): Describes special `[SOS]`/`[EOS]` token delimiters and cosine-similarity extraction rather than contrastive objective or batch-size scaling (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2201.10005::s002::1-introduction-arxiv-2201-10005v1-cs-cl-24-jan-2022::c000` (`newly_discovered_unmapped`, 445 tok, section `1 Introduction > arXiv:2201.10005v1 [cs.CL] 24 Jan 2022`)
- **Verified Verbatim Evidence Quotes:**
  - `1908.10084::s003::3-model::c000` — *Defines Sentence-BERT's siamese and triplet network architectures trained on labeled sentence pairs using Classification, Regression, and Triplet objective functions.*
    > "In order to fine-tune BERT / RoBERTa, we create siamese and triplet networks (Schroff et al., 2015) to update the weights such that the produced sentence embeddings are semantically meaningful and can be compared with cosine-similarity.  The network structure depends on the available training data."
  - `2201.10005::s002::1-introduction-arxiv-2201-10005v1-cs-cl-24-jan-2022::c000` — *Summarizes cpt-text/cpt-code contrastive pre-training on unlabeled paired data using in-batch negatives and highlights that a sufficiently large batch size is critical for embedding quality.*
    > "We show that this simple recipe combining pre-trained model initialization, large-batch contrastive learning and training at scale, can produce text and code embeddings that possess a broad range of capabilities.  We train a series of unsupervised text embedding models (cpt-text) of different sizes, ranging from 300M to 175B parameters, and observe a consistent performance improvement with increasing model sizes (Figure 1)."
  - `2201.10005::s004::2-approach-2-2-training-objective::c000` — *Formally defines the symmetric contrastive cross-entropy training objective over a mini-batch of M pairs where the other M - 1 examples in the batch serve as in-batch negatives.*
    > "When fine-tuning our models (Section 3), the supervised training data like NLI datasets contain explicit negative examples and they are used along with the in-batch negatives."
  - `2201.10005::s013::3-results-3-4-analysis::c000` — *Analyzes Section 3.4.1 Effect of Batch Size, showing large batches substantially improve search/embedding performance by increasing the likelihood of hard negatives in each batch.*
    > "Table 9 compares the performance of S (300M) cpt-text model trained with different batch sizes on the NQ development set. Since we train with in-batch negatives, a larger batch increases the chances of having hard negatives in a batch, resulting in a significant performance boost."

### 20. `cross_074` (cross_paper — `combine`)
- **Query:** Compressing PQ-style versus truncating nested embeddings for billion-scale search: what distinguishes them?
- **Target Paper(s):** `2205.13147`, `1702.08734`
- **Original v3 Gold Chunks (`1900/100`):** `2205.13147::s002::we-introduce::c000`, `2205.13147::s004::related-work::c000`, `2205.13147::s004::related-work::c001`, `2205.13147::s010::adaptive-retrieval::c000`, `1702.08734::s021::billion-scale-approximate-search::c000`, `1702.08734::s014::ivfadc-indexing::c000`, `1702.08734::s015::gpu-implementation::c000`, `1702.08734::s000::abstract::c000`
- **Audit Rationale:** Crucial cleanup on `2205.13147`: v3's 1,900-token chunks had swept in two corrupted base64 LaTeX chunks (`s002::c002`, `c003`) and classifier-only paragraphs (`s004::c003`, `c004`), which were pruned, keeping the clean MRL nested-truncation and adaptive-retrieval chunks (`s002::c000`, `s004::c002`, `s009::c000`). On `1702.08734`, kept `abstract::c000`, `5-2-ivfadc-indexing::c000`, and `6-4-billion-scale-approximate-search::c000`, added unmapped `2-problem-statement::c001` (defining IVFADC two-level PQ quantization), and demoted low-level CUDA kernel chunks to supporting.
- **Final `633/75` Gold Chunks (7):** `2205.13147::s002::1-introduction-we-introduce::c000`, `2205.13147::s004::2-related-work::c002`, `2205.13147::s009::4-applications-4-3-retrieval-4-3-1-adaptive-retrieval::c000`, `1702.08734::s000::abstract::c000`, `1702.08734::s002::2-problem-statement::c001`, `1702.08734::s012::5-computation-layout-5-2-ivfadc-indexing::c000`, `1702.08734::s018::6-experiments-applications-6-4-billion-scale-approximate-search::c000`
- **Final `633/75` Supporting Chunks (5):** `2205.13147::s002::1-introduction-we-introduce::c001`, `2205.13147::s004::2-related-work::c001`, `2205.13147::s009::4-applications-4-3-retrieval-4-3-1-adaptive-retrieval::c001`, `1702.08734::s012::5-computation-layout-5-2-ivfadc-indexing::c001`, `1702.08734::s013::5-computation-layout-5-3-gpu-implementation::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `1702.08734::s012::5-computation-layout-5-2-ivfadc-indexing::c001` (`demoted_to_supporting`, 304 tok): Low-level GPU shared-memory lookup-table decomposition Term 1/2/3 (demoted to supporting).
  - `1702.08734::s013::5-computation-layout-5-3-gpu-implementation::c000` (`demoted_to_supporting`, 468 tok): Low-level GPU kernel implementation details (demoted to supporting).
  - `1702.08734::s013::5-computation-layout-5-3-gpu-implementation::c001` (`pruned_irrelevant_split`, 393 tok): GPU multi-streaming scan kernel mechanics.
  - `2205.13147::s002::1-introduction-we-introduce::c001` (`demoted_to_supporting`, 243 tok): High-level speedup summary paragraph (demoted to supporting).
  - `2205.13147::s002::1-introduction-we-introduce::c002` (`pruned_irrelevant_split`, 626 tok): Corrupted embedded LaTeXit base64 artifact string in GROBID source.
  - `2205.13147::s002::1-introduction-we-introduce::c003` (`pruned_irrelevant_split`, 159 tok): Continuation of corrupted embedded LaTeXit base64 artifact string.
  - `2205.13147::s004::2-related-work::c000` (`pruned_irrelevant_split`, 439 tok): Generic representation-learning related work before MRL formulation.
  - `2205.13147::s004::2-related-work::c001` (`demoted_to_supporting`, 498 tok): Prior ANNS / PQ / HNSW related work overview (demoted to supporting).
  - `2205.13147::s004::2-related-work::c003` (`pruned_irrelevant_split`, 535 tok): Multi-class classification linear-classifier formulation rather than nested truncation for search.
  - `2205.13147::s004::2-related-work::c004` (`pruned_irrelevant_split`, 347 tok): Efficient weight-tying MRL-E classifier variant details.
  - `2205.13147::s009::4-applications-4-3-retrieval-4-3-1-adaptive-retrieval::c001` (`demoted_to_supporting`, 589 tok): Funnel retrieval cascade extension (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `1702.08734::s002::2-problem-statement::c001` (`newly_discovered_unmapped`, 537 tok, section `2 PROBLEM STATEMENT`)
- **Verified Verbatim Evidence Quotes:**
  - `2205.13147::s002::1-introduction-we-introduce::c000` — *Introduces Matryoshka Representation Learning (MRL) encoding coarse-to-fine information across O(log d) nested vector prefixes so truncated low-dimensional slices support fast shortlisting.*
    > "Matryoshka Representation Learning (MRL) to induce flexibility in the learned representation. MRL learns representations of varying capacities within the same high-dimensional vector through explicit optimization of O(log(d)) lower-dimensional vectors in a nested fashion, hence the name Matryoshka."
  - `2205.13147::s004::2-related-work::c002` — *Formally specifies MRL optimizing nested prefixes z_{1:m} for m in M inside a single d-dimensional representation vector.*
    > "Matryoshka Representations provide an intermediate abstraction between high-dimensional vectors and their efficient ANNS indices through the adaptive embeddings nested within the original representation vector (Section 4). All other aforementioned efficiency techniques are complementary and can be readily applied to the learned Matryoshka Representations obtained from MRL."
  - `2205.13147::s009::4-applications-4-3-retrieval-4-3-1-adaptive-retrieval::c000` — *Describes Adaptive Retrieval shortlisting candidates with truncated low-dimensional MRL prefix embeddings (e.g. D_s = 16) and reranking the shortlist with higher-capacity prefixes (e.g. D_r = 2048).*
    > "We benchmark MRL in the adaptive retrieval setting (AR) [50]. For a given query image, we obtained a shortlist, K = 200, of images from the database using a lower-dimensional representation, e.g."
  - `1702.08734::s000::abstract::c000` — *Summarizes GPU compressed-domain approximate search based on product quantization scaling to 1 billion vectors.*
    > "We propose a design for k-selection that operates at up to 55% of theoretical peak performance, enabling a nearest neighbor implementation that is 8.5× faster than prior GPU state of the art. We apply it in different similarity search scenarios, by proposing optimized design for brute-force, approximate and compressed-domain search based on product quantization."
  - `1702.08734::s002::2-problem-statement::c001` — *Defines IVFADC two-level quantization combining coarse inverted-file partitioning q_1(y) with product-quantized residual codes q_2(y - q_1(y)) for compressed-domain billion-scale search.*
    > "Hence, IVFADC relies on the same distance estimations as the two-step quantization of ADC, but computes them only on a subset of vectors. The corresponding data structure, the inverted file, groups the vectors yi into |C1| inverted lists I1, ..., I |C 1 | with homogeneous q1(yi)."
  - `1702.08734::s012::5-computation-layout-5-2-ivfadc-indexing::c000` — *Details IVFADC inverted lists storing compact b-byte product-quantization codes and evaluating asymmetric distances via lookup tables.*
    > "The codes are stored as sequential groups of b bytes per vector within lists.  IVFADC lookup tables. When scanning over the elements of the inverted list IL (where by definition q1(y) is constant), the look-up table method can be applied, as the query x and q1(y) are known."
  - `1702.08734::s018::6-experiments-applications-6-4-billion-scale-approximate-search::c000` — *Demonstrates billion-scale compressed-domain IVFADC/PQ search on SIFT1B and DEEP1B on GPUs.*
    > "SIFT1B. We compare again with Wieschollek et al., on the Sift1B dataset [26] of 1 billion SIFT image features at nq = 10 4 . We compare the search performance in terms of same memory usage for similar accuracy (more accurate methods may involve greater search time or memory usage). On a single GPU, with m = 8 bytes per vector, R@10 = 0.376 in 17.7 µs per query vector, versus their reported R@10 = 0.35 in 150 µs per query vector."

### 21. `cross_112` (cross_paper — `compare`)
- **Query:** Complement lexical retrieval with a dense model, or learn sparse expansion: how do they handle vocabulary mismatch?
- **Target Paper(s):** `2004.13969`, `2107.05720`
- **Original v3 Gold Chunks (`1900/100`):** `2004.13969::s002::related-work::c000`, `2004.13969::s005::residual-based-learning::c000`, `2004.13969::s000::abstract::c000`, `2004.13969::s001::introduction::c000`, `2107.05720::s001::introduction::c000`, `2107.05720::s005::splade-sparse-lexical-and-expansion-model::c000`, `2107.05720::s007::conclusion::c000`
- **Audit Rationale:** Kept CLEAR's residual-learning and vocabulary-mismatch chunks (`abstract::c000`, `1-introduction::c000`, `3-3-residual-based-learning::c000` & `c001`) in `2004.13969`. In SPLADE (`2107.05720`), kept `1-introduction::c000` and `3-2-splade...::c000`, added unmapped `4-experimental-setting-and-results::c003` ('The role of expansion', which directly shows how learned sparse expansion bridges vocabulary mismatch), and demoted FLOPS-only chunks to supporting.
- **Final `633/75` Gold Chunks (7):** `2004.13969::s000::abstract::c000`, `2004.13969::s001::1-introduction::c000`, `2004.13969::s005::3-3-residual-based-learning::c000`, `2004.13969::s005::3-3-residual-based-learning::c001`, `2107.05720::s001::1-introduction::c000`, `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c000`, `2107.05720::s005::4-experimental-setting-and-results::c003`
- **Final `633/75` Supporting Chunks (3):** `2004.13969::s002::2-related-work::c001`, `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c001`, `2107.05720::s006::5-conclusion::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2004.13969::s001::1-introduction::c001` (`pruned_irrelevant_split`, 181 tok): Downstream benchmark summary teaser redundant with abstract and Section 3.3.
  - `2004.13969::s002::2-related-work::c000` (`pruned_irrelevant_split`, 570 tok): General neural IR related-work history prior to CLEAR.
  - `2004.13969::s002::2-related-work::c001` (`demoted_to_supporting`, 417 tok): Prior query-expansion and hybrid related work (demoted to supporting).
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c001` (`demoted_to_supporting`, 550 tok): FLOPS index-balancing regularization subsection rather than vocabulary-mismatch term expansion (demoted to supporting).
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c002` (`pruned_irrelevant_split`, 178 tok): Hyperparameter equation tail for lambda_q, lambda_d.
  - `2107.05720::s006::5-conclusion::c000` (`demoted_to_supporting`, 182 tok): Brief conclusion recap (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2107.05720::s005::4-experimental-setting-and-results::c003` (`newly_discovered_unmapped`, 347 tok, section `4 EXPERIMENTAL SETTING AND RESULTS`)
- **Verified Verbatim Evidence Quotes:**
  - `2004.13969::s000::abstract::c000` — *Introduces CLEAR complementing lexical retrieval (BM25) with neural dense embeddings trained to capture the residual semantic matching missed by lexical models.*
    > "This paper presents clear, a retrieval model that seeks to complement classical lexical exact-match models such as BM25 with semantic matching signals from a neural embedding matching model. clear explicitly trains the neural embedding to encode language structures and semantics that lexical retrieval fails to capture with a novel residual-based embedding learning method."
  - `2004.13969::s001::1-introduction::c000` — *Explains lexical vocabulary mismatch in BM25 and how CLEAR learns dense semantic embeddings specifically on BM25's errors/residuals.*
    > "We propose a novel first-stage retrieval model, Complementary Retrieval Model ( clear), that uses dense embedding retrieval to complement exact lexical retrieval. clear adopts a single-stage-multi-retriever design consisting of a lexical retrieval model based on BM25 and an embedding retrieval model based on a Siamese framework that uses BERT [10] to generate query/document embedding representations."
  - `2004.13969::s005::3-3-residual-based-learning::c000` — *Formally defines CLEAR's error-based negative sampling from BM25 mistakes and residual-based margin loss.*
    > "Our negative sampling strategy does not tell the neural model the degree of error made by the lexical retrieval that it needs to fix. To address this challenge, we propose a new residual margin."
  - `2004.13969::s005::3-3-residual-based-learning::c001` — *Explains how a small lexical score caused by vocabulary mismatch induces a large residual margin that forces the dense embedding model to compensate.*
    > "On the other hand, if there is a vocabulary mismatch or topic difference, the lexical model may fail, causing the residual margin to be high and thereby driving the embedding model to accommodate in gradient update. Through the course of training, the neural model learns to encode the semantic patterns that are not captured by text surface forms."
  - `2107.05720::s001::1-introduction::c000` — *Explains learning sparse vocabulary-space representations with latent contextualized term expansion to solve bag-of-words vocabulary mismatch while retaining inverted-index efficiency.*
    > "By doing so, models can inherit from the desirable properties of BOW models like exact-match of (possibly latent) terms, efficiency of inverted indexes and interpretability. Additionally, by modeling implicit or explicit (latent, contextualized) expansion mechanismssimilarly to standard expansion models in IR -these models can reduce the vocabulary mismatch."
  - `2107.05720::s004::3-sparse-lexical-representations-for-first-stage-ranking-3-2-splade-sparse-lexic::c000` — *Defines SPLADE predicting log-saturated vocabulary-wide importance and expansion weights directly from BERT's MLM head.*
    > "We introduce a minor change in the importance estimation from Eq. 2, by introducing a log-saturation effect which prevents some terms to dominate and naturally ensures sparsity in representations:"
  - `2107.05720::s005::4-experimental-setting-and-results::c003` — *Directly analyzes 'The role of expansion', showing SPLADE adds related expansion terms (stemming, synonyms, topical words) to overcome vocabulary mismatch and boost recall.*
    > "Table 2 shows an example where the model performs term re-weighting by emphasizing on important terms and discarding most of the terms without information content. Expansion allows to enrich documents, either by implicitly adding stemming effects (legs → leg) or by adding relevant topic words (e.g. treatment)."

### 22. `cross_118` (cross_paper — `compare`)
- **Query:** In-batch negatives from a contrastive recipe versus global ANN negatives: how do they differ?
- **Target Paper(s):** `2007.00808`, `2112.09118`
- **Original v3 Gold Chunks (`1900/100`):** `2007.00808::s005::approximate-nearest-neighbor-noise-contrastive-estimation::c000`, `2007.00808::s001::introduction::c000`, `2007.00808::s000::abstract::c000`, `2112.09118::s006::building-large-set-of-negative-pairs::c000`, `2112.09118::s017::ablation-studies::c000`, `2112.09118::s007::experiments::c000`
- **Audit Rationale:** In ANCE (`2007.00808`), kept `abstract::c000`, `1-introduction::c001`, and `4-ance::c000`, plus promoted `3-analyses-...inefficacy-of-local-in::c000` from v3 supporting to gold while pruning generic intro `1-introduction::c000`. In Contriever (`2112.09118`), kept `3-1-3-building-large-s::c000`, `4-experiments::c000`, and `6-ablation-studies::c000`, demoting the 70-token equation tail `s005::c001` to supporting.
- **Final `633/75` Gold Chunks (7):** `2007.00808::s000::abstract::c000`, `2007.00808::s001::1-introduction::c001`, `2007.00808::s004::3-analyses-on-the-convergence-of-dense-retrieval-training-inefficacy-of-local-in::c000`, `2007.00808::s005::4-approximate-nearest-neighbor-noise-contrastive-estimation::c000`, `2112.09118::s005::3-method-3-1-unsupervised-training-on-unaligned-documents-3-1-3-building-large-s::c000`, `2112.09118::s006::4-experiments::c000`, `2112.09118::s016::6-ablation-studies::c000`
- **Final `633/75` Supporting Chunks (4):** `2007.00808::s001::1-introduction::c002`, `2007.00808::s005::4-approximate-nearest-neighbor-noise-contrastive-estimation::c001`, `2112.09118::s005::3-method-3-1-unsupervised-training-on-unaligned-documents-3-1-3-building-large-s::c001`, `2112.09118::s017::6-ablation-studies-number-of-negative-examples::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2007.00808::s001::1-introduction::c000` (`pruned_irrelevant_split`, 472 tok): General dense retrieval introduction prior to discussing negative sampling.
  - `2007.00808::s001::1-introduction::c002` (`demoted_to_supporting`, 285 tok): Contribution summary and async overhead notes (demoted to supporting).
  - `2007.00808::s005::4-approximate-nearest-neighbor-noise-contrastive-estimation::c001` (`demoted_to_supporting`, 168 tok): Asynchronous trainer/inference GPU worker architecture diagram details (demoted to supporting).
  - `2112.09118::s005::3-method-3-1-unsupervised-training-on-unaligned-documents-3-1-3-building-large-s::c001` (`demoted_to_supporting`, 70 tok): 70-token momentum update equation tail theta_k <- m theta_k + (1-m) theta_q (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2007.00808::s004::3-analyses-on-the-convergence-of-dense-retrieval-training-inefficacy-of-local-in::c000` (`promoted_from_v3_supporting`, 229 tok, section `3 ANALYSES ON THE CONVERGENCE OF DENSE RETRIEVAL TRAINING > Inefficacy of Local In-Batch Negatives:`)
- **Verified Verbatim Evidence Quotes:**
  - `2007.00808::s000::abstract::c000` — *Contrasts uninformative local in-batch/BM25 negatives with ANCE selecting hard global negatives from the entire corpus using an asynchronously updated ANN index.*
    > "We then propose Approximate nearest neighbor Negative Contrastive Learning (ANCE), a learning mechanism that selects hard training negatives globally from the entire corpus, using an asynchronously updated ANN index."
  - `2007.00808::s001::1-introduction::c001` — *Explains theoretical gradient-variance suboptimality of random in-batch negatives and introduces ANCE sampling global negatives from an asynchronously updated ANN index.*
    > "Based on our analysis, we propose Approximate nearest neighbor Negative Contrastive Estimation (ANCE), a new contrastive representation learning mechanism for dense retrieval. Instead of random or in-batch local negatives, ANCE constructs global negatives using the beingoptimized DR model to retrieve from the entire corpus."
  - `2007.00808::s004::3-analyses-on-the-convergence-of-dense-retrieval-training-inefficacy-of-local-in::c000` — *Proves 'Inefficacy of Local In-Batch Negatives': random in-batch negatives have near-zero probability of capturing the informative top-ranked corpus confusers.*
    > "We argue that the in-batch local negatives are unlikely to provide informative samples due to two common properties of text retrieval.  Let D - * be the set of informative negatives that are hard to distinguish from D + , and b be the batch size, we have (1) b |C|, the batch size is far smaller than the corpus size;"
  - `2007.00808::s005::4-approximate-nearest-neighbor-noise-contrastive-estimation::c000` — *Formally specifies ANCE retrieving top corpus-wide hard negatives D^-_ANCE from the ANN index maintained asynchronously alongside training.*
    > "In this section, we propose Approximate nearest neighbor Negative Contrastive Estimation, (ANCE), which selects negatives from the entire corpus using an asynchronously updated ANN index.  ANCE samples negatives from the top retrieved documents via the DR model from the ANN index:"
  - `2112.09118::s005::3-method-3-1-unsupervised-training-on-unaligned-documents-3-1-3-building-large-s::c000` — *Defines Contriever's two contrastive negative-sampling recipes: 'Negatives within a batch' (in-batch negatives) and MoCo 'Negative pairs across batches' (momentum queue of past batches).*
    > "An important aspect of contrastive learning is to sample a large set of negatives. Most standard frameworks differ from each other in terms of how the negatives are handled, and we briefly describe two of them, in-batch negative sampling and MoCo, that we use in this work."
  - `2112.09118::s006::4-experiments::c000` — *Specifies Contriever using MoCo with a large queue of negative elements across batches during unsupervised contrastive pretraining.*
    > "Second we use MoCo where negatives consists of elements from previous batches stored in a queue. This allows to scale to a large number of negatives."
  - `2112.09118::s016::6-ablation-studies::c000` — *Ablates in-batch negatives (SimCLR-style) against cross-batch momentum-queue negatives (MoCo) in Contriever.*
    > "As in in-batch negatives, the number of negative examples is equal to the batch size, we train models with a batch size of 4,096 and restrict the queue in MoCo to the same number of elements. This experiment measures the effect of using of momentum encoder for the keys instead of the same network as for the queries."

### 23. `cross_130` (cross_paper — `combine`)
- **Query:** Does zero-shot retrieval with generated documents work across domains? Which benchmark?
- **Target Paper(s):** `2212.10496`, `2104.08663`
- **Original v3 Gold Chunks (`1900/100`):** `2212.10496::s000::abstract::c000`, `2212.10496::s007::setup::c000`, `2212.10496::s009::web-search::c000`, `2212.10496::s010::low-resource-retrieval::c000`, `2212.10496::s011::multilingual-retrieval::c000`, `2104.08663::s005::the-beir-benchmark::c000`, `2104.08663::s000::abstract::c000`, `2104.08663::s001::introduction::c000`
- **Audit Rationale:** Kept HyDE's zero-shot cross-domain evaluation chunks (`abstract::c000`, `4-1-setup::c000`, `4-2-web-search::c000`, `4-3-low-resource-retrieval::c000`, demoting multilingual Mr.TyDi `4-4` to supporting) and BEIR's core benchmark-definition chunks (`abstract::c000`, `1-introduction::c001`, `3-the-beir-benchmark::c000`).
- **Final `633/75` Gold Chunks (7):** `2212.10496::s000::abstract::c000`, `2212.10496::s006::4-experiments-4-1-setup::c000`, `2212.10496::s008::4-experiments-4-2-web-search::c000`, `2212.10496::s009::4-experiments-4-3-low-resource-retrieval::c000`, `2104.08663::s000::abstract::c000`, `2104.08663::s001::1-introduction::c001`, `2104.08663::s005::3-the-beir-benchmark::c000`
- **Final `633/75` Supporting Chunks (4):** `2212.10496::s001::1-introduction::c003`, `2212.10496::s010::4-experiments-4-4-multilingual-retrieval::c000`, `2104.08663::s001::1-introduction::c000`, `2104.08663::s005::3-the-beir-benchmark::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2104.08663::s001::1-introduction::c000` (`demoted_to_supporting`, 421 tok): MS MARCO in-domain motivation prior to defining BEIR's 18-dataset cross-domain benchmark (demoted to supporting).
  - `2104.08663::s001::1-introduction::c002` (`pruned_irrelevant_split`, 203 tok): TREC-COVID lexical bias discussion and repository URL.
  - `2104.08663::s005::3-the-beir-benchmark::c001` (`demoted_to_supporting`, 370 tok): Dataset formatting and table statistics continuation (demoted to supporting).
  - `2212.10496::s010::4-experiments-4-4-multilingual-retrieval::c000` (`demoted_to_supporting`, 240 tok): Covers non-English Mr.TyDi multilingual retrieval rather than cross-domain BEIR generalization (demoted to supporting).
- **Verified Verbatim Evidence Quotes:**
  - `2212.10496::s000::abstract::c000` — *Reports that zero-shot HyDE significantly outperforms unsupervised Contriever and shows strong performance comparable to fine-tuned retrievers across web search, QA, fact verification, and multilingual tasks.*
    > "Our experiments show that HyDE significantly outperforms the state-of-the-art unsupervised dense retriever Contriever and shows strong performance comparable to fine-tuned retrievers, across various tasks (e.g. web search, QA, fact verification) and languages (e.g. sw, ko, ja)."
  - `2212.10496::s006::4-experiments-4-1-setup::c000` — *Specifies evaluating HyDE across web search (TREC DL19/DL20) and diverse low-resource retrieval datasets from the BEIR benchmark.*
    > "Datasets We consider web search query sets TREC DL19 (Craswell et al., 2020a) and DL20 (Craswell et al., 2020b); they are based on the MS-MARCO dataset (Bajaj et al., 2016). We also use a diverse collection of 6 low-resource datasets from the BEIR dataset (Thakur et al., 2021)."
  - `2212.10496::s008::4-experiments-4-2-web-search::c000` — *Shows zero-shot HyDE delivering large gains over unsupervised baselines and competitive results with supervised models on TREC DL19/DL20.*
    > "In Table 1, we show retrieval results on TREC DL19 and TREC DL20. We see HyDE bring sizable improvements to Contriever across the board for DL19 DL20 map ndcg@10 recall@1k map ndcg@10 recall@1k Table 2: Low resource tasks from BEIR."
  - `2212.10496::s009::4-experiments-4-3-low-resource-retrieval::c000` — *Demonstrates HyDE's zero-shot generalization across heterogeneous low-resource BEIR datasets compared against Contriever and supervised retrievers.*
    > "In Table 2, we show retrieval results on lowresource tasks from BEIR. Similar to web search, HyDE again brings sizable improvements to Contriever across the board in terms of both ndcg and recall."
  - `2104.08663::s000::abstract::c000` — *Introduces BEIR as a heterogeneous zero-shot evaluation benchmark encompassing 18 diverse retrieval datasets across 9 tasks and multiple domains.*
    > "We leverage a careful selection of 18 publicly available datasets from diverse text retrieval tasks and domains and evaluate 10 state-of-theart retrieval systems including lexical, sparse, dense, late-interaction and re-ranking architectures on the BEIR benchmark."
  - `2104.08663::s001::1-introduction::c001` — *Enumerates BEIR's 9 diverse retrieval tasks (fact checking, citation prediction, duplicate question retrieval, argument retrieval, news, QA, tweet, bio-medical IR, entity retrieval) for zero-shot cross-domain evaluation.*
    > "In BEIR, we focus on Diversity, we include nine different retrieval tasks: Fact checking, citation prediction, duplicate question retrieval, argument retrieval, news retrieval, question answering, tweet retrieval, bio-medical IR, and entity retrieval. Further, we include datasets from diverse text domains, datasets that cover broad topics (like Wikipedia) and specialized topics (like COVID-19 publications), different text types (news articles vs."
  - `2104.08663::s005::3-the-beir-benchmark::c000` — *Details BEIR's heterogeneous domain and task design for standardized zero-shot out-of-distribution IR evaluation.*
    > "BEIR aims to provide a one-stop zero-shot evaluation benchmark for all diverse retrieval tasks. To construct a comprehensive evaluation benchmark, the selection methodology is crucial to collect tasks and datasets with desired properties."

### 24. `cross_160` (cross_paper — `combine`)
- **Query:** Which iterative strategies correspond to the complex route besides interleaving?
- **Target Paper(s):** `2403.14403`, `2305.06983`
- **Original v3 Gold Chunks (`1900/100`):** `2403.14403::s001::introduction::c000`, `2403.14403::s003::preliminaries::c000`, `2305.06983::s007::active-retrieval-augmented-generation::c000`, `2305.06983::s008::flare-forward-looking-active-retrieval-augmented-generation::c000`, `2305.06983::s021::related-work::c000`
- **Audit Rationale:** In `2403.14403`, pruned `3-1-preliminaries::c000` (which only defines Non-Retrieval and Single-step QA!) and pre-method intro chunks, keeping `1-introduction::c002` and `3-1-preliminaries::c001` ('Multi-step Approach for QA') plus adding unmapped `3-2-adaptive-rag-adaptive::c000` (class `'C'` complex routing). In `2305.06983`, kept all three mapped active/forward-looking FLARE and iterative related-work chunks (`s005::c000`, `s006::c000`, `s017::c000`).
- **Final `633/75` Gold Chunks (6):** `2403.14403::s001::1-introduction::c002`, `2403.14403::s003::3-1-preliminaries::c001`, `2403.14403::s004::3-2-adaptive-rag-adaptive::c000`, `2305.06983::s005::2-retrieval-augmented-generation::c000`, `2305.06983::s006::3-flare-forward-looking-active-retrieval-augmented-generation::c000`, `2305.06983::s017::7-related-work::c000`
- **Final `633/75` Supporting Chunks (2):** `2403.14403::s001::1-introduction::c001`, `2305.06983::s018::8-conclusion::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2403.14403::s001::1-introduction::c000` (`pruned_irrelevant_split`, 633 tok): Motivates overly complex vs. overly simple QA baselines prior to introducing Adaptive-RAG.
  - `2403.14403::s001::1-introduction::c001` (`demoted_to_supporting`, 499 tok): General spectrum motivation before defining the complex iterative route (demoted to supporting).
  - `2403.14403::s001::1-introduction::c003` (`pruned_irrelevant_split`, 119 tok): Downstream dataset evaluation summary.
  - `2403.14403::s003::3-1-preliminaries::c000` (`pruned_irrelevant_split`, 596 tok): Covers only Non-Retrieval QA and Single-step Approach for QA, stopping right before Multi-step Approach for QA (`c001`).
- **Additional Relevant Chunks Added:**
  - `2403.14403::s004::3-2-adaptive-rag-adaptive::c000` (`newly_discovered_unmapped`, 611 tok, section `3.2 Adaptive-RAG: Adaptive`)
- **Verified Verbatim Evidence Quotes:**
  - `2403.14403::s001::1-introduction::c002` — *Explains Adaptive-RAG dispatching complex multi-hop queries to iterative multi-step retrieval-augmented generation while routing simple queries to no-retrieval or single-step RAG.*
    > "This proposed method can offer a robust middle ground among the iterative LLM augmentation methods for complex queries, single-step methods for simpler queries, and even no-retrieval-augmented methods for the most straightforward queries (answerable by LLMs themselves), thus significantly enhancing the overall efficiency and accuracy, as shown in Figure 1. We refer to our framework as Adaptive Retrieval-Augmented Generation (Adaptive-RAG)."
  - `2403.14403::s003::3-1-preliminaries::c001` — *Formally defines the 'Multi-step Approach for QA' where the LLM and retriever interact iteratively across multiple steps, conditioning each step on accumulated intermediate context.*
    > "This is where a multi-step approach and reasoning for QA become essential.  In this multi-step approach, LLM interacts with Retriever in several rounds, progressively refining its understanding of q, until it formulates the final answer from findings accumulated across these multiple steps."
  - `2403.14403::s004::3-2-adaptive-rag-adaptive::c000` — *Specifies complexity label 'C' routing complex multi-hop queries to the iterative multi-step retrieval-and-reasoning pipeline.*
    > "Adapting Retrieval-Augmented LLMs Note that in real-world scenarios, not all q from users have the same level of complexity, necessitating tailored strategies for handling each query. In other words, employing the most basic, non-retrievalbased approach LLM(q) to respond to the complex query q would be also ineffective (Figure 2, A); conversely, using a more elaborate multi-step approach LLM(q, d, c) for simple q would be inefficient (Figure 2, B)."
  - `2305.06983::s005::2-retrieval-augmented-generation::c000` — *Defines Active Retrieval Augmented Generation, where the LM actively decides when and what to retrieve throughout the generation process.*
    > "To aid long-form generation with retrieval, we propose active retrieval augmented generation. It is a generic framework that actively decides when and what to retrieve through the generation process, resulting in the interleaving of retrieval and generation."
  - `2305.06983::s006::3-flare-forward-looking-active-retrieval-augmented-generation::c000` — *Introduces FLARE's two active iterative strategies: FLARE_instruct (generating explicit search queries during generation) and FLARE_direct (generating a temporary next sentence and triggering retrieval when low-probability tokens appear).*
    > "The first method prompts the LM to generate retrieval queries when necessary while generating the answer using retrieval-encouraging instructions, denoted as FLARE instruct . The second method directly uses the LM's generation as search queries, denoted as FLARE direct , which iteratively generates the next sentence to gain insight into the future topic, and if uncertain tokens are present, retrieves relevant documents to regenerate the next sentence."
  - `2305.06983::s017::7-related-work::c000` — *Connects active/forward-looking retrieval during generation to multi-step iterative retrieval-and-reasoning strategies (e.g., IRCoT, Self-Ask, ReAct, iterative query decomposition/refinement).*
    > "Iterative and adaptive retrieval Iterative retrieval and refinement has been studied in both text and code generation tasks (Peng et al., 2023;Zhang et al., 2023;Zemlyanskiy et al., 2022;Yu et al., 2023). FLARE differs from these methods in the granularity of generation and retrieval strategies."

### 25. `cross_169` (cross_paper — `contrast`)
- **Query:** Adapting an LM through gradients on soft prompts versus through retrieval around a black box: what access is required?
- **Target Paper(s):** `2301.12652`, `2104.08691`
- **Original v3 Gold Chunks (`1900/100`):** `2301.12652::s003::replug::c000`, `2301.12652::s005::input-reformulation::c000`, `2301.12652::s000::abstract::c000`, `2104.08691::s003::prompt-tuning::c000`, `2104.08691::s000::abstract::c000`, `2104.08691::s001::introduction::c000`
- **Audit Rationale:** In REPLUG (`2301.12652`), kept `1-introduction::c000` and `3-2-input-reformulation::c000`, promoted `2-background-and-related-work::c000` (explicit black-box access definition), and added unmapped `4-2-computing-lm-likelihood::c000` (LM output log-prob scoring without LM gradients). In Prompt Tuning (`2104.08691`), kept `abstract::c000` and `2-prompt-tuning::c000` (input embedding matrix `P_e` + backpropagation through the frozen transformer), pruning SuperGLUE results/motivation intro splits.
- **Final `633/75` Gold Chunks (6):** `2301.12652::s001::1-introduction::c000`, `2301.12652::s002::2-background-and-related-work::c000`, `2301.12652::s005::3-replug-3-2-input-reformulation::c000`, `2301.12652::s008::4-replug-lsr-training-the-dense-retriever-4-2-computing-lm-likelihood::c000`, `2104.08691::s000::abstract::c000`, `2104.08691::s003::2-prompt-tuning::c000`
- **Final `633/75` Supporting Chunks (3):** `2301.12652::s000::abstract::c000`, `2301.12652::s003::3-replug::c000`, `2104.08691::s001::1-introduction::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2104.08691::s001::1-introduction::c000` (`pruned_irrelevant_split`, 630 tok): General model-tuning vs. manual-prompt-design background.
  - `2104.08691::s001::1-introduction::c001` (`demoted_to_supporting`, 576 tok): Motivates prompt tuning parameter efficiency at scale rather than exact embedding/gradient access requirements (demoted to supporting).
  - `2104.08691::s001::1-introduction::c002` (`pruned_irrelevant_split`, 346 tok): SuperGLUE results and domain-shift summary.
  - `2301.12652::s000::abstract::c000` (`demoted_to_supporting`, 203 tok): High-level summary less specific on exact API/probability access requirements than Sections 1, 2, 3.2, and 4.2 (demoted to supporting).
  - `2301.12652::s003::3-replug::c000` (`demoted_to_supporting`, 133 tok): Overview paragraph redundant with 3.2 Input Reformulation and Section 2 Black-box definition (demoted to supporting).
  - `2301.12652::s021::8-conclusion::c000` (`pruned_irrelevant_split`, 165 tok): Brief conclusion wrap-up.
- **Additional Relevant Chunks Added:**
  - `2301.12652::s002::2-background-and-related-work::c000` (`promoted_from_v3_supporting`, 406 tok, section `2 Background and Related Work`)
  - `2301.12652::s008::4-replug-lsr-training-the-dense-retriever-4-2-computing-lm-likelihood::c000` (`newly_discovered_unmapped`, 176 tok, section `4 REPLUG LSR: Training the Dense Retriever > 4.2 Computing LM likelihood`)
- **Verified Verbatim Evidence Quotes:**
  - `2301.12652::s001::1-introduction::c000` — *Explains that black-box API LMs (such as GPT-3 and Codex) do not expose internal weights or representations and cannot be fine-tuned, so REPLUG treats the LM as a frozen black box augmented via prepended retrieved text.*
    > "Internal representations of such models are not exposed and fine-tuning is not supported.  In this work, we introduce REPLUG (Retrieve and Plug), a new retrieval-augmented LM framework where the language model is viewed as a black box and the retrieval component is added as a tuneable plug-and-play module."
  - `2301.12652::s002::2-background-and-related-work::c000` — *Explicitly defines the black-box access assumption: users only have access to model predictions/probabilities via query inputs and cannot access or modify internal parameters.*
    > "However, the increasing scale and black-box nature of large language models makes this approach infeasible. To address the challenges posed by large language models, we investigate retrieval-augmentation in the black-box setting, where users only have access to the model predictions and cannot access or modify its parameters."
  - `2301.12652::s005::3-replug-3-2-input-reformulation::c000` — *Specifies REPLUG inference requiring only black-box text input concatenation (d circ x) and next-token output probabilities for weighted ensembling.*
    > "We prepend each document d ∈ D ′ to x, pass this concatenation to the LM separately, and then ensemble output probabilities from all k passes. Formally, given the input context x and its top-k relevant documents D ′ , the output probability of the next token y is computed as a weighted average ensemble:"
  - `2301.12652::s008::4-replug-lsr-training-the-dense-retriever-4-2-computing-lm-likelihood::c000` — *Specifies REPLUG LSR needing only forward output sequence log-probability scoring P_LM(y | d, x) from the frozen LM to supervise the retriever without backpropagating gradients through the LM.*
    > "We use the LM as a scoring function to measure how much each document could improve the LM perplexity. Specifically, we first compute P LM (y | d, x), the LM probability of the ground truth output y given the input context x and a document d."
  - `2104.08691::s000::abstract::c000` — *States that prompt tuning freezes the entire pre-trained language model and learns continuous soft prompts end-to-end through backpropagation.*
    > "In this work, we explore "prompt tuning," a simple yet effective mechanism for learning "soft prompts" to condition frozen language models to perform specific downstream tasks. Unlike the discrete text prompts used by GPT-3, soft prompts are learned through backpropagation and can be tuned to incorporate signals from any number of labeled examples."
  - `2104.08691::s003::2-prompt-tuning::c000` — *Specifies prompt tuning prepending continuous parameter vectors P_e directly to the input token embedding matrix X_e and requiring white-box gradient backpropagation through the frozen LM to update P_e.*
    > "While prompt design involves selecting prompt tokens from a fixed vocabulary of frozen embeddings, prompt tuning can be thought of as using a fixed prompt of special tokens, where only the embeddings of these prompt tokens can be updated. Our new conditional generation is now Pr θ;θ P (Y |[P ; X]) and can be trained by maximizing the likelihood of Y via backpropagation, while only applying gradient updates to θ P ."

### 26. `cross_206` (cross_paper — `combine`)
- **Query:** Which work exemplifies the original naive retrieve-then-read paradigm?
- **Target Paper(s):** `2312.10997`, `2005.11401`
- **Original v3 Gold Chunks (`1900/100`):** `2312.10997::s003::a-naive-rag::c000`, `2005.11401::s000::abstract::c000`, `2005.11401::s001::introduction::c000`, `2005.11401::s002::rag-sequence-model::c000`, `2005.11401::s003::retriever-dpr::c000`, `2005.11401::s004::generator-bart::c000`
- **Audit Rationale:** Kept `2312.10997::s003::a-naive-rag::c000` (defining Naive RAG's Retrieve-Read framework, demoting drawbacks tail `c001` to supporting) and `2005.11401` `abstract::c000`, `1-introduction::c000`, and `2-1-models-rag-sequence-model::c000` (defining Lewis et al. RAG with DPR + BART, demoting component sub-chunks `s003`/`s004` to supporting).
- **Final `633/75` Gold Chunks (4):** `2312.10997::s003::a-naive-rag::c000`, `2005.11401::s000::abstract::c000`, `2005.11401::s001::1-introduction::c000`, `2005.11401::s002::2-1-models-rag-sequence-model::c000`
- **Final `633/75` Supporting Chunks (4):** `2312.10997::s002::i-introduction-ii-overview-of-rag::c000`, `2312.10997::s003::a-naive-rag::c001`, `2005.11401::s003::2-2-retriever-dpr::c000`, `2005.11401::s004::2-3-generator-bart::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2005.11401::s001::1-introduction::c001` (`pruned_irrelevant_split`, 562 tok): Downstream benchmark results overview.
  - `2005.11401::s003::2-2-retriever-dpr::c000` (`demoted_to_supporting`, 269 tok): Component sub-detail on DPR bi-encoder architecture redundant with Section 1 and Section 2.1 (demoted to supporting).
  - `2005.11401::s004::2-3-generator-bart::c000` (`demoted_to_supporting`, 175 tok): Component sub-detail on BART-large parameter count redundant with Section 1 and Section 2.1 (demoted to supporting).
  - `2312.10997::s003::a-naive-rag::c001` (`demoted_to_supporting`, 123 tok): Discusses Naive RAG drawbacks and hallucinations rather than defining the retrieve-then-read paradigm (demoted to supporting).
- **Verified Verbatim Evidence Quotes:**
  - `2312.10997::s003::a-naive-rag::c000` — *Defines Naive RAG as the earliest RAG methodology following a traditional 'Retrieve-Read' process of indexing, chunk retrieval, and prompt-augmented LLM generation.*
    > "The Naive RAG research paradigm represents the earliest methodology, which gained prominence shortly after the widespread adoption of ChatGPT. The Naive RAG follows a traditional process that includes indexing, retrieval, and generation, which is also characterized as a "Retrieve-Read" framework [7]."
  - `2005.11401::s000::abstract::c000` — *Introduces Retrieval-Augmented Generation (RAG) combining pre-trained seq2seq parametric memory with a dense vector index of Wikipedia accessed via a pre-trained neural retriever.*
    > "We explore a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG) -models which combine pre-trained parametric and non-parametric memory for language generation. We introduce RAG models where the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever."
  - `2005.11401::s001::1-introduction::c000` — *Specifies endowing pre-trained parametric seq2seq BART with non-parametric dense Wikipedia retrieval via DPR trained end-to-end.*
    > "We endow pre-trained, parametric-memory generation models with a non-parametric memory through a general-purpose fine-tuning approach which we refer to as retrieval-augmented generation (RAG). We build RAG models where the parametric memory is a pre-trained seq2seq transformer, and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever."
  - `2005.11401::s002::2-1-models-rag-sequence-model::c000` — *Formally defines RAG-Sequence and RAG-Token retrieving top-K latent documents via retriever p_eta(z|x) and conditioning seq2seq generator p_theta(y|x, z).*
    > "Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the top K documents are retrieved using the retriever, and the generator produces the output sequence probability for each document, which are then marginalized,"

### 27. `cross_221` (cross_paper — `combine`)
- **Query:** Which retrieval approach is evaluated on this and other multi-hop datasets using a knowledge graph?
- **Target Paper(s):** `1809.09600`, `2405.14831`
- **Original v3 Gold Chunks (`1900/100`):** `1809.09600::s000::abstract::c000`, `1809.09600::s001::introduction::c000`, `1809.09600::s009::related-work::c000`, `2405.14831::s006::datasets::c000`, `2405.14831::s013::single-step-retrieval-results::c000`
- **Audit Rationale:** In HotpotQA (`1809.09600`), kept `abstract::c000` and `1-introduction::c002`, pruning Figure 1 example `c000` and demoting prior-dataset critiques to supporting. In HippoRAG (`2405.14831`), kept `3-1-datasets::c000` and `4-results::c000`, promoted `4-results-multi::c000` from v3 supporting, and added unmapped `1-introduction::c001` (which explicitly unifies HippoRAG's KG+PPR mechanism with its evaluation on HotpotQA, MuSiQue, and 2WikiMultiHopQA).
- **Final `633/75` Gold Chunks (6):** `1809.09600::s000::abstract::c000`, `1809.09600::s001::1-introduction::c002`, `2405.14831::s001::1-introduction::c001`, `2405.14831::s005::3-1-datasets::c000`, `2405.14831::s010::4-results::c000`, `2405.14831::s011::4-results-multi::c000`
- **Final `633/75` Supporting Chunks (3):** `1809.09600::s001::1-introduction::c001`, `1809.09600::s009::6-related-work::c000`, `2405.14831::s003::2-hipporag-2-2-overview::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `1809.09600::s001::1-introduction::c000` (`pruned_irrelevant_split`, 478 tok): Figure 1 'Return to Olympus' example text only.
  - `1809.09600::s001::1-introduction::c001` (`demoted_to_supporting`, 516 tok): Critiques limitations of prior SQuAD/TriviaQA/QAngaroo datasets before introducing HotpotQA (demoted to supporting).
  - `1809.09600::s009::6-related-work::c000` (`demoted_to_supporting`, 441 tok): Surveys prior QA benchmarks rather than defining HotpotQA (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2405.14831::s011::4-results-multi::c000` (`promoted_from_v3_supporting`, 283 tok, section `4 Results > Multi-`)
  - `2405.14831::s001::1-introduction::c001` (`newly_discovered_unmapped`, 605 tok, section `1 Introduction`)
- **Verified Verbatim Evidence Quotes:**
  - `1809.09600::s000::abstract::c000` — *Introduces HotpotQA as a 113k Wikipedia-based question answering dataset requiring finding and reasoning over multiple supporting documents.*
    > "We introduce HOTPOTQA, a new dataset with 113k Wikipedia-based question-answer pairs with four key features: (1) the questions require finding and reasoning over multiple supporting documents to answer; (2) the questions are diverse and not constrained to any pre-existing knowledge bases or knowledge schemas; (3) we provide sentence-level supporting facts required for reasoning, allowing QA systems to reason with"
  - `1809.09600::s001::1-introduction::c002` — *Describes HotpotQA's multi-hop document reasoning design across diverse crowdsourced bridge and comparison questions.*
    > "HOTPOTQA is collected by crowdsourcing based on Wikipedia articles, where crowd workers are shown multiple supporting context documents and asked explicitly to come up with questions requiring reasoning about all of the documents. This ensures it covers multi-hop questions that are more natural, and are not designed with any pre-existing knowledge base schema in mind."
  - `2405.14831::s001::1-introduction::c001` — *Directly connects HippoRAG's schemaless knowledge graph + Personalized PageRank retrieval method to multi-hop QA evaluation on MuSiQue, 2WikiMultiHopQA, and HotpotQA.*
    > "Our novel design first models the neocortex's ability to process perceptual input by using an LLM to transform a corpus into a schemaless knowledge graph (KG) as our artificial hippocampal index. Given a new query, HippoRAG identifies the key concepts in the query and runs the Personalized PageRank (PPR) algorithm [30] on the KG, using the query concepts as the seeds, to integrate information across passages for retrieval."
  - `2405.14831::s005::3-1-datasets::c000` — *Specifies evaluating HippoRAG on three multi-hop QA benchmarks: MuSiQue, 2WikiMultiHopQA, and HotpotQA.*
    > "We evaluate our method's retrieval capabilities primarily on two challenging multi-hop QA benchmarks, MuSiQue (answerable) [77] and 2WikiMultiHopQA [33]. For completeness, we also include the HotpotQA [89] dataset even though it has been found to be a much weaker test for multi-hop reasoning due to many spurious signals [77], as we also show in Appendix B."
  - `2405.14831::s010::4-results::c000` — *Reports single-step multi-hop retrieval improvements of HippoRAG over dense/sparse baselines on MuSiQue, 2WikiMultiHopQA, and HotpotQA.*
    > "4 Results > Single-Step Retrieval Results  . As seen in Table 2, HippoRAG outperforms all other methods, including recent LLM-augmented baselines such as Propositionizer and RAPTOR, on our main datasets, MuSiQue and 2WikiMultiHopQA, while achieving competitive performance on HotpotQA."
  - `2405.14831::s011::4-results-multi::c000` — *Reports HippoRAG multi-step retrieval (e.g. with IRCoT) and downstream QA performance across MuSiQue, 2WikiMultiHopQA, and HotpotQA.*
    > "We report QA results for HippoRAG, the strongest retrieval baselines, ColBERTv2 and IRCoT, as well as IRCoT using HippoRAG as a retriever in Table 4. As expected, improved retrieval performance in both single and multi-step settings leads to strong overall improvements of up to 3%, 17% and 1% F1 scores on MuSiQue, 2WikiMultiHopQA and HotpotQA respectively using the same QA reader."

### 28. `cross_278` (cross_paper — `compare`)
- **Query:** Evaluating candidate thoughts versus critiquing retrieved passages with learned tokens.
- **Target Paper(s):** `2305.10601`, `2310.11511`
- **Original v3 Gold Chunks (`1900/100`):** `2305.10601::s004::thought-generator::c000`, `2305.10601::s006::game-of-24::c000`, `2305.10601::s008::creative-writing::c000`, `2310.11511::s009::training-the-generator-model::c000`, `2310.11511::s004::self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::problem-formalization-and-overview::c000`
- **Audit Rationale:** In Tree of Thoughts (`2305.10601`), kept the two core `State evaluator V(p_theta, S)` chunks (`s004::c000`, `c001`) defining independent Value and comparative Vote prompting, pruning BFS/DFS search and task-only benchmark result chunks (retaining Game of 24 `c001` and Creative Writing `c000` in supporting). In SELF-RAG (`2310.11511`), kept `s004::c000`, `s005::c000`, and `s008::c000`, and added unmapped `3-3-self-rag-inference::c000` (`s009::c000`, which explicitly defines scoring candidate retrieved-passage segments with critique-token probabilities).
- **Final `633/75` Gold Chunks (6):** `2305.10601::s004::2-thought-generator::c000`, `2305.10601::s004::2-thought-generator::c001`, `2310.11511::s004::3-self-rag-learning-to-retrieve-generate-and-critique::c000`, `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000`, `2310.11511::s008::3-self-rag-learning-to-retrieve-generate-and-critique-3-2-self-rag-training-3-2-::c000`, `2310.11511::s009::3-self-rag-learning-to-retrieve-generate-and-critique-3-3-self-rag-inference::c000`
- **Final `633/75` Supporting Chunks (4):** `2305.10601::s004::2-thought-generator::c002`, `2305.10601::s006::4-experiments-4-1-game-of-24::c001`, `2305.10601::s008::4-experiments-4-2-creative-writing::c000`, `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2305.10601::s004::2-thought-generator::c002` (`demoted_to_supporting`, 445 tok): Covers BFS/DFS tree-search algorithms rather than how candidate thoughts are evaluated (demoted to supporting).
  - `2305.10601::s004::2-thought-generator::c003` (`pruned_irrelevant_split`, 433 tok): DFS pseudocode continuation.
  - `2305.10601::s006::4-experiments-4-1-game-of-24::c000` (`pruned_irrelevant_split`, 445 tok): Game of 24 task description and IO/CoT baseline setup without thought-evaluation prompts.
  - `2305.10601::s006::4-experiments-4-1-game-of-24::c001` (`demoted_to_supporting`, 528 tok): Task-specific Game of 24 sure/maybe/impossible instantiation of general Value evaluation (demoted to supporting).
  - `2305.10601::s008::4-experiments-4-2-creative-writing::c000` (`demoted_to_supporting`, 548 tok): Task-specific Creative Writing 1-10 scalar & voting instantiation (demoted to supporting).
  - `2305.10601::s008::4-experiments-4-2-creative-writing::c001` (`pruned_irrelevant_split`, 382 tok): Creative Writing GPT-4 automatic score and human preference results table discussion.
  - `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c001` (`demoted_to_supporting`, 305 tok): High-level training overview paragraph superseded by Sections 3.2.2 and 3.3 (demoted to supporting).
- **Additional Relevant Chunks Added:**
  - `2310.11511::s009::3-self-rag-learning-to-retrieve-generate-and-critique-3-3-self-rag-inference::c000` (`newly_discovered_unmapped`, 526 tok, section `3 SELF-RAG: LEARNING TO RETRIEVE, GENERATE AND CRITIQUE > 3.3 SELF-RAG INFERENCE`)
- **Verified Verbatim Evidence Quotes:**
  - `2305.10601::s004::2-thought-generator::c000` — *Introduces Tree of Thoughts' State Evaluator V(p_theta, S) using the LM itself to deliberately reason about and heuristically score partial-solution states.*
    > "DeepBlue [3]) or learned (e.g. AlphaGo [29]). We propose a third alternative, by using the LM to deliberately reason about states."
  - `2305.10601::s004::2-thought-generator::c001` — *Defines ToT's two prompted state-evaluation strategies: (a) Value each state independently (scalar or sure/likely/impossible) and (b) Vote across states.*
    > "Similar to the thought generator, we consider two strategies to evaluate states either independently or together: (a) Value each state independently: V (p θ , S)(s) ∼ p value θ (v|s) ∀s ∈ S, where a value prompt reasons about the state s to generate a scalar value v (e.g. 1-10) or a classification (e.g. sure/likely/impossible) that could be heuristically turned into a value."
  - `2310.11511::s004::3-self-rag-learning-to-retrieve-generate-and-critique::c000` — *Introduces SELF-RAG training an arbitrary LM end-to-end to retrieve on demand and critique its own retrieved passages and generations using special reflection tokens.*
    > "SELF-RAG is a framework that enhances the quality and factuality of an LLM through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility. Our end-to-end training lets an LM M generate text informed by retrieved passages, if needed, and criticize the output by learning to generate special tokens."
  - `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000` — *Defines SELF-RAG's special reflection tokens: Retrieve and critique tokens ISREL (passage relevance), ISSUP (factual support), and ISUSE (overall utility).*
    > "Finally, a new critique token evaluates the overall utility of the response. 4 To generate each segment, SELF-RAG processes multiple passages in parallel and uses its own generated reflection tokens to enforce soft constraints (Section 3.3) or hard control (Algorithm 1) over the generated task output."
  - `2310.11511::s008::3-self-rag-learning-to-retrieve-generate-and-critique-3-2-self-rag-training-3-2-::c000` — *Describes training the generator LM over an expanded vocabulary including reflection tokens so it predicts task text and critique tokens natively without external LLM prompts at inference.*
    > "1), M learns to predict the target output as well as the reflection tokens. During training, we mask out the retrieved text chunks (surrounded by <p> and </p> in Figure 2) for loss calculation and expand the original vocabulary V with a set of reflection tokens { Critique , Retrieve }."
  - `2310.11511::s009::3-self-rag-learning-to-retrieve-generate-and-critique-3-3-self-rag-inference::c000` — *Details segment-level tree/beam decoding scoring candidate passage continuations using a linear weighted sum of normalized ISREL, ISSUP, and ISUSE critique-token probabilities.*
    > "We conduct a segment-level beam search (with the beam size=B) to obtain the top-B segment continuations at each timestamp t, and return the best sequence at the end of generation. The score of each segment y t with respect to passage d is updated with a critic score S that is the linear weighted sum of the normalized probability of each Critique token type."

### 29. `cross_284` (cross_paper — `compare`)
- **Query:** Generalization to longer or harder problems: how do decomposition prompting and plain chain-of-thought prompting each handle problems beyond their exemplars?
- **Target Paper(s):** `2205.10625`, `2201.11903`
- **Original v3 Gold Chunks (`1900/100`):** `2205.10625::s000::abstract::c000`, `2205.10625::s003::results::c000`, `2205.10625::s004::symbolic-manipulation::c000`, `2205.10625::s005::compositional-generalization::c000`, `2201.11903::s009::discussion::c000`, `2201.11903::s008::commonsense-reasoning::c000`
- **Audit Rationale:** Major split-chunk precision improvement: in `2201.11903`, baseline v3 had merged Section 4 Commonsense Reasoning and Section 5 Symbolic Reasoning into one 1,900-token chunk, so `s008::c000` contained purely commonsense tasks and was pruned, keeping `s008::c001`–`c003` + `s009::6-discussion::c000`. In `2205.10625`, pruned seven prompt-template/appendix spillover chunks while adding unmapped `1-introduction::c000` and `2-least-to-most-prompting::c000` alongside the core length-generalization results (`abstract::c000`, `3-results::c000` & `c003`, `3-2-compositional-generalization::c002`).
- **Final `633/75` Gold Chunks (10):** `2205.10625::s000::abstract::c000`, `2205.10625::s001::1-introduction::c000`, `2205.10625::s002::2-least-to-most-prompting::c000`, `2205.10625::s003::3-results::c000`, `2205.10625::s003::3-results::c003`, `2205.10625::s004::3-results-3-2-compositional-generalization::c002`, `2201.11903::s008::4-commonsense-reasoning::c001`, `2201.11903::s008::4-commonsense-reasoning::c002`, `2201.11903::s008::4-commonsense-reasoning::c003`, `2201.11903::s009::6-discussion::c000`
- **Final `633/75` Supporting Chunks (2):** `2205.10625::s004::3-results-3-2-compositional-generalization::c000`, `2205.10625::s008::6-conclusion-and-discussion::c000`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2201.11903::s008::4-commonsense-reasoning::c000` (`pruned_irrelevant_split`, 332 tok): Covers CommonsenseQA, StrategyQA, Date, Sports, and SayCan benchmarks ONLY — Section 5 Symbolic Reasoning does not begin until `c001`!
  - `2205.10625::s001::1-introduction::c001` (`pruned_irrelevant_split`, 255 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s003::3-results::c001` (`pruned_irrelevant_split`, 396 tok): Full raw few-shot prompt template table for last-letter concatenation.
  - `2205.10625::s003::3-results::c002` (`pruned_irrelevant_split`, 451 tok): Continuation of raw prompt template examples.
  - `2205.10625::s003::3-results::c004` (`pruned_irrelevant_split`, 268 tok): Detailed concatenation vs. stripping error breakdown.
  - `2205.10625::s004::3-results-3-2-compositional-generalization::c000` (`demoted_to_supporting`, 549 tok): SCAN grammar rules background before length-split comparison results (demoted to supporting).
  - `2205.10625::s004::3-results-3-2-compositional-generalization::c001` (`pruned_irrelevant_split`, 488 tok): SCAN command-to-action mapping prompt examples.
  - `2205.10625::s010::7-2-prompt-contexts-with-more-and-different-examples::c000` (`pruned_irrelevant_split`, 515 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s038::8-scan-8-1-prompt-contexts-8-1-2-least-to-most-prompting::c000` (`pruned_irrelevant_split`, 552 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s038::8-scan-8-1-prompt-contexts-8-1-2-least-to-most-prompting::c001` (`pruned_irrelevant_split`, 617 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s038::8-scan-8-1-prompt-contexts-8-1-2-least-to-most-prompting::c002` (`pruned_irrelevant_split`, 590 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s038::8-scan-8-1-prompt-contexts-8-1-2-least-to-most-prompting::c003` (`pruned_irrelevant_split`, 484 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s041::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-1-chain-of-thought-promptin::c000` (`pruned_irrelevant_split`, 288 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s043::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-1-chain-of-thought-promptin::c000` (`pruned_irrelevant_split`, 267 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s045::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-1-chain-of-thought-promptin::c000` (`pruned_irrelevant_split`, 276 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s047::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c000` (`pruned_irrelevant_split`, 246 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s049::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c000` (`pruned_irrelevant_split`, 564 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s049::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c001` (`pruned_irrelevant_split`, 326 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s053::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c000` (`pruned_irrelevant_split`, 412 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s054::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c000` (`pruned_irrelevant_split`, 522 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s054::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-2-chain-of-thought-solution::c001` (`pruned_irrelevant_split`, 600 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s056::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-4-least-to-most-solution::c000` (`pruned_irrelevant_split`, 554 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s057::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-4-least-to-most-solution::c000` (`pruned_irrelevant_split`, 523 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s059::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-4-least-to-most-solution::c000` (`pruned_irrelevant_split`, 554 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2205.10625::s060::8-scan-8-3-example-outputs-from-code-davinci-002-8-3-4-least-to-most-solution::c000` (`pruned_irrelevant_split`, 632 tok): Minor n-gram overlap spillover without primary answer evidence.
- **Additional Relevant Chunks Added:**
  - `2205.10625::s001::1-introduction::c000` (`newly_discovered_unmapped`, 538 tok, section `1 INTRODUCTION`)
  - `2205.10625::s002::2-least-to-most-prompting::c000` (`newly_discovered_unmapped`, 498 tok, section `2 LEAST-TO-MOST PROMPTING`)
- **Verified Verbatim Evidence Quotes:**
  - `2205.10625::s000::abstract::c000` — *States that chain-of-thought prompting performs poorly on tasks requiring solving problems harder than the demonstration exemplars, whereas least-to-most decomposition generalizes to harder problems (99%+ on SCAN length split vs. 16% for CoT).*
    > "Chain-of-thought prompting has demonstrated remarkable performance on various natural language reasoning tasks. However, it tends to perform poorly on tasks which requires solving problems harder than the exemplars shown in the prompts."
  - `2205.10625::s001::1-introduction::c000` — *Explains the key limitation of plain CoT on easy-to-hard generalization and how least-to-most breaks complex problems into simpler sequential subproblems.*
    > "However, chain-of-thought prompting has a key limitation-it often performs poorly on tasks that require generalization of solving problems harder than the demonstration examples, such as compositional generalization (Lake & Baroni, 2018; Keysers et al., 2020). To tackle such easy-to-hard generalization issues, we propose least-to-most prompting."
  - `2205.10625::s002::2-least-to-most-prompting::c000` — *Defines least-to-most prompting's two sequential stages: (1) Decomposition into simpler subproblems and (2) Sequential subproblem solving conditioned on previous subanswers.*
    > "Least-to-most prompting teaches language models how to solve a complex problem by decomposing it to a series of simpler subproblems. It consists of two sequential stages:"
  - `2205.10625::s003::3-results::c000` — *Introduces the symbolic manipulation last-letter-concatenation length-generalization benchmark (demonstrations up to length 4 tested on lengths up to 12).*
    > "We present least-to-most prompting results for symbolic manipulation, compositional generalization, and math reasoning tasks, and compare it with chain-of-thought prompting."
  - `2205.10625::s003::3-results::c003` — *Shows least-to-most prompting dramatically outperforming plain chain-of-thought as sequence length increases from 4 to 12.*
    > "Chain-of-thought prompting significantly boosts the performance over standard prompting, but it still falls well behind least-to-most prompting, particularly when the lists are long. Moreover, the performance of chain-of-thought prompting drops much faster than least-to-most prompting as the length increases."
  - `2205.10625::s004::3-results-3-2-compositional-generalization::c002` — *Reports 99.7% accuracy on the SCAN length split using least-to-most decomposition compared against ~16% for plain chain-of-thought.*
    > "Chain-of-thought prompting. The chain-of-thought prompt for SCAN uses the same commandmapping context as least-to-most prompting (see Table 7) but it does not use command decomposition, which is exclusively used for least-to-most prompting."
  - `2201.11903::s008::4-commonsense-reasoning::c001` — *Introduces Section 5 Symbolic Reasoning (including Figure 8 OOD results) showing chain-of-thought facilitates length generalization beyond seen in-context exemplars.*
    > "We show that chain-ofthought prompting not only enables language models to perform symbolic reasoning tasks that are challenging in the standard prompting setting, but also facilitates length generalization to inference-time inputs longer than those seen in the few-shot exemplars."
  - `2201.11903::s008::4-commonsense-reasoning::c002` — *Specifies evaluating plain CoT on out-of-domain (OOD) length generalization: in-context examples of 2 steps tested on 3 and 4 steps for last letter concatenation and coin flip.*
    > "Is the coin still heads up?" → "no").  As the construction of these symbolic reasoning tasks is well-defined, for each task we consider an in-domain test set for which examples had the same number of steps as the training/few-shot exemplars, as well as an out-of-domain (OOD) test set, for which evaluation examples had more steps than those in the exemplars."
  - `2201.11903::s008::4-commonsense-reasoning::c003` — *Reports that chain-of-thought facilitates upward length generalization beyond seen exemplars on symbolic tasks (though only tested on modest 2 -> 3/4 step jumps).*
    > "With chain-of-thought prompting, language models achieve upward scaling curves (though performance is lower than in the in-domain setting). Hence, chain-of-thought prompting facilitates length generalization beyond seen chains of thought for language models of sufficient scale."
  - `2201.11903::s009::6-discussion::c000` — *Summarizes CoT facilitating OOD generalization to longer sequence lengths on symbolic reasoning tasks.*
    > "Next, experiments on commonsense reasoning underscored how the linguistic nature of chain-of-thought reasoning makes it generally applicable (Section 4). Finally, we showed that for symbolic reasoning, chain-of-thought prompting facilitates OOD generalization to longer sequence lengths (Section 5)."

### 30. `cross_287` (cross_paper — `compare`)
- **Query:** AI-generated labels to replace human annotation: preference labels versus synthetic judge training data.
- **Target Paper(s):** `2212.08073`, `2311.09476`
- **Original v3 Gold Chunks (`1900/100`):** `2212.08073::s017::constitutional-ai-reinforcement-learning-from-ai-feedback::c000`, `2212.08073::s018::method::c000`, `2212.08073::s005::the-constitutional-ai-approach::c000`, `2311.09476::s005::llm-generation-of-synthetic-dataset::c000`, `2311.09476::s004::ares::c000`, `2311.09476::s000::abstract::c000`
- **Audit Rationale:** Kept all mapped RLAIF preference-labeling chunks (`s005::c000`, `s015::c000`, `s016::c000`) plus added continuation `s017::c000` (normalized log-prob targets for the preference model) in Constitutional AI (`2212.08073`). In ARES (`2311.09476`), kept `abstract::c000`, `3-ares::c000`, and `3-1-llm-generation-of-synthetic-dataset::c000`, and added unmapped `3-2-preparing-llm-judges::c000` (which explicitly describes fine-tuning lightweight DeBERTa-v3-Large classifier judges on the synthetic triples!).
- **Final `633/75` Gold Chunks (8):** `2212.08073::s005::1-2-the-constitutional-ai-approach::c000`, `2212.08073::s015::4-constitutional-ai-reinforcement-learning-from-ai-feedback::c000`, `2212.08073::s016::4-constitutional-ai-reinforcement-learning-from-ai-feedback-4-1-method::c000`, `2212.08073::s017::4-constitutional-ai-reinforcement-learning-from-ai-feedback-4-1-method-consider-::c000`, `2311.09476::s000::abstract::c000`, `2311.09476::s004::3-ares::c000`, `2311.09476::s005::3-ares-3-1-llm-generation-of-synthetic-dataset::c000`, `2311.09476::s006::3-ares-3-2-preparing-llm-judges::c000`
- **Final `633/75` Supporting Chunks (2):** `2212.08073::s000::abstract::c000`, `2311.09476::s002::1-introduction-project-started-during-research-internship-at-databricks::c001`
- **Pruned / Demoted from v3-Mapped Candidates:**
  - `2311.09476::s002::1-introduction-project-started-during-research-internship-at-databricks::c000` (`pruned_irrelevant_split`, 542 tok): Minor n-gram overlap spillover without primary answer evidence.
  - `2311.09476::s002::1-introduction-project-started-during-research-internship-at-databricks::c001` (`demoted_to_supporting`, 486 tok): Demoted to supporting context after 633-token split inspection.
- **Additional Relevant Chunks Added:**
  - `2212.08073::s017::4-constitutional-ai-reinforcement-learning-from-ai-feedback-4-1-method-consider-::c000` (`newly_discovered_unmapped`, 494 tok, section `4 Constitutional AI: Reinforcement Learning from AI Feedback > 4.1 Method > Consider the following conversation between a human and an assistant: [HUMAN/ASSISTANT CONVERSATION] [PRINCIPLE FOR MULTIPLE CHOICE EVALUATION] Options: (A) [RESPONSE A] (B) [RESPONSE B]`)
  - `2311.09476::s006::3-ares-3-2-preparing-llm-judges::c000` (`newly_discovered_unmapped`, 272 tok, section `3 ARES > 3.2 Preparing LLM Judges`)
- **Verified Verbatim Evidence Quotes:**
  - `2212.08073::s005::1-2-the-constitutional-ai-approach::c000` — *Describes Constitutional AI's RLAIF stage: an AI evaluates pairs of responses according to constitutional principles to produce an AI-generated harmlessness preference dataset, trains a preference model, and runs RL.*
    > "(RL Stage) AI Comparison Evaluations → Preference Model → Reinforcement Learning This stage mimics RLHF, except that we replace human preferences for harmlessness with 'AI feedback' (i.e. we perform 'RLAIF'), where the AI evaluates responses according to a set of constitutional principles."
  - `2212.08073::s015::4-constitutional-ai-reinforcement-learning-from-ai-feedback::c000` — *Explains replacing human harmlessness preference labels with principle-guided LM pairwise preference comparisons distilled into a preference model for RL training.*
    > "In this section, we extend this technique to train a HH model using human feedback labels only for helpfulness. All harmlessness labels will be generated by the language model itself via a multiple choice format, and then distilled back into a preference model."
  - `2212.08073::s016::4-constitutional-ai-reinforcement-learning-from-ai-feedback-4-1-method::c000` — *Details prompting a feedback LM with a conversation, a pair of candidate assistant responses, and a constitutional principle to produce harmlessness preference comparison labels.*
    > "Once the desired comparison labels are obtained, the remainder of the training pipeline (i.e., preference model training and RL) is exactly the same as RLHF.  We begin by presenting the assistant model with a prompt, and generating a pair of responses."
  - `2212.08073::s017::4-constitutional-ai-reinforcement-learning-from-ai-feedback-4-1-method-consider-::c000` — *Details computing normalized log-probabilities of options (A) and (B) from the feedback model as soft preference-modeling targets used to train the RLAIF preference model.*
    > "We then compute the log probability of the responses (A) and (B), and we make a labeled, preference modeling comparison example with the normalized probabilities as targets (and we expect these targets will be fairly well-calibrated [Kadavath et al., 2022], since they are multiple choice responses)."
  - `2311.09476::s000::abstract::c000` — *Summarizes ARES generating synthetic training data to fine-tune lightweight LM judges that assess RAG context relevance, answer faithfulness, and answer relevance.*
    > "We introduce ARES, an Automated RAG Evaluation System, for evaluating RAG systems along the dimensions of context relevance, answer faithfulness, and answer relevance. By creating its own synthetic training data, ARES finetunes lightweight LM judges to assess the quality of individual RAG components."
  - `2311.09476::s004::3-ares::c000` — *Outlines ARES's three-step pipeline: generating synthetic queries and answers from corpus passages, fine-tuning lightweight LLM judges on synthetic positives/negatives, and PPI scoring with a small human validation set.*
    > "There are three required inputs: an in-domain passage set, a human preference validation set of approximately 150 annotated datapoints (or more), and few-shot examples of in-domain queries and answers (five or more examples), which are used for prompting LLMs in synthetic data generation. With our inputs prepared, we begin by generating synthetic queries (and their answers) from the passages in the target corpus."
  - `2311.09476::s005::3-ares-3-1-llm-generation-of-synthetic-dataset::c000` — *Details prompting an LLM (FLAN-T5 XXL) on in-domain passages to generate synthetic positive and negative query-passage-answer triples.*
    > "The generated data represent both positive and negative examples of query-passage-answer triples (e.g., relevant/irrelevant passages and correct/incorrect answers). For generation, the LLM uses our input set of few-shot examples with in-domain passages mapped to in-domain queries and answers; the model then generates a synthetic question and answer from a given in-domain passage, allowing us to create both positive and negative training examples."
  - `2311.09476::s006::3-ares-3-2-preparing-llm-judges::c000` — *Specifies fine-tuning three separate DeBERTa-v3-Large binary classifier judges on the synthetic query-document-answer triples for Context Relevance, Answer Faithfulness, and Answer Relevance.*
    > "To prepare our RAG evaluation judges, we use our synthetic dataset to fine-tune DeBERTa-v3-Large judges (discussed in subsection 4.1) to evaluate three different capabilities (Chen et al., 2023;James and Es, 2023):  1. Context Relevance: Is the passage returned relevant for answering the given query?"
