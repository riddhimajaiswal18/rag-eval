# Custom 4-Query Blind Decomposition vs. Previous 2B Decomposition & Single-Query 40/20

- **Collection:** `qwen3_grobid_633_recursive` (`corpus_version = ec81753db9890821291aef55a70914deeecd2e3317020c76a6a6462252db143a`)
- **Queries (`n = 4`, `12` total gold chunks):** `cross_006` (2 gold), `cross_025` (3 gold), `cross_008` (4 gold), `cross_011` (3 gold)
- **Un-truncated RRF:** Every method fuses **all** pooled candidates (`limit = None`, no top-K truncation during RRF) and also includes a **full-corpus (`all 2,519 chunks`)** mode so **12 / 12 (`100%`)** of gold chunks have an exact rank.

## 1. Macro Summary Across the 4 Queries (`12` Gold Chunks Total)

| Method | Mean Pool | Pool Gold (`micro`) | Pool R | R@15 | R@30 | R@50 | MRR@10 | MRR@30 | MRR@All | nDCG@10 | nDCG@30 | nDCG@All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Prev 2B Decomp (`20/5`, unwt `RRF k=15`) | 51.5 | `9/12` | 0.750 | 0.208 | **0.375** | 0.688 | 0.167 | 0.179 | 0.185 | 0.138 | **0.190** | 0.280 |
| 2. New LLM Decomp (`20/5`, unwt `RRF k=15` — 1:1 match) | 58.5 | `11/12` | 0.917 | 0.708 | **0.854** | 0.854 | 0.404 | 0.404 | 0.404 | 0.332 | **0.439** | 0.456 |
| 3. New LLM Decomp (`20/5`, `wRRF α=0.65, k=30`) | 58.5 | `11/12` | 0.917 | 0.708 | **0.708** | 0.771 | 0.553 | 0.553 | 0.553 | 0.379 | **0.468** | 0.523 |
| 4. New LLM Decomp (`20/5`, `wRRF α=0.90, k=60`) | 58.5 | `11/12` | 0.917 | 0.625 | **0.708** | 0.771 | 0.375 | 0.417 | 0.417 | 0.274 | **0.421** | 0.476 |
| 5. New LLM Decomp (`40/20`, unwt `RRF k=15`) | 126.0 | `12/12` | 1.000 | 0.688 | **0.854** | 0.938 | 0.408 | 0.408 | 0.408 | 0.398 | **0.451** | 0.488 |
| 6. New LLM Decomp (`40/20`, `wRRF α=0.65, k=30`) | 126.0 | `12/12` | 1.000 | 0.688 | **0.854** | 0.938 | 0.463 | 0.463 | 0.463 | 0.388 | **0.464** | 0.502 |
| 7. New LLM + Orig Query (`40/20`, `wRRF α=0.65, k=30`) | 138.8 | `12/12` | 1.000 | 0.771 | **0.938** | 1.000 | 0.333 | 0.356 | 0.356 | 0.291 | **0.473** | 0.492 |
| 8. New LLM Full-Corpus (`all 2519`, unwt `RRF k=15`) | 2519.0 | `12/12` | 1.000 | 0.688 | **0.854** | 0.917 | 0.358 | 0.358 | 0.358 | 0.388 | **0.445** | 0.483 |
| 9. New LLM Full-Corpus (`all 2519`, `wRRF α=0.65, k=30`) | 2519.0 | `12/12` | 1.000 | 0.688 | **1.000** | 1.000 | 0.317 | 0.317 | 0.317 | 0.359 | **0.479** | 0.479 |
| 10. Single-Query Orig (`40/20`, unwt `RRF k=15`) | 50.8 | `12/12` | 1.000 | 0.458 | **0.729** | 1.000 | 0.438 | 0.451 | 0.451 | 0.317 | **0.423** | 0.492 |
| 11. Single-Query Orig (`40/20`, `wRRF α=0.65, k=30`) | 50.8 | `12/12` | 1.000 | 0.583 | **1.000** | 1.000 | 0.312 | 0.329 | 0.329 | 0.295 | **0.458** | 0.458 |

## 2. Per-Query & Every-Gold-Chunk Exact RRF Ranks

### `cross_006` — Critique tokens in generator vs separate evaluator with web-search fallback
- **Original Query:** Two methods make RAG robust to poor retrieval: one has the generator itself emit critique tokens, another uses a separate evaluator with web-search fallback. How do the mechanisms differ?
- **Previous 2B Subqueries:**
  1. How do the mechanisms of having the generator produce critique tokens contribute to RAG robustness?
  2. How does employing a separate evaluator system with web-search fallback improve RAG robustness?
  3. What are the key differences between the two methods for enhancing RAG robustness?
- **New Blind-LLM Subqueries:**
  1. How does the generator use critique tokens to identify or respond to poor-quality or insufficient retrieved evidence?
  2. How does a separate evaluator assess retrieved evidence and trigger web-search fallback?
  3. How do the two approaches differ in architecture, decision-making, and handling insufficient evidence?

**Per-Subquery Raw Full-Corpus Ranks (Dense rank / BM25 rank out of 2,519 chunks):**

| Gold Chunk ID | Orig Q (`D / B`) | New SQ1 (`D / B`) | New SQ2 (`D / B`) | New SQ3 (`D / B`) |
| --- | :---: | :---: | :---: | :---: |
| `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000` | `#23 / #24` | `#3 / #3` | `#117 / #65` | `#305 / #597` |
| `2401.15884::s005::4-crag-4-1-overview-of-model-inference::c000` | `#11 / #115` | `#8 / #575` | `#6 / #15` | `#91 / #2189` |

**Fused RRF Rank of Every Gold Chunk (Un-truncated Pool):**

| Gold Chunk ID | Prev 2B (20/5, RRF15) | New LLM (20/5, RRF15) | New LLM (20/5, wRRF .65/30) | New LLM (40/20, wRRF .65/30) | New+Orig (40/20, wRRF .65/30) | New Full-2519 (wRRF .65/30) | Single 40/20 (wRRF .65/30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000` | **#42** *(/50)* | **#4** *(/63)* | **#5** *(/63)* | **#10** *(/140)* | **#12** *(/164)* | **#9** *(/2519)* | **#25** *(/54)* |
| `2401.15884::s005::4-crag-4-1-overview-of-model-inference::c000` | **#45** *(/50)* | **#10** *(/63)* | **#1** *(/63)* | **#2** *(/140)* | **#2** *(/164)* | **#2** *(/2519)* | **#15** *(/54)* |
| **Query `R@30` (`nDCG@30`)** | `R@30=0.00` (`nDCG=0.00`) | `R@30=1.00` (`nDCG=0.44`) | `R@30=1.00` (`nDCG=0.85`) | `R@30=1.00` (`nDCG=0.56`) | `R@30=1.00` (`nDCG=0.55`) | `R@30=1.00` (`nDCG=0.57`) | `R@30=1.00` (`nDCG=0.28`) |

### `cross_025` — Dense retrieval vs BM25 across different benchmarks
- **Original Query:** In-domain open-domain QA results show dense retrieval beating BM25, yet a heterogeneous benchmark shows a different picture. What is the difference?
- **Previous 2B Subqueries:**
  1. What is the performance difference between dense retrieval and BM25 in open-domain question-answering tasks? Specifically, how do these retrieval methods compare in terms of effectiveness and relevance?
  2. How do different types of benchmarks influence the observed performance of retrieval methods in open-domain QA?
  3. What factors contribute to the discrepancy between dense retrieval and BM25 in open-domain QA?
- **New Blind-LLM Subqueries:**
  1. How do dense retrieval and BM25 compare on in-domain open-domain QA benchmarks, including the reported datasets and evaluation results?
  2. How do dense retrieval and BM25 compare on heterogeneous benchmarks, including the reported datasets and evaluation results?
  3. What differences in benchmark composition or experimental conditions explain the contrasting retrieval performance, according to the papers?

**Per-Subquery Raw Full-Corpus Ranks (Dense rank / BM25 rank out of 2,519 chunks):**

| Gold Chunk ID | Orig Q (`D / B`) | New SQ1 (`D / B`) | New SQ2 (`D / B`) | New SQ3 (`D / B`) |
| --- | :---: | :---: | :---: | :---: |
| `2004.04906::s000::abstract::c000` | `#7 / #2` | `#1 / #1` | `#29 / #20` | `#981 / #827` |
| `2104.08663::s000::abstract::c000` | `#13 / #5` | `#25 / #51` | `#3 / #3` | `#53 / #287` |
| `2104.08663::s010::5-results-and-analysis::c001` | `#16 / #169` | `#23 / #134` | `#31 / #193` | `#58 / #1452` |

**Fused RRF Rank of Every Gold Chunk (Un-truncated Pool):**

| Gold Chunk ID | Prev 2B (20/5, RRF15) | New LLM (20/5, RRF15) | New LLM (20/5, wRRF .65/30) | New LLM (40/20, wRRF .65/30) | New+Orig (40/20, wRRF .65/30) | New Full-2519 (wRRF .65/30) | Single 40/20 (wRRF .65/30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2004.04906::s000::abstract::c000` | **#2** *(/38)* | **#5** *(/54)* | **#9** *(/54)* | **#4** *(/123)* | **#3** *(/128)* | **#8** *(/2519)* | **#2** *(/46)* |
| `2104.08663::s000::abstract::c000` | miss *(/38)* | **#8** *(/54)* | **#11** *(/54)* | **#8** *(/123)* | **#6** *(/128)* | **#6** *(/2519)* | **#6** *(/46)* |
| `2104.08663::s010::5-results-and-analysis::c001` | miss *(/38)* | miss *(/54)* | miss *(/54)* | **#23** *(/123)* | **#24** *(/128)* | **#29** *(/2519)* | **#24** *(/46)* |
| **Query `R@30` (`nDCG@30`)** | `R@30=0.33` (`nDCG=0.30`) | `R@30=0.67` (`nDCG=0.33`) | `R@30=0.67` (`nDCG=0.27`) | `R@30=1.00` (`nDCG=0.45`) | `R@30=1.00` (`nDCG=0.50`) | `R@30=1.00` (`nDCG=0.41`) | `R@30=1.00` (`nDCG=0.56`) |

### `cross_008` — Learned support-checking vs reference-free evaluation metric
- **Original Query:** How could support-checking of generated text against passages be both learned inside a model and measured by a reference-free metric?
- **Previous 2B Subqueries:**
  1. How can support-checking of generated text be learned inside a model through in-context learning and structured training techniques?
  2. How can support-checking of generated text be measured using a reference-free metric such as zero-shot or no-reference evaluation techniques?
  3. What are the methods for learning support-checking in a model?
- **New Blind-LLM Subqueries:**
  1. How does a model learn to determine whether generated statements are supported by retrieved passages, including its training or supervision approach?
  2. How does the reference-free metric measure whether generated text is supported by retrieved passages, and what inputs does it require?
  3. How do the learned support-checking mechanism and reference-free metric differ in methodology and purpose?

**Per-Subquery Raw Full-Corpus Ranks (Dense rank / BM25 rank out of 2,519 chunks):**

| Gold Chunk ID | Orig Q (`D / B`) | New SQ1 (`D / B`) | New SQ2 (`D / B`) | New SQ3 (`D / B`) |
| --- | :---: | :---: | :---: | :---: |
| `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000` | `#6 / #53` | `#14 / #3` | `#9 / #4` | `#35 / #583` |
| `2310.11511::s008::3-self-rag-learning-to-retrieve-generate-and-critique-3-2-self-rag-training-3-2-::c000` | `#17 / #167` | `#19 / #21` | `#153 / #69` | `#84 / #691` |
| `2309.15217::s004::3-evaluation-strategies::c000` | `#10 / #3` | `#152 / #25` | `#2 / #10` | `#56 / #16` |
| `2309.15217::s004::3-evaluation-strategies::c001` | `#29 / #177` | `#115 / #2` | `#30 / #12` | `#101 / #126` |

**Fused RRF Rank of Every Gold Chunk (Un-truncated Pool):**

| Gold Chunk ID | Prev 2B (20/5, RRF15) | New LLM (20/5, RRF15) | New LLM (20/5, wRRF .65/30) | New LLM (40/20, wRRF .65/30) | New+Orig (40/20, wRRF .65/30) | New Full-2519 (wRRF .65/30) | Single 40/20 (wRRF .65/30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2310.11511::s005::3-self-rag-learning-to-retrieve-generate-and-critique-3-1-problem-formalization-::c000` | **#63** *(/63)* | **#1** *(/61)* | **#1** *(/61)* | **#1** *(/119)* | **#2** *(/132)* | **#2** *(/2519)* | **#10** *(/54)* |
| `2310.11511::s008::3-self-rag-learning-to-retrieve-generate-and-critique-3-2-self-rag-training-3-2-::c000` | **#9** *(/63)* | **#57** *(/61)* | **#46** *(/61)* | **#63** *(/119)* | **#33** *(/132)* | **#27** *(/2519)* | **#19** *(/54)* |
| `2309.15217::s004::3-evaluation-strategies::c000` | **#6** *(/63)* | **#16** *(/61)* | **#13** *(/61)* | **#10** *(/119)* | **#7** *(/132)* | **#4** *(/2519)* | **#4** *(/54)* |
| `2309.15217::s004::3-evaluation-strategies::c001` | **#42** *(/63)* | **#15** *(/61)* | **#53** *(/61)* | **#15** *(/119)* | **#15** *(/132)* | **#12** *(/2519)* | **#29** *(/54)* |
| **Query `R@30` (`nDCG@30`)** | `R@30=0.50` (`nDCG=0.26`) | `R@30=0.75` (`nDCG=0.58`) | `R@30=0.50` (`nDCG=0.49`) | `R@30=0.75` (`nDCG=0.60`) | `R@30=0.75` (`nDCG=0.47`) | `R@30=1.00` (`nDCG=0.60`) | `R@30=1.00` (`nDCG=0.45`) |

### `cross_011` — Fixed evaluator-triggered fallback vs reasoning-driven search actions
- **Original Query:** How do a fixed evaluator-triggered fallback to web search and an LLM that chooses search actions through its own reasoning differ?
- **Previous 2B Subqueries:**
  1. How does a fixed evaluator-triggered fallback mechanism function in automated search systems?
  2. How does an LLM determine and execute search actions based on its internal reasoning processes?
  3. What are the differences between the two systems in terms of decision-making and execution?
- **New Blind-LLM Subqueries:**
  1. How does an evaluator-based RAG system determine that retrieved evidence is insufficient and trigger a predefined web-search fallback?
  2. How does a reasoning-driven LLM decide when to search, which search actions to take, and when to stop?
  3. How do the two approaches differ in control flow, autonomy, and decision-making?

**Per-Subquery Raw Full-Corpus Ranks (Dense rank / BM25 rank out of 2,519 chunks):**

| Gold Chunk ID | Orig Q (`D / B`) | New SQ1 (`D / B`) | New SQ2 (`D / B`) | New SQ3 (`D / B`) |
| --- | :---: | :---: | :---: | :---: |
| `2401.15884::s007::4-crag-4-3-action-trigger::c000` | `#32 / #5` | `#38 / #3` | `#116 / #33` | `#283 / #1167` |
| `2210.03629::s001::1-introduction::c004` | `#23 / #56` | `#858 / #828` | `#7 / #3` | `#36 / #127` |
| `2210.03629::s003::3-knowledge-intensive-reasoning-tasks-3-1-setup-action-space::c000` | `#6 / #10` | `#258 / #90` | `#12 / #5` | `#247 / #722` |

**Fused RRF Rank of Every Gold Chunk (Un-truncated Pool):**

| Gold Chunk ID | Prev 2B (20/5, RRF15) | New LLM (20/5, RRF15) | New LLM (20/5, wRRF .65/30) | New LLM (40/20, wRRF .65/30) | New+Orig (40/20, wRRF .65/30) | New Full-2519 (wRRF .65/30) | Single 40/20 (wRRF .65/30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2401.15884::s007::4-crag-4-3-action-trigger::c000` | **#21** *(/55)* | **#21** *(/56)* | **#54** *(/56)* | **#37** *(/122)* | **#18** *(/131)* | **#27** *(/2519)* | **#9** *(/49)* |
| `2210.03629::s001::1-introduction::c004` | **#24** *(/55)* | **#6** *(/56)* | **#10** *(/56)* | **#10** *(/122)* | **#14** *(/131)* | **#10** *(/2519)* | **#28** *(/49)* |
| `2210.03629::s003::3-knowledge-intensive-reasoning-tasks-3-1-setup-action-space::c000` | miss *(/55)* | **#11** *(/56)* | **#14** *(/56)* | **#23** *(/122)* | **#11** *(/131)* | **#24** *(/2519)* | **#2** *(/49)* |
| **Query `R@30` (`nDCG@30`)** | `R@30=0.67` (`nDCG=0.21`) | `R@30=1.00` (`nDCG=0.40`) | `R@30=0.67` (`nDCG=0.26`) | `R@30=0.67` (`nDCG=0.24`) | `R@30=1.00` (`nDCG=0.36`) | `R@30=1.00` (`nDCG=0.33`) | `R@30=1.00` (`nDCG=0.53`) |

