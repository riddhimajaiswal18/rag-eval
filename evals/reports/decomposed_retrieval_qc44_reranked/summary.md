# Decomposed QC44 retrieval ranking comparison

The same saved candidate pool (per-subquery BM25@5 ∪ dense@20) is evaluated in two orders: the original saved RRF ranking and the BAAI/bge-reranker-v2-m3 cross-encoder ranking. K=20/25/30 are prefixes; no retrieval or model inference was rerun for this extension. Labels are the corrected QC gold chunk sets for 44 complete questions.

Mean candidate precision/recall: 0.044/0.703; mean unique pool 38.80.

## Cross-encoder

| K | Chunk P | Chunk R | Chunk F1 | Hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required set coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.0716 | 0.6311 | 0.1262 | 0.8409 | 0.4135 | 0.6977 | 0.4194 | 0.1873 | 0.8977 | 0.8409 |
| 25 | 0.0602 | 0.6519 | 0.1085 | 0.8864 | 0.4155 | 0.7126 | 0.4260 | 0.1506 | 0.8977 | 0.8409 |
| 30 | 0.0512 | 0.6519 | 0.0938 | 0.8864 | 0.4155 | 0.7126 | 0.4260 | 0.1298 | 0.8977 | 0.8409 |

## Saved RRF reference (same candidate pools)

| K | Chunk P | Chunk R | Chunk F1 | Hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required set coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.0716 | 0.6254 | 0.1261 | 0.8636 | 0.3250 | 0.6145 | 0.3513 | 0.1681 | 0.8864 | 0.8182 |
| 25 | 0.0593 | 0.6386 | 0.1068 | 0.8636 | 0.3250 | 0.6246 | 0.3557 | 0.1369 | 0.8977 | 0.8409 |
| 30 | 0.0527 | 0.6633 | 0.0964 | 0.8864 | 0.3258 | 0.6387 | 0.3627 | 0.1217 | 0.8977 | 0.8409 |

All values are macro-averaged over 44 questions. Chunk metrics use binary corrected-gold chunk relevance; DCG gain is 1/log2(rank+1). Paper metrics deduplicate papers in the selected chunk prefix. Required-set coverage means at least one full `required_doc_sets` alternative appears. This is not answer accuracy. Candidate and gold label limitations apply: unlabelled chunks count as non-matches. The saved RRF ranking is only available through rank 30, which suffices for these K values.

Per-question JSONs include cross-encoder and RRF metrics at each K, plus the complete cross-encoder scored candidate order.
