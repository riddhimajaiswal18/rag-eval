# 01 — Embedding model comparison

## Question

How do candidate embedding models trade off evidence retrieval quality and encoding/query cost on the evaluated paper corpus?

## Setup

The saved v2 comparison encoded 2,906 chunks from 64 candidate papers and evaluated 50 questions across Yuan-embedding-2.0-en, E5-Mistral-7B-Instruct, and Qwen3-Embedding-8B. Saved metrics are in `evals/embeddings/results_v2.csv` and related files.

## Result

| Model | Evidence recall@1 | @5 | @10 | Chunks/s | Encode time | Median query time |
|---|---:|---:|---:|---:|---:|---:|
| Yuan 0.8B fp16 | 0.143 | 0.363 | 0.490 | 17.6 | 164.8 s | 82.1 ms |
| E5 Mistral 7B 4-bit | 0.077 | 0.190 | 0.270 | 2.0 | 1,440.8 s | 155.4 ms |
| Qwen3 8B 4-bit | 0.210 | 0.530 | 0.687 | 1.1 | 2,578.4 s | 181.6 ms |

These are saved historical measurements, not a new run. The rankings predate section-qualified chunk IDs and need reproduction against a consistent current corpus before being treated as a current comparison.

## Takeaway

In that run Qwen had the highest evidence recall and Yuan had lower encoding and median query times. The choice of Qwen for the current embedding path is a workload trade-off, not a general model ranking. See [evaluation methodology](../evaluation-methodology.md).
