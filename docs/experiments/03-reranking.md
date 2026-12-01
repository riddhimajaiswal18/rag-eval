# 03 — Reranking

## Question

How much does cross-encoder reranking improve evidence ordering, and what query-time cost does it add?

## Setup

The current text retrieval modes apply a cross-encoder to retrieved candidates. A comparison should use the same query set, corpus/index version, candidate pool, and final K, then compare reranking on/off where supported. Measure candidate retrieval and reranking latency separately if instrumentation allows.

## Result

No controlled reranking-on versus reranking-off result is asserted here. Reranking is part of current retrieval behavior, not evidence by itself that quality improved.

## Takeaway

Reranking is an implemented second stage with a compute/latency cost. Quantify its effect through an ablation with a fixed candidate pool and report both quality and timing.
