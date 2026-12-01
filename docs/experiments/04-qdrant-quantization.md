# 04 — Qdrant quantization

## Question

Can Qdrant vector quantization reduce actual collection storage while preserving retrieval quality and acceptable latency?

## Current state

This is a planned experiment. The uploader stores dense vectors as float32 and does not configure Qdrant quantization or report collection storage. `scripts/export_quantized_embeddings.py` writes an optional int8 archive from the float32 cache; that archive is not used for Qdrant retrieval.

## Protocol

1. Freeze corpus/chunk version, embedding cache, query set, labels, retrieval mode, filters, K, candidate depths, and required reranking.
2. Preserve an unquantized float32 baseline. Use a separate quantized collection or restorable snapshot.
3. Record Qdrant configuration, point count, server-reported vector/index/payload/disk/RAM storage where available, and build time.
4. Run the same queries and report eligible-query counts, retrieval metrics, and latency for both conditions.
5. Label unavailable measurements and avoid substituting theoretical compression or archive size for observed Qdrant storage.

## Result and takeaway

No Qdrant quantization result is available to report. The int8 export's size/reconstruction diagnostics do not measure retrieval quality, latency, or Qdrant storage.
