# 04 — Qdrant quantization

## Question

How far can Qdrant vector quantization reduce actual collection storage while preserving retrieval quality and acceptable latency, and how much can the existing cross-encoder reranker recover from ranking changes among the retrieved candidates?

## Current state

This is a planned experiment. The uploader stores dense vectors as float32 and does not configure Qdrant quantization or report collection storage. `scripts/export_quantized_embeddings.py` writes an optional int8 archive from the float32 cache; that archive is not used for Qdrant retrieval. The float32 Qdrant collection is the unquantized baseline.

The planned iteration will sweep supported Qdrant quantization settings from lighter to more aggressive compression and compare the memory saved against any loss in candidate retrieval quality. For each setting, measure retrieval before and after the same text cross-encoder reranker used by the current pipeline. The reranker scores retrieved chunk text against the original query; it does not restore precision to the stored vectors or recover relevant chunks absent from the quantized candidate set. If testing Qdrant rescoring with original vectors, record that as a separate condition because retaining originals changes the memory trade-off.

## Protocol

1. Freeze corpus/chunk version, embedding cache, query set, labels, retrieval mode, filters, candidate depth, final K, and cross-encoder model/settings.
2. Preserve the unquantized float32 baseline. Test each quantization setting in an isolated collection or restorable snapshot; keep Qdrant rescoring with original vectors as a separately identified condition if included.
3. Record quantization and rescoring configuration, point count, server-reported vector/index/payload/disk/RAM storage where available, and build time.
4. Run the same queries for every condition. Report candidate-stage retrieval metrics and latency separately from final reranked metrics and end-to-end retrieval latency. Keep cross-encoder reranking policy and candidate budget fixed.
5. Compare the memory reduction with candidate recall, final ranking metrics, and latency to identify the useful compression/quality trade-off. Reranking can improve ordering only within the candidates it receives; it cannot recover relevant items missed at retrieval.
6. Label unavailable measurements and avoid substituting theoretical compression or archive size for observed Qdrant storage.

## Result and takeaway

No Qdrant quantization result is available to report. The int8 export's size/reconstruction diagnostics do not measure retrieval quality, latency, or Qdrant storage. The planned quantization sweep and reranking comparison have not been run.
