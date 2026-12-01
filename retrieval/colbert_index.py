"""Build the optional Qdrant ColBERT multi-vector collection from current chunks."""
from __future__ import annotations

import os
import uuid
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from retrieval import qdrant_setup
from retrieval.search import COLBERT_COLLECTION_SUFFIX, COLBERT_MODEL, colbert_encode

COLBERT_DIMENSION = 128


def collection_name(base_collection: str | None = None) -> str:
    return f"{base_collection or qdrant_setup.collection_name_for()}{COLBERT_COLLECTION_SUFFIX}"


def ensure_colbert_collection(client: QdrantClient, name: str) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={
                "colbert": models.VectorParams(
                    size=COLBERT_DIMENSION,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                )
            },
        )
    else:
        info = client.get_collection(name)
        vectors = info.config.params.vectors
        vector = vectors.get("colbert") if isinstance(vectors, dict) else None
        if (
            vector is None
            or vector.size != COLBERT_DIMENSION
            or vector.multivector_config is None
            or vector.multivector_config.comparator != models.MultiVectorComparator.MAX_SIM
        ):
            raise ValueError(f"Collection {name!r} does not have the expected ColBERT MAX_SIM vector.")
    for field in ("corpus_version", "document_id", "colbert_model"):
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def index_colbert(batch_size: int = 16) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    missing = [key for key in ("QDRANT_URL", "QDRANT_API_KEY") if not os.getenv(key, "").strip()]
    if missing:
        raise ValueError(f"Missing Qdrant environment settings: {', '.join(missing)}")

    print("Validating current chunks and dense cache for corpus identity...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    name = collection_name()
    print(f"Indexing {len(chunks)} chunks with {COLBERT_MODEL} into {name!r}...", flush=True)
    # Multivector batches are much larger than the dense vectors and can take
    # longer than Qdrant client's short default request timeout to acknowledge.
    client = QdrantClient(
        url=os.environ["QDRANT_URL"].strip(),
        api_key=os.environ["QDRANT_API_KEY"].strip(),
        timeout=120,
    )
    try:
        ensure_colbert_collection(client, name)
        total = len(chunks)
        active_filter = models.Filter(must=[
            models.FieldCondition(key="corpus_version", match=models.MatchValue(value=version)),
            models.FieldCondition(key="colbert_model", match=models.MatchValue(value=COLBERT_MODEL)),
        ])
        existing: set[str] = set()
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=name,
                scroll_filter=active_filter,
                limit=512,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            existing.update(str(point.payload["chunk_id"]) for point in points if point.payload and point.payload.get("chunk_id"))
            if offset is None:
                break
        pending = [chunk for chunk in chunks if chunk["chunk_id"] not in existing]
        print(f"Resuming ColBERT indexing: {len(existing)}/{total} chunks already present.", flush=True)
        for start in range(0, len(pending), batch_size):
            stop = min(start + batch_size, len(pending))
            points: list[models.PointStruct] = []
            for chunk in pending[start:stop]:
                token_vectors = colbert_encode(chunk["text"], role="passage")
                if not token_vectors or any(len(vector) != COLBERT_DIMENSION for vector in token_vectors):
                    raise ValueError(f"Unexpected ColBERT vector shape for {chunk['chunk_id']!r}.")
                payload: dict[str, Any] = {
                    key: chunk[key]
                    for key in (
                        "chunk_id", "document_id", "section_title", "section_index",
                        "chunk_index", "token_count", "overlap_prev_tokens", "text",
                    )
                }
                payload["corpus_version"] = version
                payload["colbert_model"] = COLBERT_MODEL
                points.append(models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
                    vector={"colbert": np.asarray(token_vectors, dtype=np.float32).tolist()},
                    payload=payload,
                ))
            qdrant_setup.upsert_batch_with_retry(
                client, name, points, start, stop, len(pending)
            )
            print(f"ColBERT indexing progress: {len(existing) + stop}/{total} chunks indexed.", flush=True)

        count = client.count(collection_name=name, count_filter=active_filter, exact=True).count
        if count != total:
            raise RuntimeError(f"ColBERT index contains {count} points for this corpus; expected {total}.")
        print(f"Verified {count} ColBERT points in {name!r} for corpus {version[:12]}.", flush=True)
    finally:
        client.close()
