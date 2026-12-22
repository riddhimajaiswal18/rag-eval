"""Dense, BM25, hybrid, ColBERT multivector, and cross-encoder retrieval."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import httpx
try:  # Support both ``python retrieval/search.py`` and package imports.
    from .qdrant_setup import collection_name_for
except ImportError:
    from qdrant_setup import collection_name_for
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from preprocessing.config import MAX_SEQ_LENGTH

QWEN_MODEL = "Qwen/Qwen3-Embedding-8B"
COLBERT_MODEL = "colbert-ir/colbertv2.0"
COLBERT_COLLECTION_SUFFIX = "_colbert"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 2048
RERANKER_BATCH_SIZE = 1
RERANKER_PRECISION = "float16"
QUERY_HTTP_ATTEMPTS = 3


class Retriever:
    def __init__(self, collection: str, corpus_version: str, model_name: str = QWEN_MODEL):
        missing = [key for key in ("QDRANT_URL", "QDRANT_API_KEY") if not os.getenv(key)]
        if missing:
            raise ValueError(f"Missing Qdrant environment settings: {', '.join(missing)}")
        self.client = QdrantClient(
            url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"]
        )
        self.http_client = httpx.Client(timeout=60.0)
        self.collection = collection
        self.version = corpus_version
        self.model_name = model_name
        self.encoder = None

    def close(self) -> None:
        """Close the pooled HTTP and Qdrant clients when this retriever is retired."""
        self.http_client.close()
        self.client.close()

    def encode_query(self, query: str) -> list[float]:
        if self.encoder is None:
            if self.model_name == QWEN_MODEL:
                import torch
                from transformers import BitsAndBytesConfig

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "Qwen3-Embedding-8B query encoding requires CUDA with the configured 4-bit loader."
                    )
                self.encoder = SentenceTransformer(
                    self.model_name,
                    model_kwargs={
                        "quantization_config": BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,
                        ),
                        "torch_dtype": torch.float16,
                    },
                    device="cuda",
                    tokenizer_kwargs={"padding_side": "left"},
                    trust_remote_code=True,
                )
                self.encoder.max_seq_length = MAX_SEQ_LENGTH
            else:
                self.encoder = SentenceTransformer(self.model_name, trust_remote_code=True)
        elif self.encoder.device.type != "cuda":
            self.encoder.to("cuda")
        vector = self.encoder.encode_query(query, normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32).tolist()

    def _filter(self, document_id: str | None = None) -> models.Filter:
        conditions = [models.FieldCondition(
            key="corpus_version", match=models.MatchValue(value=self.version)
        )]
        if document_id:
            conditions.append(models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id)
            ))
        return models.Filter(must=conditions)

    def _filter_json(self, document_id: str | None = None) -> dict[str, Any]:
        must: list[dict[str, Any]] = [
            {"key": "corpus_version", "match": {"value": self.version}}
        ]
        if document_id:
            must.append({"key": "document_id", "match": {"value": document_id}})
        return {"must": must}

    def _colbert_search(self, query: str, limit: int, document_id: str | None) -> list[dict[str, Any]]:
        query_vectors = colbert_encode(query, role="query")
        filters = self._filter(document_id).must or []
        filters.append(models.FieldCondition(
            key="colbert_model", match=models.MatchValue(value=COLBERT_MODEL)
        ))
        response = self.client.query_points(
            collection_name=f"{self.collection}{COLBERT_COLLECTION_SUFFIX}",
            query=query_vectors,
            using="colbert",
            query_filter=models.Filter(must=filters),
            limit=limit,
            with_payload=True,
        )
        return [
            {"id": str(point.id), "score": float(point.score), **(point.payload or {})}
            for point in response.points
        ]

    def _query_text_api(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """Call Qdrant's Query API for BM25 text queries.

        qdrant-client versions before their TextQuery model was generated still
        support the server API; send its documented JSON directly in that case.
        """
        base_url = os.environ["QDRANT_URL"].rstrip("/")
        headers = {"api-key": os.environ["QDRANT_API_KEY"], "Content-Type": "application/json"}
        url = f"{base_url}/collections/{self.collection}/points/query"
        last_error: Exception | None = None
        for attempt in range(QUERY_HTTP_ATTEMPTS):
            try:
                response = self.http_client.post(url, json=body, headers=headers)
                if response.is_error:
                    detail = response.text[:1000]
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = RuntimeError(
                            f"HTTP {response.status_code} from Qdrant: {detail}"
                        )
                    else:
                        raise RuntimeError(
                            f"Qdrant rejected the query with HTTP {response.status_code}: {detail}"
                        )
                else:
                    break
            except httpx.TransportError as exc:
                last_error = exc
            if attempt + 1 < QUERY_HTTP_ATTEMPTS:
                time.sleep(2**attempt)
        else:
            raise RuntimeError(
                f"Qdrant query for collection {self.collection!r} failed after "
                f"{QUERY_HTTP_ATTEMPTS} attempts: {last_error}"
            ) from last_error
        result = response.json().get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else []
        return [{"id": str(point.get("id")), "score": float(point.get("score", 0)), **(point.get("payload") or {})} for point in points]

    def _text_search(self, query: str, limit: int, document_id: str | None) -> list[dict[str, Any]]:
        return self._query_text_api({
            "query": {"text": query},
            "using": "text",
            "filter": self._filter_json(document_id),
            "limit": limit,
            "with_payload": True,
        })

    def _hybrid_search(
        self,
        query: str,
        vector: list[float],
        limit: int,
        document_id: str | None,
        dense_limit: int,
        bm25_limit: int,
    ) -> list[dict[str, Any]]:
        query_filter = self._filter_json(document_id)
        return self._query_text_api({
            "prefetch": [
                {"query": vector, "using": "dense", "filter": query_filter, "limit": dense_limit},
                {"query": {"text": query}, "using": "text", "filter": query_filter, "limit": bm25_limit},
            ],
            "query": {"fusion": "rrf"},
            "filter": query_filter,
            "limit": limit,
            "with_payload": True,
        })

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        limit: int = 100,
        document_id: str | None = None,
        candidate_limit: int | None = None,
        unique_documents: bool = False,
        dense_candidate_limit: int | None = None,
        bm25_candidate_limit: int | None = None,
        reranker_model: str = RERANKER_MODEL,
        reranker_max_length: int | None = RERANKER_MAX_LENGTH,
        reranker_batch_size: int = RERANKER_BATCH_SIZE,
    ) -> list[dict[str, Any]]:
        retrieval_limit = candidate_limit if candidate_limit is not None else limit
        if retrieval_limit < limit:
            raise ValueError("candidate_limit must be at least limit")

        common = dict(query_filter=self._filter(document_id), limit=retrieval_limit, with_payload=True)
        if mode == "dense":
            qvec = self.encode_query(query)
            response = self.client.query_points(
                collection_name=self.collection, query=qvec, using="dense", **common
            )
            candidates = [{"id": str(p.id), "score": float(p.score), **(p.payload or {})} for p in response.points]
        elif mode == "bm25":
            candidates = self._text_search(query, retrieval_limit, document_id)
        elif mode == "hybrid":
            qvec = self.encode_query(query)
            candidates = self._hybrid_search(
                query,
                np.asarray(qvec, dtype=np.float32).tolist(),
                retrieval_limit,
                document_id,
                dense_limit=dense_candidate_limit if dense_candidate_limit is not None else retrieval_limit,
                bm25_limit=bm25_candidate_limit if bm25_candidate_limit is not None else retrieval_limit,
            )
        elif mode == "colbert":
            candidates = self._colbert_search(query, retrieval_limit, document_id)
        else:
            raise ValueError("mode must be dense, bm25, or hybrid")
        if (
            reranker_model == RERANKER_MODEL
            and reranker_max_length == RERANKER_MAX_LENGTH
            and reranker_batch_size == RERANKER_BATCH_SIZE
        ):
            ranked = rerank(query, candidates)
        else:
            ranked = rerank(
                query, candidates, reranker_model, reranker_max_length, reranker_batch_size
            )
        if unique_documents:
            selected: list[dict[str, Any]] = []
            seen_documents: set[str] = set()
            for item in ranked:
                # Keep records without a paper ID distinct by their chunk/point ID.
                document_key = str(item.get("document_id") or item.get("chunk_id") or item.get("id"))
                if document_key in seen_documents:
                    continue
                seen_documents.add(document_key)
                selected.append(item)
                if len(selected) == limit:
                    break
            return selected
        return ranked[:limit]


@lru_cache(maxsize=4)
def _load_reranker(model_name: str, max_length: int | None = RERANKER_MAX_LENGTH) -> CrossEncoder:
    import torch

    return CrossEncoder(
        model_name,
        max_length=max_length,
        model_kwargs={"torch_dtype": getattr(torch, RERANKER_PRECISION)},
    )


def _sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping an unbounded cross-encoder logit to (0, 1)."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str = RERANKER_MODEL,
    max_length: int | None = RERANKER_MAX_LENGTH,
    batch_size: int = RERANKER_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Always cross-encoder rerank the retrieved candidate set and retain logits."""
    if not candidates:
        return []
    model = _load_reranker(model_name, max_length)
    if model.device.type != "cuda":
        model.to("cuda")
    pairs = [(query, item["text"]) for item in candidates]
    scores = model.predict(pairs, batch_size=batch_size)
    ranked: list[dict[str, Any]] = []
    for raw_score, item in sorted(zip(scores, candidates), key=lambda pair: float(pair[0]), reverse=True):
        logit = float(raw_score)
        ranked.append({**item, "rerank_score": logit, "rerank_prob": _sigmoid(logit)})
    return ranked


@lru_cache(maxsize=1)
def _load_colbert_model(model_name: str):
    try:
        from fastembed import LateInteractionTextEmbedding
    except ImportError as exc:
        raise RuntimeError(
            "ColBERT mode requires the optional FastEmbed dependency. Install it with `uv sync --extra colbert`."
        ) from exc
    return LateInteractionTextEmbedding(model_name)


def colbert_encode(text: str, model_name: str = COLBERT_MODEL, role: str = "passage") -> list[list[float]]:
    """Encode ColBERT token vectors for Qdrant MAX_SIM multi-vector search."""
    model = _load_colbert_model(model_name)
    if role == "query":
        vector = next(model.query_embed(text))
    elif role == "passage":
        # ColBERTv2's encoder has a finite token window. Keep all text from the
        # project's much larger chunks by embedding overlapping short windows.
        windows = _passage_windows(text)
        vector = np.concatenate(list(model.passage_embed(windows)), axis=0)
    else:
        raise ValueError("role must be 'query' or 'passage'")
    return np.asarray(vector, dtype=np.float32).tolist()


def _passage_windows(text: str, max_chars: int = 900, overlap_chars: int = 100) -> list[str]:
    if not text.strip():
        return []
    windows: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        window = text[start:end].strip()
        if window:
            windows.append(window)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Query text (positional form retained for compatibility).")
    parser.add_argument("--query", dest="query_text", help="Query text.")
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid", "colbert"), default="hybrid")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--version", help="Optional corpus_version; inferred from the selected local corpus cache by default.")
    args = parser.parse_args()
    query = args.query_text or args.question
    if not query:
        parser.error("provide --query or a positional query")
    if args.query_text and args.question:
        parser.error("provide either --query or a positional query, not both")
    collection = collection_name_for()
    version = args.version
    if not version:
        try:
            from . import qdrant_setup
        except ImportError:
            import qdrant_setup

        chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
        version = qdrant_setup.corpus_version(chunks, metadata)
    if not version:
        raise RuntimeError("Could not determine the selected corpus version; pass --version explicitly.")
    retriever = Retriever(collection, version)
    try:
        hits = retriever.search(query, args.mode, args.limit)
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
