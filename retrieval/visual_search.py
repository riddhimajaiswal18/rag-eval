"""ColPali-family visual multi-vector indexing and query retrieval."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sentence_transformers import MultiVectorEncoder

ROOT = Path(__file__).resolve().parents[1]
REGIONS_PATH = ROOT / "preprocessing" / "data" / "visual_regions" / "regions.jsonl"
EMBEDDINGS_ROOT = ROOT / "preprocessing" / "data" / "visual_embeddings"
DEFAULT_VISUAL_MODEL = "models/colqwen3"
DEFAULT_MAX_PIXELS = 1_048_576
VISUAL_QUERY_ATTEMPTS = 4
RETRY_BASE_DELAY_SECONDS = 1.0
RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def visual_max_pixels() -> int:
    value = int(os.getenv("VISUAL_MAX_PIXELS", str(DEFAULT_MAX_PIXELS)))
    if value < 1:
        raise ValueError("VISUAL_MAX_PIXELS must be a positive integer")
    return value


def visual_model_name() -> str:
    value = os.getenv("VISUAL_EMBEDDING_MODEL", DEFAULT_VISUAL_MODEL)
    candidate = Path(value)
    if not candidate.is_absolute():
        local_candidate = ROOT / candidate
        if local_candidate.exists():
            return candidate.as_posix()
    return value


def visual_collection_name() -> str:
    return os.getenv("QDRANT_VISUAL_COLLECTION", "colpali_visual_regions")


def model_slug(model_name: str | None = None) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model_name or visual_model_name()).strip("-")


def model_load_location(model_name: str) -> str:
    candidate = Path(model_name)
    if not candidate.is_absolute():
        local_candidate = ROOT / candidate
        if local_candidate.exists():
            return str(local_candidate.resolve())
    return model_name


def read_regions(path: Path = REGIONS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Visual region manifest not found: {path}. Run scripts/extract_visual_regions.py first.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row.get("region_id") for row in rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("Visual manifest contains missing or duplicate region_id values.")
    return rows


def _image_path(record: dict[str, Any]) -> Path:
    path = (ROOT / record["crop_uri"]).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Crop path escapes the repository root: {record['crop_uri']!r}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Visual crop missing for {record['region_id']}: {path}")
    return path


def _vector_cache_path(record: dict[str, Any], model_name: str) -> Path:
    key = hashlib.sha256(record["region_id"].encode("utf-8")).hexdigest()
    return EMBEDDINGS_ROOT / model_slug(model_name) / f"{key}.npy"


def _load_vector_cache(
    record: dict[str, Any], model_name: str, max_pixels: int
) -> np.ndarray | None:
    path = _vector_cache_path(record, model_name)
    metadata_path = path.with_suffix(".json")
    if not path.exists() or not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("crop_sha256") != record.get("crop_sha256")
                or metadata.get("model") != model_name
                or metadata.get("max_pixels") != max_pixels):
            return None
        vector = np.load(path, allow_pickle=False)
        if vector.ndim != 2 or not np.isfinite(vector).all():
            return None
        return vector.astype(np.float32, copy=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _save_vector_cache(
    record: dict[str, Any], model_name: str, max_pixels: int, vector: np.ndarray
) -> Path:
    path = _vector_cache_path(record, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".npy.tmp")
    with temp.open("wb") as stream:
        np.save(stream, vector.astype(np.float32, copy=False), allow_pickle=False)
    temp.replace(path)
    path.with_suffix(".json").write_text(json.dumps({
        "region_id": record["region_id"],
        "crop_sha256": record.get("crop_sha256"),
        "model": model_name,
        "max_pixels": max_pixels,
        "shape": list(vector.shape),
        "dtype": "float32",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _encode_document(encoder: MultiVectorEncoder, path: Path) -> np.ndarray:
    embeddings = encoder.encode_document(
        [str(path)], batch_size=1, show_progress_bar=False, convert_to_numpy=True
    )
    vector = np.asarray(embeddings)
    if vector.dtype == object:
        vector = np.asarray(vector[0])
    if vector.ndim == 3:
        vector = vector[0]
    if vector.ndim != 2 or vector.shape[0] < 1 or vector.shape[1] < 1:
        raise ValueError(f"ColPali returned an unexpected visual embedding shape: {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("ColPali returned non-finite image embeddings")
    return vector.astype(np.float32, copy=False)


def _corpus_version(records: list[dict[str, Any]], model_name: str, max_pixels: int) -> str:
    identity = {
        "model": model_name,
        "max_pixels": max_pixels,
        "regions": sorted((row["region_id"], row.get("crop_sha256")) for row in records),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _client() -> QdrantClient:
    missing = [key for key in ("QDRANT_URL", "QDRANT_API_KEY") if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing Qdrant settings: {', '.join(missing)}")
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"])


def _ensure_collection(client: QdrantClient, name: str, dimension: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={"colpali": models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                hnsw_config=models.HnswConfigDiff(m=0),
            )},
        )
    info = client.get_collection(name)
    vectors = info.config.params.vectors
    configured = vectors.get("colpali") if isinstance(vectors, dict) else None
    if (configured is None or configured.size != dimension
            or configured.distance != models.Distance.COSINE
            or configured.multivector_config is None
            or configured.multivector_config.comparator != models.MultiVectorComparator.MAX_SIM):
        raise ValueError(
            f"Visual collection {name!r} must have a {dimension}-dimensional 'colpali' MAX_SIM multivector. "
            "Use a new collection name rather than changing the text collection schema."
        )
    for field in ("document_id", "region_type", "visual_corpus_version"):
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def index_visual_regions(
    records: list[dict[str, Any]] | None = None,
    model_name: str | None = None,
    device: str | None = None,
    batch_size: int = 4,
) -> dict[str, Any]:
    records = records if records is not None else read_regions()
    if not records:
        raise ValueError("No visual regions are available to index.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model_name = model_name or visual_model_name()
    max_pixels = visual_max_pixels()
    started = time.perf_counter()
    cache_hits = 0
    vectors: list[np.ndarray] = []
    encoder = MultiVectorEncoder(
        model_load_location(model_name),
        device=device or os.getenv("VISUAL_DEVICE") or None,
        processor_kwargs={"max_pixels": max_pixels},
        local_files_only=Path(model_load_location(model_name)).is_dir(),
    )
    for index, record in enumerate(records, start=1):
        vector = _load_vector_cache(record, model_name, max_pixels)
        if vector is None:
            vector = _encode_document(encoder, _image_path(record))
            _save_vector_cache(record, model_name, max_pixels, vector)
        else:
            cache_hits += 1
        vectors.append(vector)
        print(f"Encoded visual region {index}/{len(records)} ({record['region_id']})")

    dimension = int(vectors[0].shape[1])
    if any(vector.shape[1] != dimension for vector in vectors):
        raise ValueError("ColPali vectors have inconsistent dimensions")
    version = _corpus_version(records, model_name, max_pixels)
    client = _client()
    collection = visual_collection_name()
    _ensure_collection(client, collection, dimension)

    # Upload fixed-size batches. Deterministic point IDs make an interrupted
    # rerun safe; the active version filter keeps older points out of search.
    for offset in range(0, len(records), batch_size):
        points = []
        for record, vector in zip(records[offset:offset + batch_size], vectors[offset:offset + batch_size]):
            payload = {key: value for key, value in record.items() if not key.startswith("_")}
            payload.update({
                "visual_model": model_name,
                "visual_corpus_version": version,
            })
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{version}:{record['region_id']}")),
                vector={"colpali": vector.tolist()},
                payload=payload,
            ))
        client.upsert(collection_name=collection, points=points, wait=True)
        print(f"Uploaded visual regions {offset + 1}-{offset + len(points)}/{len(records)}")

    count_filter = models.Filter(must=[models.FieldCondition(
        key="visual_corpus_version", match=models.MatchValue(value=version)
    )])
    point_count = client.count(collection_name=collection, count_filter=count_filter, exact=True).count
    if point_count != len(records):
        raise RuntimeError(f"Qdrant contains {point_count} visual regions for this version; expected {len(records)}")

    vector_bytes = sum(vector.nbytes for vector in vectors)
    image_bytes = sum(_image_path(row).stat().st_size for row in records)
    report = {
        "visual_model": model_name,
        "visual_max_pixels": max_pixels,
        "collection": collection,
        "visual_corpus_version": version,
        "regions": len(records),
        "cache_hits": cache_hits,
        "cache_misses": len(records) - cache_hits,
        "vector_dimension": dimension,
        "multivector_count": sum(int(vector.shape[0]) for vector in vectors),
        "embedding_matrix_bytes": vector_bytes,
        "crop_image_bytes": image_bytes,
        "index_elapsed_seconds": round(time.perf_counter() - started, 3),
        "monetary_cost_usd": None,
        "cost_note": "Local compute cost is represented by elapsed time and bytes; no monetary rate is configured.",
    }
    report_path = EMBEDDINGS_ROOT / model_slug(model_name) / "index_run.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


class VisualRetriever:
    def __init__(
        self,
        collection: str | None = None,
        model_name: str | None = None,
        corpus_version: str | None = None,
        device: str | None = None,
    ):
        self.collection = collection or visual_collection_name()
        self.model_name = model_name or visual_model_name()
        self.max_pixels = visual_max_pixels()
        self.client = _client()
        if corpus_version is None:
            run_path = EMBEDDINGS_ROOT / model_slug(self.model_name) / "index_run.json"
            if not run_path.exists():
                raise FileNotFoundError(f"Visual index metadata is missing: {run_path}")
            corpus_version = json.loads(run_path.read_text(encoding="utf-8"))["visual_corpus_version"]
        self.version = corpus_version
        if not self.client.collection_exists(self.collection):
            raise FileNotFoundError(f"Qdrant visual collection does not exist: {self.collection}")
        self.device = device or os.getenv("VISUAL_DEVICE") or None
        self.encoder = None

    def _load_encoder(self) -> MultiVectorEncoder:
        model_location = model_load_location(self.model_name)
        self.encoder = MultiVectorEncoder(
            model_location,
            device=self.device,
            processor_kwargs={"max_pixels": self.max_pixels},
            local_files_only=Path(model_location).is_dir(),
        )
        return self.encoder

    def search(self, query: str, limit: int = 5, document_id: str | None = None) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        encoder = self.encoder or self._load_encoder()
        if self.device and self.device.startswith("cuda") and encoder.device.type != "cuda":
            encoder.to(self.device)
        vectors = encoder.encode_query(
            [query], batch_size=1, show_progress_bar=False, convert_to_numpy=True
        )
        query_vector = np.asarray(vectors)
        if query_vector.dtype == object:
            query_vector = np.asarray(query_vector[0])
        if query_vector.ndim == 3:
            query_vector = query_vector[0]
        if query_vector.ndim != 2:
            raise ValueError(f"ColPali returned an unexpected query embedding shape: {query_vector.shape}")
        must = [models.FieldCondition(
            key="visual_corpus_version", match=models.MatchValue(value=self.version)
        )]
        if document_id:
            must.append(models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id)
            ))
        request = {
            "collection_name": self.collection,
            "query": query_vector.astype(np.float32).tolist(),
            "using": "colpali",
            "query_filter": models.Filter(must=must),
            "limit": limit,
            "with_payload": True,
        }
        for attempt in range(1, VISUAL_QUERY_ATTEMPTS + 1):
            try:
                response = self.client.query_points(**request)
                break
            except ResponseHandlingException as exc:
                retryable = isinstance(exc.source, httpx.TransportError)
                if not retryable or attempt == VISUAL_QUERY_ATTEMPTS:
                    raise
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                print(
                    f"Transient Qdrant visual-query connection error "
                    f"({type(exc.source).__name__}; attempt {attempt}/{VISUAL_QUERY_ATTEMPTS}); "
                    f"retrying in {delay:g}s.",
                    flush=True,
                )
                time.sleep(delay)
            except UnexpectedResponse as exc:
                if exc.status_code not in RETRYABLE_HTTP_STATUS_CODES or attempt == VISUAL_QUERY_ATTEMPTS:
                    raise
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                print(
                    f"Transient Qdrant visual-query HTTP {exc.status_code} "
                    f"(attempt {attempt}/{VISUAL_QUERY_ATTEMPTS}); retrying in {delay:g}s.",
                    flush=True,
                )
                time.sleep(delay)
        return [{"id": str(point.id), "score": float(point.score), **(point.payload or {})}
                for point in response.points]
