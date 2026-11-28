#!/usr/bin/env python3
"""Write a compact, standalone int8 export of the validated float32 cache.

The float32 cache remains the working cache for embedding reuse and Qdrant
uploads. This export is an archival copy and is not consumed by retrieval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.qdrant_setup import EMBEDDINGS_FILE, load_and_validate_cache

DEFAULT_OUTPUT = EMBEDDINGS_FILE.with_name("embeddings.int8.npz")
QUANTIZATION_SCHEMA = "symmetric_per_vector_int8_v1"
BATCH_SIZE = 128


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each row symmetrically to int8 and retain its float32 scale."""
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite, two-dimensional embedding matrix.")

    codes = np.empty(vectors.shape, dtype=np.int8)
    scales = np.empty(vectors.shape[0], dtype=np.float32)
    for start in range(0, vectors.shape[0], BATCH_SIZE):
        stop = min(start + BATCH_SIZE, vectors.shape[0])
        block = np.asarray(vectors[start:stop], dtype=np.float32)
        max_abs = np.max(np.abs(block), axis=1)
        block_scales = max_abs / np.float32(127.0)
        safe_scales = np.where(block_scales > 0, block_scales, np.float32(1.0))
        quantized = np.rint(block / safe_scales[:, None])
        codes[start:stop] = np.clip(quantized, -127, 127).astype(np.int8)
        scales[start:stop] = block_scales
    return codes, scales


def export(output: Path) -> tuple[int, int, float, float]:
    chunks, vectors, source_metadata = load_and_validate_cache()
    source_hash = file_sha256(EMBEDDINGS_FILE)
    codes, scales = quantize(vectors)

    restored = codes.astype(np.float32) * scales[:, None]
    absolute_error = np.abs(restored - np.asarray(vectors, dtype=np.float32))
    row_norms = np.linalg.norm(restored, axis=1) * np.linalg.norm(vectors, axis=1)
    cosine = np.divide(
        np.sum(restored * vectors, axis=1),
        row_norms,
        out=np.ones(len(chunks), dtype=np.float32),
        where=row_norms > 0,
    )
    metadata = {
        "schema_version": 1,
        "quantization": QUANTIZATION_SCHEMA,
        "scale_axis": "per_vector",
        "zero_point": 0,
        "code_dtype": "int8",
        "scale_dtype": "float32",
        "dequantization": "vectors_int8.astype(float32) * scales[:, None]",
        "source_file": EMBEDDINGS_FILE.name,
        "source_sha256": source_hash,
        "source_dtype": str(vectors.dtype),
        "shape": list(vectors.shape),
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "chunk_fingerprints": [chunk["fingerprint"] for chunk in chunks],
        "embedding_cache_metadata": source_metadata,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "wb") as target:
            np.savez_compressed(
                target,
                vectors_int8=codes,
                scales=scales,
                metadata_json=np.asarray(json.dumps(metadata, separators=(",", ":"))),
            )
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_name, output)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    return (
        output.stat().st_size,
        EMBEDDINGS_FILE.stat().st_size,
        float(np.mean(absolute_error)),
        float(np.min(cosine)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output archive (default: {DEFAULT_OUTPUT.relative_to(ROOT)}).",
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    archive_bytes, source_bytes, mean_abs_error, min_cosine = export(output)
    print(f"Wrote quantized export: {output}")
    print(f"Source float32 cache: {source_bytes:,} bytes")
    print(f"Quantized archive: {archive_bytes:,} bytes")
    print(f"Archive/source size ratio: {archive_bytes / source_bytes:.3f}")
    print(f"Mean absolute reconstruction error: {mean_abs_error:.8g}")
    print(f"Minimum per-vector cosine after reconstruction: {min_cosine:.8f}")
    print("The float32 cache and Qdrant upload path are unchanged.")


if __name__ == "__main__":
    main()
