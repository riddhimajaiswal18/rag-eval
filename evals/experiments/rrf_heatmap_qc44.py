"""Two-phase cached Weighted RRF (k x alpha) 5-fold CV tuning and heatmap generator.

Phase 1 (runs once, skipped automatically when a matching cache already exists):
  Batch-encodes queries once with Qwen3-Embedding-8B, queries Qdrant for raw
  dense@40 and raw bm25@20 candidate lists (no reranker, no server-side RRF),
  and saves compact [chunk_id, score] pairs to a local cache JSON file.

Phase 2 (pure CPU, <1s, zero Qdrant/GPU calls):
  Slices any requested (dense_k, bm25_k) <= cached depths, evaluates a 2D
  Weighted RRF grid (k x alpha) plus Min-Max Convex Combination via stratified
  5-fold CV, and writes PNG heatmaps + JSON/Markdown summaries.

Usage:
  uv run python -u evals/experiments/rrf_heatmap_qc44.py
  uv run python -u evals/experiments/rrf_heatmap_qc44.py --analyze-only --dense-k 20 --bm25-k 5
  uv run python -u evals/experiments/rrf_heatmap_qc44.py --analyze-only --dense-k 40 --bm25-k 20
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATASETS = (
    ROOT / "evals" / "reports" / "decomposed_retrieval_qc44_input" / "single_paper_qc44.jsonl",
    ROOT / "evals" / "reports" / "decomposed_retrieval_qc44_input" / "cross_paper_qc44.jsonl",
)
DEFAULT_OUTPUT_DIR = ROOT / "evals" / "reports" / "rrf_tuning_qc44"
DEFAULT_CACHE_NAME = "raw_candidates_qc44.json"
DEFAULT_CACHE_DENSE_DEPTH = 40
DEFAULT_CACHE_BM25_DEPTH = 20
DEFAULT_ANALYSIS_DENSE_K = 20
DEFAULT_ANALYSIS_BM25_K = 5
DEFAULT_K_GRID = (5, 15, 30, 60, 100)
DEFAULT_ALPHA_GRID = (0.0, 0.5, 0.65, 0.8, 0.9, 1.0)
DEFAULT_FOLDS = 5
DEFAULT_SEED = 42
CACHE_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Dataset & cache helpers (pure stdlib; no ML imports)
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dataset_hashes(paths: list[Path]) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def load_eligible_queries(paths: list[Path]) -> tuple[list[dict[str, Any]], int]:
    """Load reviewed rows with nonempty gold_chunk_ids in deterministic order."""
    eligible: list[dict[str, Any]] = []
    skipped = 0
    seen_ids: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            gold = row.get("gold_chunk_ids")
            status = row.get("gold_chunk_annotation_status")
            if status != "reviewed" or not isinstance(gold, list) or not gold:
                skipped += 1
                continue
            qid = str(row["query_id"])
            if qid in seen_ids:
                raise ValueError(f"Duplicate query_id {qid!r} across input datasets")
            seen_ids.add(qid)
            eligible.append({
                "query_id": qid,
                "dataset": path.name,
                "task_type": str(row.get("task_type") or ("single_doc" if "single" in qid else "cross_doc")),
                "query": str(row["query"]),
                "gold_chunk_ids": list(dict.fromkeys(str(cid) for cid in gold)),
            })
    return eligible, skipped


def atomic_write_json(path: Path, payload: dict[str, Any], attempts: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(rendered, encoding="utf-8")
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(0.25 * (2 ** (attempt - 1)))


def dedupe_scored_rows(rows: list[list[Any]] | list[tuple[str, float]]) -> list[list[Any]]:
    seen: set[str] = set()
    unique: list[list[Any]] = []
    for item in rows:
        cid = str(item[0])
        score = float(item[1])
        if cid and cid not in seen:
            seen.add(cid)
            unique.append([cid, score])
    return unique


def cache_is_compatible(
    cache: dict[str, Any],
    expected_hashes: dict[str, str],
    expected_corpus_version: str | None,
    min_dense_depth: int,
    min_bm25_depth: int,
) -> tuple[bool, str]:
    if cache.get("schema_version") != CACHE_SCHEMA_VERSION:
        return False, "schema_version mismatch"
    if cache.get("dataset_sha256") != expected_hashes:
        return False, "dataset_sha256 mismatch"
    if expected_corpus_version and cache.get("corpus_version") != expected_corpus_version:
        return False, "corpus_version mismatch"
    if int(cache.get("cache_dense_depth", 0)) < min_dense_depth:
        return False, f"cached dense depth {cache.get('cache_dense_depth')} < requested {min_dense_depth}"
    if int(cache.get("cache_bm25_depth", 0)) < min_bm25_depth:
        return False, f"cached bm25 depth {cache.get('cache_bm25_depth')} < requested {min_bm25_depth}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Phase 1: Retrieve raw candidates ONCE from Qdrant (lazy ML imports)
# ---------------------------------------------------------------------------

def _encode_queries_batched(
    retriever: Any,
    queries: list[str],
    batch_size: int = 8,
) -> list[list[float]]:
    """Load Qwen3 once, encode all pending queries in batches, then offload to CPU."""
    import numpy as np
    import torch

    if not queries:
        return []
    # Trigger the Retriever's canonical 4-bit NF4 + MAX_SEQ_LENGTH loader on the first query.
    first_vec = retriever.encode_query(queries[0])
    vectors: list[list[float]] = [first_vec]
    remaining = queries[1:]
    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        encoded = retriever.encoder.encode_query(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
        )
        for row in np.asarray(encoded, dtype=np.float32):
            vectors.append(row.tolist())
        done = 1 + min(start + len(batch), len(remaining))
        print(f"  Encoded {done}/{len(queries)} queries on CUDA...", flush=True)

    # Free VRAM immediately after query encoding; Qdrant requests need no GPU.
    if retriever.encoder is not None:
        try:
            retriever.encoder.to("cpu")
        except Exception:
            retriever.encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Offloaded query encoder from CUDA to CPU.", flush=True)
    return vectors


def ensure_candidate_cache(
    dataset_paths: list[Path],
    records: list[dict[str, Any]],
    cache_path: Path,
    cache_dense_depth: int,
    cache_bm25_depth: int,
    encode_batch_size: int = 8,
    refresh: bool = False,
    version_override: str | None = None,
    chunks_dir: Path | None = None,
    embedding_dir: Path | None = None,
    collection_override: str | None = None,
) -> dict[str, Any]:
    """Fetch raw dense@D and bm25@B candidates once; reuse cache on all future runs."""
    hashes = dataset_hashes(dataset_paths)
    expected_ids = {rec["query_id"] for rec in records}

    existing_cache: dict[str, Any] | None = None
    if cache_path.is_file() and not refresh:
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            ok, reason = cache_is_compatible(
                loaded,
                expected_hashes=hashes,
                expected_corpus_version=version_override,
                min_dense_depth=cache_dense_depth,
                min_bm25_depth=cache_bm25_depth,
            )
            if ok:
                existing_cache = loaded
                saved_entries = loaded.get("queries", {})
                if expected_ids <= set(saved_entries.keys()):
                    print(
                        f"Reusing complete candidate cache at {cache_path} "
                        f"({len(expected_ids)}/{len(expected_ids)} queries); skipping GPU and Qdrant.",
                        flush=True,
                    )
                    return loaded
                print(
                    f"Resuming partial candidate cache at {cache_path} "
                    f"({len(expected_ids & set(saved_entries.keys()))}/{len(expected_ids)} already fetched).",
                    flush=True,
                )
            else:
                print(f"Existing cache incompatible ({reason}); fetching fresh candidates.", flush=True)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read existing cache ({exc}); fetching fresh candidates.", flush=True)

    # Lazy imports: only needed when we actually have missing queries to fetch.
    from retrieval import qdrant_setup
    from retrieval.search import QWEN_MODEL, Retriever

    corpus_version = version_override or (existing_cache.get("corpus_version") if existing_cache else None)
    if not corpus_version:
        chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache(chunks_dir, embedding_dir)
        corpus_version = qdrant_setup.corpus_version(chunks, metadata)
    collection = collection_override or qdrant_setup.collection_name_for()

    saved_queries: dict[str, dict[str, Any]] = {}
    if existing_cache and existing_cache.get("corpus_version") == corpus_version:
        saved_queries = dict(existing_cache.get("queries", {}))

    pending = [rec for rec in records if rec["query_id"] not in saved_queries]
    if not pending:
        assert existing_cache is not None
        return existing_cache

    print(
        f"Phase 1: Fetching raw dense@{cache_dense_depth} + bm25@{cache_bm25_depth} "
        f"for {len(pending)} queries (collection={collection!r}, version={corpus_version[:12]}...)...",
        flush=True,
    )
    retriever = Retriever(collection, corpus_version)
    try:
        # Preflight Qdrant before spending time loading Qwen3-Embedding-8B.
        print(f"Checking Qdrant connection for collection {collection!r}...", flush=True)
        retriever.client.get_collection(collection)
        print("Qdrant preflight passed.", flush=True)

        print(f"Batch-encoding {len(pending)} pending queries with {QWEN_MODEL}...", flush=True)
        query_vectors = _encode_queries_batched(
            retriever,
            [rec["query"] for rec in pending],
            batch_size=encode_batch_size,
        )

        cache_payload: dict[str, Any] = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "created_utc": (
                existing_cache.get("created_utc")
                if existing_cache
                else datetime.now(timezone.utc).isoformat()
            ),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "datasets": [p.name for p in dataset_paths],
            "dataset_sha256": hashes,
            "collection": collection,
            "corpus_version": corpus_version,
            "embedding_model": QWEN_MODEL,
            "cache_dense_depth": cache_dense_depth,
            "cache_bm25_depth": cache_bm25_depth,
            "reranker_applied": False,
            "server_rrf_applied": False,
            "queries": saved_queries,
        }

        query_filter = retriever._filter(document_id=None)
        for idx, (rec, qvec) in enumerate(zip(pending, query_vectors), start=1):
            qid = rec["query_id"]
            dense_resp = retriever.client.query_points(
                collection_name=collection,
                query=qvec,
                using="dense",
                query_filter=query_filter,
                limit=cache_dense_depth,
                with_payload=True,
            )
            dense_rows = dedupe_scored_rows([
                [str((p.payload or {}).get("chunk_id", "")), float(p.score)]
                for p in dense_resp.points
            ])
            bm25_hits = retriever._text_search(rec["query"], cache_bm25_depth, document_id=None)
            bm25_rows = dedupe_scored_rows([
                [str(h.get("chunk_id", "")), float(h.get("score", 0.0))]
                for h in bm25_hits
            ])
            saved_queries[qid] = {
                "query_id": qid,
                "dataset": rec["dataset"],
                "task_type": rec["task_type"],
                "dense": dense_rows,
                "bm25": bm25_rows,
            }
            cache_payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(cache_path, cache_payload)
            if idx == 1 or idx % 5 == 0 or idx == len(pending):
                print(
                    f"  Fetched & cached {len(saved_queries)}/{len(records)} queries "
                    f"(latest: {qid}, dense={len(dense_rows)}, bm25={len(bm25_rows)})",
                    flush=True,
                )
        print(f"Candidate cache complete: {cache_path}", flush=True)
        return cache_payload
    finally:
        retriever.close()


# ---------------------------------------------------------------------------
# Phase 2: Pure offline fusion, metrics, 5-fold CV, and PNG heatmaps
# ---------------------------------------------------------------------------

def weighted_rrf(
    dense_rows: list[list[Any]],
    bm25_rows: list[list[Any]],
    k: float,
    alpha: float,
    limit: int = 30,
) -> list[str]:
    """Compute weighted RRF over dense and BM25 ranked [chunk_id, score] lists."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    order = 0

    if alpha > 0.0:
        for rank, (cid, _raw_score) in enumerate(dense_rows, start=1):
            if cid not in first_seen:
                first_seen[cid] = order
                order += 1
            scores[cid] = scores.get(cid, 0.0) + alpha / (k + rank)

    bm25_weight = 1.0 - alpha
    if bm25_weight > 0.0:
        for rank, (cid, _raw_score) in enumerate(bm25_rows, start=1):
            if cid not in first_seen:
                first_seen[cid] = order
                order += 1
            scores[cid] = scores.get(cid, 0.0) + bm25_weight / (k + rank)

    ranked = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))
    return ranked[:limit]


def _minmax_map(rows: list[list[Any]]) -> dict[str, float]:
    if not rows:
        return {}
    vals = [float(r[1]) for r in rows]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {str(r[0]): 1.0 for r in rows}
    return {str(r[0]): (float(r[1]) - lo) / span for r in rows}


def minmax_convex_combination(
    dense_rows: list[list[Any]],
    bm25_rows: list[list[Any]],
    alpha: float,
    limit: int = 30,
) -> list[str]:
    """Min-Max normalized convex combination (Bruch et al., TOIS 2023)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    dense_norm = _minmax_map(dense_rows) if alpha > 0.0 else {}
    bm25_norm = _minmax_map(bm25_rows) if alpha < 1.0 else {}

    first_seen: dict[str, int] = {}
    order = 0
    for cid, _ in (dense_rows if alpha > 0.0 else []):
        if cid not in first_seen:
            first_seen[cid] = order
            order += 1
    for cid, _ in (bm25_rows if alpha < 1.0 else []):
        if cid not in first_seen:
            first_seen[cid] = order
            order += 1

    scores = {
        cid: alpha * dense_norm.get(cid, 0.0) + (1.0 - alpha) * bm25_norm.get(cid, 0.0)
        for cid in first_seen
    }
    ranked = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))
    return ranked[:limit]


def ranking_metrics(ranked_ids: list[str], gold_ids: list[str]) -> dict[str, float]:
    gold = set(gold_ids)
    if not gold:
        raise ValueError("ranking_metrics requires a nonempty gold_ids list")

    def _ndcg_at(cutoff: int) -> float:
        top = ranked_ids[:cutoff]
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, cid in enumerate(top, start=1)
            if cid in gold
        )
        ideal_hits = min(len(gold), cutoff)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        return dcg / idcg if idcg > 0 else 0.0

    def _mrr_at(cutoff: int) -> float:
        for rank, cid in enumerate(ranked_ids[:cutoff], start=1):
            if cid in gold:
                return 1.0 / rank
        return 0.0

    def _recall_at(cutoff: int) -> float:
        hits = len(set(ranked_ids[:cutoff]) & gold)
        return hits / len(gold)

    return {
        "ndcg_at_10": _ndcg_at(10),
        "mrr_at_10": _mrr_at(10),
        "recall_at_10": _recall_at(10),
        "recall_at_15": _recall_at(15),
        "recall_at_30": _recall_at(30),
    }


def stratified_kfold_indices(
    records: list[dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
) -> list[list[int]]:
    """Deterministic stratified K-fold split preserving task_type balance."""
    if n_splits < 2 or n_splits > len(records):
        raise ValueError(f"n_splits ({n_splits}) must be between 2 and {len(records)}")
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_stratum[str(rec.get("task_type", "default"))].append(idx)

    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    fold_cursor = 0
    for stratum in sorted(by_stratum):
        indices = list(by_stratum[stratum])
        rng.shuffle(indices)
        for idx in indices:
            folds[fold_cursor % n_splits].append(idx)
            fold_cursor += 1
    return [sorted(fold) for fold in folds]


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)


def evaluate_weighted_rrf_cv(
    records: list[dict[str, Any]],
    cached_queries: dict[str, dict[str, Any]],
    dense_k: int,
    bm25_k: int,
    k_grid: list[int],
    alpha_grid: list[float],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run stratified K-fold CV across (k, alpha) grid + Min-Max CC comparison."""
    folds = stratified_kfold_indices(records, n_splits=n_splits, seed=seed)
    metrics_names = ("ndcg_at_10", "mrr_at_10", "recall_at_10", "recall_at_15", "recall_at_30")

    # Pre-slice each query's cached raw lists once.
    sliced: list[tuple[list[list[Any]], list[list[Any]], list[str], str]] = []
    for rec in records:
        entry = cached_queries[rec["query_id"]]
        sliced.append((
            entry["dense"][:dense_k],
            entry["bm25"][:bm25_k],
            rec["gold_chunk_ids"],
            rec["task_type"],
        ))

    # Per-query scores for every (alpha, k) cell.
    cell_per_query: dict[tuple[float, int], list[dict[str, float]]] = {}
    grid_summary: dict[str, dict[str, Any]] = {}

    for alpha in alpha_grid:
        for k in k_grid:
            per_q = [
                ranking_metrics(weighted_rrf(d_rows, b_rows, k=k, alpha=alpha, limit=30), gold)
                for d_rows, b_rows, gold, _tt in sliced
            ]
            cell_per_query[(alpha, k)] = per_q

            fold_stats: dict[str, dict[str, float]] = {}
            by_task: dict[str, dict[str, float]] = {}
            for m in metrics_names:
                fold_means = [
                    sum(per_q[i][m] for i in fold) / len(fold)
                    for fold in folds
                ]
                mean_v, std_v = _mean_std(fold_means)
                overall_v = sum(row[m] for row in per_q) / len(per_q)
                fold_stats[m] = {
                    "cv_mean": mean_v,
                    "cv_std": std_v,
                    "overall_mean": overall_v,
                }
            for task_type in sorted({tt for _, _, _, tt in sliced}):
                idxs = [i for i, (_, _, _, tt) in enumerate(sliced) if tt == task_type]
                by_task[task_type] = {
                    m: sum(per_q[i][m] for i in idxs) / len(idxs)
                    for m in metrics_names
                }

            key = f"alpha={alpha:.2f}|k={k}"
            grid_summary[key] = {
                "alpha": alpha,
                "k": k,
                "metrics": fold_stats,
                "by_task_type": by_task,
            }

    # Nested / held-out 5-fold CV selection check (prevents hyperparameter leakage).
    nested_cv: dict[str, Any] = {}
    for target_metric in ("ndcg_at_10", "recall_at_30"):
        heldout_scores: list[float] = []
        fold_choices: list[dict[str, Any]] = []
        for fold_idx, val_indices in enumerate(folds):
            val_set = set(val_indices)
            train_indices = [i for i in range(len(records)) if i not in val_set]
            best_pair = max(
                ((alpha, k) for alpha in alpha_grid for k in k_grid),
                key=lambda pair: (
                    sum(cell_per_query[pair][i][target_metric] for i in train_indices) / len(train_indices),
                    -abs(pair[1] - 60),  # deterministic tie-break favoring stable k
                ),
            )
            train_score = sum(cell_per_query[best_pair][i][target_metric] for i in train_indices) / len(train_indices)
            val_score = sum(cell_per_query[best_pair][i][target_metric] for i in val_indices) / len(val_indices)
            heldout_scores.append(val_score)
            fold_choices.append({
                "fold": fold_idx + 1,
                "selected_alpha": best_pair[0],
                "selected_k": best_pair[1],
                "train_score": train_score,
                "heldout_score": val_score,
            })
        ho_mean, ho_std = _mean_std(heldout_scores)
        nested_cv[target_metric] = {
            "heldout_mean": ho_mean,
            "heldout_std": ho_std,
            "folds": fold_choices,
        }

    # Bonus comparison: Min-Max Convex Combination over same alpha_grid.
    minmax_summary: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        per_q = [
            ranking_metrics(minmax_convex_combination(d_rows, b_rows, alpha=alpha, limit=30), gold)
            for d_rows, b_rows, gold, _tt in sliced
        ]
        m_stats = {}
        for m in metrics_names:
            fold_means = [sum(per_q[i][m] for i in fold) / len(fold) for fold in folds]
            mean_v, std_v = _mean_std(fold_means)
            m_stats[m] = {
                "cv_mean": mean_v,
                "cv_std": std_v,
                "overall_mean": sum(row[m] for row in per_q) / len(per_q),
            }
        minmax_summary.append({"alpha": alpha, "metrics": m_stats})

    return {
        "n_queries": len(records),
        "task_counts": {
            tt: sum(1 for _, _, _, t in sliced if t == tt)
            for tt in sorted({t for _, _, _, t in sliced})
        },
        "dense_k": dense_k,
        "bm25_k": bm25_k,
        "k_grid": k_grid,
        "alpha_grid": alpha_grid,
        "n_splits": n_splits,
        "seed": seed,
        "grid": grid_summary,
        "nested_cv": nested_cv,
        "minmax_convex_combination": minmax_summary,
    }


# ---------------------------------------------------------------------------
# Publication-quality PNG heatmap renderer (Pillow — zero extra dependencies)
# ---------------------------------------------------------------------------

_VIRIDIS_STOPS = (
    (0.00, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.00, (253, 231, 37)),
)


def _viridis_rgb(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    for i in range(len(_VIRIDIS_STOPS) - 1):
        t0, c0 = _VIRIDIS_STOPS[i]
        t1, c1 = _VIRIDIS_STOPS[i + 1]
        if t <= t1:
            ratio = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return (
                int(round(c0[0] + ratio * (c1[0] - c0[0]))),
                int(round(c0[1] + ratio * (c1[1] - c0[1]))),
                int(round(c0[2] + ratio * (c1[2] - c0[2]))),
            )
    return _VIRIDIS_STOPS[-1][1]


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_heatmap_png(
    means: list[list[float]],
    stds: list[list[float]],
    k_grid: list[int],
    alpha_grid: list[float],
    title: str,
    subtitle: str,
    metric_label: str,
    output_path: Path,
) -> None:
    """Render an annotated 2D heatmap PNG using Pillow (no matplotlib required)."""
    from PIL import Image, ImageDraw

    n_rows = len(alpha_grid)
    n_cols = len(k_grid)
    cell_w, cell_h = 156, 92
    left_pad, top_pad = 170, 125
    right_pad, bottom_pad = 165, 95
    width = left_pad + n_cols * cell_w + right_pad
    height = top_pad + n_rows * cell_h + bottom_pad

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(24, bold=True)
    font_sub = _load_font(15, bold=False)
    font_axis = _load_font(16, bold=True)
    font_tick = _load_font(15, bold=False)
    font_val = _load_font(18, bold=True)
    font_std = _load_font(13, bold=False)

    # Title and subtitle
    draw.text((left_pad, 24), title, fill=(20, 24, 33), font=font_title)
    draw.text((left_pad, 58), subtitle, fill=(82, 92, 108), font=font_sub)

    flat = [v for row in means for v in row]
    vmin, vmax = min(flat), max(flat)
    span = vmax - vmin if vmax > vmin else 1.0
    best_val = vmax

    # Draw cells
    best_coords: list[tuple[int, int]] = []
    for r, alpha in enumerate(alpha_grid):
        for c, k in enumerate(k_grid):
            val = means[r][c]
            sd = stds[r][c]
            norm = (val - vmin) / span
            rgb = _viridis_rgb(norm)
            x0 = left_pad + c * cell_w
            y0 = top_pad + r * cell_h
            x1 = x0 + cell_w - 4
            y1 = y0 + cell_h - 4
            draw.rectangle([x0, y0, x1, y1], fill=rgb, outline=(255, 255, 255), width=2)

            if abs(val - best_val) <= 1e-12:
                best_coords.append((r, c))

            # High-contrast adaptive text color
            luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            fg = (15, 20, 28) if luminance > 150 else (248, 250, 252)
            sub_fg = (40, 48, 60) if luminance > 150 else (218, 226, 236)

            val_txt = f"{val:.3f}"
            std_txt = f"+/- {sd:.3f}"
            vb = draw.textbbox((0, 0), val_txt, font=font_val)
            sb = draw.textbbox((0, 0), std_txt, font=font_std)
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2
            draw.text((cx - (vb[2] - vb[0]) / 2, cy - 22), val_txt, fill=fg, font=font_val)
            draw.text((cx - (sb[2] - sb[0]) / 2, cy + 4), std_txt, fill=sub_fg, font=font_std)

    # Highlight best cell(s) with crisp crimson/gold border
    for r, c in best_coords:
        x0 = left_pad + c * cell_w
        y0 = top_pad + r * cell_h
        x1 = x0 + cell_w - 4
        y1 = y0 + cell_h - 4
        draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], outline=(220, 38, 38), width=4)

    # Row ticks (alpha)
    for r, alpha in enumerate(alpha_grid):
        tag = f"{alpha:.2f}"
        if alpha == 0.0:
            tag += " (BM25)"
        elif alpha == 0.5:
            tag += " (Eq)"
        elif alpha == 1.0:
            tag += " (Dense)"
        tb = draw.textbbox((0, 0), tag, font=font_tick)
        y_mid = top_pad + r * cell_h + (cell_h - 4) / 2
        draw.text((left_pad - 14 - (tb[2] - tb[0]), y_mid - (tb[3] - tb[1]) / 2), tag, fill=(30, 36, 46), font=font_tick)

    # Column ticks (k)
    grid_bottom = top_pad + n_rows * cell_h
    for c, k in enumerate(k_grid):
        tag = f"k={k}"
        tb = draw.textbbox((0, 0), tag, font=font_tick)
        x_mid = left_pad + c * cell_w + (cell_w - 4) / 2
        draw.text((x_mid - (tb[2] - tb[0]) / 2, grid_bottom + 12), tag, fill=(30, 36, 46), font=font_tick)

    # Axis labels
    x_label = "RRF Smoothing Constant (k)"
    xb = draw.textbbox((0, 0), x_label, font=font_axis)
    draw.text(
        (left_pad + (n_cols * cell_w) / 2 - (xb[2] - xb[0]) / 2, grid_bottom + 46),
        x_label,
        fill=(20, 24, 33),
        font=font_axis,
    )
    draw.text((22, top_pad - 34), "Dense Weight (alpha)", fill=(20, 24, 33), font=font_axis)

    # Vertical colorbar on the right
    bar_x0 = left_pad + n_cols * cell_w + 28
    bar_w = 26
    bar_y0 = top_pad
    bar_h = n_rows * cell_h - 4
    for dy in range(bar_h):
        t = 1.0 - (dy / max(1, bar_h - 1))
        draw.line([(bar_x0, bar_y0 + dy), (bar_x0 + bar_w, bar_y0 + dy)], fill=_viridis_rgb(t))
    draw.rectangle([bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + bar_h], outline=(100, 110, 125), width=1)
    draw.text((bar_x0 - 8, bar_y0 - 28), metric_label, fill=(20, 24, 33), font=font_tick)
    for frac in (1.0, 0.75, 0.5, 0.25, 0.0):
        val = vmin + frac * (vmax - vmin)
        y = bar_y0 + int((1.0 - frac) * bar_h) - 8
        draw.text((bar_x0 + bar_w + 10, y), f"{val:.3f}", fill=(45, 55, 70), font=font_std)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def render_summary_markdown(
    analysis: dict[str, Any],
    cache_meta: dict[str, Any],
    ndcg_png: Path,
    recall_png: Path,
) -> str:
    k_grid = analysis["k_grid"]
    alpha_grid = analysis["alpha_grid"]
    grid = analysis["grid"]

    def _table(metric: str) -> list[str]:
        header = "| Dense weight (alpha) | " + " | ".join(f"k={k}" for k in k_grid) + " |"
        sep = "|---|" + "|".join("---:" for _ in k_grid) + "|"
        rows = [header, sep]
        for alpha in alpha_grid:
            label = f"`{alpha:.2f}`"
            if alpha == 0.0:
                label += " (BM25 only)"
            elif alpha == 0.5:
                label += " (Unweighted RRF)"
            elif alpha == 1.0:
                label += " (Dense only)"
            vals = []
            for k in k_grid:
                stat = grid[f"alpha={alpha:.2f}|k={k}"]["metrics"][metric]
                vals.append(f"{stat['cv_mean']:.3f} ± {stat['cv_std']:.3f}")
            rows.append(f"| {label} | " + " | ".join(vals) + " |")
        return rows

    best_ndcg = max(grid.values(), key=lambda c: c["metrics"]["ndcg_at_10"]["cv_mean"])
    best_r30 = max(grid.values(), key=lambda c: c["metrics"]["recall_at_30"]["cv_mean"])
    nested_ndcg = analysis["nested_cv"]["ndcg_at_10"]
    nested_r30 = analysis["nested_cv"]["recall_at_30"]

    lines = [
        "# Weighted RRF 2D Grid Tuning (QC44 Verified Subset)",
        "",
        f"- **Queries scored:** {analysis['n_queries']} ({analysis['task_counts']})",
        f"- **Corpus version:** `{cache_meta.get('corpus_version')}` (collection `{cache_meta.get('collection')}`)",
        f"- **Cached candidate depths:** `dense@{cache_meta.get('cache_dense_depth')}`, `bm25@{cache_meta.get('cache_bm25_depth')}` (fetched once; reranking disabled)",
        f"- **Evaluated slice depths:** `dense@{analysis['dense_k']}`, `bm25@{analysis['bm25_k']}`",
        f"- **Validation protocol:** Stratified {analysis['n_splits']}-fold CV (`seed={analysis['seed']}`)",
        "",
        "## Graph 2 — nDCG@10 Heatmap (mean ± std across 5 folds)",
        "",
        f"![Weighted RRF nDCG@10 Heatmap]({ndcg_png.name})",
        "",
        *_table("ndcg_at_10"),
        "",
        f"**Best grid cell (nDCG@10):** `alpha={best_ndcg['alpha']:.2f}`, `k={best_ndcg['k']}` → "
        f"**{best_ndcg['metrics']['ndcg_at_10']['cv_mean']:.3f} ± {best_ndcg['metrics']['ndcg_at_10']['cv_std']:.3f}** "
        f"(MRR@10 `{best_ndcg['metrics']['mrr_at_10']['cv_mean']:.3f}`, Recall@30 `{best_ndcg['metrics']['recall_at_30']['cv_mean']:.3f}`).",
        f"**Unbiased nested 5-fold CV (nDCG@10):** **{nested_ndcg['heldout_mean']:.3f} ± {nested_ndcg['heldout_std']:.3f}**.",
        "",
        "## Graph 2b — Recall@30 Heatmap (candidate coverage for downstream reranking)",
        "",
        f"![Weighted RRF Recall@30 Heatmap]({recall_png.name})",
        "",
        *_table("recall_at_30"),
        "",
        f"**Best grid cell (Recall@30):** `alpha={best_r30['alpha']:.2f}`, `k={best_r30['k']}` → "
        f"**{best_r30['metrics']['recall_at_30']['cv_mean']:.3f} ± {best_r30['metrics']['recall_at_30']['cv_std']:.3f}**.",
        f"**Unbiased nested 5-fold CV (Recall@30):** **{nested_r30['heldout_mean']:.3f} ± {nested_r30['heldout_std']:.3f}**.",
        "",
        "## Offline Bonus — Min-Max Convex Combination (Score-Based Fusion)",
        "",
        "| Dense weight (alpha) | nDCG@10 (5-fold CV) | MRR@10 (5-fold CV) | Recall@15 | Recall@30 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in analysis["minmax_convex_combination"]:
        m = row["metrics"]
        lines.append(
            f"| `{row['alpha']:.2f}` | {m['ndcg_at_10']['cv_mean']:.3f} ± {m['ndcg_at_10']['cv_std']:.3f} | "
            f"{m['mrr_at_10']['cv_mean']:.3f} ± {m['mrr_at_10']['cv_std']:.3f} | "
            f"{m['recall_at_15']['cv_mean']:.3f} | {m['recall_at_30']['cv_mean']:.3f} |"
        )

    lines.extend([
        "",
        "## Interpretation & Scope Caveats",
        "",
        "- Because `n=44` (~9 queries per fold), treat narrow single-cell peaks cautiously and prefer broad stable plateaus.",
        "- These 44 queries are a development tuning cohort (`QC44`); confirm any chosen `(k, alpha)` on the remaining held-out v3 queries before generalizing.",
        "- Reranking and answer generation are disabled here; this measures first-stage fusion quality only.",
    ])
    return "\n".join(lines) + "\n"


def _parse_int_list(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("k-grid values must be positive integers")
    return values


def _parse_float_list(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values or any(not 0.0 <= v <= 1.0 for v in values):
        raise argparse.ArgumentTypeError("alpha-grid values must be in [0.0, 1.0]")
    return values


def run_analysis(
    records: list[dict[str, Any]],
    cache_payload: dict[str, Any],
    output_dir: Path,
    dense_k: int,
    bm25_k: int,
    k_grid: list[int],
    alpha_grid: list[float],
    n_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if dense_k > int(cache_payload["cache_dense_depth"]):
        raise ValueError(
            f"--dense-k ({dense_k}) exceeds cached depth ({cache_payload['cache_dense_depth']}); "
            "rerun with --refresh-cache --cache-dense-depth >= --dense-k."
        )
    if bm25_k > int(cache_payload["cache_bm25_depth"]):
        raise ValueError(
            f"--bm25-k ({bm25_k}) exceeds cached depth ({cache_payload['cache_bm25_depth']}); "
            "rerun with --refresh-cache --cache-bm25-depth >= --bm25-k."
        )

    analysis = evaluate_weighted_rrf_cv(
        records=records,
        cached_queries=cache_payload["queries"],
        dense_k=dense_k,
        bm25_k=bm25_k,
        k_grid=k_grid,
        alpha_grid=alpha_grid,
        n_splits=n_splits,
        seed=seed,
    )

    def _matrices(metric: str) -> tuple[list[list[float]], list[list[float]]]:
        means, stds = [], []
        for alpha in alpha_grid:
            m_row, s_row = [], []
            for k in k_grid:
                stat = analysis["grid"][f"alpha={alpha:.2f}|k={k}"]["metrics"][metric]
                m_row.append(stat["cv_mean"])
                s_row.append(stat["cv_std"])
            means.append(m_row)
            stds.append(s_row)
        return means, stds

    ndcg_png = output_dir / "rrf_heatmap_ndcg10.png"
    recall_png = output_dir / "rrf_heatmap_recall30.png"
    subtitle = (
        f"QC44 verified subset (n={analysis['n_queries']}, 5-fold stratified CV) | "
        f"dense@{dense_k} + bm25@{bm25_k} | corpus {str(cache_payload.get('corpus_version', ''))[:10]}..."
    )

    ndcg_means, ndcg_stds = _matrices("ndcg_at_10")
    render_heatmap_png(
        ndcg_means, ndcg_stds, k_grid, alpha_grid,
        title="Weighted RRF Tuning: nDCG@10 (k vs. Dense Weight alpha)",
        subtitle=subtitle,
        metric_label="nDCG@10",
        output_path=ndcg_png,
    )

    r30_means, r30_stds = _matrices("recall_at_30")
    render_heatmap_png(
        r30_means, r30_stds, k_grid, alpha_grid,
        title="Weighted RRF Tuning: Recall@30 (Candidate Coverage)",
        subtitle=subtitle,
        metric_label="Recall@30",
        output_path=recall_png,
    )

    summary_payload = {
        "cache_metadata": {k: v for k, v in cache_payload.items() if k != "queries"},
        "analysis": analysis,
        "artifacts": {
            "ndcg10_heatmap_png": ndcg_png.name,
            "recall30_heatmap_png": recall_png.name,
        },
    }
    atomic_write_json(output_dir / "summary.json", summary_payload)
    md = render_summary_markdown(analysis, summary_payload["cache_metadata"], ndcg_png, recall_png)
    (output_dir / "summary.md").write_text(md, encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=Path, default=list(DEFAULT_DATASETS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-path", type=Path, help="Defaults to <output-dir>/raw_candidates_qc44.json")
    parser.add_argument("--cache-dense-depth", type=int, default=DEFAULT_CACHE_DENSE_DEPTH)
    parser.add_argument("--cache-bm25-depth", type=int, default=DEFAULT_CACHE_BM25_DEPTH)
    parser.add_argument("--dense-k", type=int, default=DEFAULT_ANALYSIS_DENSE_K)
    parser.add_argument("--bm25-k", type=int, default=DEFAULT_ANALYSIS_BM25_K)
    parser.add_argument("--k-grid", type=_parse_int_list, default=list(DEFAULT_K_GRID))
    parser.add_argument("--alpha-grid", type=_parse_float_list, default=list(DEFAULT_ALPHA_GRID))
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--chunks-dir", type=Path, help="Optional chunk directory override for corpus validation")
    parser.add_argument("--embedding-dir", type=Path, help="Optional embedding cache directory override")
    parser.add_argument("--collection", help="Optional Qdrant collection override")
    parser.add_argument("--version", help="Optional corpus_version override")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch/resume the raw candidate cache")
    parser.add_argument("--analyze-only", action="store_true", help="Strictly offline analysis using existing cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Force re-fetching candidates from Qdrant")
    args = parser.parse_args()

    if args.fetch_only and args.analyze_only:
        parser.error("Cannot pass both --fetch-only and --analyze-only")
    if args.dense_k < 1 or args.bm25_k < 1:
        parser.error("--dense-k and --bm25-k must be positive")

    cache_path = args.cache_path or (args.output_dir / DEFAULT_CACHE_NAME)
    records, skipped = load_eligible_queries(args.datasets)
    print(f"Loaded {len(records)} eligible reviewed queries (skipped {skipped}).", flush=True)
    if not records:
        raise RuntimeError("No eligible reviewed queries found in input datasets.")

    if args.analyze_only:
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Candidate cache not found at {cache_path}. Run once without --analyze-only to fetch candidates."
            )
        cache_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        ok, reason = cache_is_compatible(
            cache_payload,
            expected_hashes=dataset_hashes(args.datasets),
            expected_corpus_version=args.version,
            min_dense_depth=args.dense_k,
            min_bm25_depth=args.bm25_k,
        )
        if not ok:
            raise RuntimeError(f"Cached candidates are incompatible with current inputs/depths: {reason}")
        print(f"Phase 2 (offline): loaded cached candidates from {cache_path}.", flush=True)
    else:
        cache_payload = ensure_candidate_cache(
            dataset_paths=args.datasets,
            records=records,
            cache_path=cache_path,
            cache_dense_depth=max(args.cache_dense_depth, args.dense_k),
            cache_bm25_depth=max(args.cache_bm25_depth, args.bm25_k),
            encode_batch_size=args.encode_batch_size,
            refresh=args.refresh_cache,
            version_override=args.version,
            chunks_dir=args.chunks_dir,
            embedding_dir=args.embedding_dir,
            collection_override=args.collection,
        )

    if args.fetch_only:
        print("Finished --fetch-only; exiting without analysis.", flush=True)
        return

    started = time.perf_counter()
    summary = run_analysis(
        records=records,
        cache_payload=cache_payload,
        output_dir=args.output_dir,
        dense_k=args.dense_k,
        bm25_k=args.bm25_k,
        k_grid=args.k_grid,
        alpha_grid=args.alpha_grid,
        n_splits=args.folds,
        seed=args.seed,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    nested = summary["analysis"]["nested_cv"]["ndcg_at_10"]
    print(
        f"Phase 2 complete in {elapsed_ms:.1f} ms. "
        f"Nested 5-fold CV nDCG@10 = {nested['heldout_mean']:.3f} +/- {nested['heldout_std']:.3f}.",
        flush=True,
    )
    print(f"Saved heatmaps & summary under: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
