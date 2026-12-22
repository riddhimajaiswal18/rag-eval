"""Two-phase cached cross-encoder reranker threshold calibration & elbow plot generator.

Phase 1 (GPU once, resumable per query; zero Qdrant calls):
  Hydrates Top-pool_k candidates from a saved raw candidate cache (via Weighted RRF)
  and local chunk JSONs, scores each (query, chunk) pair once with BAAI/bge-reranker-v2-m3
  retaining both raw logit (`rerank_score`) and sigmoid probability (`rerank_prob`),
  and saves compact scored lists to a local cache JSON file.

Phase 2 (pure CPU, <1s, zero GPU/Qdrant calls):
  Compares three chunk-gating policies via stratified 5-fold nested CV:
    1. Fixed Top-K cutoff (K in 1..30)
    2. Absolute Sigmoid / Raw-Logit threshold (rerank_prob >= tau  <=>  logit >= t)
    3. Relative Logit-Gap from query's top hit (z_max - z_i <= delta)
  Selects optimal operating points under both F2 maximization and constrained
  Precision maximization (keeping >= recall_floor_ratio of Top-pool_k Recall),
  and writes two PNG figures plus JSON/Markdown summaries.

Usage:
  uv run python -u evals/experiments/reranker_threshold_elbow.py
  uv run python -u evals/experiments/reranker_threshold_elbow.py --analyze-only --min-k 3 --max-k 15
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.experiments.rrf_heatmap_qc44 import (  # noqa: E402
    _mean_std,
    atomic_write_json,
    dataset_hashes,
    load_eligible_queries,
    stratified_kfold_indices,
    weighted_rrf,
)

DEFAULT_DATASETS = (
    ROOT / "evals" / "reports" / "decomposed_retrieval_grobid_633_recursive_qc44_input" / "single_paper_qc44_grobid633.jsonl",
    ROOT / "evals" / "reports" / "decomposed_retrieval_grobid_633_recursive_qc44_input" / "cross_paper_qc44_grobid633.jsonl",
)
DEFAULT_CANDIDATE_CACHE = (
    ROOT / "evals" / "reports" / "rrf_tuning_qc44_grobid_633_recursive" / "raw_candidates_qc44.json"
)
DEFAULT_CHUNKS_DIR = ROOT / "preprocessing" / "data" / "chunks_grobid_633_recursive"
DEFAULT_OUTPUT_DIR = ROOT / "evals" / "reports" / "reranker_threshold_elbow_qc44_grobid_633"
DEFAULT_CACHE_NAME = "reranked_candidates_qc44.json"

DEFAULT_DENSE_K = 40
DEFAULT_BM25_K = 20
DEFAULT_ALPHA = 0.65
DEFAULT_RRF_K = 30
DEFAULT_POOL_K = 30

DEFAULT_FIXED_K_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)
DEFAULT_TAU_GRID = (
    0.00, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30,
    0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95,
)
DEFAULT_DELTA_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
DEFAULT_MIN_K = 1
DEFAULT_MAX_K = 30
DEFAULT_RECALL_FLOOR_RATIO = 0.95
DEFAULT_FOLDS = 5
DEFAULT_SEED = 42
CACHE_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Helpers (pure stdlib; no ML imports)
# ---------------------------------------------------------------------------

def _sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def _prob_to_logit(prob: float) -> float | None:
    if prob <= 0.0:
        return float("-inf")
    if prob >= 1.0:
        return float("inf")
    return math.log(prob / (1.0 - prob))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_chunk_text_map(chunks_dir: Path) -> dict[str, dict[str, Any]]:
    """Load chunk text and basic metadata from *_chunks.json without Qdrant."""
    chunk_map: dict[str, dict[str, Any]] = {}
    for path in sorted(chunks_dir.glob("*_chunks.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("chunks", []) if isinstance(payload, dict) else payload
        for row in rows:
            cid = str(row.get("chunk_id", ""))
            if not cid:
                continue
            chunk_map[cid] = {
                "chunk_id": cid,
                "document_id": row.get("document_id") or cid.split("::", 1)[0],
                "section_title": row.get("section_title"),
                "text": str(row.get("text", "")),
            }
    if not chunk_map:
        raise ValueError(f"No *_chunks.json records loaded from {chunks_dir}")
    return chunk_map


def cache_is_compatible(
    cache: dict[str, Any],
    expected_dataset_hashes: dict[str, str],
    expected_candidate_cache_sha256: str,
    dense_k: int,
    bm25_k: int,
    alpha: float,
    rrf_k: float,
    pool_k: int,
    reranker_model: str,
) -> tuple[bool, str]:
    if cache.get("schema_version") != CACHE_SCHEMA_VERSION:
        return False, "schema_version mismatch"
    if cache.get("dataset_sha256") != expected_dataset_hashes:
        return False, "dataset_sha256 mismatch"
    if cache.get("candidate_cache_sha256") != expected_candidate_cache_sha256:
        return False, "candidate_cache_sha256 mismatch"
    if int(cache.get("dense_k", -1)) != dense_k or int(cache.get("bm25_k", -1)) != bm25_k:
        return False, "dense_k/bm25_k mismatch"
    if abs(float(cache.get("alpha", -1.0)) - alpha) > 1e-9 or abs(float(cache.get("rrf_k", -1.0)) - rrf_k) > 1e-9:
        return False, "alpha/rrf_k mismatch"
    if int(cache.get("pool_k", 0)) < pool_k:
        return False, f"cached pool_k {cache.get('pool_k')} < requested {pool_k}"
    if str(cache.get("reranker_model", "")) != reranker_model:
        return False, f"reranker_model mismatch ({cache.get('reranker_model')} != {reranker_model})"
    return True, "ok"


# ---------------------------------------------------------------------------
# Phase 1: Score Top-pool_k candidates ONCE with BAAI/bge-reranker-v2-m3
# ---------------------------------------------------------------------------

def ensure_reranked_cache(
    dataset_paths: list[Path],
    records: list[dict[str, Any]],
    candidate_cache_path: Path,
    chunks_dir: Path,
    rerank_cache_path: Path,
    dense_k: int = DEFAULT_DENSE_K,
    bm25_k: int = DEFAULT_BM25_K,
    alpha: float = DEFAULT_ALPHA,
    rrf_k: float = DEFAULT_RRF_K,
    pool_k: int = DEFAULT_POOL_K,
    reranker_model: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Score fused candidates once with the cross-encoder and cache raw logits + sigmoids."""
    if not candidate_cache_path.is_file():
        raise FileNotFoundError(
            f"Candidate cache not found at {candidate_cache_path}. "
            "Run evals/experiments/rrf_heatmap_qc44.py first to create raw_candidates_qc44.json."
        )

    ds_hashes = dataset_hashes(dataset_paths)
    cand_sha = file_sha256(candidate_cache_path)
    expected_ids = {rec["query_id"] for rec in records}

    # Resolve canonical reranker model name lazily only if not explicitly passed
    target_model = reranker_model or "BAAI/bge-reranker-v2-m3"

    existing_cache: dict[str, Any] | None = None
    if rerank_cache_path.is_file() and not refresh:
        try:
            loaded = json.loads(rerank_cache_path.read_text(encoding="utf-8"))
            ok, reason = cache_is_compatible(
                loaded,
                expected_dataset_hashes=ds_hashes,
                expected_candidate_cache_sha256=cand_sha,
                dense_k=dense_k,
                bm25_k=bm25_k,
                alpha=alpha,
                rrf_k=rrf_k,
                pool_k=pool_k,
                reranker_model=target_model,
            )
            if ok:
                existing_cache = loaded
                saved = loaded.get("queries", {})
                if expected_ids <= set(saved.keys()):
                    print(
                        f"Reusing complete reranker cache at {rerank_cache_path} "
                        f"({len(expected_ids)}/{len(expected_ids)} queries); skipping GPU.",
                        flush=True,
                    )
                    return loaded
                print(
                    f"Resuming partial reranker cache at {rerank_cache_path} "
                    f"({len(expected_ids & set(saved.keys()))}/{len(expected_ids)} already scored).",
                    flush=True,
                )
            else:
                print(f"Existing reranker cache incompatible ({reason}); rescoring fresh.", flush=True)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read existing reranker cache ({exc}); rescoring fresh.", flush=True)

    # Lazy ML imports — only executed when GPU scoring is actually needed.
    import torch
    from retrieval.search import (
        RERANKER_BATCH_SIZE,
        RERANKER_MAX_LENGTH,
        RERANKER_MODEL,
        RERANKER_PRECISION,
        _load_reranker,
        rerank,
    )

    model_name = reranker_model or RERANKER_MODEL
    cand_payload = json.loads(candidate_cache_path.read_text(encoding="utf-8"))
    cand_queries = cand_payload.get("queries", {})
    missing_from_cand = sorted(expected_ids - set(cand_queries.keys()))
    if missing_from_cand:
        raise KeyError(f"Candidate cache missing queries: {missing_from_cand[:5]}")

    print(f"Loading local chunk text from {chunks_dir}...", flush=True)
    chunk_map = load_chunk_text_map(chunks_dir)
    print(f"Loaded {len(chunk_map)} chunks from disk.", flush=True)

    saved_queries: dict[str, dict[str, Any]] = {}
    if existing_cache is not None:
        saved_queries = dict(existing_cache.get("queries", {}))

    pending = [rec for rec in records if rec["query_id"] not in saved_queries]
    if not pending:
        assert existing_cache is not None
        return existing_cache

    cache_payload: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "created_utc": (
            existing_cache.get("created_utc")
            if existing_cache
            else datetime.now(timezone.utc).isoformat()
        ),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [p.name for p in dataset_paths],
        "dataset_sha256": ds_hashes,
        "candidate_cache": str(candidate_cache_path),
        "candidate_cache_sha256": cand_sha,
        "corpus_version": cand_payload.get("corpus_version"),
        "collection": cand_payload.get("collection"),
        "dense_k": dense_k,
        "bm25_k": bm25_k,
        "alpha": alpha,
        "rrf_k": rrf_k,
        "pool_k": pool_k,
        "reranker_model": model_name,
        "reranker_max_length": RERANKER_MAX_LENGTH,
        "reranker_batch_size": RERANKER_BATCH_SIZE,
        "reranker_precision": RERANKER_PRECISION,
        "queries": saved_queries,
    }

    print(
        f"Phase 1: Scoring Top-{pool_k} WRRF(alpha={alpha}, k={rrf_k}) candidates "
        f"for {len(pending)} queries with {model_name} (max_len={RERANKER_MAX_LENGTH}, {RERANKER_PRECISION})...",
        flush=True,
    )
    started = time.perf_counter()
    try:
        for idx, rec in enumerate(pending, start=1):
            qid = rec["query_id"]
            qdata = cand_queries[qid]
            d_rows = qdata["dense"][:dense_k]
            b_rows = qdata["bm25"][:bm25_k]
            fused_ids = weighted_rrf(d_rows, b_rows, k=rrf_k, alpha=alpha, limit=pool_k)

            hydrated: list[dict[str, Any]] = []
            missing_chunks: list[str] = []
            for rrf_rank, cid in enumerate(fused_ids, start=1):
                chunk = chunk_map.get(cid)
                if chunk is None:
                    missing_chunks.append(cid)
                    continue
                hydrated.append({**chunk, "rrf_rank": rrf_rank})
            if missing_chunks:
                raise KeyError(
                    f"Query {qid}: {len(missing_chunks)} chunk IDs not found in {chunks_dir}: {missing_chunks[:3]}"
                )

            q_start = time.perf_counter()
            ranked = rerank(
                rec["query"],
                hydrated,
                model_name=model_name,
                max_length=RERANKER_MAX_LENGTH,
                batch_size=RERANKER_BATCH_SIZE,
            )
            q_ms = round((time.perf_counter() - q_start) * 1000.0, 2)

            saved_queries[qid] = {
                "query": rec["query"],
                "task_type": rec["task_type"],
                "rerank_ms": q_ms,
                "pool_size": len(ranked),
                # Compact list: [chunk_id, raw_logit, sigmoid_prob, pre_rerank_rrf_rank]
                "candidates": [
                    [
                        str(item["chunk_id"]),
                        float(item["rerank_score"]),
                        float(item["rerank_prob"]),
                        int(item["rrf_rank"]),
                    ]
                    for item in ranked
                ],
            }
            cache_payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(rerank_cache_path, cache_payload)
            if idx == 1 or idx % 5 == 0 or idx == len(pending):
                top_logit = ranked[0]["rerank_score"] if ranked else float("nan")
                top_prob = ranked[0]["rerank_prob"] if ranked else float("nan")
                print(
                    f"  Scored & cached {idx}/{len(pending)} ({qid}, pool={len(ranked)}, "
                    f"top_logit={top_logit:.3f}, top_prob={top_prob:.3f}, {q_ms:.0f} ms)",
                    flush=True,
                )
    finally:
        # Release reranker from CUDA to keep VRAM clean.
        try:
            model = _load_reranker(model_name, RERANKER_MAX_LENGTH)
            model.to("cpu")
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - started
    print(f"Reranker cache complete in {elapsed_s:.1f}s: {rerank_cache_path}", flush=True)
    return cache_payload


# ---------------------------------------------------------------------------
# Phase 2: Pure CPU gating policies, metrics, 5-fold nested CV, and plots
# ---------------------------------------------------------------------------

def select_fixed_k(candidates: list[list[Any]], k: int) -> list[str]:
    return [str(row[0]) for row in candidates[:k]]


def select_sigmoid_threshold(
    candidates: list[list[Any]],
    tau: float,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
) -> list[str]:
    """Keep reranked chunks with sigmoid(logit) >= tau, clamped to [min_k, max_k]."""
    selected = [str(row[0]) for row in candidates if float(row[2]) >= tau]
    if len(selected) < min_k:
        selected = [str(row[0]) for row in candidates[:min_k]]
    if len(selected) > max_k:
        selected = selected[:max_k]
    return selected


def select_logit_gap(
    candidates: list[list[Any]],
    delta: float,
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
) -> list[str]:
    """Keep reranked chunks within `delta` logits of the query's top-1 logit."""
    if not candidates:
        return []
    top_logit = float(candidates[0][1])
    selected = [str(row[0]) for row in candidates if (top_logit - float(row[1])) <= delta]
    if len(selected) < min_k:
        selected = [str(row[0]) for row in candidates[:min_k]]
    if len(selected) > max_k:
        selected = selected[:max_k]
    return selected


def score_selection(selected_ids: list[str], gold_ids: list[str]) -> dict[str, float]:
    """Compute per-query Precision, Recall, F1, F2, MRR, nDCG, Hit, Full, and Paper Recall."""
    gold = set(gold_ids)
    g = len(gold)
    if g == 0:
        raise ValueError("score_selection requires a nonempty gold_ids list")

    k_sent = len(selected_ids)
    hits_ranks = [rank for rank, cid in enumerate(selected_ids, start=1) if cid in gold]
    tp = len(hits_ranks)
    precision = tp / k_sent if k_sent > 0 else 0.0
    recall = tp / g
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f2 = (5.0 * precision * recall / (4.0 * precision + recall)) if (4.0 * precision + recall) > 0 else 0.0
    mrr = (1.0 / hits_ranks[0]) if hits_ranks else 0.0

    dcg = sum(1.0 / math.log2(rank + 1) for rank in hits_ranks)
    ideal_hits = min(g, max(k_sent, 1))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    gold_papers = {cid.split("::", 1)[0] for cid in gold}
    ret_papers = {cid.split("::", 1)[0] for cid in selected_ids}
    paper_recall = len(gold_papers & ret_papers) / len(gold_papers) if gold_papers else 0.0

    return {
        "k_sent": float(k_sent),
        "tp": float(tp),
        "gold_count": float(g),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "mrr": mrr,
        "ndcg": ndcg,
        "hit": 1.0 if tp > 0 else 0.0,
        "full": 1.0 if tp == g else 0.0,
        "zero_returned": 1.0 if k_sent == 0 else 0.0,
        "paper_recall": paper_recall,
    }


def _aggregate_subset(per_query_metrics: list[dict[str, float]]) -> dict[str, float]:
    n = len(per_query_metrics)
    if n == 0:
        return {}
    total_tp = sum(m["tp"] for m in per_query_metrics)
    total_gold = sum(m["gold_count"] for m in per_query_metrics)
    out = {
        key: sum(m[key] for m in per_query_metrics) / n
        for key in ("k_sent", "precision", "recall", "f1", "f2", "mrr", "ndcg", "hit", "full", "zero_returned", "paper_recall")
    }
    out["micro_recall"] = (total_tp / total_gold) if total_gold > 0 else 0.0
    return out


def _evaluate_policy_grid(
    records: list[dict[str, Any]],
    scored_queries: dict[str, dict[str, Any]],
    folds: list[list[int]],
    policy_name: str,
    param_values: list[Any],
    selector_fn: Any,
    pool_recall_by_idx: list[float],
    recall_floor_ratio: float,
) -> dict[str, Any]:
    """Evaluate every parameter value across all queries + stratified 5-fold nested CV."""
    n = len(records)
    per_param_metrics: list[list[dict[str, float]]] = []
    grid_rows: list[dict[str, Any]] = []

    for param in param_values:
        q_metrics = [
            score_selection(
                selector_fn(scored_queries[rec["query_id"]]["candidates"], param),
                rec["gold_chunk_ids"],
            )
            for rec in records
        ]
        per_param_metrics.append(q_metrics)

        fold_aggs = [_aggregate_subset([q_metrics[i] for i in fold]) for fold in folds]
        cv_summary: dict[str, dict[str, float]] = {}
        overall_agg = _aggregate_subset(q_metrics)
        for metric_key in ("k_sent", "precision", "recall", "micro_recall", "f1", "f2", "mrr", "ndcg", "hit", "full", "paper_recall"):
            cv_mean, cv_std = _mean_std([fa[metric_key] for fa in fold_aggs])
            cv_summary[metric_key] = {
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "overall_mean": overall_agg[metric_key],
            }

        single_idxs = [i for i, r in enumerate(records) if r["task_type"] == "single_doc"]
        cross_idxs = [i for i, r in enumerate(records) if r["task_type"] == "cross_doc"]
        row: dict[str, Any] = {
            "policy": policy_name,
            "param": param,
            "metrics": cv_summary,
            "single_doc": _aggregate_subset([q_metrics[i] for i in single_idxs]) if single_idxs else {},
            "cross_doc": _aggregate_subset([q_metrics[i] for i in cross_idxs]) if cross_idxs else {},
        }
        if policy_name == "sigmoid_threshold":
            logit_eq = _prob_to_logit(float(param))
            row["equivalent_logit"] = None if logit_eq is None or math.isinf(logit_eq) else round(logit_eq, 4)
        grid_rows.append(row)

    # Nested 5-fold CV under (A) F2 maximization and (B) Constrained Precision (>= recall_floor_ratio of Top-pool_k Recall)
    nested_f2_folds = []
    nested_constrained_folds = []
    for f_idx, test_indices in enumerate(folds):
        test_set = set(test_indices)
        train_indices = [i for i in range(n) if i not in test_set]
        train_pool_recall = sum(pool_recall_by_idx[i] for i in train_indices) / len(train_indices)
        recall_target = recall_floor_ratio * train_pool_recall

        # Objective A: max train F2 (tie-break: higher recall, then smaller k_sent)
        best_f2_p_idx = max(
            range(len(param_values)),
            key=lambda p_i: (
                sum(per_param_metrics[p_i][i]["f2"] for i in train_indices) / len(train_indices),
                sum(per_param_metrics[p_i][i]["recall"] for i in train_indices) / len(train_indices),
                -(sum(per_param_metrics[p_i][i]["k_sent"] for i in train_indices) / len(train_indices)),
            ),
        )
        test_f2_agg = _aggregate_subset([per_param_metrics[best_f2_p_idx][i] for i in test_indices])
        nested_f2_folds.append({
            "fold": f_idx + 1,
            "selected_param": param_values[best_f2_p_idx],
            "train_f2": sum(per_param_metrics[best_f2_p_idx][i]["f2"] for i in train_indices) / len(train_indices),
            "heldout_f2": test_f2_agg["f2"],
            "heldout_recall": test_f2_agg["recall"],
            "heldout_precision": test_f2_agg["precision"],
            "heldout_k_sent": test_f2_agg["k_sent"],
        })

        # Objective B: max train Precision subject to train Recall >= recall_floor_ratio * pool_recall
        feasible = [
            p_i for p_i in range(len(param_values))
            if (sum(per_param_metrics[p_i][i]["recall"] for i in train_indices) / len(train_indices)) >= recall_target - 1e-9
        ]
        if not feasible:
            feasible = [max(
                range(len(param_values)),
                key=lambda p_i: sum(per_param_metrics[p_i][i]["recall"] for i in train_indices) / len(train_indices),
            )]
        best_c_p_idx = max(
            feasible,
            key=lambda p_i: (
                sum(per_param_metrics[p_i][i]["precision"] for i in train_indices) / len(train_indices),
                -(sum(per_param_metrics[p_i][i]["k_sent"] for i in train_indices) / len(train_indices)),
            ),
        )
        test_c_agg = _aggregate_subset([per_param_metrics[best_c_p_idx][i] for i in test_indices])
        nested_constrained_folds.append({
            "fold": f_idx + 1,
            "selected_param": param_values[best_c_p_idx],
            "train_recall_target": recall_target,
            "heldout_recall": test_c_agg["recall"],
            "heldout_precision": test_c_agg["precision"],
            "heldout_f2": test_c_agg["f2"],
            "heldout_k_sent": test_c_agg["k_sent"],
        })

    def _summarize_nested(fold_rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"folds": fold_rows}
        for key in ("heldout_f2", "heldout_recall", "heldout_precision", "heldout_k_sent"):
            m, s = _mean_std([fr[key] for fr in fold_rows])
            out[f"{key}_mean"] = m
            out[f"{key}_std"] = s
        return out

    # Full-cohort best operating points (for clear visualization alongside nested CV)
    best_f2_row = max(
        grid_rows,
        key=lambda r: (r["metrics"]["f2"]["overall_mean"], r["metrics"]["recall"]["overall_mean"]),
    )
    overall_pool_recall = sum(pool_recall_by_idx) / n
    feasible_rows = [
        r for r in grid_rows
        if r["metrics"]["recall"]["overall_mean"] >= recall_floor_ratio * overall_pool_recall - 1e-9
    ]
    best_constrained_row = (
        max(feasible_rows, key=lambda r: (r["metrics"]["precision"]["overall_mean"], -r["metrics"]["k_sent"]["overall_mean"]))
        if feasible_rows
        else max(grid_rows, key=lambda r: r["metrics"]["recall"]["overall_mean"])
    )

    return {
        "policy": policy_name,
        "grid": grid_rows,
        "best_f2": best_f2_row,
        "best_constrained_recall": best_constrained_row,
        "nested_cv_f2": _summarize_nested(nested_f2_folds),
        "nested_cv_constrained": _summarize_nested(nested_constrained_folds),
    }


def evaluate_threshold_policies(
    records: list[dict[str, Any]],
    scored_queries: dict[str, dict[str, Any]],
    fixed_k_grid: list[int] = list(DEFAULT_FIXED_K_GRID),
    tau_grid: list[float] = list(DEFAULT_TAU_GRID),
    delta_grid: list[float] = list(DEFAULT_DELTA_GRID),
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
    recall_floor_ratio: float = DEFAULT_RECALL_FLOOR_RATIO,
    n_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    folds = stratified_kfold_indices(records, n_splits=n_splits, seed=seed)

    # Full-pool ceiling (Top-pool_k after reranking) + gold vs non-gold score distributions
    pool_recall_by_idx: list[float] = []
    gold_logits: list[float] = []
    nongold_logits: list[float] = []
    gold_probs: list[float] = []
    nongold_probs: list[float] = []
    pre_rrf_mrr10: list[float] = []
    post_rerank_mrr10: list[float] = []
    pre_rrf_ndcg10: list[float] = []
    post_rerank_ndcg10: list[float] = []

    for rec in records:
        qid = rec["query_id"]
        gold = set(rec["gold_chunk_ids"])
        cands = scored_queries[qid]["candidates"]
        all_ids = [str(row[0]) for row in cands]
        pool_recall_by_idx.append(len(set(all_ids) & gold) / len(gold))

        for cid, logit, prob, _rrf_rank in cands:
            if str(cid) in gold:
                gold_logits.append(float(logit))
                gold_probs.append(float(prob))
            else:
                nongold_logits.append(float(logit))
                nongold_probs.append(float(prob))

        # Pre-rerank (sorted by rrf_rank) vs post-rerank @10 comparison
        pre_ids = [str(row[0]) for row in sorted(cands, key=lambda r: int(r[3]))]
        pre_s = score_selection(pre_ids[:10], rec["gold_chunk_ids"])
        post_s = score_selection(all_ids[:10], rec["gold_chunk_ids"])
        pre_rrf_mrr10.append(pre_s["mrr"])
        post_rerank_mrr10.append(post_s["mrr"])
        pre_rrf_ndcg10.append(pre_s["ndcg"])
        post_rerank_ndcg10.append(post_s["ndcg"])

    fixed_k_eval = _evaluate_policy_grid(
        records, scored_queries, folds,
        policy_name="fixed_k",
        param_values=fixed_k_grid,
        selector_fn=lambda cands, k: select_fixed_k(cands, int(k)),
        pool_recall_by_idx=pool_recall_by_idx,
        recall_floor_ratio=recall_floor_ratio,
    )
    sigmoid_eval = _evaluate_policy_grid(
        records, scored_queries, folds,
        policy_name="sigmoid_threshold",
        param_values=tau_grid,
        selector_fn=lambda cands, tau: select_sigmoid_threshold(cands, float(tau), min_k=min_k, max_k=max_k),
        pool_recall_by_idx=pool_recall_by_idx,
        recall_floor_ratio=recall_floor_ratio,
    )
    logit_gap_eval = _evaluate_policy_grid(
        records, scored_queries, folds,
        policy_name="logit_gap",
        param_values=delta_grid,
        selector_fn=lambda cands, delta: select_logit_gap(cands, float(delta), min_k=min_k, max_k=max_k),
        pool_recall_by_idx=pool_recall_by_idx,
        recall_floor_ratio=recall_floor_ratio,
    )

    def _dist_stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {}
        s = sorted(vals)
        m, sd = _mean_std(vals)
        def pct(p: float) -> float:
            idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
            return s[idx]
        return {
            "count": len(vals),
            "mean": m,
            "std": sd,
            "p10": pct(0.10),
            "p25": pct(0.25),
            "median": pct(0.50),
            "p75": pct(0.75),
            "p90": pct(0.90),
        }

    return {
        "n_queries": len(records),
        "task_counts": {
            "single_doc": sum(1 for r in records if r["task_type"] == "single_doc"),
            "cross_doc": sum(1 for r in records if r["task_type"] == "cross_doc"),
        },
        "min_k": min_k,
        "max_k": max_k,
        "recall_floor_ratio": recall_floor_ratio,
        "pool_recall_ceiling": sum(pool_recall_by_idx) / len(pool_recall_by_idx),
        "rerank_lift_at_10": {
            "pre_rerank_mrr10": sum(pre_rrf_mrr10) / len(pre_rrf_mrr10),
            "post_rerank_mrr10": sum(post_rerank_mrr10) / len(post_rerank_mrr10),
            "pre_rerank_ndcg10": sum(pre_rrf_ndcg10) / len(pre_rrf_ndcg10),
            "post_rerank_ndcg10": sum(post_rerank_ndcg10) / len(post_rerank_ndcg10),
        },
        "score_distributions": {
            "gold_logits": _dist_stats(gold_logits),
            "nongold_logits": _dist_stats(nongold_logits),
            "gold_probs": _dist_stats(gold_probs),
            "nongold_probs": _dist_stats(nongold_probs),
            "_raw_gold_logits": gold_logits,
            "_raw_nongold_logits": nongold_logits,
            "_raw_gold_probs": gold_probs,
            "_raw_nongold_probs": nongold_probs,
        },
        "policies": {
            "fixed_k": fixed_k_eval,
            "sigmoid_threshold": sigmoid_eval,
            "logit_gap": logit_gap_eval,
        },
    }


def _load_plot_font(size: int, bold: bool = False):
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


def _draw_dashed_line(
    draw: Any,
    p0: tuple[float, float],
    p1: tuple[float, float],
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _draw_marker(draw: Any, cx: float, cy: float, kind: str, color: tuple[int, int, int], r: int = 5) -> None:
    if kind == "o":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(255, 255, 255), width=1)
    elif kind == "s":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(255, 255, 255), width=1)
    else:  # triangle
        pts = [(cx, cy - r - 1), (cx - r - 1, cy + r), (cx + r + 1, cy + r)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))


def render_elbow_curve_png(analysis: dict[str, Any], subtitle: str, output_path: Path) -> None:
    """Publication-quality dual-panel elbow PNG rendered via Pillow (zero extra dependencies)."""
    from PIL import Image, ImageDraw

    W, H = 1680, 760
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_plot_font(24, bold=True)
    f_sub = _load_plot_font(15, bold=False)
    f_panel = _load_plot_font(18, bold=True)
    f_axis = _load_plot_font(14, bold=True)
    f_tick = _load_plot_font(13, bold=False)
    f_leg = _load_plot_font(12, bold=False)
    f_ann = _load_plot_font(13, bold=True)

    draw.text((40, 18), "Cross-Encoder Reranker Threshold Elbow Analysis", fill=(20, 24, 31), font=f_title)
    draw.text((40, 50), subtitle, fill=(82, 92, 108), font=f_sub)

    styles = {
        "fixed_k": ("Fixed Top-K", (76, 120, 168), "o", False),
        "sigmoid_threshold": ("Sigmoid / Logit (tau)", (228, 87, 86), "s", False),
        "logit_gap": ("Relative Logit-Gap (delta)", (84, 162, 75), "^", True),
    }

    # Determine x range across all policies
    all_xs = [
        r["metrics"]["k_sent"]["overall_mean"]
        for key in styles
        for r in analysis["policies"][key]["grid"]
    ]
    x_max = max(5.0, math.ceil(max(all_xs) / 5.0) * 5.0) if all_xs else 30.0

    def draw_panel(
        box: tuple[int, int, int, int],
        panel_title: str,
        y_label: str,
        y_max: float,
        primary_metric: str,
        secondary_metric: str,
        show_ceiling: bool,
    ) -> None:
        x0, y0, x1, y1 = box
        draw.text((x0, y0 - 30), panel_title, fill=(25, 30, 40), font=f_panel)
        draw.rectangle(box, fill=(252, 253, 255), outline=(185, 192, 204), width=1)

        def sx(val: float) -> float:
            return x0 + (val / x_max) * (x1 - x0)

        def sy(val: float) -> float:
            return y1 - (max(0.0, min(y_max, val)) / y_max) * (y1 - y0)

        # Horizontal & vertical gridlines + tick labels
        for step in range(6):
            yv = y_max * step / 5.0
            py = sy(yv)
            draw.line([(x0, py), (x1, py)], fill=(230, 234, 240), width=1)
            draw.text((x0 - 48, py - 8), f"{yv:.2f}", fill=(70, 78, 92), font=f_tick)

        x_ticks = [0, 5, 10, 15, 20, 25, 30] if x_max >= 25 else [round(x_max * i / 5.0, 1) for i in range(6)]
        for xv in x_ticks:
            if xv > x_max + 1e-6:
                continue
            px = sx(xv)
            draw.line([(px, y0), (px, y1)], fill=(236, 239, 244), width=1)
            lbl = f"{int(xv)}" if abs(xv - round(xv)) < 1e-6 else f"{xv:.1f}"
            draw.text((px - 8, y1 + 8), lbl, fill=(70, 78, 92), font=f_tick)

        draw.text(((x0 + x1) / 2 - 115, y1 + 36), "Mean Chunks Passed to Answer LLM", fill=(35, 42, 54), font=f_axis)
        draw.text((x0 - 52, y0 - 28), y_label, fill=(70, 78, 92), font=f_leg)

        if show_ceiling:
            ceil = analysis["pool_recall_ceiling"]
            floor_v = analysis["recall_floor_ratio"] * ceil
            _draw_dashed_line(draw, (x0, sy(ceil)), (x1, sy(ceil)), (120, 126, 138), width=2, dash=6, gap=5)
            draw.text((x0 + 8, max(y0 + 4, sy(ceil) - 18)), f"Top-pool Recall ceiling: {ceil:.3f}", fill=(95, 102, 115), font=f_leg)
            _draw_dashed_line(draw, (x0, sy(floor_v)), (x1, sy(floor_v)), (158, 102, 171), width=2, dash=10, gap=6)
            draw.text((x0 + 8, min(y1 - 18, sy(floor_v) + 4)), f"{int(analysis['recall_floor_ratio']*100)}% Recall floor: {floor_v:.3f}", fill=(138, 82, 151), font=f_leg)

        # Plot series
        for key, (_label, color, marker, is_dashed) in styles.items():
            rows = sorted(analysis["policies"][key]["grid"], key=lambda r: r["metrics"]["k_sent"]["overall_mean"])
            pts_p = [(sx(r["metrics"]["k_sent"]["overall_mean"]), sy(r["metrics"][primary_metric]["overall_mean"])) for r in rows]
            pts_s = [(sx(r["metrics"]["k_sent"]["overall_mean"]), sy(r["metrics"][secondary_metric]["overall_mean"])) for r in rows]
            for a, b in zip(pts_p, pts_p[1:]):
                if is_dashed:
                    _draw_dashed_line(draw, a, b, color, width=3, dash=9, gap=5)
                else:
                    draw.line([a, b], fill=color, width=3)
            for a, b in zip(pts_s, pts_s[1:]):
                _draw_dashed_line(draw, a, b, color, width=2, dash=4, gap=4)
            for px, py in pts_p:
                _draw_marker(draw, px, py, marker, color, r=5)
            for px, py in pts_s:
                _draw_marker(draw, px, py, marker, color, r=3)

        # Highlight optimal Sigmoid operating point
        target = (
            analysis["policies"]["sigmoid_threshold"]["best_constrained_recall"]
            if show_ceiling
            else analysis["policies"]["sigmoid_threshold"]["best_f2"]
        )
        tx = sx(target["metrics"]["k_sent"]["overall_mean"])
        ty = sy(target["metrics"][primary_metric]["overall_mean"])
        draw.ellipse((tx - 10, ty - 10, tx + 10, ty + 10), outline=(190, 25, 25), width=3)
        ann_text = (
            f"tau={target['param']:.2f} (k={target['metrics']['k_sent']['overall_mean']:.1f}, "
            f"{'R' if show_ceiling else 'F2'}={target['metrics'][primary_metric]['overall_mean']:.3f})"
        )
        ax_txt = min(x1 - 210, max(x0 + 10, tx + 14))
        ay_txt = min(y1 - 26, max(y0 + 12, ty + (18 if show_ceiling else -28)))
        draw.rectangle((ax_txt - 4, ay_txt - 3, ax_txt + 206, ay_txt + 19), fill=(255, 248, 248), outline=(220, 120, 120), width=1)
        draw.text((ax_txt, ay_txt), ann_text, fill=(175, 25, 25), font=f_ann)

        # Compact legend box inside panel
        lx, ly = x1 - 280, y1 - 118 if show_ceiling else y0 + 14
        draw.rectangle((lx - 8, ly - 6, x1 - 10, ly + 108), fill=(255, 255, 255), outline=(210, 215, 224), width=1)
        cur_y = ly
        for key, (label, color, marker, is_dashed) in styles.items():
            if is_dashed:
                _draw_dashed_line(draw, (lx, cur_y + 7), (lx + 24, cur_y + 7), color, width=3, dash=6, gap=4)
            else:
                draw.line([(lx, cur_y + 7), (lx + 24, cur_y + 7)], fill=color, width=3)
            _draw_marker(draw, lx + 12, cur_y + 7, marker, color, r=4)
            draw.text((lx + 32, cur_y), f"{label}", fill=(35, 42, 54), font=f_leg)
            cur_y += 22
        draw.text((lx, cur_y + 4), f"Solid/Long-dash: {primary_metric.upper()}", fill=(75, 84, 98), font=f_leg)
        draw.text((lx, cur_y + 20), f"Short-dot: {secondary_metric.upper()}", fill=(75, 84, 98), font=f_leg)

    # Compute clean y_max for F2/F1 panel
    max_f = max(
        max(r["metrics"]["f2"]["overall_mean"], r["metrics"]["f1"]["overall_mean"])
        for key in styles
        for r in analysis["policies"][key]["grid"]
    )
    f_ymax = min(1.0, max(0.30, math.ceil((max_f + 0.08) * 10.0) / 10.0))

    draw_panel((95, 130, 805, 665), "Panel A — Recall & Precision vs. Mean Chunks Sent", "", 1.0, "recall", "precision", True)
    draw_panel((925, 130, 1635, 665), "Panel B — F2 (2x Recall) & F1 vs. Mean Chunks Sent", "", f_ymax, "f2", "f1", False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def render_score_distributions_png(analysis: dict[str, Any], subtitle: str, output_path: Path) -> None:
    """Dual-panel Gold vs. Non-Gold density histogram PNG rendered via Pillow."""
    from PIL import Image, ImageDraw

    W, H = 1680, 700
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    odraw = ImageDraw.Draw(overlay)

    f_title = _load_plot_font(24, bold=True)
    f_sub = _load_plot_font(15, bold=False)
    f_panel = _load_plot_font(18, bold=True)
    f_axis = _load_plot_font(14, bold=True)
    f_tick = _load_plot_font(13, bold=False)
    f_leg = _load_plot_font(12, bold=False)

    draw.text((40, 18), "Gold vs. Non-Gold Cross-Encoder Score Separation", fill=(20, 24, 31, 255), font=f_title)
    draw.text((40, 50), subtitle, fill=(82, 92, 108, 255), font=f_sub)

    dist = analysis["score_distributions"]
    best_f2 = analysis["policies"]["sigmoid_threshold"]["best_f2"]
    best_c = analysis["policies"]["sigmoid_threshold"]["best_constrained_recall"]

    def _histogram_density(values: list[float], vmin: float, vmax: float, bins: int) -> list[float]:
        if not values or vmax <= vmin:
            return [0.0] * bins
        counts = [0] * bins
        width = (vmax - vmin) / bins
        for v in values:
            idx = int((v - vmin) / width)
            idx = max(0, min(bins - 1, idx))
            counts[idx] += 1
        total = len(values) * width
        return [c / total for c in counts]

    def draw_hist_panel(
        box: tuple[int, int, int, int],
        panel_title: str,
        x_label: str,
        gold_vals: list[float],
        nongold_vals: list[float],
        fixed_range: tuple[float, float] | None,
        vlines: list[tuple[float, str, tuple[int, int, int]]],
    ) -> None:
        x0, y0, x1, y1 = box
        draw.text((x0, y0 - 30), panel_title, fill=(25, 30, 40, 255), font=f_panel)
        draw.rectangle(box, fill=(252, 253, 255, 255), outline=(185, 192, 204, 255), width=1)

        all_v = gold_vals + nongold_vals
        if fixed_range is not None:
            vmin, vmax = fixed_range
        else:
            vmin = math.floor(min(all_v)) if all_v else -10.0
            vmax = math.ceil(max(all_v)) if all_v else 10.0
            if vmax <= vmin:
                vmax = vmin + 1.0

        bins = 24
        d_ng = _histogram_density(nongold_vals, vmin, vmax, bins)
        d_g = _histogram_density(gold_vals, vmin, vmax, bins)
        ymax = max(max(d_ng, default=0.1), max(d_g, default=0.1)) * 1.15
        if ymax <= 0:
            ymax = 1.0

        def sx(v: float) -> float:
            return x0 + ((v - vmin) / (vmax - vmin)) * (x1 - x0)

        def sy(v: float) -> float:
            return y1 - (v / ymax) * (y1 - y0)

        for step in range(5):
            yv = ymax * step / 4.0
            py = sy(yv)
            draw.line([(x0, py), (x1, py)], fill=(230, 234, 240, 255), width=1)
            draw.text((x0 - 48, py - 8), f"{yv:.2f}", fill=(70, 78, 92, 255), font=f_tick)

        for step in range(6):
            xv = vmin + (vmax - vmin) * step / 5.0
            px = sx(xv)
            draw.line([(px, y0), (px, y1)], fill=(238, 240, 245, 255), width=1)
            draw.text((px - 14, y1 + 8), f"{xv:.2f}" if fixed_range else f"{xv:.1f}", fill=(70, 78, 92, 255), font=f_tick)

        bin_w = (x1 - x0) / bins
        for b in range(bins):
            bx0 = x0 + b * bin_w + 1
            bx1 = x0 + (b + 1) * bin_w - 1
            if d_ng[b] > 0:
                odraw.rectangle((bx0, sy(d_ng[b]), bx1, y1), fill=(76, 155, 165, 130), outline=(55, 125, 135, 180))
            if d_g[b] > 0:
                odraw.rectangle((bx0, sy(d_g[b]), bx1, y1), fill=(228, 87, 86, 155), outline=(185, 50, 50, 210))

        for val, _lbl, col in vlines:
            if vmin <= val <= vmax:
                vx = sx(val)
                _draw_dashed_line(odraw, (vx, y0), (vx, y1), (*col, 240), width=3, dash=9, gap=5)

        draw.text(((x0 + x1) / 2 - 90, y1 + 36), x_label, fill=(35, 42, 54, 255), font=f_axis)

        # Legend
        lx, ly = x1 - 260, y0 + 14
        h_leg = 54 + 20 * len(vlines)
        odraw.rectangle((lx - 8, ly - 6, x1 - 10, ly + h_leg), fill=(255, 255, 255, 235), outline=(210, 215, 224, 255), width=1)
        odraw.rectangle((lx, ly + 2, lx + 16, ly + 14), fill=(228, 87, 86, 180), outline=(185, 50, 50, 255))
        odraw.text((lx + 24, ly), f"Gold chunks (n={len(gold_vals)})", fill=(35, 42, 54, 255), font=f_leg)
        odraw.rectangle((lx, ly + 22, lx + 16, ly + 34), fill=(76, 155, 165, 150), outline=(55, 125, 135, 255))
        odraw.text((lx + 24, ly + 20), f"Non-Gold chunks (n={len(nongold_vals)})", fill=(35, 42, 54, 255), font=f_leg)
        cur_y = ly + 42
        for _val, lbl, col in vlines:
            _draw_dashed_line(odraw, (lx, cur_y + 7), (lx + 18, cur_y + 7), (*col, 255), width=3, dash=5, gap=3)
            odraw.text((lx + 24, cur_y), lbl, fill=(35, 42, 54, 255), font=f_leg)
            cur_y += 20

    logit_lines = []
    if best_f2.get("equivalent_logit") is not None:
        logit_lines.append((float(best_f2["equivalent_logit"]), f"Best F2 logit ({best_f2['equivalent_logit']:+.2f})", (185, 30, 30)))
    if best_c.get("equivalent_logit") is not None:
        logit_lines.append((float(best_c["equivalent_logit"]), f"95%-Recall logit ({best_c['equivalent_logit']:+.2f})", (52, 96, 155)))

    prob_lines = [
        (float(best_f2["param"]), f"Best F2 tau={best_f2['param']:.2f}", (185, 30, 30)),
        (float(best_c["param"]), f"95%-Recall tau={best_c['param']:.2f}", (52, 96, 155)),
    ]

    draw_hist_panel(
        (95, 130, 805, 610),
        "Panel A — Raw Cross-Encoder Logit (rerank_score)",
        "Raw Logit (rerank_score)",
        dist["_raw_gold_logits"], dist["_raw_nongold_logits"],
        fixed_range=None,
        vlines=logit_lines,
    )
    draw_hist_panel(
        (925, 130, 1635, 610),
        "Panel B — Sigmoid Probability (rerank_prob)",
        "Sigmoid Probability (rerank_prob)",
        dist["_raw_gold_probs"], dist["_raw_nongold_probs"],
        fixed_range=(0.0, 1.0),
        vlines=prob_lines,
    )

    final_img = Image.alpha_composite(img, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(output_path, format="PNG")


def render_summary_markdown(
    analysis: dict[str, Any],
    cache_meta: dict[str, Any],
    elbow_png: Path,
    dist_png: Path,
) -> str:
    lift = analysis["rerank_lift_at_10"]
    lines = [
        "# Cross-Encoder Reranker Threshold & Elbow Analysis (QC44 Verified Subset)",
        "",
        f"- **Queries scored:** {analysis['n_queries']} (`single_doc`: {analysis['task_counts']['single_doc']}, `cross_doc`: {analysis['task_counts']['cross_doc']})",
        f"- **Corpus / collection:** `{cache_meta.get('corpus_version')}` (`{cache_meta.get('collection')}`)",
        f"- **First-stage candidate pool:** `dense@{cache_meta.get('dense_k')} + bm25@{cache_meta.get('bm25_k')}` fused via `Weighted RRF(alpha={cache_meta.get('alpha')}, k={cache_meta.get('rrf_k')})` → Top-`{cache_meta.get('pool_k')}` (Recall ceiling: **{analysis['pool_recall_ceiling']:.4f}**)",
        f"- **Reranker:** `{cache_meta.get('reranker_model')}` (max_len=`{cache_meta.get('reranker_max_length')}`, `{cache_meta.get('reranker_precision')}`)",
        f"- **Guardrails:** `min_k={analysis['min_k']}`, `max_k={analysis['max_k']}`, recall floor ratio=`{analysis['recall_floor_ratio']:.2f}`",
        f"- **Reranker lift @10 (before → after):** `MRR@10`: **{lift['pre_rerank_mrr10']:.4f} → {lift['post_rerank_mrr10']:.4f}** | `nDCG@10`: **{lift['pre_rerank_ndcg10']:.4f} → {lift['post_rerank_ndcg10']:.4f}**",
        "",
        "## Plot 1 — Reranker Threshold Elbow Curve (Fixed Top-K vs. Sigmoid/Logit vs. Relative Logit-Gap)",
        "",
        f"![Reranker Threshold Elbow Curve]({elbow_png.name})",
        "",
        "## Plot 2 — Gold vs. Non-Gold Score Distributions (Raw Logit & Sigmoid)",
        "",
        f"![Gold vs Non-Gold Reranker Distributions]({dist_png.name})",
        "",
        "## Policy Comparison Summary (5-Fold Stratified Nested CV)",
        "",
        "| Policy | Best F2 Param | Nested CV F2 | Held-out Recall / Precision / Mean K | Best >=95%-Recall Param | Held-out Recall / Precision / Mean K |",
        "|---|---|---|---|---|---|",
    ]
    for key, title in (
        ("fixed_k", "Fixed Top-K"),
        ("sigmoid_threshold", "Absolute Sigmoid/Logit (`tau`)"),
        ("logit_gap", "Relative Logit-Gap (`delta`)"),
    ):
        pol = analysis["policies"][key]
        nf = pol["nested_cv_f2"]
        nc = pol["nested_cv_constrained"]
        bf = pol["best_f2"]
        bc = pol["best_constrained_recall"]
        f_lbl = f"`{bf['param']}`" + (f" (logit `{bf['equivalent_logit']}`)" if bf.get("equivalent_logit") is not None else "")
        c_lbl = f"`{bc['param']}`" + (f" (logit `{bc['equivalent_logit']}`)" if bc.get("equivalent_logit") is not None else "")
        lines.append(
            f"| {title} | {f_lbl} | **{nf['heldout_f2_mean']:.3f} ± {nf['heldout_f2_std']:.3f}** | "
            f"{nf['heldout_recall_mean']:.3f} / {nf['heldout_precision_mean']:.3f} / `{nf['heldout_k_sent_mean']:.1f}` | "
            f"{c_lbl} | {nc['heldout_recall_mean']:.3f} / {nc['heldout_precision_mean']:.3f} / `{nc['heldout_k_sent_mean']:.1f}` |"
        )

    # Detailed tables for Fixed K and Sigmoid Threshold
    lines.extend([
        "",
        "## Detailed Sweep — Fixed Top-K (After Cross-Encoder Reranking)",
        "",
        "| K | Macro P | Macro R | Micro R | Macro F1 | Macro F2 | Single R | Cross R |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in analysis["policies"]["fixed_k"]["grid"]:
        m = r["metrics"]
        lines.append(
            f"| `{r['param']}` | {m['precision']['overall_mean']:.4f} | {m['recall']['overall_mean']:.4f} | "
            f"{m['micro_recall']['overall_mean']:.4f} | {m['f1']['overall_mean']:.4f} | {m['f2']['overall_mean']:.4f} | "
            f"{r['single_doc'].get('recall', 0.0):.4f} | {r['cross_doc'].get('recall', 0.0):.4f} |"
        )

    lines.extend([
        "",
        "## Detailed Sweep — Absolute Sigmoid / Raw-Logit Threshold (`rerank_prob >= tau`)",
        "",
        "| tau | Equiv. Logit | Mean K Sent | Macro P | Macro R | Micro R | Macro F1 | Macro F2 | Single K / R | Cross K / R |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in analysis["policies"]["sigmoid_threshold"]["grid"]:
        m = r["metrics"]
        eq = "−∞" if r.get("equivalent_logit") is None else f"{r['equivalent_logit']:+.2f}"
        lines.append(
            f"| `{r['param']:.2f}` | `{eq}` | `{m['k_sent']['overall_mean']:.1f}` | "
            f"{m['precision']['overall_mean']:.4f} | {m['recall']['overall_mean']:.4f} | "
            f"{m['micro_recall']['overall_mean']:.4f} | {m['f1']['overall_mean']:.4f} | {m['f2']['overall_mean']:.4f} | "
            f"`{r['single_doc'].get('k_sent', 0.0):.1f}` / {r['single_doc'].get('recall', 0.0):.3f} | "
            f"`{r['cross_doc'].get('k_sent', 0.0):.1f}` / {r['cross_doc'].get('recall', 0.0):.3f} |"
        )

    lines.extend([
        "",
        "## Detailed Sweep — Relative Logit-Gap (`z_max - z_i <= delta`)",
        "",
        "| delta | Mean K Sent | Macro P | Macro R | Micro R | Macro F1 | Macro F2 | Single K / R | Cross K / R |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in analysis["policies"]["logit_gap"]["grid"]:
        m = r["metrics"]
        lines.append(
            f"| `{r['param']:.1f}` | `{m['k_sent']['overall_mean']:.1f}` | "
            f"{m['precision']['overall_mean']:.4f} | {m['recall']['overall_mean']:.4f} | "
            f"{m['micro_recall']['overall_mean']:.4f} | {m['f1']['overall_mean']:.4f} | {m['f2']['overall_mean']:.4f} | "
            f"`{r['single_doc'].get('k_sent', 0.0):.1f}` / {r['single_doc'].get('recall', 0.0):.3f} | "
            f"`{r['cross_doc'].get('k_sent', 0.0):.1f}` / {r['cross_doc'].get('recall', 0.0):.3f} |"
        )

    lines.extend([
        "",
        "## Interpretation & Scope Caveats",
        "",
        "- Raw logit thresholding (`z >= t`) and Sigmoid thresholding (`sigmoid(z) >= tau`) are strictly monotonic 1-to-1 equivalents; the table reports both scales side by side.",
        "- Because `n = 44` is the Verified Dev-44 tuning cohort, prefer broad plateau thresholds confirmed by nested 5-fold CV and validate any locked threshold on an untouched held-out subset before production deployment.",
        "- This script evaluates retrieval & reranker gating only; answer generation faithfulness/quality is not scored here.",
    ])
    return "\n".join(lines) + "\n"


def run_offline_analysis(
    records: list[dict[str, Any]],
    cache_payload: dict[str, Any],
    output_dir: Path,
    fixed_k_grid: list[int] = list(DEFAULT_FIXED_K_GRID),
    tau_grid: list[float] = list(DEFAULT_TAU_GRID),
    delta_grid: list[float] = list(DEFAULT_DELTA_GRID),
    min_k: int = DEFAULT_MIN_K,
    max_k: int = DEFAULT_MAX_K,
    recall_floor_ratio: float = DEFAULT_RECALL_FLOOR_RATIO,
    n_splits: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    analysis = evaluate_threshold_policies(
        records=records,
        scored_queries=cache_payload["queries"],
        fixed_k_grid=fixed_k_grid,
        tau_grid=tau_grid,
        delta_grid=delta_grid,
        min_k=min_k,
        max_k=max_k,
        recall_floor_ratio=recall_floor_ratio,
        n_splits=n_splits,
        seed=seed,
    )

    elbow_png = output_dir / "reranker_elbow_curve.png"
    dist_png = output_dir / "reranker_score_distributions.png"
    subtitle = (
        f"QC44 (n={analysis['n_queries']}, 5-fold CV) | WRRF(alpha={cache_payload.get('alpha')}, k={cache_payload.get('rrf_k')}) "
        f"-> {cache_payload.get('reranker_model')} | min_k={min_k}, max_k={max_k}"
    )
    render_elbow_curve_png(analysis, subtitle, elbow_png)
    render_score_distributions_png(analysis, subtitle, dist_png)

    # Strip bulky raw arrays before writing summary.json
    clean_analysis = dict(analysis)
    clean_analysis["score_distributions"] = {
        k: v for k, v in analysis["score_distributions"].items() if not k.startswith("_raw_")
    }
    cache_meta = {k: v for k, v in cache_payload.items() if k != "queries"}
    summary_payload = {
        "cache_metadata": cache_meta,
        "analysis": clean_analysis,
        "artifacts": {
            "elbow_curve_png": elbow_png.name,
            "score_distributions_png": dist_png.name,
        },
    }
    atomic_write_json(output_dir / "summary.json", summary_payload)
    md = render_summary_markdown(clean_analysis, cache_meta, elbow_png, dist_png)
    (output_dir / "summary.md").write_text(md, encoding="utf-8")
    return summary_payload


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("Expected at least one integer")
    return vals


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("Expected at least one float")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=Path, default=list(DEFAULT_DATASETS))
    parser.add_argument("--candidate-cache", type=Path, default=DEFAULT_CANDIDATE_CACHE)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-path", type=Path, help="Defaults to <output-dir>/reranked_candidates_qc44.json")
    parser.add_argument("--dense-k", type=int, default=DEFAULT_DENSE_K)
    parser.add_argument("--bm25-k", type=int, default=DEFAULT_BM25_K)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--rrf-k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument("--pool-k", type=int, default=DEFAULT_POOL_K)
    parser.add_argument("--reranker-model", help="Defaults to retrieval.search.RERANKER_MODEL")
    parser.add_argument("--fixed-k-grid", type=_parse_int_list, default=list(DEFAULT_FIXED_K_GRID))
    parser.add_argument("--tau-grid", type=_parse_float_list, default=list(DEFAULT_TAU_GRID))
    parser.add_argument("--delta-grid", type=_parse_float_list, default=list(DEFAULT_DELTA_GRID))
    parser.add_argument("--min-k", type=int, default=DEFAULT_MIN_K)
    parser.add_argument("--max-k", type=int, default=DEFAULT_MAX_K)
    parser.add_argument("--recall-floor-ratio", type=float, default=DEFAULT_RECALL_FLOOR_RATIO)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fetch-only", action="store_true", help="Only score & cache reranker logits")
    parser.add_argument("--analyze-only", action="store_true", help="Strictly offline CPU analysis using existing cache")
    parser.add_argument("--refresh-cache", action="store_true", help="Force rescoring candidates on GPU")
    args = parser.parse_args()

    if args.fetch_only and args.analyze_only:
        parser.error("Cannot pass both --fetch-only and --analyze-only")
    if args.min_k < 0 or args.max_k < 1 or args.min_k > args.max_k:
        parser.error("Invalid --min-k / --max-k bounds")

    cache_path = args.cache_path or (args.output_dir / DEFAULT_CACHE_NAME)
    records, skipped = load_eligible_queries(args.datasets)
    print(f"Loaded {len(records)} eligible reviewed queries (skipped {skipped}).", flush=True)
    if not records:
        raise RuntimeError("No eligible reviewed queries found in input datasets.")

    if args.analyze_only:
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Reranker cache not found at {cache_path}. Run once without --analyze-only to score candidates."
            )
        cache_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Phase 2 (offline): loaded cached reranker scores from {cache_path}.", flush=True)
    else:
        cache_payload = ensure_reranked_cache(
            dataset_paths=args.datasets,
            records=records,
            candidate_cache_path=args.candidate_cache,
            chunks_dir=args.chunks_dir,
            rerank_cache_path=cache_path,
            dense_k=args.dense_k,
            bm25_k=args.bm25_k,
            alpha=args.alpha,
            rrf_k=args.rrf_k,
            pool_k=args.pool_k,
            reranker_model=args.reranker_model,
            refresh=args.refresh_cache,
        )

    if args.fetch_only:
        print("Finished --fetch-only; exiting without analysis.", flush=True)
        return

    t0 = time.perf_counter()
    summary = run_offline_analysis(
        records=records,
        cache_payload=cache_payload,
        output_dir=args.output_dir,
        fixed_k_grid=args.fixed_k_grid,
        tau_grid=args.tau_grid,
        delta_grid=args.delta_grid,
        min_k=args.min_k,
        max_k=args.max_k,
        recall_floor_ratio=args.recall_floor_ratio,
        n_splits=args.folds,
        seed=args.seed,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sig_cv = summary["analysis"]["policies"]["sigmoid_threshold"]["nested_cv_f2"]
    lift = summary["analysis"]["rerank_lift_at_10"]
    print(
        f"Phase 2 complete in {elapsed_ms:.1f} ms. "
        f"Rerank nDCG@10: {lift['pre_rerank_ndcg10']:.3f} -> {lift['post_rerank_ndcg10']:.3f} | "
        f"Sigmoid nested CV F2: {sig_cv['heldout_f2_mean']:.3f} +/- {sig_cv['heldout_f2_std']:.3f} "
        f"(Recall={sig_cv['heldout_recall_mean']:.3f}, Mean K={sig_cv['heldout_k_sent_mean']:.1f}).",
        flush=True,
    )
    print(f"Saved plots & summary under: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
