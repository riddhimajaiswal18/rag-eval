"""Retrieve and RRF-fuse custom blind query decompositions without top-K truncation,
tracking every gold chunk's exact rank across the full candidate pool and full corpus,
and scoring head-to-head against:
  1) Previous local-2B query decomposition (`decomposed_retrieval_grobid_633_recursive_qc44_k30`)
  2) Single-query `dense@40 + bm25@20` (`rrf_tuning_qc44_grobid_633_recursive/raw_candidates_qc44.json`)

Usage (PowerShell):
  .venv\\Scripts\\python.exe -u evals/experiments/compare_custom_decompositions_qc44.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DECOMPOSITIONS = ROOT / "evals/experiments/custom_4query_decompositions_qc44.json"
DEFAULT_DATASET = (
    ROOT / "evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_input/cross_paper_qc44_grobid633.jsonl"
)
DEFAULT_PREV_DECOMP_DIR = ROOT / "evals/reports/decomposed_retrieval_grobid_633_recursive_qc44_k30"
DEFAULT_SINGLE_CACHE = ROOT / "evals/reports/rrf_tuning_qc44_grobid_633_recursive/raw_candidates_qc44.json"
DEFAULT_CHUNKS_DIR = ROOT / "preprocessing/data/chunks_grobid_633_recursive"
DEFAULT_EMBEDDING_DIR = ROOT / "preprocessing/data/embeddings/chunks_grobid_633_recursive"
DEFAULT_COLLECTION = "qwen3_grobid_633_recursive"
DEFAULT_OUTPUT_DIR = ROOT / "evals/reports/custom_4query_decomposition_comparison"

# Fetch all 2,519 chunks in qwen3_grobid_633_recursive by default so EVERY gold chunk
# gets an exact similarity score and rank (zero "missed / outside top-K" blind spots),
# while top-K retrieval slices (20/5, 40/20) are sliced cleanly offline.
DEFAULT_FETCH_DENSE_DEPTH = 3000
DEFAULT_FETCH_BM25_DEPTH = 3000
EVAL_CUTOFFS = (10, 15, 20, 30, 50)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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


def rrf_fuse_untruncated(
    weighted_lists: list[tuple[str, float, list[str]]],
    rrf_k: int = 15,
) -> list[dict[str, Any]]:
    """Weighted or unweighted RRF across any number of ranked lists with NO top-K truncation.

    Each entry in `weighted_lists` is `(source_label, weight, ordered_chunk_ids)`.
    For standard unweighted RRF (`decomposed_retrieval_pipeline.py`), pass `weight = 1.0`
    for every list and `rrf_k = 15`.
    For Weighted RRF (`alpha` for dense, `1 - alpha` for bm25), pass `weight = alpha` on
    each dense list and `weight = 1.0 - alpha` on each bm25 list.
    Returns ALL unique candidates across all input lists sorted by `(-rrf_score, first_seen)`.
    """
    scores: dict[str, float] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    first_seen: dict[str, int] = {}
    order = 0

    for label, weight, chunk_ids in weighted_lists:
        if weight <= 0.0:
            continue
        seen: set[str] = set()
        for rank, raw_cid in enumerate(chunk_ids, start=1):
            cid = str(raw_cid)
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if cid not in scores:
                scores[cid] = 0.0
                contributions[cid] = []
                first_seen[cid] = order
                order += 1
            delta = float(weight) / (rrf_k + rank)
            scores[cid] += delta
            contributions[cid].append(
                {
                    "list": label,
                    "rank": rank,
                    "weight": float(weight),
                    "rrf_contribution": delta,
                }
            )

    ordered_ids = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))
    return [
        {
            "rank": rank,
            "chunk_id": cid,
            "rrf_score": scores[cid],
            "sources": [c["list"] for c in contributions[cid]],
            "contributions": contributions[cid],
        }
        for rank, cid in enumerate(ordered_ids, start=1)
    ]


def score_ranking_full_and_cutoffs(
    ranked_rows: list[dict[str, Any]],
    gold_chunk_ids: list[str],
    cutoffs: tuple[int, ...] = EVAL_CUTOFFS,
) -> dict[str, Any]:
    """Score an un-truncated RRF ranking at fixed cutoffs AND across the entire pool (`all`),
    recording the exact 1-based rank of every gold chunk (`None` only if absent from pool).
    """
    gold_list = list(dict.fromkeys(gold_chunk_ids))
    gold_set = set(gold_list)
    n_gold = len(gold_list)
    if n_gold == 0:
        raise ValueError("gold_chunk_ids must be non-empty")

    rank_lookup = {str(row["chunk_id"]): int(row["rank"]) for row in ranked_rows}
    gold_ranks: dict[str, int | None] = {
        cid: rank_lookup.get(cid) for cid in gold_list
    }
    found_in_pool = [cid for cid, rk in gold_ranks.items() if rk is not None]
    missed_in_pool = [cid for cid, rk in gold_ranks.items() if rk is None]

    def _metrics_for_limit(limit: int | None) -> dict[str, Any]:
        prefix = ranked_rows if limit is None else ranked_rows[:limit]
        denom = len(prefix)
        hit_ranks = sorted(
            idx for idx, row in enumerate(prefix, start=1) if str(row["chunk_id"]) in gold_set
        )
        found = [str(prefix[r - 1]["chunk_id"]) for r in hit_ranks]
        recall = len(hit_ranks) / n_gold
        precision = (len(hit_ranks) / denom) if denom > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mrr = (1.0 / hit_ranks[0]) if hit_ranks else 0.0
        dcg = sum(1.0 / math.log2(r + 1) for r in hit_ranks)
        ideal_count = n_gold if limit is None else min(n_gold, limit)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_count + 1))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        return {
            "k": "all" if limit is None else limit,
            "pool_size_evaluated": denom,
            "gold_found_count": len(hit_ranks),
            "gold_total": n_gold,
            "gold_found": found,
            "gold_missed": [g for g in gold_list if g not in set(found)],
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "mrr": mrr,
            "dcg": dcg,
            "ndcg": ndcg,
            "full_gold_coverage": len(hit_ranks) == n_gold,
        }

    by_k = {f"at_{k}": _metrics_for_limit(k) for k in cutoffs}
    by_k["at_all"] = _metrics_for_limit(None)
    return {
        "pool_size": len(ranked_rows),
        "gold_chunk_ids": gold_list,
        "gold_ranks_in_pool": gold_ranks,
        "pool_gold_found": found_in_pool,
        "pool_gold_missed": missed_in_pool,
        "pool_recall": len(found_in_pool) / n_gold,
        "metrics": by_k,
    }


def build_subquery_weighted_lists(
    subquery_entries: list[dict[str, Any]],
    dense_depth: int | None,
    bm25_depth: int | None,
    alpha: float | None = None,
    original_entry: dict[str, Any] | None = None,
) -> list[tuple[str, float, list[str]]]:
    """Construct `(label, weight, chunk_ids)` lists for RRF fusion.

    - If `alpha is None`, uses unweighted RRF (`weight = 1.0` for both BM25 and Dense),
      matching `decomposed_retrieval_pipeline.py` (BM25 first, Dense second per subquery).
    - If `alpha is not None`, weights Dense by `alpha` and BM25 by `1.0 - alpha`.
    """
    w_dense = 1.0 if alpha is None else float(alpha)
    w_bm25 = 1.0 if alpha is None else float(1.0 - alpha)
    lists: list[tuple[str, float, list[str]]] = []

    if original_entry is not None:
        b_ids = [row[0] for row in (original_entry["bm25"][:bm25_depth] if bm25_depth else original_entry["bm25"])]
        d_ids = [row[0] for row in (original_entry["dense"][:dense_depth] if dense_depth else original_entry["dense"])]
        lists.append(("orig_bm25", w_bm25, b_ids))
        lists.append(("orig_dense", w_dense, d_ids))

    for idx, sq in enumerate(subquery_entries, start=1):
        b_rows = sq["bm25"][:bm25_depth] if bm25_depth is not None else sq["bm25"]
        d_rows = sq["dense"][:dense_depth] if dense_depth is not None else sq["dense"]
        lists.append((f"subquery_{idx}_bm25", w_bm25, [r[0] for r in b_rows]))
        lists.append((f"subquery_{idx}_dense", w_dense, [r[0] for r in d_rows]))
    return lists


def _encode_texts_batched(retriever: Any, texts: list[str], batch_size: int = 8) -> list[list[float]]:
    import numpy as np
    import torch

    if not texts:
        return []
    first = retriever.encode_query(texts[0])
    vectors: list[list[float]] = [first]
    rest = texts[1:]
    for start in range(0, len(rest), batch_size):
        batch = rest[start : start + batch_size]
        enc = retriever.encoder.encode_query(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
        )
        for row in np.asarray(enc, dtype=np.float32):
            vectors.append(row.tolist())
        done = 1 + min(start + len(batch), len(rest))
        print(f"  Encoded {done}/{len(texts)} query strings on CUDA...", flush=True)

    if retriever.encoder is not None:
        try:
            retriever.encoder.to("cpu")
        except Exception:
            retriever.encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Offloaded Qwen3 query encoder from CUDA to CPU.", flush=True)
    return vectors


def fetch_or_load_subquery_cache(
    decomp_items: list[dict[str, Any]],
    cache_path: Path,
    collection: str,
    chunks_dir: Path,
    embedding_dir: Path,
    dense_depth: int,
    bm25_depth: int,
    refresh: bool = False,
) -> dict[str, Any]:
    spec_hash = hashlib.sha256(
        json.dumps(decomp_items, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    if cache_path.is_file() and not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("spec_sha256") == spec_hash
                and cached.get("collection") == collection
                and int(cached.get("fetch_dense_depth", 0)) >= dense_depth
                and int(cached.get("fetch_bm25_depth", 0)) >= bm25_depth
            ):
                print(f"Reusing cached subquery retrieval lists from {cache_path}", flush=True)
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    os.environ["QDRANT_COLLECTION"] = collection
    from retrieval import qdrant_setup
    from retrieval.search import QWEN_MODEL, Retriever

    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache(chunks_dir, embedding_dir)
    corpus_ver = qdrant_setup.corpus_version(chunks, metadata)
    total_corpus_chunks = len(chunks)
    eff_dense_depth = max(dense_depth, total_corpus_chunks)
    eff_bm25_depth = max(bm25_depth, total_corpus_chunks)

    print(
        f"Connecting to Qdrant collection={collection!r} "
        f"(corpus_version={corpus_ver[:12]}..., {total_corpus_chunks} chunks; "
        f"fetching dense@{eff_dense_depth} + bm25@{eff_bm25_depth} so all gold chunks are ranked)...",
        flush=True,
    )
    retriever = Retriever(collection, corpus_ver)
    info = retriever.client.get_collection(collection)
    print(f"Qdrant preflight passed (points_count={info.points_count}).", flush=True)

    # Flatten unique texts (original queries + all subqueries) for a single batched GPU pass
    unique_texts: list[str] = []
    seen_texts: set[str] = set()
    for item in decomp_items:
        for t in [item["query"], *item["subqueries"]]:
            if t not in seen_texts:
                seen_texts.add(t)
                unique_texts.append(t)

    print(f"Batch-encoding {len(unique_texts)} total strings (4 originals + 12 subqueries) with {QWEN_MODEL}...", flush=True)
    vecs = _encode_texts_batched(retriever, unique_texts, batch_size=8)
    vec_by_text = dict(zip(unique_texts, vecs))

    q_filter = retriever._filter(document_id=None)

    def _query_one_text(text: str) -> dict[str, Any]:
        dense_resp = retriever.client.query_points(
            collection_name=collection,
            query=vec_by_text[text],
            using="dense",
            query_filter=q_filter,
            limit=eff_dense_depth,
            with_payload=["chunk_id"],
        )
        dense_rows = dedupe_scored_rows(
            [[str((p.payload or {}).get("chunk_id", "")), float(p.score)] for p in dense_resp.points]
        )
        # Lightweight payload text search for BM25
        bm25_resp = retriever._query_text_api(
            {
                "query": {"text": text},
                "using": "text",
                "filter": retriever._filter_json(document_id=None),
                "limit": eff_bm25_depth,
                "with_payload": ["chunk_id"],
            }
        )
        bm25_rows = dedupe_scored_rows(
            [[str(h.get("chunk_id", "")), float(h.get("score", 0.0))] for h in bm25_resp]
        )
        return {"text": text, "dense": dense_rows, "bm25": bm25_rows}

    queries_payload: dict[str, Any] = {}
    for item in decomp_items:
        qid = item["query_id"]
        print(f"Fetching full-corpus Dense + BM25 rankings for {qid} (original + {len(item['subqueries'])} subqueries)...", flush=True)
        orig_res = _query_one_text(item["query"])
        sq_results = []
        for idx, sq_text in enumerate(item["subqueries"], start=1):
            res = _query_one_text(sq_text)
            print(
                f"  {qid} subquery {idx}: dense={len(res['dense'])} chunks, bm25={len(res['bm25'])} matching chunks",
                flush=True,
            )
            sq_results.append(res)
        queries_payload[qid] = {
            "query_id": qid,
            "query": item["query"],
            "original": orig_res,
            "subqueries": sq_results,
        }

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "spec_sha256": spec_hash,
        "collection": collection,
        "corpus_version": corpus_ver,
        "total_corpus_chunks": total_corpus_chunks,
        "embedding_model": QWEN_MODEL,
        "fetch_dense_depth": eff_dense_depth,
        "fetch_bm25_depth": eff_bm25_depth,
        "queries": queries_payload,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved raw full-corpus subquery cache to {cache_path}", flush=True)
    return payload


def load_prev_decomp_entry(prev_dir: Path, query_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    path = prev_dir / f"{query_id}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    sq_entries = []
    sq_texts = []
    for sq in raw["subqueries"]:
        sq_texts.append(str(sq.get("retrieval_query") or sq.get("subquery")))
        d_rows = dedupe_scored_rows(
            [[str(r.get("chunk_id", "")), float(r.get("score", 0.0))] for r in sq["retrieval_lists"]["dense"]]
        )
        b_rows = dedupe_scored_rows(
            [[str(r.get("chunk_id", "")), float(r.get("score", 0.0))] for r in sq["retrieval_lists"]["bm25"]]
        )
        sq_entries.append({"text": sq_texts[-1], "dense": d_rows, "bm25": b_rows})
    return sq_entries, sq_texts


def macro_average(per_query_evals: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(per_query_evals)
    keys = ("at_10", "at_15", "at_20", "at_30", "at_50", "at_all")
    agg: dict[str, Any] = {
        "mean_pool_size": sum(x["pool_size"] for x in per_query_evals) / n,
        "macro_pool_recall": sum(x["pool_recall"] for x in per_query_evals) / n,
        "micro_gold_found_in_pool": sum(len(x["pool_gold_found"]) for x in per_query_evals),
        "micro_gold_total": sum(len(x["gold_chunk_ids"]) for x in per_query_evals),
        "metrics": {},
    }
    for k_key in keys:
        agg["metrics"][k_key] = {
            metric: sum(x["metrics"][k_key][metric] for x in per_query_evals) / n
            for metric in ("recall", "precision", "f1", "mrr", "dcg", "ndcg")
        }
        agg["metrics"][k_key]["micro_gold_found"] = sum(
            x["metrics"][k_key]["gold_found_count"] for x in per_query_evals
        )
    return agg


def render_markdown_report(
    method_order: list[tuple[str, str]],
    macro_by_method: dict[str, dict[str, Any]],
    per_query_reports: list[dict[str, Any]],
    corpus_version: str,
    collection: str,
) -> str:
    lines = [
        "# Custom 4-Query Blind Decomposition vs. Previous 2B Decomposition & Single-Query 40/20",
        "",
        f"- **Collection:** `{collection}` (`corpus_version = {corpus_version}`)",
        "- **Queries (`n = 4`, `12` total gold chunks):** `cross_006` (2 gold), `cross_025` (3 gold), `cross_008` (4 gold), `cross_011` (3 gold)",
        "- **Un-truncated RRF:** Every method fuses **all** pooled candidates (`limit = None`, no top-K truncation during RRF) and also includes a **full-corpus (`all 2,519 chunks`)** mode so **12 / 12 (`100%`)** of gold chunks have an exact rank.",
        "",
        "## 1. Macro Summary Across the 4 Queries (`12` Gold Chunks Total)",
        "",
        "| Method | Mean Pool | Pool Gold (`micro`) | Pool R | R@15 | R@30 | R@50 | MRR@10 | MRR@30 | MRR@All | nDCG@10 | nDCG@30 | nDCG@All |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_key, m_label in method_order:
        m = macro_by_method[m_key]
        mt = m["metrics"]
        lines.append(
            f"| {m_label} | {m['mean_pool_size']:.1f} | "
            f"`{m['micro_gold_found_in_pool']}/{m['micro_gold_total']}` | "
            f"{m['macro_pool_recall']:.3f} | "
            f"{mt['at_15']['recall']:.3f} | "
            f"**{mt['at_30']['recall']:.3f}** | "
            f"{mt['at_50']['recall']:.3f} | "
            f"{mt['at_10']['mrr']:.3f} | "
            f"{mt['at_30']['mrr']:.3f} | "
            f"{mt['at_all']['mrr']:.3f} | "
            f"{mt['at_10']['ndcg']:.3f} | "
            f"**{mt['at_30']['ndcg']:.3f}** | "
            f"{mt['at_all']['ndcg']:.3f} |"
        )

    lines.extend(["", "## 2. Per-Query & Every-Gold-Chunk Exact RRF Ranks", ""])

    short_cols = [
        ("prev_decomp_20_5_rrf15", "Prev 2B (20/5, RRF15)"),
        ("new_decomp_20_5_rrf15", "New LLM (20/5, RRF15)"),
        ("new_decomp_20_5_wrrf_065_30", "New LLM (20/5, wRRF .65/30)"),
        ("new_decomp_40_20_wrrf_065_30", "New LLM (40/20, wRRF .65/30)"),
        ("new_plus_orig_40_20_wrrf_065_30", "New+Orig (40/20, wRRF .65/30)"),
        ("new_decomp_full_corpus_wrrf_065_30", "New Full-2519 (wRRF .65/30)"),
        ("single_40_20_wrrf_065_30", "Single 40/20 (wRRF .65/30)"),
    ]

    for qrep in per_query_reports:
        qid = qrep["query_id"]
        lines.append(f"### `{qid}` — {qrep['label']}")
        lines.append(f"- **Original Query:** {qrep['query']}")
        lines.append("- **Previous 2B Subqueries:**")
        for idx, sq in enumerate(qrep["prev_subqueries"], 1):
            lines.append(f"  {idx}. {sq}")
        lines.append("- **New Blind-LLM Subqueries:**")
        for idx, sq in enumerate(qrep["new_subqueries"], 1):
            lines.append(f"  {idx}. {sq}")
        lines.append("")

        # Per-subquery full-corpus individual Dense / BM25 ranks for every gold chunk!
        lines.append("**Per-Subquery Raw Full-Corpus Ranks (Dense rank / BM25 rank out of 2,519 chunks):**")
        lines.append("")
        lines.append("| Gold Chunk ID | Orig Q (`D / B`) | New SQ1 (`D / B`) | New SQ2 (`D / B`) | New SQ3 (`D / B`) |")
        lines.append("| --- | :---: | :---: | :---: | :---: |")
        for gcid in qrep["gold_chunk_ids"]:
            raw_rk = qrep["per_subquery_full_ranks"][gcid]
            cells = []
            for key in ("original", "subquery_1", "subquery_2", "subquery_3"):
                d_rk = raw_rk[key]["dense_rank"]
                b_rk = raw_rk[key]["bm25_rank"]
                d_s = f"#{d_rk}" if d_rk is not None else "—"
                b_s = f"#{b_rk}" if b_rk is not None else "0-match"
                cells.append(f"`{d_s} / {b_s}`")
            lines.append(f"| `{gcid}` | " + " | ".join(cells) + " |")
        lines.append("")

        # Exact RRF rank table across methods
        header = "| Gold Chunk ID | " + " | ".join(lbl for _, lbl in short_cols) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in short_cols) + " |"
        lines.append("**Fused RRF Rank of Every Gold Chunk (Un-truncated Pool):**")
        lines.append("")
        lines.append(header)
        lines.append(sep)
        for gcid in qrep["gold_chunk_ids"]:
            row_cells = []
            for m_key, _ in short_cols:
                ev = qrep["evaluations"][m_key]
                rk = ev["gold_ranks_in_pool"][gcid]
                pool_n = ev["pool_size"]
                row_cells.append(f"**#{rk}** *(/{pool_n})*" if rk is not None else f"miss *(/{pool_n})*")
            lines.append(f"| `{gcid}` | " + " | ".join(row_cells) + " |")

        # Per-query R@30 / MRR@30 / nDCG@30 row
        r30_cells = [
            f"`R@30={qrep['evaluations'][mk]['metrics']['at_30']['recall']:.2f}` (`nDCG={qrep['evaluations'][mk]['metrics']['at_30']['ndcg']:.2f}`)"
            for mk, _ in short_cols
        ]
        lines.append("| **Query `R@30` (`nDCG@30`)** | " + " | ".join(r30_cells) + " |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decompositions-json", type=Path, default=DEFAULT_DECOMPOSITIONS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prev-decomp-dir", type=Path, default=DEFAULT_PREV_DECOMP_DIR)
    parser.add_argument("--single-query-cache", type=Path, default=DEFAULT_SINGLE_CACHE)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fetch-dense-depth", type=int, default=DEFAULT_FETCH_DENSE_DEPTH)
    parser.add_argument("--fetch-bm25-depth", type=int, default=DEFAULT_FETCH_BM25_DEPTH)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    spec = json.loads(args.decompositions_json.read_text(encoding="utf-8"))
    decomp_items: list[dict[str, Any]] = spec["queries"]
    gold_records = {row["query_id"]: row for row in read_jsonl(args.dataset)}
    single_cache_all = (
        json.loads(args.single_query_cache.read_text(encoding="utf-8")).get("queries", {})
        if args.single_query_cache.is_file()
        else {}
    )

    for item in decomp_items:
        qid = item["query_id"]
        if qid not in gold_records:
            raise KeyError(f"Query {qid!r} not found in {args.dataset}")
        if gold_records[qid]["query"].strip() != item["query"].strip():
            raise ValueError(f"Query text mismatch for {qid!r} vs {args.dataset.name}")

    cache_path = args.output_dir / "raw_subquery_full_rankings.json"
    fetched = fetch_or_load_subquery_cache(
        decomp_items=decomp_items,
        cache_path=cache_path,
        collection=args.collection,
        chunks_dir=args.chunks_dir,
        embedding_dir=args.embedding_dir,
        dense_depth=args.fetch_dense_depth,
        bm25_depth=args.fetch_bm25_depth,
        refresh=args.refresh_cache,
    )

    method_order: list[tuple[str, str]] = [
        ("prev_decomp_20_5_rrf15", "1. Prev 2B Decomp (`20/5`, unwt `RRF k=15`)"),
        ("new_decomp_20_5_rrf15", "2. New LLM Decomp (`20/5`, unwt `RRF k=15` — 1:1 match)"),
        ("new_decomp_20_5_wrrf_065_30", "3. New LLM Decomp (`20/5`, `wRRF α=0.65, k=30`)"),
        ("new_decomp_20_5_wrrf_090_60", "4. New LLM Decomp (`20/5`, `wRRF α=0.90, k=60`)"),
        ("new_decomp_40_20_rrf15", "5. New LLM Decomp (`40/20`, unwt `RRF k=15`)"),
        ("new_decomp_40_20_wrrf_065_30", "6. New LLM Decomp (`40/20`, `wRRF α=0.65, k=30`)"),
        ("new_plus_orig_40_20_wrrf_065_30", "7. New LLM + Orig Query (`40/20`, `wRRF α=0.65, k=30`)"),
        ("new_decomp_full_corpus_rrf15", "8. New LLM Full-Corpus (`all 2519`, unwt `RRF k=15`)"),
        ("new_decomp_full_corpus_wrrf_065_30", "9. New LLM Full-Corpus (`all 2519`, `wRRF α=0.65, k=30`)"),
        ("single_40_20_rrf15", "10. Single-Query Orig (`40/20`, unwt `RRF k=15`)"),
        ("single_40_20_wrrf_065_30", "11. Single-Query Orig (`40/20`, `wRRF α=0.65, k=30`)"),
    ]

    evals_by_method: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in method_order}
    per_query_reports: list[dict[str, Any]] = []

    for item in decomp_items:
        qid = item["query_id"]
        gold_ids: list[str] = gold_records[qid]["gold_chunk_ids"]
        q_fetched = fetched["queries"][qid]
        new_sq_entries = q_fetched["subqueries"]
        orig_full_entry = q_fetched["original"]

        # Use saved raw_candidates_qc44.json for single-query 40/20 baseline if present, else freshly fetched original
        single_entry = single_cache_all.get(qid, orig_full_entry)
        prev_sq_entries, prev_sq_texts = load_prev_decomp_entry(args.prev_decomp_dir, qid)

        # Record exact per-subquery full-corpus rank for every gold chunk
        per_sq_full_ranks: dict[str, dict[str, dict[str, int | None]]] = {}
        for gcid in gold_ids:
            per_sq_full_ranks[gcid] = {}
            for key_name, entry in [
                ("original", orig_full_entry),
                *[(f"subquery_{i}", sq) for i, sq in enumerate(new_sq_entries, 1)],
            ]:
                d_map = {r[0]: idx for idx, r in enumerate(entry["dense"], 1)}
                b_map = {r[0]: idx for idx, r in enumerate(entry["bm25"], 1)}
                per_sq_full_ranks[gcid][key_name] = {
                    "dense_rank": d_map.get(gcid),
                    "bm25_rank": b_map.get(gcid),
                }

        configs: dict[str, list[dict[str, Any]]] = {
            "prev_decomp_20_5_rrf15": rrf_fuse_untruncated(
                build_subquery_weighted_lists(prev_sq_entries, dense_depth=20, bm25_depth=5, alpha=None),
                rrf_k=15,
            ),
            "new_decomp_20_5_rrf15": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=20, bm25_depth=5, alpha=None),
                rrf_k=15,
            ),
            "new_decomp_20_5_wrrf_065_30": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=20, bm25_depth=5, alpha=0.65),
                rrf_k=30,
            ),
            "new_decomp_20_5_wrrf_090_60": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=20, bm25_depth=5, alpha=0.90),
                rrf_k=60,
            ),
            "new_decomp_40_20_rrf15": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=40, bm25_depth=20, alpha=None),
                rrf_k=15,
            ),
            "new_decomp_40_20_wrrf_065_30": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=40, bm25_depth=20, alpha=0.65),
                rrf_k=30,
            ),
            "new_plus_orig_40_20_wrrf_065_30": rrf_fuse_untruncated(
                build_subquery_weighted_lists(
                    new_sq_entries,
                    dense_depth=40,
                    bm25_depth=20,
                    alpha=0.65,
                    original_entry=orig_full_entry,
                ),
                rrf_k=30,
            ),
            "new_decomp_full_corpus_rrf15": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=None, bm25_depth=None, alpha=None),
                rrf_k=15,
            ),
            "new_decomp_full_corpus_wrrf_065_30": rrf_fuse_untruncated(
                build_subquery_weighted_lists(new_sq_entries, dense_depth=None, bm25_depth=None, alpha=0.65),
                rrf_k=30,
            ),
            "single_40_20_rrf15": rrf_fuse_untruncated(
                [
                    ("orig_dense", 1.0, [r[0] for r in single_entry["dense"][:40]]),
                    ("orig_bm25", 1.0, [r[0] for r in single_entry["bm25"][:20]]),
                ],
                rrf_k=15,
            ),
            "single_40_20_wrrf_065_30": rrf_fuse_untruncated(
                [
                    ("orig_dense", 0.65, [r[0] for r in single_entry["dense"][:40]]),
                    ("orig_bm25", 0.35, [r[0] for r in single_entry["bm25"][:20]]),
                ],
                rrf_k=30,
            ),
        }

        q_evals: dict[str, Any] = {}
        for m_key, _ in method_order:
            scored = score_ranking_full_and_cutoffs(configs[m_key], gold_ids)
            q_evals[m_key] = scored
            evals_by_method[m_key].append(scored)

        q_report = {
            "query_id": qid,
            "label": item.get("label", qid),
            "query": item["query"],
            "gold_chunk_ids": gold_ids,
            "prev_subqueries": prev_sq_texts,
            "new_subqueries": item["subqueries"],
            "per_subquery_full_ranks": per_sq_full_ranks,
            "evaluations": q_evals,
        }
        per_query_reports.append(q_report)
        (args.output_dir / f"{qid}_comparison.json").write_text(
            json.dumps(q_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    macro_by_method = {
        m_key: macro_average(evals_by_method[m_key]) for m_key, _ in method_order
    }
    summary_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "collection": fetched["collection"],
        "corpus_version": fetched["corpus_version"],
        "total_corpus_chunks": fetched["total_corpus_chunks"],
        "query_ids": [item["query_id"] for item in decomp_items],
        "macro_summary": macro_by_method,
        "per_query": per_query_reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = args.output_dir / "summary.json"
    summary_md_path = args.output_dir / "summary.md"
    summary_json_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(
        method_order=method_order,
        macro_by_method=macro_by_method,
        per_query_reports=per_query_reports,
        corpus_version=fetched["corpus_version"],
        collection=fetched["collection"],
    )
    summary_md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"Saved JSON report: {summary_json_path}", flush=True)
    print(f"Saved Markdown report: {summary_md_path}", flush=True)


if __name__ == "__main__":
    main()
