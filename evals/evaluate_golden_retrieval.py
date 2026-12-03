"""Evaluate paper-level retrieval against the draft golden JSONL datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval import qdrant_setup
from retrieval.search import (
    COLBERT_COLLECTION_SUFFIX,
    COLBERT_MODEL,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL,
    RERANKER_PRECISION,
    Retriever,
)

CHECKPOINT_REPLACE_ATTEMPTS = 5
CHECKPOINT_REPLACE_BASE_DELAY_SECONDS = 0.25


def replace_checkpoint_with_retry(source: Path, destination: Path) -> bool:
    """Retry transient Windows file locks with exponential backoff."""
    for attempt in range(1, CHECKPOINT_REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, destination)
            return True
        except PermissionError:
            if attempt == CHECKPOINT_REPLACE_ATTEMPTS:
                return False
            delay = CHECKPOINT_REPLACE_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            print(
                f"Checkpoint destination is temporarily locked; retrying "
                f"({attempt}/{CHECKPOINT_REPLACE_ATTEMPTS - 1}) in {delay:.2f}s...",
                flush=True,
            )
            time.sleep(delay)
    return False


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def paper_id(value: Any) -> str:
    result = str(value)
    return result.removeprefix("arxiv:")


def score_record(record: dict[str, Any], hits: list[dict[str, Any]], k: int) -> dict[str, Any]:
    relevant = {
        paper_id(item)
        for item in record.get("gold_paper_ids", record.get("relevant_doc_ids", []))
    }
    top_hits = hits[:k]
    retrieved_chunk_ids = [str(item.get("chunk_id", "")) for item in top_hits]
    retrieved_ids = list(dict.fromkeys(
        paper_id(item.get("document_id", "")) for item in top_hits
    ))
    if record.get("answerability") == "unanswerable":
        return {
            "query_id": record.get("query_id"),
            "answerability": "unanswerable",
            "retrieved_anything_at_k": bool(top_hits),
            "retrieved_paper_ids": retrieved_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
        }
    true_positives = len(set(retrieved_ids) & relevant)
    precision = true_positives / k
    recall = len(set(retrieved_ids) & relevant) / len(relevant) if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    required_sets = record.get("required_doc_sets", [])
    required_set_covered = any(
        {paper_id(item) for item in required} <= set(retrieved_ids)
        for required in required_sets
    ) if required_sets else None
    result = {
        "query_id": record.get("query_id"),
        "answerability": record.get("answerability", "answerable"),
        "challenge_tags": record.get("challenge_tags", []),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "required_doc_set_covered": required_set_covered,
        "retrieved_paper_ids": retrieved_ids,
        "retrieved_chunk_ids": retrieved_chunk_ids,
    }
    gold_chunks = record.get("gold_chunk_ids")
    annotation_status = record.get("gold_chunk_annotation_status")
    if (
        isinstance(gold_chunks, list)
        and gold_chunks
        and annotation_status == "reviewed"
    ):
        gold_chunk_set = set(map(str, gold_chunks))
        retrieved_chunk_set = {chunk_id for chunk_id in retrieved_chunk_ids if chunk_id}
        chunk_true_positives = len(gold_chunk_set & retrieved_chunk_set)
        # Precision uses the number of distinct chunks actually returned. This
        # avoids penalizing short result lists as though they contained k items.
        chunk_precision = (
            chunk_true_positives / len(retrieved_chunk_set)
            if retrieved_chunk_set
            else 0.0
        )
        chunk_recall = chunk_true_positives / len(gold_chunk_set)
        chunk_f1 = (
            2 * chunk_precision * chunk_recall / (chunk_precision + chunk_recall)
            if chunk_precision + chunk_recall
            else 0.0
        )
        result.update({
            "chunk_precision_at_k": chunk_precision,
            "chunk_recall_at_k": chunk_recall,
            "chunk_f1_at_k": chunk_f1,
        })
    return result


def summarize(
    path: Path,
    results: list[dict[str, Any]],
    mode: str,
    k: int,
    candidate_limit: int | None,
    dense_candidate_limit: int | None,
    bm25_candidate_limit: int | None,
    unique_documents: bool,
    reranker_model: str,
    reranker_max_length: int | None,
    reranker_batch_size: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "dataset": path.name,
        "queries": len(results),
        "k": k,
        "mode": mode,
        "candidate_limit": candidate_limit if candidate_limit is not None else k,
        "dense_candidate_limit": dense_candidate_limit,
        "bm25_candidate_limit": bm25_candidate_limit,
        "unique_documents": unique_documents,
        "reranker": {
            "model": reranker_model,
            "max_pair_tokens": reranker_max_length,
            "batch_size": reranker_batch_size,
            "precision": RERANKER_PRECISION,
        },
    }
    scored = [row for row in results if "precision_at_k" in row]
    summary["answerable_queries_scored"] = len(scored)
    summary["unanswerable_queries"] = len(results) - len(scored)
    for metric in ("precision_at_k", "recall_at_k", "f1_at_k"):
        summary[metric] = sum(row[metric] for row in scored) / len(scored) if scored else 0.0
    chunk_scored = [row for row in results if "chunk_precision_at_k" in row]
    summary["chunk_annotated_queries_scored"] = len(chunk_scored)
    for metric in ("chunk_precision_at_k", "chunk_recall_at_k", "chunk_f1_at_k"):
        if chunk_scored:
            summary[metric] = sum(row[metric] for row in chunk_scored) / len(chunk_scored)
    coverage = [row["required_doc_set_covered"] for row in scored if row["required_doc_set_covered"] is not None]
    if coverage:
        summary["required_doc_set_coverage"] = sum(coverage) / len(coverage)
    unanswerable = [row for row in results if row.get("answerability") == "unanswerable"]
    if unanswerable:
        summary["unanswerable_retrieval_rate"] = sum(row["retrieved_anything_at_k"] for row in unanswerable) / len(unanswerable)
    summary["per_query"] = results
    return summary


def save_checkpoint(path: Path, signature: dict[str, Any], completed: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    rendered = json.dumps({"signature": signature, "completed": completed}, ensure_ascii=False)
    temporary_path.write_text(rendered, encoding="utf-8")
    if replace_checkpoint_with_retry(temporary_path, path):
        print(f"Checkpoint saved: {path}", flush=True)
    else:
        snapshot = path.with_name(f"{path.name}.snapshot-{len(completed)}-{time.time_ns()}.json")
        snapshot.write_text(rendered, encoding="utf-8")
        print(
            f"Checkpoint replacement failed after retries; saved fallback snapshot: {snapshot}",
            flush=True,
        )
    prune_checkpoint_snapshots(path)


def prune_checkpoint_snapshots(path: Path, keep: int = 2) -> None:
    snapshots = sorted(
        path.parent.glob(path.name + ".snapshot-*.json"),
        key=lambda candidate: candidate.stat().st_mtime_ns,
        reverse=True,
    )
    for stale in snapshots[keep:]:
        try:
            stale.unlink()
        except OSError:
            pass


def dataset_signature(
    paths: list[Path],
    mode: str,
    k: int,
    candidate_limit: int | None,
    dense_candidate_limit: int | None,
    bm25_candidate_limit: int | None,
    unique_documents: bool,
    version: str,
    collection: str,
    reranker_model: str,
    reranker_max_length: int | None,
    reranker_batch_size: int,
) -> dict[str, Any]:
    sources = []
    for path in paths:
        content = path.read_bytes()
        sources.append({
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(content).hexdigest(),
        })
    return {
        # Bump when score semantics change so checkpoints don't preserve old scores.
        "metrics_version": 2,
        "datasets": sources,
        "mode": mode,
        "k": k,
        "candidate_limit": candidate_limit,
        "dense_candidate_limit": dense_candidate_limit,
        "bm25_candidate_limit": bm25_candidate_limit,
        "unique_documents": unique_documents,
        "version": version,
        "collection": f"{collection}{COLBERT_COLLECTION_SUFFIX}" if mode == "colbert" else collection,
        "retrieval_model": COLBERT_MODEL if mode == "colbert" else None,
        "reranker_model": reranker_model,
        "reranker_max_length": reranker_max_length,
        "reranker_batch_size": reranker_batch_size,
        "reranker_precision": RERANKER_PRECISION,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path, help="Golden JSONL dataset paths")
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid", "colbert"), default="hybrid")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, help="Number of chunks to retrieve and rerank before returning K results")
    parser.add_argument("--dense-candidate-limit", type=int, help="Hybrid dense prefetch depth")
    parser.add_argument("--bm25-candidate-limit", type=int, help="Hybrid BM25 prefetch depth")
    parser.add_argument("--reranker-model", default=RERANKER_MODEL, help="Cross-encoder model ID")
    parser.add_argument(
        "--reranker-max-length", type=int, default=RERANKER_MAX_LENGTH,
        help="Maximum joint query/document tokens; longer inputs are truncated",
    )
    parser.add_argument(
        "--reranker-batch-size", type=int, default=RERANKER_BATCH_SIZE,
        help="Cross-encoder inference batch size; reduce for longer inputs or limited GPU memory",
    )
    parser.add_argument(
        "--unique-documents",
        action="store_true",
        default=False,
        help="Return at most one top-ranked chunk per paper (disabled by default)",
    )
    parser.add_argument("--version", help="Corpus version; inferred from the local chunk cache by default")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--no-resume", action="store_true", help="Ignore and replace any existing checkpoint")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.reranker_max_length < 1:
        parser.error("--reranker-max-length must be positive")
    if args.reranker_batch_size < 1:
        parser.error("--reranker-batch-size must be positive")
    if args.candidate_limit is not None and args.candidate_limit < args.k:
        parser.error("--candidate-limit must be at least --k")
    for name in ("dense_candidate_limit", "bm25_candidate_limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.mode != "hybrid" and (
        args.dense_candidate_limit is not None or args.bm25_candidate_limit is not None
    ):
        parser.error("dense and BM25 candidate limits apply only with --mode hybrid")

    version = args.version
    if not version:
        chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
        version = qdrant_setup.corpus_version(chunks, metadata)
    if not version:
        raise RuntimeError("Could not determine corpus version; pass --version explicitly")

    collection = qdrant_setup.collection_name_for()
    checkpoint_path = (
        args.output.with_name(args.output.name + ".checkpoint.json")
        if args.output
        else ROOT / "evals" / "reports" / "golden_retrieval.checkpoint.json"
    )
    signature = dataset_signature(
        args.datasets,
        args.mode,
        args.k,
        args.candidate_limit,
        args.dense_candidate_limit,
        args.bm25_candidate_limit,
        args.unique_documents,
        version,
        collection,
        args.reranker_model,
        args.reranker_max_length,
        args.reranker_batch_size,
    )
    completed: dict[str, dict[str, Any]] = {}
    if not args.no_resume:
        candidates = [checkpoint_path, checkpoint_path.with_name(checkpoint_path.name + ".tmp")]
        candidates.extend(checkpoint_path.parent.glob(checkpoint_path.name + ".recovery-*.json"))
        candidates.extend(checkpoint_path.parent.glob(checkpoint_path.name + ".snapshot-*.json"))
        compatible: list[tuple[int, int, Path, dict[str, Any]]] = []
        mismatched = False
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                saved = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if saved.get("signature") == signature:
                saved_completed = saved.get("completed", {})
                compatible.append((len(saved_completed), candidate.stat().st_mtime_ns, candidate, saved_completed))
            else:
                mismatched = True
        if compatible:
            count, _modified, source, completed = max(compatible, key=lambda item: (item[0], item[1]))
            print(f"Resuming from {source} ({count} completed queries).")
        elif mismatched:
            print("Existing checkpoint does not match these datasets/settings; starting a fresh evaluation.")
    else:
        checkpoint_path.unlink(missing_ok=True)
        checkpoint_path.with_name(checkpoint_path.name + ".tmp").unlink(missing_ok=True)
        for recovery in checkpoint_path.parent.glob(checkpoint_path.name + ".recovery-*.json"):
            recovery.unlink(missing_ok=True)
        for snapshot in checkpoint_path.parent.glob(checkpoint_path.name + ".snapshot-*.json"):
            snapshot.unlink(missing_ok=True)

    pending = [
        (path, record)
        for path in args.datasets
        for record in read_jsonl(path)
        if f"{path.resolve()}::{record.get('query_id')}" not in completed
    ]
    total_queries = len(completed) + len(pending)
    retriever = Retriever(collection, version) if pending else None
    print(
        f"Starting {args.mode} retrieval for {len(pending)} remaining queries "
        f"(K={args.k}, candidate limit={args.candidate_limit or args.k}, "
        f"dense={args.dense_candidate_limit}, BM25={args.bm25_candidate_limit}).",
        flush=True,
    )
    try:
        for completed_index, (path, record) in enumerate(pending, start=1):
            key = f"{path.resolve()}::{record.get('query_id')}"
            hits = retriever.search(
                record["query"],
                mode=args.mode,
                limit=args.k,
                candidate_limit=args.candidate_limit,
                unique_documents=args.unique_documents,
                dense_candidate_limit=args.dense_candidate_limit,
                bm25_candidate_limit=args.bm25_candidate_limit,
                reranker_model=args.reranker_model,
                reranker_max_length=args.reranker_max_length,
                reranker_batch_size=args.reranker_batch_size,
            )
            completed[key] = score_record(record, hits, args.k)
            save_checkpoint(checkpoint_path, signature, completed)
            if completed_index == 1 or completed_index % 10 == 0 or completed_index == len(pending):
                print(
                    f"Retrieval progress: {len(completed)}/{total_queries} queries complete; "
                    f"checkpoint saved to {checkpoint_path}.",
                    flush=True,
                )
    except KeyboardInterrupt:
        save_checkpoint(checkpoint_path, signature, completed)
        print(f"Evaluation paused. Saved {len(completed)} completed queries to {checkpoint_path}; rerun the same command to resume.")
        raise SystemExit(130)

    report = []
    for path in args.datasets:
        records = read_jsonl(path)
        results = [completed[f"{path.resolve()}::{record.get('query_id')}"] for record in records]
        report.append(summarize(
            path,
            results,
            args.mode,
            args.k,
            args.candidate_limit,
            args.dense_candidate_limit,
            args.bm25_candidate_limit,
            args.unique_documents,
            args.reranker_model,
            args.reranker_max_length,
            args.reranker_batch_size,
        ))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    checkpoint_path.unlink(missing_ok=True)
    checkpoint_path.with_name(checkpoint_path.name + ".tmp").unlink(missing_ok=True)
    for recovery in checkpoint_path.parent.glob(checkpoint_path.name + ".recovery-*.json"):
        try:
            recovery.unlink(missing_ok=True)
        except PermissionError:
            pass
    for snapshot in checkpoint_path.parent.glob(checkpoint_path.name + ".snapshot-*.json"):
        try:
            snapshot.unlink(missing_ok=True)
        except PermissionError:
            pass


if __name__ == "__main__":
    main()
