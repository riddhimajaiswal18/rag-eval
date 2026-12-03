"""Compare three hybrid-text candidate budgets with fixed ColPali top-K retrieval."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval import qdrant_setup
from retrieval.multimodal_rag import _release_text_models, _release_visual_model, _rrf
from retrieval.search import (
    QWEN_MODEL,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL,
    RERANKER_PRECISION,
    Retriever,
)
from retrieval.visual_search import VisualRetriever

CONFIGS = {
    # Keep dense K=5 while varying BM25 candidate depth.
    "hybrid_bm25_20_dense_5": {"fused": 25, "dense": 5, "bm25": 20},
    "hybrid_bm25_5_dense_5": {"fused": 10, "dense": 5, "bm25": 5},
    # Keep BM25 K=5 while varying dense candidate depth.
    "hybrid_dense_10_bm25_5": {"fused": 15, "dense": 10, "bm25": 5},
}

CHECKPOINT_REPLACE_ATTEMPTS = 5
CHECKPOINT_REPLACE_BASE_DELAY_SECONDS = 0.25


def replace_with_retry(source: Path, destination: Path, *, label: str) -> bool:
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
                f"{label} destination is temporarily locked; retrying "
                f"({attempt}/{CHECKPOINT_REPLACE_ATTEMPTS - 1}) in {delay:.2f}s...",
                flush=True,
            )
            time.sleep(delay)
    return False


def preflight_qdrant(collection_name: str) -> None:
    """Check Qdrant access before spending time loading retrieval models."""
    required = ("QDRANT_URL", "QDRANT_API_KEY")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(f"Missing Qdrant environment settings: {', '.join(missing)}")

    url = os.environ["QDRANT_URL"].strip()
    api_key = os.environ["QDRANT_API_KEY"].strip()
    os.environ["QDRANT_URL"] = url
    os.environ["QDRANT_API_KEY"] = api_key
    print(f"Checking Qdrant connection and collection {collection_name!r} before model loading...", flush=True)
    client = qdrant_setup.QdrantClient(url=url, api_key=api_key, timeout=10)
    try:
        client.get_collection(collection_name)
    except Exception as exc:
        message = str(exc).replace(api_key, "[REDACTED]")
        raise RuntimeError(
            f"Qdrant preflight failed before model loading ({type(exc).__name__}): {message}"
        ) from exc
    finally:
        client.close()
    print("Qdrant connection and collection check passed.", flush=True)


def save_text_checkpoint(
    path: Path,
    signature: dict[str, Any],
    completed: dict[str, dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    rendered = json.dumps({"signature": signature, "completed": completed}, ensure_ascii=False)
    temporary.write_text(rendered, encoding="utf-8")
    if replace_with_retry(temporary, path, label="Checkpoint"):
        print(f"Checkpoint saved: {path}.", flush=True)
    else:
        # If Windows keeps denying replacement, save a new independent file.
        snapshot = path.with_name(f"{path.name}.snapshot-{len(completed)}-{time.time_ns()}.json")
        snapshot.write_text(rendered, encoding="utf-8")
        print(f"Checkpoint replacement failed after retries; saved fallback snapshot: {snapshot}.", flush=True)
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


def load_checkpoint(path: Path, signature: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
    """Load the newest compatible complete checkpoint, temp file, or recovery copy."""
    candidates = [path, path.with_name(path.name + ".tmp")]
    candidates.extend(path.parent.glob(path.name + ".recovery-*.json"))
    candidates.extend(path.parent.glob(path.name + ".snapshot-*.json"))
    compatible: list[tuple[int, int, Path, dict[str, Any]]] = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            saved = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(saved, dict):
            continue
        if saved.get("signature") != signature:
            continue
        completed = saved.get("completed", {})
        if not isinstance(completed, dict):
            continue
        compatible.append((len(completed), candidate.stat().st_mtime_ns, candidate, completed))
    if not compatible:
        return {}, None
    _count, _modified, source, completed = max(compatible, key=lambda entry: (entry[0], entry[1]))
    return completed, source


def save_run_status(path: Path, status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not replace_with_retry(temporary, path, label="Run-status"):
        recovery = path.with_name(f"{path.name}.recovery-{time.time_ns()}.json")
        recovery.write_text(temporary.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Run-status destination is locked; saved status copy to {recovery}.", flush=True)


def redact_secrets(message: str) -> str:
    for name in ("QDRANT_API_KEY", "NVIDIA_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(name, "")
        if value:
            message = message.replace(value, "[REDACTED]")
            if value.strip():
                message = message.replace(value.strip(), "[REDACTED]")
    return message


def persist_run_status(context: dict[str, Any]) -> None:
    status = context.get("status")
    status_path = context.get("status_path")
    if status is None or status_path is None:
        return
    status["elapsed_seconds"] = round(time.perf_counter() - context["started_perf"], 3)
    status["phase_timings_ms"] = context.get("phase_timings_ms", {})
    phase_started = context.get("phase_started_perf")
    if phase_started is not None:
        status["current_phase_elapsed_ms"] = round((time.perf_counter() - phase_started) * 1000, 3)
    save_run_status(status_path, status)


def mark_run_phase(context: dict[str, Any], phase: str) -> None:
    context["status"]["phase"] = phase
    context["phase_started_perf"] = time.perf_counter()
    persist_run_status(context)


def read_datasets(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                record["_dataset"] = path.name
                rows.append(record)
    return rows


def paper_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(x).removeprefix("arxiv:") for x in rows}


def score_hits(record: dict[str, Any], hits: list[dict[str, Any]], k: int, source: str) -> dict[str, Any]:
    top = hits[:k]
    retrieved_docs = list(dict.fromkeys(str(x.get("document_id", "")).removeprefix("arxiv:") for x in top))
    gold_docs = paper_ids(record.get("gold_paper_ids", record.get("relevant_doc_ids", [])))
    if record.get("answerability") == "unanswerable":
        return {"retrieved_anything_at_k": bool(top), "retrieved_paper_ids": retrieved_docs}
    relevant_docs = len(set(retrieved_docs) & gold_docs)
    result: dict[str, Any] = {
        "paper_precision_at_k": relevant_docs / k,
        "paper_recall_at_k": relevant_docs / len(gold_docs) if gold_docs else 0.0,
        "retrieved_paper_ids": retrieved_docs,
        "retrieved_chunk_ids": [str(x["chunk_id"]) for x in top if x.get("chunk_id")],
        "retrieved_region_ids": [str(x["region_id"]) for x in top if x.get("region_id")],
    }
    required_sets = record.get("required_doc_sets", [])
    if required_sets:
        result["required_doc_set_covered"] = any(
            paper_ids(req) <= set(retrieved_docs) for req in required_sets
        )
    if source in {"text", "both"} and record.get("gold_chunk_annotation_status") == "reviewed":
        gold = set(record.get("gold_chunk_ids") or [])
        got = set(result["retrieved_chunk_ids"])
        result["chunk_recall_at_k"] = len(gold & got) / len(gold) if gold else None
        result["chunk_precision_at_k"] = (
            len(gold & got) / len(got) if got else (0.0 if gold else None)
        )
    if source in {"visual", "both"} and record.get("gold_visual_region_annotation_status") == "reviewed":
        gold = set(record.get("gold_visual_region_ids") or [])
        got = set(result["retrieved_region_ids"])
        if gold:
            result["region_recall_at_k"] = len(gold & got) / len(gold)
            result["region_precision_at_k"] = len(gold & got) / k
    if (
        source == "both"
        and record.get("visual_requirement") == "both"
        and record.get("gold_chunk_annotation_status") == "reviewed"
        and record.get("gold_visual_region_annotation_status") == "reviewed"
    ):
        gold_chunks = set(record.get("gold_chunk_ids") or [])
        gold_regions = set(record.get("gold_visual_region_ids") or [])
        result["both_evidence_covered"] = bool(gold_chunks & set(result["retrieved_chunk_ids"])) and bool(
            gold_regions & set(result["retrieved_region_ids"])
        )
    return result


def summarize(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    scored = [r for r in rows if "paper_recall_at_k" in r]
    def mean(key: str, records: list[dict[str, Any]]) -> float | None:
        values = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        return sum(values) / len(values) if values else None
    chunk_rows = [r for r in scored if "chunk_recall_at_k" in r]
    region_rows = [r for r in scored if "region_recall_at_k" in r]
    coverage_rows = [r for r in scored if "required_doc_set_covered" in r]
    both_rows = [r for r in scored if "both_evidence_covered" in r]
    return {
        "queries": len(rows), "answerable_queries": len(scored), "k": k,
        "paper_precision_at_k": mean("paper_precision_at_k", scored),
        "paper_recall_at_k": mean("paper_recall_at_k", scored),
        "required_doc_set_coverage": mean("required_doc_set_covered", coverage_rows),
        "required_doc_set_queries": len(coverage_rows),
        "chunk_annotated_queries": len(chunk_rows),
        "chunk_precision_at_k": mean("chunk_precision_at_k", chunk_rows),
        "chunk_recall_at_k": mean("chunk_recall_at_k", chunk_rows),
        "visual_region_annotated_queries": len(region_rows),
        "region_precision_at_k": mean("region_precision_at_k", region_rows),
        "region_recall_at_k": mean("region_recall_at_k", region_rows),
        "both_evidence_annotated_queries": len(both_rows),
        "both_evidence_coverage": mean("both_evidence_covered", both_rows),
        "unanswerable_retrieval_rate": mean("retrieved_anything_at_k", [r for r in rows if "retrieved_anything_at_k" in r]),
        "unanswerable_queries": sum("retrieved_anything_at_k" in r for r in rows),
    }


def _run_evaluation(context: dict[str, Any]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--text-k", type=int, default=15, help="Final reranked RAG chunks to score")
    parser.add_argument("--visual-k", type=int, default=5, help="ColPali visual regions to retrieve and score")
    parser.add_argument("--fusion-k", type=int, default=10, help="Final RRF-fused results to score")
    parser.add_argument("--dense-candidates", type=int, help="Add a hybrid configuration with this dense candidate depth")
    parser.add_argument("--bm25-candidates", type=int, help="Add a hybrid configuration with this BM25 candidate depth")
    parser.add_argument(
        "--separate-only",
        action="store_true",
        help="Report standalone RAG and ColPali results without computing or reporting RRF fusion.",
    )
    parser.add_argument(
        "--include-retrieved-content",
        action="store_true",
        help="Include the full retrieved text chunks and visual-region metadata in per-query results.",
    )
    parser.add_argument("--output", type=Path, default=Path("evals/reports/multimodal_retrieval_comparison.json"))
    args = parser.parse_args()
    if min(args.text_k, args.visual_k, args.fusion_k) < 1:
        parser.error("--text-k, --visual-k, and --fusion-k must be positive")
    if (args.dense_candidates is None) != (args.bm25_candidates is None):
        parser.error("--dense-candidates and --bm25-candidates must be provided together")
    if args.dense_candidates is not None and min(args.dense_candidates, args.bm25_candidates) < 1:
        parser.error("candidate depths must be positive")
    configs = dict(CONFIGS)
    if args.dense_candidates is not None:
        name = f"hybrid_dense_{args.dense_candidates}_bm25_{args.bm25_candidates}"
        configs[name] = {
            "fused": args.dense_candidates + args.bm25_candidates,
            "dense": args.dense_candidates,
            "bm25": args.bm25_candidates,
        }
    context["status_path"] = args.output.with_name(args.output.name + ".run-status.json")
    context["phase_timings_ms"] = {}
    context["status"] = {
        "status": "running",
        "phase": "qdrant_preflight",
        "run_started_utc": context["started_utc"],
        "dataset_paths": [str(path) for path in args.datasets],
        "retrieval_settings": {
            "text_k": args.text_k,
            "visual_k": args.visual_k,
            "fusion_k": None if args.separate_only else args.fusion_k,
            "fusion_enabled": not args.separate_only,
            "include_retrieved_content": args.include_retrieved_content,
            "candidate_configurations": configs,
        },
        "completed_text_queries": 0,
        "completed_visual_queries": 0,
    }
    context["phase_started_perf"] = time.perf_counter()
    persist_run_status(context)

    text_collection = qdrant_setup.collection_name_for()
    phase_started = time.perf_counter()
    preflight_qdrant(text_collection)
    context["phase_timings_ms"]["qdrant_preflight"] = round((time.perf_counter() - phase_started) * 1000, 3)
    mark_run_phase(context, "dataset_and_cache_validation")

    phase_started = time.perf_counter()
    records = read_datasets(args.datasets)
    fusion_label = f"RRF@{args.fusion_k}" if not args.separate_only else "RRF disabled"
    print(
        f"Starting evaluation for {len(records)} queries; RAG@{args.text_k}, "
        f"ColPali@{args.visual_k}, {fusion_label}; {len(configs)} hybrid candidate settings.",
        flush=True,
    )
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    text_version = qdrant_setup.corpus_version(chunks, metadata)
    context["phase_timings_ms"]["dataset_and_cache_validation"] = round((time.perf_counter() - phase_started) * 1000, 3)
    context["status"].update({"total_queries": len(records), "text_corpus_version": text_version})
    mark_run_phase(context, "text_retrieval")

    run_started = context["started_perf"]
    run_started_utc = context["started_utc"]
    text_retriever = Retriever(text_collection, text_version)
    text_hits: dict[str, dict[str, list[dict[str, Any]]]] = {n: {} for n in configs}
    latencies: dict[str, dict[str, float]] = {n: {} for n in configs}
    dataset_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.datasets}
    text_signature = {
        "datasets": dataset_hashes,
        "text_corpus_version": text_version,
        "text_collection": text_collection,
        "text_k": args.text_k,
        "candidate_configurations": configs,
        "text_embedding_model": QWEN_MODEL,
        "reranker_model": RERANKER_MODEL,
        "reranker_max_length": RERANKER_MAX_LENGTH,
        "reranker_batch_size": RERANKER_BATCH_SIZE,
        "reranker_precision": RERANKER_PRECISION,
    }
    text_checkpoint_path = args.output.with_name(args.output.name + ".text-checkpoint.json")
    completed_text: dict[str, dict[str, Any]] = {}
    completed_text, text_checkpoint_source = load_checkpoint(text_checkpoint_path, text_signature)
    if text_checkpoint_source is not None:
        try:
            for query_key, values in completed_text.items():
                for name in configs:
                    text_hits[name][query_key] = values["hits"][name]
                    latencies[name][query_key] = values["latencies"][name]
            print(
                f"Resuming text retrieval from {text_checkpoint_source}: "
                f"{len(completed_text)}/{len(records)} queries already complete.",
                flush=True,
            )
        except (KeyError, TypeError):
            completed_text = {}
            print("Ignoring malformed text checkpoint contents.", flush=True)
    context["status"]["completed_text_queries"] = len(completed_text)
    persist_run_status(context)

    text_phase_started = time.perf_counter()
    # Keep the text encoder loaded across the sweep, then release it before ColQwen.
    for record in records:
        qid = f"{record['_dataset']}::{record['query_id']}"
        if qid in completed_text:
            continue
        query_hits: dict[str, list[dict[str, Any]]] = {}
        query_latencies: dict[str, float] = {}
        for name, cfg in configs.items():
            started = time.perf_counter()
            query_hits[name] = text_retriever.search(
                record["query"], mode="hybrid", limit=args.text_k,
                candidate_limit=max(args.text_k, cfg["fused"]),
                dense_candidate_limit=cfg["dense"], bm25_candidate_limit=cfg["bm25"],
            )
            query_latencies[name] = (time.perf_counter() - started) * 1000
        completed_text[qid] = {"hits": query_hits, "latencies": query_latencies}
        for name in configs:
            text_hits[name][qid] = query_hits[name]
            latencies[name][qid] = query_latencies[name]
        if len(completed_text) == 1 or len(completed_text) % 10 == 0 or len(completed_text) == len(records):
            save_text_checkpoint(text_checkpoint_path, text_signature, completed_text)
            context["status"]["completed_text_queries"] = len(completed_text)
            persist_run_status(context)
            print(
                f"Text retrieval progress: {len(completed_text)}/{len(records)} queries "
                f"completed across {len(configs)} configurations; checkpoint saved.",
                flush=True,
            )
    context["phase_timings_ms"]["text_retrieval_total"] = round((time.perf_counter() - text_phase_started) * 1000, 3)
    _release_text_models(text_retriever)
    text_retriever.close()
    del text_retriever
    gc.collect()

    mark_run_phase(context, "visual_model_load")
    visual_load_started = time.perf_counter()
    print("Loading ColPali visual retriever...", flush=True)
    visual_retriever = VisualRetriever()
    visual_model_load_ms = (time.perf_counter() - visual_load_started) * 1000
    visual_version = visual_retriever.version
    visual_collection = visual_retriever.collection
    visual_model_name = visual_retriever.model_name
    visual_max_pixels = visual_retriever.max_pixels
    visual_hits: dict[str, list[dict[str, Any]]] = {}
    visual_latency: dict[str, float] = {}
    visual_signature = {
        "datasets": dataset_hashes,
        "visual_corpus_version": visual_version,
        "visual_collection": visual_collection,
        "visual_model": visual_model_name,
        "visual_max_pixels": visual_max_pixels,
        "visual_k": args.visual_k,
    }
    visual_checkpoint_path = args.output.with_name(args.output.name + ".visual-checkpoint.json")
    completed_visual: dict[str, dict[str, Any]] = {}
    completed_visual, visual_checkpoint_source = load_checkpoint(visual_checkpoint_path, visual_signature)
    if visual_checkpoint_source is not None:
        try:
            for query_key, values in completed_visual.items():
                visual_hits[query_key] = values["hits"]
                visual_latency[query_key] = values["latency_ms"]
            print(
                f"Resuming ColPali retrieval from {visual_checkpoint_source}: "
                f"{len(completed_visual)}/{len(records)} queries already complete.",
                flush=True,
            )
        except (KeyError, TypeError):
            completed_visual = {}
            print("Ignoring malformed ColPali checkpoint contents.", flush=True)

    context["phase_timings_ms"]["visual_retriever_setup"] = round(visual_model_load_ms, 3)
    context["status"].update({
        "visual_corpus_version": visual_version,
        "completed_visual_queries": len(completed_visual),
    })
    mark_run_phase(context, "visual_retrieval")
    context["status"]["completed_visual_queries"] = len(completed_visual)
    persist_run_status(context)
    visual_phase_started = time.perf_counter()
    visual_first_query_key = (
        f"{records[0]['_dataset']}::{records[0]['query_id']}" if records else None
    )
    if visual_first_query_key in visual_latency:
        context["status"]["visual_first_query_latency_ms"] = round(
            visual_latency[visual_first_query_key], 3
        )
        context["status"]["visual_first_query_includes_lazy_model_load"] = True
        persist_run_status(context)
    for record in records:
        qid = f"{record['_dataset']}::{record['query_id']}"
        if qid in completed_visual:
            continue
        started = time.perf_counter()
        hits = visual_retriever.search(record["query"], limit=args.visual_k)
        latency = (time.perf_counter() - started) * 1000
        visual_hits[qid] = hits
        visual_latency[qid] = latency
        completed_visual[qid] = {"hits": hits, "latency_ms": latency}
        if qid == visual_first_query_key:
            context["status"]["visual_first_query_latency_ms"] = round(latency, 3)
            context["status"]["visual_first_query_includes_lazy_model_load"] = True
            persist_run_status(context)
        if len(completed_visual) == 1 or len(completed_visual) % 10 == 0 or len(completed_visual) == len(records):
            save_text_checkpoint(visual_checkpoint_path, visual_signature, completed_visual)
            context["status"]["completed_visual_queries"] = len(completed_visual)
            persist_run_status(context)
            print(
                f"ColPali retrieval progress: {len(completed_visual)}/{len(records)} queries completed; checkpoint saved.",
                flush=True,
            )
    context["phase_timings_ms"]["visual_retrieval_total"] = round((time.perf_counter() - visual_phase_started) * 1000, 3)
    _release_visual_model(visual_retriever)
    del visual_retriever
    gc.collect()

    mark_run_phase(context, "score_and_write_report")
    report_phase_started = time.perf_counter()
    report: dict[str, Any] = {
        "datasets": [p.name for p in args.datasets],
        "k": {
            "rag": args.text_k,
            "colpali": args.visual_k,
            "rrf": None if args.separate_only else args.fusion_k,
        },
        "run_started_utc": run_started_utc,
        "dataset_sha256": dataset_hashes,
        "text_corpus_version": text_version,
        "visual_corpus_version": visual_version,
        "text_collection": text_collection,
        "visual_collection": visual_collection,
        "models": {
            "text_embedding": QWEN_MODEL,
            "text_reranker": RERANKER_MODEL,
            "text_reranker_max_length": RERANKER_MAX_LENGTH,
            "text_reranker_batch_size": RERANKER_BATCH_SIZE,
            "text_reranker_precision": RERANKER_PRECISION,
            "visual_embedding": visual_model_name,
            "visual_max_pixels": visual_max_pixels,
        },
        "retrieval_settings": {
            "text_mode": "hybrid",
            "text_output_k": args.text_k,
            "visual_output_k": args.visual_k,
            "rrf_output_k": None if args.separate_only else args.fusion_k,
            "rrf_constant": None if args.separate_only else 60,
            "unique_documents": False,
            "answer_generation": False,
            "visual_retriever_setup_ms": round(visual_model_load_ms, 3),
            "visual_first_query_latency_ms": round(visual_latency.get(visual_first_query_key, 0.0), 3)
            if visual_first_query_key is not None else None,
            "visual_first_query_includes_lazy_model_load": True,
            "text_first_query_latency_includes_lazy_model_load": True,
        },
        "phase_timings_ms": context["phase_timings_ms"],
        "candidate_configurations": configs,
        "note": (
            "Standalone RAG and ColPali results are reported separately. RRF fusion was disabled. "
            if args.separate_only else
            "RAG, ColPali, and RRF results are reported. "
        ) + (
            "Full retrieved text and visual-region metadata are included. "
            if args.include_retrieved_content else ""
        ) + "Paper-level recall is available for all answerable rows. Chunk/region metrics require reviewed labels. Latencies are local retrieval wall times; answer generation is excluded.",
        "experiments": {},
    }
    for name in configs:
        text_rows, visual_rows, both_rows = [], [], []
        for record in records:
            qid = f"{record['_dataset']}::{record['query_id']}"
            th = text_hits[name][qid]
            vh = visual_hits[qid]
            text_row = {"query_id": record["query_id"], "dataset": record["_dataset"],
                        **score_hits(record, th, args.text_k, "text"),
                        "latency_ms": round(latencies[name][qid], 3)}
            visual_row = {"query_id": record["query_id"], "dataset": record["_dataset"],
                          **score_hits(record, vh, args.visual_k, "visual"),
                          "latency_ms": round(visual_latency[qid], 3)}
            if args.include_retrieved_content:
                text_row["retrieved_chunks"] = [
                    {key: hit.get(key) for key in (
                        "chunk_id", "document_id", "section_title", "section_index",
                        "chunk_index", "token_count", "score", "text",
                    )}
                    for hit in th
                ]
                visual_row["retrieved_regions"] = [
                    {key: hit.get(key) for key in (
                        "region_id", "document_id", "region_type", "page_number",
                        "caption", "crop_uri", "score",
                    )}
                    for hit in vh
                ]
            text_rows.append(text_row)
            visual_rows.append(visual_row)
            if not args.separate_only:
                fused = _rrf([("text", th), ("visual", vh)], args.fusion_k)
                both_rows.append({"query_id": record["query_id"], "dataset": record["_dataset"],
                                  **score_hits(record, fused, args.fusion_k, "both"),
                                  "latency_ms": round(latencies[name][qid] + visual_latency[qid], 3)})
        experiment = {
            "RAG_hybrid": {"summary": summarize(text_rows, args.text_k), "per_query": text_rows},
            "ColPali": {"summary": summarize(visual_rows, args.visual_k), "per_query": visual_rows},
        }
        if not args.separate_only:
            experiment["RAG_plus_ColPali_RRF"] = {
                "summary": summarize(both_rows, args.fusion_k), "per_query": both_rows,
            }
        report["experiments"][name] = experiment

    # Compare candidate settings on each scored retrieval metric. The same
    # ColPali-only result is repeated under each text candidate setting, so only
    # text RAG and fused RRF arms are ranked here.
    metric_directions = {
        "paper_precision_at_k": "higher",
        "paper_recall_at_k": "higher",
        "required_doc_set_coverage": "higher",
        "chunk_precision_at_k": "higher",
        "chunk_recall_at_k": "higher",
        "both_evidence_coverage": "higher",
        "unanswerable_retrieval_rate": "lower",
    }
    best_settings: dict[str, Any] = {}
    for arm in ("RAG_hybrid", "RAG_plus_ColPali_RRF"):
        if args.separate_only and arm == "RAG_plus_ColPali_RRF":
            continue
        for metric, direction in metric_directions.items():
            candidates = []
            for config_name, experiment in report["experiments"].items():
                summary = experiment.get(arm, {}).get("summary", {})
                value = summary.get(metric)
                if isinstance(value, (int, float)):
                    eligible = summary.get(
                        "chunk_annotated_queries" if metric.startswith("chunk_")
                        else "both_evidence_annotated_queries" if metric == "both_evidence_coverage"
                        else "required_doc_set_queries" if metric == "required_doc_set_coverage"
                        else "unanswerable_queries" if metric == "unanswerable_retrieval_rate"
                        else "answerable_queries"
                    )
                    candidates.append({
                        "candidate_setting": config_name,
                        "score": value,
                        "eligible_queries": eligible,
                        "k": summary.get("k"),
                    })
            if candidates:
                best_value = (
                    max(item["score"] for item in candidates)
                    if direction == "higher"
                    else min(item["score"] for item in candidates)
                )
                best_settings[f"{arm}.{metric}"] = {
                    "direction": direction,
                    "best_score": best_value,
                    "settings": [item for item in candidates if item["score"] == best_value],
                }
    report["best_candidate_settings_by_metric"] = best_settings
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["run_duration_seconds"] = round(time.perf_counter() - run_started, 3)
    report["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    context["phase_timings_ms"]["score_and_report"] = round((time.perf_counter() - report_phase_started) * 1000, 3)
    report["phase_timings_ms"] = context["phase_timings_ms"]
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {arm: obj["summary"] for arm, obj in arms.items()}
                      for name, arms in report["experiments"].items()}, ensure_ascii=False, indent=2))
    print(f"Detailed report: {args.output}")
    context["status"].update({
        "status": "complete",
        "run_finished_utc": report["run_finished_utc"],
        "report_path": str(args.output),
    })
    mark_run_phase(context, "complete")
    persist_run_status(context)


def main() -> None:
    context: dict[str, Any] = {
        "started_perf": time.perf_counter(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "phase_timings_ms": {},
    }
    try:
        _run_evaluation(context)
    except KeyboardInterrupt:
        status = context.get("status")
        if status is not None:
            status.update({"status": "interrupted", "failed_phase": status.get("phase")})
            status["phase"] = "interrupted"
            persist_run_status(context)
        raise
    except Exception as exc:
        status = context.get("status")
        if status is not None:
            failed_phase = status.get("phase", "unknown")
            status.update({
                "status": "failed",
                "failed_phase": failed_phase,
                "phase": "failed",
                "error": f"{type(exc).__name__}: {redact_secrets(str(exc))}",
                "run_failed_utc": datetime.now(timezone.utc).isoformat(),
            })
            persist_run_status(context)
        raise


if __name__ == "__main__":
    main()
