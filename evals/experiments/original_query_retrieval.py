"""Measure the v3 retrieval baseline using each original query once.

This mirrors the candidate depths, RRF ranking, and chunk metrics used by the
query-decomposition evaluation, but sends the untouched query directly to
BM25 and dense retrieval. Only reviewed, nonempty chunk-label rows are scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.experiments.decomposed_retrieval_pipeline import (
    BM25_K,
    DEFAULT_DATASETS,
    DENSE_K,
    FINAL_KS,
    RRF_K,
    chunk_metrics_at_k,
    raw_dense_search,
    read_dataset,
    rrf,
    unique_chunk_rows,
)

DEFAULT_OUTPUT_DIR = ROOT / "evals/reports/original_query_retrieval"
BASELINE_VERSION = 1


def eligible_records(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Select the same reviewed, nonempty chunk-label cohort used in README metrics."""
    eligible = [
        row for row in rows
        if row.get("gold_chunk_annotation_status") == "reviewed"
        and isinstance(row.get("gold_chunk_ids"), list)
        and bool(row["gold_chunk_ids"])
    ]
    return eligible, len(rows) - len(eligible)


def score_record(record: dict[str, Any], retriever: Any) -> dict[str, Any]:
    query = record["query"]
    gold = set(record["gold_chunk_ids"])
    print(f"  {record['query_id']}: original query BM25@{BM25_K} + dense@{DENSE_K}", flush=True)

    bm25 = retriever._text_search(query, BM25_K, document_id=None)
    dense = raw_dense_search(retriever, query)
    bm25_unique = unique_chunk_rows(bm25)
    dense_unique = unique_chunk_rows(dense)
    candidates = unique_chunk_rows(bm25_unique + dense_unique)
    candidate_hits = {str(row["chunk_id"]) for row in candidates} & gold

    ranking = rrf(
        [("original_bm25", bm25), ("original_dense", dense)],
        max(FINAL_KS),
    )
    ranking = unique_chunk_rows(ranking)[: max(FINAL_KS)]
    for rank, row in enumerate(ranking, 1):
        row["rank"] = rank
        row["gold_match"] = str(row["chunk_id"]) in gold

    at30 = chunk_metrics_at_k(ranking, gold, 30)
    hits = [
        rank for rank, row in enumerate(ranking[:30], 1)
        if str(row["chunk_id"]) in gold
    ]
    at30["mrr"] = 1.0 / hits[0] if hits else 0.0
    at30["dcg"] = sum(1.0 / math.log2(rank + 1) for rank in hits)

    return {
        "query_identifier": record["query_id"],
        "dataset_filename": record["dataset_filename"],
        "label_source": (
            f"{record['dataset_filename']} exact query_id={record['query_id']} row, "
            "field=gold_chunk_ids"
        ),
        "dataset_version": record.get("dataset_version"),
        "original_query": query,
        "gold_chunk_ids": sorted(gold),
        "golden_chunk_count": len(gold),
        "retrieval": {
            "decomposition": False,
            "bm25_depth": BM25_K,
            "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "final_k": list(FINAL_KS),
            "reranking": False,
            "answer_generation": False,
        },
        "retrieval_lists": {"bm25": bm25, "dense": dense},
        "candidate_retriever_metrics": {
            "bm25_at_5_union": chunk_metrics_at_k(bm25_unique, gold, len(bm25_unique)),
            "dense_at_20_union": chunk_metrics_at_k(dense_unique, gold, len(dense_unique)),
        },
        "candidate_summary": {
            "unique_candidate_count": len(candidates),
            "golden_found": sorted(candidate_hits),
            "golden_missed": sorted(gold - candidate_hits),
            "recall": len(candidate_hits) / len(gold),
            "metric_status": "measured_against_reviewed_golden_chunk_labels",
        },
        "rrf_ranking_top30": ranking,
        "chunk_metrics_at_30": at30,
        "ranking_metrics_at_30": {
            "chunk_precision_at_30": at30["precision"],
            "chunk_recall_at_30": at30["recall"],
            "mrr_at_30": at30["mrr"],
            "dcg_at_30": at30["dcg"],
            "chunk_f1_at_30": at30["f1"],
        },
    }


def checkpoint_signature(
    record: dict[str, Any], dataset_hash: str, corpus_version: str
) -> str:
    value = {
        "baseline_version": BASELINE_VERSION,
        "dataset_filename": record["dataset_filename"],
        "dataset_sha256": dataset_hash,
        "query_id": record["query_id"],
        "original_query": record["query"],
        "gold_chunk_ids": sorted(set(record["gold_chunk_ids"])),
        "corpus_version": corpus_version,
        "bm25_depth": BM25_K,
        "dense_depth": DENSE_K,
        "rrf_k": RRF_K,
        "final_k": list(FINAL_KS),
        "reranking": False,
    }
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path, record: dict[str, Any], signature: str) -> dict[str, Any] | None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    valid = (
        isinstance(result, dict)
        and result.get("checkpoint_status") == "complete"
        and result.get("checkpoint_signature") == signature
        and result.get("query_identifier") == record["query_id"]
        and result.get("dataset_filename") == record["dataset_filename"]
        and result.get("original_query") == record["query"]
        and result.get("gold_chunk_ids") == sorted(set(record["gold_chunk_ids"]))
        and isinstance(result.get("rrf_ranking_top30"), list)
    )
    return result if valid else None


def save_checkpoint(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def macro_average(reports: list[dict[str, Any]], key_path: tuple[str, ...]) -> float:
    values = []
    for report in reports:
        value: Any = report
        for key in key_path:
            value = value[key]
        values.append(float(value))
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", action="append", type=Path,
        help="JSONL dataset; repeat to process multiple files (defaults to both v3 datasets)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rerun-completed", action="store_true",
                        help="Ignore matching original-query checkpoints and recompute")
    args = parser.parse_args()

    dataset_paths = [path.resolve() for path in args.dataset] if args.dataset else list(DEFAULT_DATASETS)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped_unreviewed = 0
    for path in dataset_paths:
        all_rows = read_dataset(path)
        selected, skipped = eligible_records(all_rows)
        skipped_unreviewed += skipped
        overlap = seen_ids & {row["query_id"] for row in selected}
        if overlap:
            parser.error(f"Duplicate eligible query IDs across datasets: {sorted(overlap)}")
        seen_ids.update(row["query_id"] for row in selected)
        dataset_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        records.extend({**row, "_dataset_sha256": dataset_hash} for row in selected)
    if not records:
        parser.error("No reviewed queries with nonempty gold_chunk_ids were found")
    if len({record["query_id"] for record in records}) != len(records):
        parser.error("Eligible query rows were duplicated during dataset selection")

    print(f"Selected {len(records)} reviewed, nonempty chunk-label queries; skipped {skipped_unreviewed} rows.", flush=True)
    from retrieval import qdrant_setup
    from retrieval.search import Retriever

    print("Loading validated corpus cache metadata...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    corpus_version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), corpus_version)
    reports: list[dict[str, Any]] = []
    skipped_completed = 0
    try:
        for record in records:
            path = args.output_dir / f"{record['query_id']}.json"
            signature = checkpoint_signature(
                record, record["_dataset_sha256"], corpus_version
            )
            cached = None if args.rerun_completed else load_checkpoint(path, record, signature)
            if cached is not None:
                reports.append(cached)
                skipped_completed += 1
                print(f"Skipping {record['query_id']}: matching completed checkpoint.", flush=True)
                continue
            print(f"Processing {record['query_id']} ({record['dataset_filename']})", flush=True)
            report = score_record(record, retriever)
            report["corpus_version"] = corpus_version
            report["checkpoint_signature"] = signature
            report["checkpoint_status"] = "complete"
            save_checkpoint(path, report)
            reports.append(report)
    finally:
        retriever.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = [
        "# Original-query retrieval baseline (no query decomposition)", "",
        f"Corpus version: `{corpus_version}`.",
        f"Eligible queries: {len(reports)} reviewed rows with nonempty gold chunk labels; skipped {skipped_unreviewed} rows.",
        "Each original query was sent once to BM25@5 and dense@20. The two ranked lists were fused with the same rank-only RRF settings as the decomposition run; reranking and answer generation are disabled.", "",
        "## Macro averages", "",
        "| Metric | Macro average over eligible queries |", "|---|---:|",
        f"| BM25@5 union Recall | {macro_average(reports, ('candidate_retriever_metrics', 'bm25_at_5_union', 'recall')):.3%} |",
        f"| Dense@20 union Recall | {macro_average(reports, ('candidate_retriever_metrics', 'dense_at_20_union', 'recall')):.3%} |",
        f"| Candidate Recall | {macro_average(reports, ('candidate_summary', 'recall')):.3%} |",
        f"| Chunk Precision@30 | {macro_average(reports, ('chunk_metrics_at_30', 'precision')):.3%} |",
        f"| Chunk Recall@30 | {macro_average(reports, ('chunk_metrics_at_30', 'recall')):.3%} |",
        f"| MRR@30 | {macro_average(reports, ('chunk_metrics_at_30', 'mrr')):.3f} |",
        f"| DCG@30 | {macro_average(reports, ('chunk_metrics_at_30', 'dcg')):.3f} |",
        f"| F1@30 | {macro_average(reports, ('chunk_metrics_at_30', 'f1')):.3f} |", "",
        "Metrics are macro-averaged per query. Candidate recall is over the unique union of the original query's BM25@5 and dense@20 results. P/R/F1 use distinct chunks in the fused top 30; MRR uses the first gold chunk, and DCG uses binary relevance. The verified gold evidence IDs define positive relevance; chunks outside that set count as non-matches for these metrics.", "",
        "## Per-query metrics", "",
        "| Dataset | Query ID | Gold | BM25 Recall | Dense Recall | Candidate Recall | P@30 | R@30 | MRR@30 | DCG@30 | F1@30 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        ranked = report["chunk_metrics_at_30"]
        summary.append(
            f"| `{report['dataset_filename']}` | `{report['query_identifier']}` | {report['golden_chunk_count']} | "
            f"{report['candidate_retriever_metrics']['bm25_at_5_union']['recall']:.3f} | "
            f"{report['candidate_retriever_metrics']['dense_at_20_union']['recall']:.3f} | "
            f"{report['candidate_summary']['recall']:.3f} | {ranked['precision']:.3f} | "
            f"{ranked['recall']:.3f} | {ranked['mrr']:.3f} | {ranked['dcg']:.3f} | {ranked['f1']:.3f} |"
        )
    summary_path = args.output_dir / "summary.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(
        f"Skipped {skipped_completed} completed queries; wrote {len(reports)} total reports and {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
