"""Retrieve from the frozen selective-decomposition JSON specification."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval import qdrant_setup
from retrieval.search import Retriever

SPEC_PATH = ROOT / "evals/experiments/selective_query_decomposition.json"
DATASETS = {
    "golden_single_paper_v3.jsonl": ROOT / "evals/datasets/golden_single_paper_v3.jsonl",
    "golden_cross_paper_v3.jsonl": ROOT / "evals/datasets/golden_cross_paper_v3.jsonl",
}
BASELINE_DIR = ROOT / "evals/reports/expanded_query_retrieval"
REPORT_DIR = ROOT / "evals/reports/selective_query_decomposition"
SUMMARY_PATH = ROOT / "evals/reports/selective_query_decomposition.md"
DEBUG_LOG = ROOT / "docs/experiments/chunk-retrieval-investigations.md"
BM25_K = 5
DENSE_K = 20
RRF_K = 15
TOP_KS = (15, 30)


def load_dataset_record(item: dict[str, Any]) -> dict[str, Any] | None:
    filename = item.get("dataset_filename")
    if filename is None:
        return None
    if filename not in DATASETS:
        raise ValueError(f"Unsupported dataset filename: {filename}")
    baseline_path = BASELINE_DIR / f"{item['query_id']}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("expanded_query") != item.get("input_query"):
        raise RuntimeError(f"Input query differs from the saved expanded-query run for {item['query_id']}")
    original_query = baseline.get("original_query")
    matches = []
    for line in DATASETS[filename].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("query_id") == item["query_id"] and row.get("query") == original_query:
            matches.append(row)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one exact original query match for {item['query_id']} in {filename}; found {len(matches)}"
        )
    return matches[0]


def validate_spec(spec: dict[str, Any]) -> None:
    if spec.get("experiment") != "selective_query_decomposition":
        raise ValueError("Unexpected experiment name in decomposition specification")
    queries = spec.get("queries")
    if not isinstance(queries, list) or len(queries) != 7:
        raise ValueError("Expected exactly seven query records in the frozen specification")
    seen_ids: set[str] = set()
    for item in queries:
        qid = item.get("query_id")
        if not qid or qid in seen_ids:
            raise ValueError(f"Missing or duplicate query_id: {qid!r}")
        seen_ids.add(qid)
        subqueries = item.get("subqueries")
        if not isinstance(subqueries, list) or not 2 <= len(subqueries) <= 3:
            raise ValueError(f"{qid} must have 2–3 decomposed subqueries")
        for entry in subqueries:
            if not isinstance(entry.get("subquery"), str) or not entry["subquery"].strip():
                raise ValueError(f"{qid} has an empty subquery")
            if not isinstance(entry.get("expand"), bool) or not entry.get("reason"):
                raise ValueError(f"{qid} subquery must have a Boolean expand and a reason")
            expanded = entry.get("expanded_query")
            if entry["expand"] and (not isinstance(expanded, str) or not expanded.strip()):
                raise ValueError(f"{qid} selected expansion without expanded_query text")
            if not entry["expand"] and expanded is not None:
                raise ValueError(f"{qid} has expanded_query text when expand is false")


def raw_dense_search(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    vector = retriever.encode_query(query)
    response = retriever.client.query_points(
        collection_name=retriever.collection,
        query=vector,
        using="dense",
        query_filter=retriever._filter(),
        limit=DENSE_K,
        with_payload=True,
    )
    return [
        {"chunk_id": str(point.payload.get("chunk_id", "")),
         "score": float(point.score),
         "document_id": point.payload.get("document_id"),
         "section_title": point.payload.get("section_title")}
        for point in response.points
    ]


def raw_bm25_search(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    return retriever._text_search(query, BM25_K, document_id=None)


def rrf(lists: list[tuple[str, list[dict[str, Any]]]], limit: int) -> list[dict[str, Any]]:
    totals: dict[str, float] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    records: dict[str, dict[str, Any]] = {}
    first_seen: dict[str, int] = {}
    sequence = 0
    for label, ranked in lists:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, 1):
            chunk_id = str(item.get("chunk_id", ""))
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            if chunk_id not in totals:
                totals[chunk_id] = 0.0
                contributions[chunk_id] = []
                records[chunk_id] = item
                first_seen[chunk_id] = sequence
                sequence += 1
            score = 1.0 / (RRF_K + rank)
            totals[chunk_id] += score
            contributions[chunk_id].append({
                "list": label,
                "rank": rank,
                "rrf_contribution": score,
            })
    order = sorted(totals, key=lambda cid: (-totals[cid], first_seen[cid]))[:limit]
    return [
        {**records[cid], "chunk_id": cid, "rrf_score": totals[cid],
         "rrf_contributions": contributions[cid]}
        for cid in order
    ]


def recall_summary(ranked: list[dict[str, Any]], gold: set[str], k: int) -> dict[str, Any]:
    selected = ranked[:k]
    hits = {str(item["chunk_id"]) for item in selected} & gold
    ranks = {str(item["chunk_id"]): rank for rank, item in enumerate(ranked, 1)}
    return {
        "k": k,
        "golden_found": sorted(hits),
        "golden_missed": sorted(gold - hits),
        "recall": len(hits) / len(gold),
        "golden_final_ranks": {cid: ranks.get(cid) for cid in sorted(gold)},
    }


def run_query(
    item: dict[str, Any], record: dict[str, Any] | None,
    retriever: Retriever, corpus_version: str,
) -> dict[str, Any]:
    baseline_path = BASELINE_DIR / f"{item['query_id']}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("expanded_query") != item["input_query"]:
        raise RuntimeError(f"Expanded-query baseline text mismatch for {item['query_id']}")
    gold_ids = record.get("gold_chunk_ids") if record else baseline.get("gold_chunk_ids")
    if not isinstance(gold_ids, list) or not gold_ids:
        raise RuntimeError(f"No golden chunk IDs available for {item['query_id']}")
    gold = set(gold_ids)
    per_subquery: list[dict[str, Any]] = []
    lists_for_fusion: list[tuple[str, list[dict[str, Any]]]] = []
    all_raw_results: list[dict[str, Any]] = []

    for subquery_index, entry in enumerate(item["subqueries"], 1):
        effective_query = entry["expanded_query"] if entry["expand"] else entry["subquery"]
        print(f"  {item['query_id']} subquery {subquery_index}/{len(item['subqueries'])}: BM25@5 + dense@20", flush=True)
        bm25 = raw_bm25_search(retriever, effective_query)
        dense = raw_dense_search(retriever, effective_query)
        subquery_row: dict[str, Any] = {
            "subquery_index": subquery_index,
            "subquery": entry["subquery"],
            "expand": entry["expand"],
            "reason": entry["reason"],
            "expanded_query": entry["expanded_query"],
            "retrieval_query": effective_query,
            "retrieval_lists": {},
        }
        for modality, results in (("bm25", bm25), ("dense", dense)):
            label = f"subquery_{subquery_index}_{modality}"
            lists_for_fusion.append((label, results))
            found = sorted({str(row.get("chunk_id", "")) for row in results} & gold)
            subquery_row["retrieval_lists"][modality] = {
                "requested_depth": BM25_K if modality == "bm25" else DENSE_K,
                "result_count": len(results),
                "golden_found": found,
                "golden_missed": sorted(gold - set(found)),
                "results": results,
            }
            all_raw_results.extend({
                "subquery_index": subquery_index,
                "retrieval_query": effective_query,
                "retriever": modality,
                "original_rank": rank,
                "chunk_id": str(row.get("chunk_id", "")),
                "raw_score": float(row.get("score", 0.0)),
                "gold_match": str(row.get("chunk_id", "")) in gold,
                "document_id": row.get("document_id"),
                "section_title": row.get("section_title"),
            } for rank, row in enumerate(results, 1))
        per_subquery.append(subquery_row)

    candidates = {row["chunk_id"] for row in all_raw_results if row["chunk_id"]}
    found_candidates = candidates & gold
    fused = rrf(lists_for_fusion, 30)
    by_strategy: dict[str, Any] = {}
    for k in TOP_KS:
        by_strategy[str(k)] = recall_summary(fused, gold, k)
    baseline_metrics = {
        "candidate_recall": baseline["candidate_summary_before_fusion"]["candidate_recall"],
        "candidate_count": baseline["candidate_summary_before_fusion"]["unique_candidate_count"],
        "recall_at_15": baseline["recall_at_15"]["recall"],
        "recall_at_30": baseline["recall_at_30"]["recall"],
        "source_report": str(baseline_path.relative_to(ROOT)),
    }
    return {
        "experiment": "selective_query_decomposition",
        "query_identifier": item["query_id"],
        "dataset_filename": item.get("dataset_filename"),
        "label_source": (
            f"Exact original query record in {item['dataset_filename']}"
            if record else baseline.get("label_provenance")
        ),
        "gold_chunk_ids": sorted(gold),
        "golden_chunk_count": len(gold),
        "input_query": item["input_query"],
        "decomposition_provenance": item.get("construction_note"),
        "retrieval_configuration": {
            "corpus_version": corpus_version,
            "bm25_depth": BM25_K,
            "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "fusion": "Direct rank-only RRF over every subquery BM25 and dense list; raw scores are not combined.",
            "tie_breaking": "stable first-seen order: subquery order, BM25 then dense",
            "final_k_values": list(TOP_KS),
            "reranking": False,
            "answer_generation": False,
        },
        "baseline_expanded_query": baseline_metrics,
        "subqueries": per_subquery,
        "raw_results_all_occurrences": all_raw_results,
        "candidate_summary_before_fusion": {
            "unique_candidate_count": len(candidates),
            "golden_found": sorted(found_candidates),
            "golden_missed": sorted(gold - candidates),
            "candidate_recall": len(found_candidates) / len(gold),
        },
        "rrf_ranking_top30": [
            {"rank": rank, **row, "gold_match": str(row["chunk_id"]) in gold}
            for rank, row in enumerate(fused, 1)
        ],
        "recall_at_15": by_strategy["15"],
        "recall_at_30": by_strategy["30"],
        "golden_chunks_lost_at_15": sorted(found_candidates - set(by_strategy["15"]["golden_found"])),
        "golden_chunks_lost_at_30": sorted(found_candidates - set(by_strategy["30"]["golden_found"])),
    }


def markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Selective Query Decomposition Results", "",
        "The retrieval input for each subquery is its expanded form only when `expand` is true; otherwise it is the original subquery. Raw BM25@5 and dense@20 results are retained for every effective subquery. Candidate Recall uses the unique union. Direct RRF (`k=15`) fuses all per-subquery lists for Recall@15 and Recall@30.", "",
        "The baseline is the previous single expanded-query run on the same input text. It uses two retrieval lists; decomposition uses multiple lists, so the comparison is diagnostic rather than a controlled test of wording alone.", "",
        "| Query | Gold | Baseline candidate Recall | Decomposed candidate Recall | Baseline Recall@15 | Decomposed Recall@15 | Baseline Recall@30 | Decomposed Recall@30 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        base = report["baseline_expanded_query"]
        lines.append(
            f"| {report['query_identifier']} | {report['golden_chunk_count']} | {base['candidate_recall']:.3f} | "
            f"{report['candidate_summary_before_fusion']['candidate_recall']:.3f} | "
            f"{base['recall_at_15']:.3f} | {report['recall_at_15']['recall']:.3f} | "
            f"{base['recall_at_30']:.3f} | {report['recall_at_30']['recall']:.3f} |"
        )
    for report in reports:
        lines.extend(["", f"## {report['query_identifier']}", "",
                      f"Input: {report['input_query']}", "",
                      f"Golden labels: {report['golden_chunk_count']} from {report['label_source']}.", "",
                      "| Subquery | Expanded? | BM25 gold | Dense gold |", "|---|---|---|---|"])
        for sub in report["subqueries"]:
            lines.append(
                f"| {sub['subquery']} | {'yes' if sub['expand'] else 'no'} | "
                f"{', '.join(sub['retrieval_lists']['bm25']['golden_found']) or '—'} | "
                f"{', '.join(sub['retrieval_lists']['dense']['golden_found']) or '—'} |"
            )
        rank_text = "; ".join(
            f"{cid}: {rank if rank is not None else '—'}"
            for cid, rank in report["recall_at_30"]["golden_final_ranks"].items()
        )
        lines.extend(["", f"Candidate Recall: {report['candidate_summary_before_fusion']['candidate_recall']:.3f} "
                      f"({len(report['candidate_summary_before_fusion']['golden_found'])}/{report['golden_chunk_count']}); "
                      f"Recall@15: {report['recall_at_15']['recall']:.3f}; "
                      f"Recall@30: {report['recall_at_30']['recall']:.3f}.",
                      f"Candidate-missed gold: {', '.join(report['candidate_summary_before_fusion']['golden_missed']) or 'none'}.",
                      f"Gold ranks in top-30 RRF: {rank_text}."])
    lines.extend(["", "## Interpretation limits", "",
                  "Decomposition decisions are recorded in `evals/experiments/selective_query_decomposition.json`. They were phrased from the query wording and not from labels or retrieval documents; however, this run follows earlier experiments whose outcomes were already known, so it is not a fully blind decomposition evaluation. Precision is unavailable in this report. The active v3 gold questions and evidence mappings have been verified. No answer generation or answer-quality evaluation was performed.", ""])
    return "\n".join(lines)


def append_debug_log(reports: list[dict[str, Any]]) -> None:
    log = DEBUG_LOG.read_text(encoding="utf-8")
    test_numbers = []
    for line in log.splitlines():
        if line.startswith("## Test "):
            parts = line.split()
            if len(parts) > 2 and parts[2].isdigit():
                test_numbers.append(int(parts[2]))
    test_number = max(test_numbers, default=0) + 1
    rows = []
    for r in reports:
        baseline = r["baseline_expanded_query"]
        decomposed = r["candidate_summary_before_fusion"]["candidate_recall"]
        rows.append(
            f"| `{r['query_identifier']}` | {baseline['candidate_recall']:.3f} → {decomposed:.3f} | "
            f"{baseline['recall_at_15']:.3f} → {r['recall_at_15']['recall']:.3f} | "
            f"{baseline['recall_at_30']:.3f} → {r['recall_at_30']['recall']:.3f} |"
        )
    rows = "\n".join(rows)
    section = f"""
## Test {test_number} — Selective query decomposition (completed run)

**Why it was run:** Complete the selective-expansion retrieval run after the earlier attempt stopped because the configured Qdrant hostname did not resolve.

**Retrieval setup:** For each 2–3 subqueries, retrieve raw BM25@5 and dense@20. Run the expanded form only when selected in the frozen JSON spec; otherwise use the original subquery. Candidate Recall is the unique result union. Direct rank-only RRF (`k=15`) produces Recall@15 and Recall@30. No reranking, answer generation, or raw-score addition.

**Results (expanded-query baseline → selective decomposition):**

| Query ID | Candidate Recall | Recall@15 | Recall@30 |
| --- | ---: | ---: | ---: |
{rows}

Subqueries and expansion decisions are in the JSON spec. Decisions were phrased from query wording without consulting labels or retrieved documents; earlier experiment outcomes were already known, so this remains a development comparison rather than a fully blind evaluation. The completed run supersedes the failed retrieval status in Test 7; Test 7 is retained as a record of that failed attempt. Precision is unavailable in this report; the active v3 gold questions and evidence mappings have been verified.

**Artifacts:**

- Frozen structured specification: [`selective_query_decomposition.json`](../../evals/experiments/selective_query_decomposition.json)
- Runner: [`selective_query_decomposition.py`](../../evals/experiments/selective_query_decomposition.py)
- Combined report: [`selective_query_decomposition.md`](../../evals/reports/selective_query_decomposition.md)
- Run status/history: [`selective_query_decomposition_status.md`](../../evals/reports/selective_query_decomposition_status.md)
- Previous expanded-query baseline: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)
- Per-query reports: [`reports directory`](../../evals/reports/selective_query_decomposition/)
"""
    if "## Next test\n" not in log:
        raise RuntimeError("Could not find Next test marker in debugging log")
    DEBUG_LOG.write_text(log.replace("## Next test\n", section + "\n## Next test\n"), encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    validate_spec(spec)
    dataset_records = {item["query_id"]: load_dataset_record(item) for item in spec["queries"]}
    print("Validated seven queries and their v3 label sources; loading existing cache metadata...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    reports = []
    try:
        for item in spec["queries"]:
            print(f"Processing {item['query_id']} with {len(item['subqueries'])} subqueries", flush=True)
            reports.append(run_query(item, dataset_records[item["query_id"]], retriever, version))
    finally:
        retriever.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for report in reports:
        path = REPORT_DIR / f"{report['query_identifier']}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        json.loads(path.read_text(encoding="utf-8"))
        print(f"Validated JSON: {path}", flush=True)
    SUMMARY_PATH.write_text(markdown_summary(reports), encoding="utf-8")
    print(f"Wrote summary: {SUMMARY_PATH}", flush=True)
    append_debug_log(reports)
    print(f"Updated experiment log: {DEBUG_LOG}", flush=True)


if __name__ == "__main__":
    main()
