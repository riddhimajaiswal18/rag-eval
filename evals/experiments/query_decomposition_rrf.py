"""Raw retrieval and RRF comparison for four fixed query decompositions.

Run from the repository root with the configured project environment. This
reads the v3 golden datasets and the active Qdrant index; it does not modify
gold labels, embeddings, corpus files, or the index.
"""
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

SINGLE_DATASET = "golden_single_paper_v3.jsonl"
CROSS_DATASET = "golden_cross_paper_v3.jsonl"
DATASETS = {
    SINGLE_DATASET: ROOT / "evals" / "datasets" / SINGLE_DATASET,
    CROSS_DATASET: ROOT / "evals" / "datasets" / CROSS_DATASET,
}
EXPERIMENTS: list[dict[str, Any]] = [
    {
        "query_id": "single_033", "dataset": SINGLE_DATASET,
        "query": "How is contrastive pre-training of text and code embeddings set up?",
        "subqueries": [
            "How is contrastive pre-training used to learn text embeddings?",
            "How is contrastive pre-training used to learn code embeddings?",
            "How are positive and negative training pairs constructed for contrastive pre-training of text and code embeddings?",
        ],
    },
    {
        "query_id": "single_061", "dataset": SINGLE_DATASET,
        "query": "How is the graph index built and used to answer global questions over a corpus?",
        "subqueries": [
            "How are documents, chunks or entities extracted and represented as nodes in a corpus graph index?",
            "How are relationships between nodes identified and stored as edges when building a graph index?",
            "How is a graph index traversed or queried to answer global questions requiring information across an entire corpus?",
        ],
    },
    {
        "query_id": "cross_001", "dataset": CROSS_DATASET,
        "query": "Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?",
        "subqueries": [
            "How does a generative reader use a latent-variable formulation to marginalize over retrieved Wikipedia documents when answering open-domain QA questions?",
            "How does a generative reader fuse information from multiple retrieved Wikipedia passages inside the decoder?",
            "How do document-level marginalization and decoder-level passage fusion differ in how they combine evidence for open-domain question answering?",
        ],
    },
    {
        "query_id": "cross_009", "dataset": CROSS_DATASET,
        "query": "What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?",
        "subqueries": [
            "How can a retrieval-augmented language model be improved by training or updating its model weights?",
            "How can a retrieval-augmented language model be improved when the underlying language model is a black box and its weights cannot be modified?",
            "What are the differences in optimization methods, constraints and trade-offs between weight-training approaches and black-box approaches to improving retrieval-augmented language models?",
        ],
    },
]
RRF_K = 15
FINAL_K = 15
BM25_K = 5
DENSE_K = 20
REPORT_DIR = ROOT / "evals" / "reports" / "query_decomposition_rrf"
SUMMARY_PATH = ROOT / "evals" / "reports" / "query_decomposition_rrf.md"


def find_golden_record(experiment: dict[str, Any]) -> dict[str, Any]:
    path = DATASETS[experiment["dataset"]]
    matches = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line).get("query") == experiment["query"]
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one exact query match in {experiment['dataset']}; found {len(matches)}"
        )
    record = matches[0]
    if record.get("query_id") != experiment["query_id"]:
        raise RuntimeError(
            f"Exact query resolved to unexpected query_id {record.get('query_id')!r}"
        )
    gold = record.get("gold_chunk_ids")
    if not isinstance(gold, list) or not gold or len(gold) != len(set(gold)):
        raise RuntimeError(f"Invalid or duplicate gold_chunk_ids for {experiment['query_id']}")
    return record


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
         "score": float(point.score), "document_id": point.payload.get("document_id"),
         "section_title": point.payload.get("section_title")}
        for point in response.points
    ]


def raw_bm25_search(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    return retriever._text_search(query, BM25_K, document_id=None)


def rrf(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]], limit: int
) -> list[dict[str, Any]]:
    """RRF with per-list contributions and stable first-seen tie breaking."""
    totals: dict[str, float] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    records: dict[str, dict[str, Any]] = {}
    first_seen: dict[str, int] = {}
    sequence = 0
    for label, ranked in ranked_lists:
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
            value = 1.0 / (RRF_K + rank)
            totals[chunk_id] += value
            contributions[chunk_id].append({
                "list": label, "rank": rank, "rrf_contribution": value,
            })
    ordered = sorted(totals, key=lambda cid: (-totals[cid], first_seen[cid]))[:limit]
    return [
        {**records[cid], "chunk_id": cid, "rrf_score": totals[cid],
         "rrf_contributions": contributions[cid]}
        for cid in ordered
    ]


def candidate_ids(lists: list[list[dict[str, Any]]]) -> set[str]:
    return {str(item["chunk_id"]) for ranked in lists for item in ranked if item.get("chunk_id")}


def summarize_fusion(
    candidates: set[str], ranked: list[dict[str, Any]], gold: set[str]
) -> dict[str, Any]:
    found = candidate_ids([ranked]) & gold
    final_ranks = {str(item["chunk_id"]): rank for rank, item in enumerate(ranked, 1)}
    return {
        "unique_candidates_before_fusion": len(candidates),
        "candidate_golden_found": sorted(candidates & gold),
        "candidate_golden_missed": sorted(gold - candidates),
        "candidate_recall": len(candidates & gold) / len(gold),
        "top_k": FINAL_K,
        "golden_found": sorted(found),
        "golden_missed": sorted(gold - found),
        "recall_at_15": len(found) / len(gold),
        "golden_final_ranks": {cid: final_ranks.get(cid) for cid in sorted(gold)},
        "golden_lost_between_candidates_and_top15": sorted((candidates & gold) - found),
        "ranking": [
            {"rank": rank, **item}
            for rank, item in enumerate(ranked, 1)
        ],
    }


def run_experiment(
    experiment: dict[str, Any], record: dict[str, Any], retriever: Retriever,
    corpus_version: str,
) -> dict[str, Any]:
    gold = set(record["gold_chunk_ids"])
    queries = [experiment["query"], *experiment["subqueries"]]
    raw_lists: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    print(f"Retrieving {experiment['query_id']}: original + 3 subqueries", flush=True)
    for query_index, query in enumerate(queries):
        query_label = "original" if query_index == 0 else f"subquery_{query_index}"
        for modality, results in (
            ("bm25", raw_bm25_search(retriever, query)),
            ("dense", raw_dense_search(retriever, query)),
        ):
            entries = []
            for rank, item in enumerate(results, 1):
                row = {
                    "query_identifier": query_label,
                    "query": query,
                    "retriever": modality,
                    "original_rank": rank,
                    "chunk_id": str(item.get("chunk_id", "")),
                    "raw_score": float(item.get("score", 0.0)),
                    "gold_match": str(item.get("chunk_id", "")) in gold,
                    "document_id": item.get("document_id"),
                    "section_title": item.get("section_title"),
                }
                entries.append(row)
                raw_lists.append(row)
            by_key[(query_label, modality)] = entries

    def list_summary(query_label: str, modality: str) -> dict[str, Any]:
        entries = by_key[(query_label, modality)]
        ids = {row["chunk_id"] for row in entries}
        return {
            "query_identifier": query_label,
            "retriever": modality,
            "requested_depth": BM25_K if modality == "bm25" else DENSE_K,
            "result_count": len(entries),
            "chunk_ids_in_rank_order": [row["chunk_id"] for row in entries],
            "golden_found": sorted(ids & gold),
            "golden_missed": sorted(gold - ids),
            "candidate_recall": len(ids & gold) / len(gold),
        }

    list_summaries = [
        list_summary(label, modality)
        for label in ["original", "subquery_1", "subquery_2", "subquery_3"]
        for modality in ["bm25", "dense"]
    ]
    original_raw_lists = [by_key[("original", "bm25")], by_key[("original", "dense")]]
    decomposed_raw_lists = [
        by_key[(f"subquery_{i}", modality)]
        for i in range(1, 4) for modality in ("bm25", "dense")
    ]
    original_candidates = candidate_ids(original_raw_lists)
    decomposed_candidates = candidate_ids(decomposed_raw_lists)

    # Fuse each modality across all of its subqueries without dropping any
    # candidates, then fuse the two complete modality rankings.
    bm25_intermediate = rrf(
        [(f"subquery_{i}_bm25", by_key[(f"subquery_{i}", "bm25")]) for i in range(1, 4)],
        sum(len(by_key[(f"subquery_{i}", "bm25")]) for i in range(1, 4)),
    )
    dense_intermediate = rrf(
        [(f"subquery_{i}_dense", by_key[(f"subquery_{i}", "dense")]) for i in range(1, 4)],
        sum(len(by_key[(f"subquery_{i}", "dense")]) for i in range(1, 4)),
    )
    original_fused = rrf(
        [("original_bm25", by_key[("original", "bm25")]),
         ("original_dense", by_key[("original", "dense")])],
        FINAL_K,
    )
    hierarchical_fused = rrf(
        [("decomposed_bm25_rrf", bm25_intermediate),
         ("decomposed_dense_rrf", dense_intermediate)], FINAL_K,
    )
    direct_fused = rrf(
        [(f"subquery_{i}_{modality}", by_key[(f"subquery_{i}", modality)])
         for i in range(1, 4) for modality in ("bm25", "dense")], FINAL_K,
    )

    subquery_analysis = []
    subquery_candidates: dict[int, set[str]] = {}
    for i in range(1, 4):
        bm25_ids = candidate_ids([by_key[(f"subquery_{i}", "bm25")]])
        dense_ids = candidate_ids([by_key[(f"subquery_{i}", "dense")]])
        combined = bm25_ids | dense_ids
        subquery_candidates[i] = combined
        subquery_analysis.append({
            "query_identifier": f"subquery_{i}",
            "query": experiment["subqueries"][i - 1],
            "bm25_golden_found": sorted(bm25_ids & gold),
            "dense_golden_found": sorted(dense_ids & gold),
            "combined_golden_found": sorted(combined & gold),
            "combined_candidate_recall": len(combined & gold) / len(gold),
        })
    overlaps = []
    for left in range(1, 4):
        for right in range(left + 1, 4):
            shared = subquery_candidates[left] & subquery_candidates[right]
            overlaps.append({
                "pair": [f"subquery_{left}", f"subquery_{right}"],
                "shared_candidate_count": len(shared),
                "shared_golden_chunk_ids": sorted(shared & gold),
                "left_only_golden_chunk_ids": sorted((subquery_candidates[left] - subquery_candidates[right]) & gold),
                "right_only_golden_chunk_ids": sorted((subquery_candidates[right] - subquery_candidates[left]) & gold),
            })

    strategies = {
        "original_baseline": summarize_fusion(
            original_candidates, original_fused, gold),
        "hierarchical_rrf": summarize_fusion(
            decomposed_candidates, hierarchical_fused, gold),
        "direct_rrf": summarize_fusion(
            decomposed_candidates, direct_fused, gold),
    }
    return {
        "experiment": "query_decomposition_rrf",
        "dataset_filename": experiment["dataset"],
        "query_identifier": experiment["query_id"],
        "dataset_version": record.get("dataset_version"),
        "original_query": experiment["query"],
        "subqueries": experiment["subqueries"],
        "gold_chunk_ids": record["gold_chunk_ids"],
        "golden_chunk_count": len(gold),
        "retrieval_configuration": {
            "corpus_version": corpus_version,
            "bm25_depth": BM25_K,
            "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "final_chunk_budget": FINAL_K,
            "ranking": "Raw Qdrant ranks; no reranking. RRF uses ranks only; raw modality scores are not combined.",
            "tie_breaking": "stable first-seen order; query/list traversal order is recorded in contributions",
        },
        "experiment_a": {
            "raw_result_occurrence_count": len(raw_lists),
            "raw_results": raw_lists,
            "retrieval_lists": list_summaries,
            "original_candidate_summary": {
                "unique_candidate_count": len(original_candidates),
                "golden_found": sorted(original_candidates & gold),
                "golden_missed": sorted(gold - original_candidates),
                "candidate_recall": len(original_candidates & gold) / len(gold),
            },
            "decomposed_candidate_summary": {
                "unique_candidate_count": len(decomposed_candidates),
                "golden_found": sorted(decomposed_candidates & gold),
                "golden_missed": sorted(gold - decomposed_candidates),
                "candidate_recall": len(decomposed_candidates & gold) / len(gold),
            },
            "subquery_analysis": subquery_analysis,
            "subquery_candidate_overlap": overlaps,
            "complementary_golden_evidence_found": any(
                row["left_only_golden_chunk_ids"] or row["right_only_golden_chunk_ids"]
                for row in overlaps
            ),
        },
        "experiment_b": {
            "strategies": strategies,
            "hierarchical_intermediate_rankings": {
                "bm25": bm25_intermediate,
                "dense": dense_intermediate,
            },
        },
    }


def fmt_ids(values: list[str]) -> str:
    return ", ".join(values) if values else "—"


def markdown_report(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Query Decomposition + RRF Comparison", "",
        "Retrieval evidence coverage only. Raw BM25@5 and dense@20 lists are preserved, including duplicate chunk occurrences across lists. No reranking, answer generation, precision, or answer quality is evaluated.", "",
        "RRF uses k=15, rank contributions only, stable first-seen tie breaking, and a final budget of 15 unique chunks. Raw BM25 and dense scores are not combined.", "",
        "## Results", "",
        "| Query ID | Dataset | Gold count | Original candidate Recall | Decomposed candidate Recall | Baseline Recall@15 | Hierarchical Recall@15 | Direct Recall@15 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        a, b = report["experiment_a"], report["experiment_b"]["strategies"]
        lines.append(
            f"| {report['query_identifier']} | {report['dataset_filename']} | {report['golden_chunk_count']} | "
            f"{a['original_candidate_summary']['candidate_recall']:.3f} | "
            f"{a['decomposed_candidate_summary']['candidate_recall']:.3f} | "
            f"{b['original_baseline']['recall_at_15']:.3f} | "
            f"{b['hierarchical_rrf']['recall_at_15']:.3f} | {b['direct_rrf']['recall_at_15']:.3f} |"
        )
    for report in reports:
        a, b = report["experiment_a"], report["experiment_b"]["strategies"]
        lines.extend(["", f"## {report['query_identifier']}: {report['original_query']}", "",
                      f"Dataset: `{report['dataset_filename']}`; query identifier: `{report['query_identifier']}`; golden chunk count: **{report['golden_chunk_count']}**.", "",
                      "### Raw list evidence", "",
                      "| Query/list | Retriever | Results | Golden found | Candidate Recall |", "|---|---|---:|---|---:|"])
        for item in a["retrieval_lists"]:
            lines.append(
                f"| {item['query_identifier']} | {item['retriever']} | {item['result_count']} | "
                f"{fmt_ids(item['golden_found'])} | {item['candidate_recall']:.3f} |"
            )
        lines.extend(["", "Subquery golden coverage and overlap:", "",
                      "| Subquery | BM25 gold | Dense gold | Combined gold | Candidate Recall |", "|---|---|---|---|---:|"])
        for item in a["subquery_analysis"]:
            lines.append(
                f"| {item['query_identifier']} | {fmt_ids(item['bm25_golden_found'])} | "
                f"{fmt_ids(item['dense_golden_found'])} | {fmt_ids(item['combined_golden_found'])} | "
                f"{item['combined_candidate_recall']:.3f} |"
            )
        lines.extend(["", "| Subquery pair | Shared candidates | Shared gold | Left-only gold | Right-only gold |", "|---|---:|---|---|---|"])
        for item in a["subquery_candidate_overlap"]:
            lines.append(
                f"| {' / '.join(item['pair'])} | {item['shared_candidate_count']} | "
                f"{fmt_ids(item['shared_golden_chunk_ids'])} | "
                f"{fmt_ids(item['left_only_golden_chunk_ids'])} | "
                f"{fmt_ids(item['right_only_golden_chunk_ids'])} |"
            )
        lines.extend(["", f"Decomposition adds complementary golden evidence across subqueries: **{'yes' if a['complementary_golden_evidence_found'] else 'no'}**.",
                      f"Combined decomposed candidate Recall changes from {a['original_candidate_summary']['candidate_recall']:.3f} (original; {a['original_candidate_summary']['unique_candidate_count']} unique candidates) to {a['decomposed_candidate_summary']['candidate_recall']:.3f} (decomposed; {a['decomposed_candidate_summary']['unique_candidate_count']} unique candidates).",
                      "", "### Fusion results", "",
                      "| Strategy | Candidate Recall | Candidates | Recall@15 | Found gold | Missed gold | Gold ranks | Lost at top 15 |",
                      "|---|---:|---:|---:|---|---|---|---:|"])
        for strategy_name, item in b.items():
            ranks = "; ".join(f"{cid}: {rank if rank is not None else '—'}" for cid, rank in item["golden_final_ranks"].items())
            lines.append(
                f"| {strategy_name} | {item['candidate_recall']:.3f} | {item['unique_candidates_before_fusion']} | "
                f"{item['recall_at_15']:.3f} | {fmt_ids(item['golden_found'])} | {fmt_ids(item['golden_missed'])} | "
                f"{ranks} | {len(item['golden_lost_between_candidates_and_top15'])} |"
            )
        best_sub = max(a["subquery_analysis"], key=lambda x: (len(x["combined_golden_found"]), -int(x["query_identifier"].split("_")[-1])))
        max_retained = max(len(item["golden_found"]) for item in b.values())
        best_strategies = [name for name, item in b.items() if len(item["golden_found"]) == max_retained]
        baseline_recall = b["original_baseline"]["recall_at_15"]
        decomp_best = max(b["hierarchical_rrf"]["recall_at_15"], b["direct_rrf"]["recall_at_15"])
        lines.extend(["", f"Subquery retrieving the most gold: **{best_sub['query_identifier']}** ({len(best_sub['combined_golden_found'])}/{report['golden_chunk_count']}; {fmt_ids(best_sub['combined_golden_found'])}).",
                      f"Fusion retaining the most gold: **{', '.join(best_strategies)}** ({max_retained}/{report['golden_chunk_count']}).",
                      f"Best decomposed Recall@15 versus baseline: **{decomp_best:.3f} vs {baseline_recall:.3f}** ({'improved' if decomp_best > baseline_recall else 'equal' if decomp_best == baseline_recall else 'lower'}).",
                      ""])
    lines.extend(["", "## Interpretation limits", "",
                  "Recall is calculated against all golden chunk IDs in the exact matching v3 record for each query. Results describe retrieval and evidence coverage; they do not establish precision, answer quality, or faithfulness.", ""])
    return "\n".join(lines)


def main() -> None:
    load_dotenv(ROOT / ".env")
    records = {item["query_id"]: find_golden_record(item) for item in EXPERIMENTS}
    print("Validating existing embedding cache and active corpus version...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    reports = []
    try:
        for experiment in EXPERIMENTS:
            reports.append(run_experiment(experiment, records[experiment["query_id"]], retriever, version))
    finally:
        retriever.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for report in reports:
        path = REPORT_DIR / f"{report['query_identifier']}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        json.loads(path.read_text(encoding="utf-8"))
        print(f"Validated JSON: {path}", flush=True)
    SUMMARY_PATH.write_text(markdown_report(reports), encoding="utf-8")
    print(f"Wrote summary: {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
