"""One-off raw BM25/dense decomposition experiment for cross_013 only.

Run from the repository root with the project's configured Python environment.
This reads the existing embedding metadata and Qdrant collection; it does not
write to the index, regenerate embeddings, or modify retrieval behavior.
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


DATASET = ROOT / "evals" / "datasets" / "golden_cross_paper_v3.jsonl"
SUBQUERIES = [
    "How does corrective retrieval improve retrieved context through knowledge refinement, filtering and external web search, and how can claim recall and context precision diagnose retriever-side failures?",
    "How can faithfulness and noise sensitivity diagnose generator-side failures when a RAG generator receives relevant and irrelevant retrieved chunks?",
]
GOLD_CHUNK_IDS = {
    "2401.15884::s009::knowledge-refinement::c000",
    "2401.15884::s010::web-search::c000",
    "2408.08067::s009::retriever-metrics::c000",
    "2408.08067::s010::generator-metrics::c000",
    "2408.08067::s016::suggestions-to-rag-builders::c000",
}
RRF_K = 60
OUTPUT_PATH = ROOT / "evals" / "reports" / "cross_013_decomposition_live.json"


def get_record() -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matches = [record for record in records if record.get("query_id") == "cross_013"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one cross_013 record, found {len(matches)}")
    if set(matches[0].get("gold_chunk_ids", [])) != GOLD_CHUNK_IDS:
        raise RuntimeError("cross_013 dataset gold IDs differ from the supplied experiment IDs")
    return matches[0]


def raw_dense_search(retriever: Retriever, query: str, limit: int) -> list[dict[str, Any]]:
    """Run the existing Qdrant dense query without Retriever.search reranking."""
    vector = retriever.encode_query(query)
    response = retriever.client.query_points(
        collection_name=retriever.collection,
        query=vector,
        using="dense",
        query_filter=retriever._filter(),
        limit=limit,
        with_payload=True,
    )
    return [
        {"chunk_id": str(point.payload.get("chunk_id", "")),
         "score": float(point.score),
         "document_id": point.payload.get("document_id"),
         "section_title": point.payload.get("section_title"),
         "text": point.payload.get("text", "")}
        for point in response.points
    ]


def raw_bm25_search(retriever: Retriever, query: str, limit: int) -> list[dict[str, Any]]:
    """Use the Retriever's existing Qdrant text/BM25 implementation."""
    return retriever._text_search(query, limit, document_id=None)


def rrf(lists: list[list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    """Fuse ranks only, with RRF constant 60; ties use first-seen order."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    records: dict[str, dict[str, Any]] = {}
    sequence = 0
    for ranked in lists:
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            chunk_id = str(item.get("chunk_id", ""))
            if not chunk_id or chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            if chunk_id not in scores:
                scores[chunk_id] = 0.0
                first_seen[chunk_id] = sequence
                records[chunk_id] = item
                sequence += 1
            scores[chunk_id] += 1.0 / (RRF_K + rank)
    ordered = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))[:limit]
    return [
        {**records[cid], "rrf_score": scores[cid]}
        for cid in ordered
    ]


def mark_results(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"rank": rank, "chunk_id": str(item.get("chunk_id", "")),
         "score": float(item.get("rrf_score", item.get("score", 0.0))),
         "score_type": "rrf" if "rrf_score" in item else "qdrant_raw",
         "gold_match": str(item.get("chunk_id", "")) in GOLD_CHUNK_IDS,
         "document_id": item.get("document_id"),
         "section_title": item.get("section_title")}
        for rank, item in enumerate(items, start=1)
    ]


def count_matches(items: list[dict[str, Any]]) -> int:
    return len({str(item.get("chunk_id", "")) for item in items} & GOLD_CHUNK_IDS)


def main() -> None:
    load_dotenv(ROOT / ".env")
    record = get_record()  # Gold labels are read for validation/scoring only.
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    queries = [record["query"], *SUBQUERIES]
    try:
        runs: list[dict[str, Any]] = []
        for query_index, query in enumerate(queries):
            print(f"Retrieving query {query_index + 1}/3", flush=True)
            runs.append({
                "bm25": raw_bm25_search(retriever, query, 5),
                "dense": raw_dense_search(retriever, query, 20),
            })
    finally:
        retriever.close()

    # Original baseline: RRF over its raw BM25@5 and dense@20 lists.
    original_fused = rrf([runs[0]["bm25"], runs[0]["dense"]], 15)
    # Decomposition: RRF within each modality across the two query variants,
    # then RRF those modality rankings. This gives BM25 and dense equal voting
    # weight while retaining each modality's original depth limits.
    decomposed_bm25 = rrf([runs[1]["bm25"], runs[2]["bm25"]], 40)
    decomposed_dense = rrf([runs[1]["dense"], runs[2]["dense"]], 40)
    decomposed_fused = rrf([decomposed_bm25, decomposed_dense], 15)

    table = [
        ("Original query", count_matches(runs[0]["bm25"]), count_matches(runs[0]["dense"]),
         sum(item["chunk_id"] in GOLD_CHUNK_IDS for item in original_fused) / len(GOLD_CHUNK_IDS)),
        ("Decomposed query 1", count_matches(runs[1]["bm25"]), count_matches(runs[1]["dense"]), "N/A"),
        ("Decomposed query 2", count_matches(runs[2]["bm25"]), count_matches(runs[2]["dense"]), "N/A"),
        ("Merged decomposed results", count_matches(decomposed_bm25), count_matches(decomposed_dense),
         sum(item["chunk_id"] in GOLD_CHUNK_IDS for item in decomposed_fused) / len(GOLD_CHUNK_IDS)),
    ]
    print("\n| Retrieval approach | BM25 matches | Dense matches | Recall@15 |")
    print("| --- | ---: | ---: | ---: |")
    for name, bm25_matches, dense_matches, recall in table:
        rendered_recall = f"{recall:.3f}" if isinstance(recall, float) else recall
        print(f"| {name} | {bm25_matches} | {dense_matches} | {rendered_recall} |")
    print(
        "\nRanking: raw Qdrant BM25 and dense ranks; no cross-encoder reranking. "
        f"Fused rankings use reciprocal-rank fusion (RRF), constant k={RRF_K}. "
        "For the original query, RRF combines BM25@5 and dense@20. For decomposition, "
        "each modality first fuses the two subquery lists, then modality rankings are "
        "RRF-fused for the merged top 15. Raw BM25 and dense scores are never added. "
        "Recall@15 is unique gold chunk IDs in the fused top 15 divided by 5."
    )

    output = {
        "query_id": "cross_013",
        "original_query": record["query"],
        "subqueries": SUBQUERIES,
        "gold_chunk_ids": sorted(GOLD_CHUNK_IDS),
        "rrf_constant": RRF_K,
        "ranking_method": "raw per-modality results; RRF within modality across subqueries, then RRF across modalities; stable first-seen tie break",
        "summary": [
            {"approach": name, "bm25_matches": bm25, "dense_matches": dense,
             "recall_at_15": recall}
            for name, bm25, dense, recall in table
        ],
        "original_query": {
            "bm25_top5": mark_results(runs[0]["bm25"]),
            "dense_top20": mark_results(runs[0]["dense"]),
            "rrf_top15": mark_results(original_fused),
        },
        "decomposed_query_1": {
            "query": SUBQUERIES[0],
            "bm25_top5": mark_results(runs[1]["bm25"]),
            "dense_top20": mark_results(runs[1]["dense"]),
        },
        "decomposed_query_2": {
            "query": SUBQUERIES[1],
            "bm25_top5": mark_results(runs[2]["bm25"]),
            "dense_top20": mark_results(runs[2]["dense"]),
        },
        "merged_decomposed": {
            "bm25_rrf_union": mark_results(decomposed_bm25),
            "dense_rrf_union": mark_results(decomposed_dense),
            "rrf_top15": mark_results(decomposed_fused),
        },
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(f"\nFull ranked results (JSON): {OUTPUT_PATH}")
    lists = [
        ("Original BM25@5", output["original_query"]["bm25_top5"]),
        ("Original dense@20", output["original_query"]["dense_top20"]),
        ("Subquery 1 BM25@5", output["decomposed_query_1"]["bm25_top5"]),
        ("Subquery 1 dense@20", output["decomposed_query_1"]["dense_top20"]),
        ("Subquery 2 BM25@5", output["decomposed_query_2"]["bm25_top5"]),
        ("Subquery 2 dense@20", output["decomposed_query_2"]["dense_top20"]),
        ("Merged BM25 RRF", output["merged_decomposed"]["bm25_rrf_union"]),
        ("Merged dense RRF", output["merged_decomposed"]["dense_rrf_union"]),
        ("Merged RRF top15", output["merged_decomposed"]["rrf_top15"]),
        ("Original RRF top15", output["original_query"]["rrf_top15"]),
    ]
    for label, ranked in lists:
        print(f"\n{label}:")
        for item in ranked:
            marker = " GOLD" if item["gold_match"] else ""
            print(f"  {item['rank']:>2}. {item['chunk_id']} score={item['score']:.6f}{marker}")


if __name__ == "__main__":
    main()
