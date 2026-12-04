"""One-off raw BM25/dense retrieval comparison for unsupervised vs supervised retrievers.

Run from the repository root with the configured project Python environment.
Reads the existing embedding metadata and Qdrant collection; does not write to
the index, regenerate embeddings, use relevance labels, or generate answers.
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


ORIGINAL_QUERY = (
    "Unsupervised versus supervised training of dense retrievers: how does learning "
    "from a masked-LM signal differ from learning from question-passage pairs?"
)
SUBQUERIES = [
    "How are dense retrievers trained using an unsupervised masked language modeling "
    "(MLM) signal, and how does this signal help learn dense representations for retrieval?",
    "How are dense retrievers trained using supervised question-passage pairs, and how "
    "do these pairs teach the retriever to distinguish relevant passages from irrelevant ones?",
]
RRF_K = 60
OUTPUT_PATH = ROOT / "evals" / "reports" / "unsup_vs_sup_retrieval.json"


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
    results = retriever._text_search(query, limit, document_id=None)
    return [
        {"chunk_id": str(item.get("chunk_id", "")),
         "score": float(item.get("score", 0.0)),
         "document_id": item.get("document_id"),
         "section_title": item.get("section_title"),
         "text": item.get("text", "")}
        for item in results
    ]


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
    return [{**records[cid], "rrf_score": scores[cid]} for cid in ordered]


def deduplicate(lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Union ranked lists by chunk ID, preserving first occurrence and raw score."""
    records: dict[str, dict[str, Any]] = {}
    for ranked in lists:
        for item in ranked:
            chunk_id = str(item.get("chunk_id", ""))
            if chunk_id and chunk_id not in records:
                records[chunk_id] = item
    return list(records.values())


def mark_results(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    marked = []
    for rank, item in enumerate(items, start=1):
        is_rrf = "rrf_score" in item
        marked.append({
            "rank": rank,
            "chunk_id": str(item.get("chunk_id", "")),
            "score": float(item.get("rrf_score", item.get("score", 0.0))),
            "score_type": "rrf" if is_rrf else "qdrant_raw",
            "document_id": item.get("document_id"),
            "section_title": item.get("section_title"),
            "text": item.get("text", ""),
        })
    return marked


def ids(items: list[dict[str, Any]]) -> set[str]:
    return {str(item.get("chunk_id", "")) for item in items if item.get("chunk_id")}


def main() -> None:
    load_dotenv(ROOT / ".env")
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    queries = [ORIGINAL_QUERY, *SUBQUERIES]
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

    original_fused = rrf([runs[0]["bm25"], runs[0]["dense"]], 15)
    # Same two-stage procedure as cross_013: fuse each modality across both
    # subqueries, then combine the modality rankings with equal RRF voting.
    decomposed_bm25 = rrf([runs[1]["bm25"], runs[2]["bm25"]], 40)
    decomposed_dense = rrf([runs[1]["dense"], runs[2]["dense"]], 40)
    decomposed_fused = rrf([decomposed_bm25, decomposed_dense], 15)

    original_candidates = ids(deduplicate([runs[0]["bm25"], runs[0]["dense"]]))
    decomposed_candidates = ids(deduplicate([
        runs[1]["bm25"], runs[1]["dense"], runs[2]["bm25"], runs[2]["dense"]
    ]))
    overlap = original_candidates & decomposed_candidates
    original_top = ids(original_fused)
    decomposed_top = ids(decomposed_fused)

    output = {
        "experiment": "unsupervised_vs_supervised_dense_retriever_training",
        "original_query": ORIGINAL_QUERY,
        "subqueries": [
            {"name": "unsupervised_mlm", "query": SUBQUERIES[0]},
            {"name": "supervised_question_passage_pairs", "query": SUBQUERIES[1]},
        ],
        "retrieval_settings": {
            "bm25_limit": 5,
            "dense_limit": 20,
            "reranking": False,
            "rrf_constant": RRF_K,
            "dense_model": retriever.model_name,
            "corpus_version": version,
        },
        "method": (
            "Raw Qdrant BM25 and dense retrieval; no cross-encoder reranking. Original "
            "RRF combines its BM25@5 and dense@20 lists. Decomposed RRF first fuses "
            "each modality across the two subqueries, then fuses the modality rankings. "
            "RRF uses 1/(60+rank), with stable first-seen tie breaking; raw scores are "
            "reported but never added to RRF scores."
        ),
        "coverage_and_overlap": {
            "original_unique_candidate_count_before_fusion": len(original_candidates),
            "decomposed_unique_candidate_count_before_fusion": len(decomposed_candidates),
            "candidate_overlap_count": len(overlap),
            "candidate_overlap_chunk_ids": sorted(overlap),
            "uniquely_retrieved_by_original_candidate_set": sorted(original_candidates - decomposed_candidates),
            "uniquely_retrieved_by_decomposed_candidate_set": sorted(decomposed_candidates - original_candidates),
            "original_fused_top15_count": len(original_top),
            "decomposed_fused_top15_count": len(decomposed_top),
            "fused_top15_overlap_count": len(original_top & decomposed_top),
            "fused_top15_overlap_chunk_ids": sorted(original_top & decomposed_top),
            "uniquely_in_original_fused_top15": sorted(original_top - decomposed_top),
            "uniquely_in_decomposed_fused_top15": sorted(decomposed_top - original_top),
            "interpretation": (
                "Candidate counts and overlap describe retrieval coverage only. Without "
                "gold chunk IDs or human relevance judgments, they do not establish "
                "which approach retrieved more relevant evidence."
            ),
        },
        "original_query_results": {
            "bm25_top5": mark_results(runs[0]["bm25"]),
            "dense_top20": mark_results(runs[0]["dense"]),
            "rrf_top15": mark_results(original_fused),
        },
        "subquery_1_results": {
            "bm25_top5": mark_results(runs[1]["bm25"]),
            "dense_top20": mark_results(runs[1]["dense"]),
        },
        "subquery_2_results": {
            "bm25_top5": mark_results(runs[2]["bm25"]),
            "dense_top20": mark_results(runs[2]["dense"]),
        },
        "merged_decomposed_results": {
            "bm25_rrf_union": mark_results(decomposed_bm25),
            "dense_rrf_union": mark_results(decomposed_dense),
            "rrf_top15": mark_results(decomposed_fused),
        },
        "relevance_labels_used": False,
        "recall_at_15": None,
        "answer_generation_performed": False,
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(f"\nUnique candidate count before fusion: original={len(original_candidates)}, decomposed={len(decomposed_candidates)}", flush=True)
    print(f"Candidate overlap={len(overlap)}; unique original={len(original_candidates - decomposed_candidates)}; unique decomposed={len(decomposed_candidates - original_candidates)}", flush=True)
    for title, ranked in (("Original RRF top 15", original_fused), ("Decomposed RRF top 15", decomposed_fused)):
        print(f"\n{title}:", flush=True)
        for rank, item in enumerate(ranked, start=1):
            print(f"{rank:>2}. {item['chunk_id']} score={item['rrf_score']:.6f}", flush=True)
    print(f"\nFull ranked results (JSON): {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
