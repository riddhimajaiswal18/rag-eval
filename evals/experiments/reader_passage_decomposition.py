"""Isolated retrieval-only decomposition and RRF experiment for single_022."""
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

DATASET = ROOT / "evals/datasets/golden_single_paper_v3.jsonl"
GOLD_CHUNK_IDS = {
    "2007.01282::s001::introduction::c000",
    "2007.01282::s000::abstract::c000",
    "2007.01282::s005::experiments::c000",
}
SUBQUERIES = [
    "How does increasing the number of retrieved passages affect the reader's performance or answer accuracy in retrieval-augmented question answering?",
    "Why does providing a reader with more retrieved passages improve its ability to answer questions? How does additional passage evidence improve the chance of finding relevant information?",
    "What happens to reader performance as the number of retrieved passages increases, and are there diminishing returns or negative effects from adding irrelevant passages?",
]
RRF_K = 15
TOP_K = 15
OUTPUT_JSON = ROOT / "evals/reports/reader_passage_decomposition.json"
OUTPUT_MD = ROOT / "evals/reports/reader_passage_decomposition.md"


def get_record() -> dict[str, Any]:
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    matches = [row for row in rows if row.get("query_id") == "single_022"]
    if len(matches) != 1 or set(matches[0].get("gold_chunk_ids", [])) != GOLD_CHUNK_IDS:
        raise RuntimeError("single_022 must occur once and match the exact three v3 golden chunk IDs")
    return matches[0]


def raw_dense_search(retriever: Retriever, query: str, limit: int) -> list[dict[str, Any]]:
    vector = retriever.encode_query(query)
    response = retriever.client.query_points(
        collection_name=retriever.collection, query=vector, using="dense",
        query_filter=retriever._filter(), limit=limit, with_payload=True,
    )
    return [{"chunk_id": str(p.payload.get("chunk_id", "")), "score": float(p.score),
             "document_id": p.payload.get("document_id"), "section_title": p.payload.get("section_title")}
            for p in response.points]


def rrf(lists: list[tuple[str, list[dict[str, Any]]]], limit: int) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    first_seen: dict[str, int] = {}
    records: dict[str, dict[str, Any]] = {}
    seq = 0
    for label, ranked in lists:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            cid = str(item.get("chunk_id", ""))
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if cid not in scores:
                scores[cid] = 0.0
                contributions[cid] = []
                records[cid] = item
                first_seen[cid] = seq
                seq += 1
            value = 1.0 / (RRF_K + rank)
            scores[cid] += value
            contributions[cid].append({"list": label, "rank": rank, "rrf_contribution": value})
    ordered = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))[:limit]
    return [{**records[cid], "chunk_id": cid, "rrf_score": scores[cid],
             "rrf_contributions": contributions[cid]} for cid in ordered]


def analyze_fusion(candidates: set[str], ranked: list[dict[str, Any]]) -> dict[str, Any]:
    found = {str(x["chunk_id"]) for x in ranked} & GOLD_CHUNK_IDS
    ranks = {str(x["chunk_id"]): i for i, x in enumerate(ranked, 1)}
    return {"unique_candidates_before_fusion": len(candidates), "top_k": TOP_K,
            "found": sorted(found), "missed": sorted(GOLD_CHUNK_IDS - found),
            "recall_at_15": len(found) / len(GOLD_CHUNK_IDS),
            "golden_final_ranks": {cid: ranks.get(cid) for cid in sorted(GOLD_CHUNK_IDS)},
            "golden_lost_between_candidates_and_top15": sorted((candidates & GOLD_CHUNK_IDS) - found),
            "ranking": [{"rank": i, **x} for i, x in enumerate(ranked, 1)]}


def main() -> None:
    load_dotenv(ROOT / ".env")
    record = get_record()
    queries = [record["query"], *SUBQUERIES]
    print("Validating existing embedding cache and corpus version...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    raw: list[dict[str, Any]] = []
    try:
        for qi, query in enumerate(queries):
            print(f"Retrieving query {qi + 1}/{len(queries)}: BM25@5 and dense@20", flush=True)
            for modality, items in (("bm25", retriever._text_search(query, 5, document_id=None)),
                                    ("dense", raw_dense_search(retriever, query, 20))):
                raw.extend({"query": query, "query_type": "original" if qi == 0 else f"subquery_{qi}",
                            "retriever": modality, "original_rank": rank,
                            "chunk_id": item["chunk_id"], "raw_score": item["score"],
                            "gold_match": item["chunk_id"] in GOLD_CHUNK_IDS,
                            "document_id": item.get("document_id"), "section_title": item.get("section_title")}
                           for rank, item in enumerate(items, 1))
    finally:
        retriever.close()

    lists = {(q, m): sorted([x for x in raw if x["query"] == q and x["retriever"] == m], key=lambda x: x["original_rank"])
             for q in queries for m in ("bm25", "dense")}
    def as_ranked(key: tuple[str, str]) -> list[dict[str, Any]]:
        return [{"chunk_id": x["chunk_id"], "score": x["raw_score"], "document_id": x["document_id"],
                 "section_title": x["section_title"]} for x in lists[key]]
    raw_summary = []
    for query in queries:
        for modality in ("bm25", "dense"):
            rows = lists[(query, modality)]
            ids = [x["chunk_id"] for x in rows]
            raw_summary.append({"query": query, "query_type": "original" if query == queries[0] else f"subquery_{queries.index(query)}",
                                "retriever": modality, "results": len(rows), "gold_matches": sorted(set(ids) & GOLD_CHUNK_IDS),
                                "unique_candidates": len(set(ids)),
                                "candidate_recall": len(set(ids) & GOLD_CHUNK_IDS) / len(GOLD_CHUNK_IDS), "chunk_ids": ids})
    query_union = {}
    for query in queries:
        ids = {x["chunk_id"] for m in ("bm25", "dense") for x in lists[(query, m)]}
        query_union[query] = ids
    overlaps = {f"subquery_{i}-subquery_{j}": sorted(query_union[queries[i]] & query_union[queries[j]])
                for i in range(1, 4) for j in range(i + 1, 4)}
    all_candidates = set(x["chunk_id"] for x in raw)
    orig_lists = [("original_bm25", as_ranked((queries[0], "bm25"))), ("original_dense", as_ranked((queries[0], "dense")))]
    hierarchical_bm = rrf([(f"subquery_{i}_bm25", as_ranked((queries[i], "bm25"))) for i in range(1, 4)], 15)
    hierarchical_dense = rrf([(f"subquery_{i}_dense", as_ranked((queries[i], "dense"))) for i in range(1, 4)], 60)
    strategies = {
        "original_baseline": (set(x["chunk_id"] for pair in orig_lists for x in pair[1]), rrf(orig_lists, TOP_K)),
        "hierarchical_rrf": (set(x["chunk_id"] for i in range(1, 4) for m in ("bm25", "dense") for x in as_ranked((queries[i], m))),
                             rrf([("decomposed_bm25_rrf", hierarchical_bm), ("decomposed_dense_rrf", hierarchical_dense)], TOP_K)),
        "direct_rrf": (set(x["chunk_id"] for i in range(1, 4) for m in ("bm25", "dense") for x in as_ranked((queries[i], m))),
                       rrf([(f"subquery_{i}_{m}", as_ranked((queries[i], m))) for i in range(1, 4) for m in ("bm25", "dense")], TOP_K)),
    }
    fusion = {name: analyze_fusion(candidates, ranked) for name, (candidates, ranked) in strategies.items()}
    out = {"experiment": "reader_passage_decomposition", "query_id": "single_022", "original_query": queries[0],
           "subqueries": SUBQUERIES, "gold_chunk_ids": sorted(GOLD_CHUNK_IDS), "rrf_k": RRF_K, "final_chunk_budget": TOP_K,
           "retrieval": "raw Qdrant BM25 text and dense; no reranking; raw occurrences preserved",
           "raw_results": raw, "raw_list_summary": raw_summary, "subquery_candidate_overlaps": overlaps,
           "candidate_unique_union_all_lists": len(all_candidates), "candidate_golden_found": sorted(all_candidates & GOLD_CHUNK_IDS),
           "candidate_golden_missed": sorted(GOLD_CHUNK_IDS - all_candidates), "fusion_strategies": fusion}
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    best_sub = max(range(1, 4), key=lambda i: len(set().union(*(set(x["chunk_ids"]) & GOLD_CHUNK_IDS for x in raw_summary if x["query_type"] == f"subquery_{i}"))))
    sub_counts = {f"subquery_{i}": len(set().union(*(set(x["chunk_ids"]) & GOLD_CHUNK_IDS for x in raw_summary if x["query_type"] == f"subquery_{i}"))) for i in range(1, 4)}
    best_fusion = max(fusion, key=lambda n: len(fusion[n]["found"]))
    lines = ["# Reader passage retrieval decomposition", "", f"Query: {queries[0]}", "",
             "Retrieval only: raw BM25@5 and dense@20; no LLM, answer generation, reranking, or precision calculation.", "",
             "## Raw retrieval", "", "| Query | Retriever | Results | Unique chunks | Golden chunks (candidate Recall) |", "|---|---:|---:|---:|---|"]
    lines += [f"| {x['query_type']} | {x['retriever']} | {x['results']} | {x['unique_candidates']} | {', '.join(x['gold_matches']) or 'none'} ({x['candidate_recall']:.3f}) |" for x in raw_summary]
    lines += ["", f"Unique candidates across all six subquery lists: **{len(set(x['chunk_id'] for i in range(1,4) for m in ('bm25','dense') for x in as_ranked((queries[i],m))))}**.",
              f"Subquery golden-hit counts (union of BM25 and dense): `{json.dumps(sub_counts)}`. Subquery {best_sub} finds the most golden chunks; the top result is tied.",
              "", "## Subquery overlap", "", "| Pair | Shared candidate chunks |", "|---|---:|"]
    lines += [f"| {pair} | {len(ids)} |" for pair, ids in overlaps.items()]
    subquery_gold = [query_union[queries[i]] & GOLD_CHUNK_IDS for i in range(1, 4)]
    complements = len(set().union(*subquery_gold)) > max(map(len, subquery_gold))
    lines += ["", f"Subqueries provide complementary golden evidence: **{'yes' if complements else 'no'}**.",
              "", "## RRF evaluation", "", "RRF uses k=15; each strategy returns 15 unique chunks. Golden rank `—` means absent.", "",
              "| Strategy | Candidate unique | Found | Missed | Recall@15 | Golden final ranks | Lost after fusion |", "|---|---:|---:|---|---:|---|---|"]
    for name, result in fusion.items():
        ranks = "; ".join(f"{cid}: {result['golden_final_ranks'][cid] or '—'}" for cid in sorted(GOLD_CHUNK_IDS))
        lines.append(f"| {name} | {result['unique_candidates_before_fusion']} | {len(result['found'])}/3 | {len(result['missed'])} | {result['recall_at_15']:.3f} | {ranks} | {len(result['golden_lost_between_candidates_and_top15'])} |")
    max_found = max(len(x["found"]) for x in fusion.values())
    winners = [n for n,x in fusion.items() if len(x["found"]) == max_found]
    lines += ["", f"Strategy retaining the most golden chunks: **{', '.join(winners)}** ({max_found}/3).", "",
              "Candidate retrieval may contain repeated chunk IDs across lists; raw occurrences and their ranks/scores are retained in the JSON report. No precision or answer-quality claim is made.", ""]
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}", flush=True)
    print(f"Wrote {OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
