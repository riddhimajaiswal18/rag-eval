"""Run the seven user-supplied expanded queries against raw BM25 and dense search."""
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

DATASETS = {
    "golden_single_paper_v3.jsonl": ROOT / "evals/datasets/golden_single_paper_v3.jsonl",
    "golden_cross_paper_v3.jsonl": ROOT / "evals/datasets/golden_cross_paper_v3.jsonl",
}
EXPANDED_QUERIES: list[dict[str, Any]] = [
    {
        "query_id": "cross_013", "dataset": "golden_cross_paper_v3.jsonl",
        "original_query": "To find whether failures of a corrected RAG pipeline come from retriever or generator, which diagnostics apply?",
        "expanded_query": "How can failures in a Corrective Retrieval-Augmented Generation (CRAG) or corrected RAG pipeline be diagnosed and attributed to the retrieval component versus the generation component? What retrieval diagnostics evaluate document relevance, retrieval quality, recall, ranking and retrieval errors? What generation diagnostics evaluate answer correctness, faithfulness, hallucination, grounding and use of retrieved evidence? How can retrieval evaluation and generation evaluation distinguish retriever failures from generator failures?",
        "query_construction_note": "User marked the expansion as gold-informed; interpret as debugging evidence, not an unbiased baseline.",
    },
    {
        "query_id": "unsup_vs_sup_retrieval", "dataset": None,
        "original_query": "Unsupervised versus supervised training of dense retrievers: how does learning from a masked-LM signal differ from learning from question-passage pairs?",
        "expanded_query": "How do unsupervised and supervised training approaches differ for dense passage retrieval and neural information retrieval? How does unsupervised retriever pre-training use masked language modeling (MLM), masked-token prediction and self-supervised learning objectives to learn document representations? How does supervised retriever training use question-passage pairs, query-document relevance labels, positive and negative passages, contrastive learning and ranking losses? How do their training signals, objectives and learned embedding spaces differ?",
        "query_construction_note": "Expanded wording supplied by the user. Gold IDs come from the debugging log and were recorded after the earlier retrieval run; no exact v3 query record is claimed.",
        "gold_chunk_ids": [
            "2002.08909::s001::introduction::c000",
            "2002.08909::s003::approach::c000",
            "2002.08909::s009::injecting-inductive-biases-into-pre-training::c000",
            "2002.08909::s000::abstract::c000",
            "2004.04906::s005::training::c000",
            "2004.04906::s000::abstract::c000",
            "2004.04906::s001::introduction::c000",
        ],
    },
    {
        "query_id": "single_022", "dataset": "golden_single_paper_v3.jsonl",
        "original_query": "Why does the reader keep improving as more passages are retrieved?",
        "expanded_query": "Why does increasing the number of retrieved passages improve reader performance in retrieval-augmented question answering (Open-Domain QA)? How does the number of retrieved documents or evidence passages affect answer accuracy, evidence coverage and the probability of retrieving relevant information? How do additional passages provide complementary evidence and improve answer generation? Are there diminishing returns, context-window limitations, noise accumulation or performance degradation when too many irrelevant passages are included?",
        "query_construction_note": "Expanded wording supplied by the user; whether it was drafted before inspecting labels is unspecified.",
    },
    {
        "query_id": "single_033", "dataset": "golden_single_paper_v3.jsonl",
        "original_query": "How is contrastive pre-training of text and code embeddings set up?",
        "expanded_query": "How is contrastive learning used to pre-train joint text and code embeddings? How are text and code representations learned in a shared embedding space using contrastive objectives? How are positive and negative pairs constructed from natural-language descriptions, source code, documentation and code snippets? How are matching text-code pairs pulled closer and non-matching pairs pushed apart? What training objectives, similarity functions, batch construction strategies and negative sampling methods are used?",
        "query_construction_note": "Expanded wording supplied by the user; whether it was drafted before inspecting labels is unspecified.",
    },
    {
        "query_id": "single_061", "dataset": "golden_single_paper_v3.jsonl",
        "original_query": "How is the graph index built and used to answer global questions over a corpus?",
        "expanded_query": "How is a graph-based index constructed over a document corpus to support global question answering? How are documents processed to extract entities, concepts, relationships and communities, and how are these represented as graph nodes and edges? How are graph structures, entity relationships, community detection and hierarchical summaries used to represent corpus-wide information? How does graph retrieval, graph traversal and multi-hop reasoning help answer global questions that require synthesizing information across multiple documents?",
        "query_construction_note": "Expanded wording supplied by the user; whether it was drafted before inspecting labels is unspecified.",
    },
    {
        "query_id": "cross_001", "dataset": "golden_cross_paper_v3.jsonl",
        "original_query": "Two generative readers for open-domain QA condition on retrieved Wikipedia passages: one marginalizes over documents with a latent-variable formulation, the other fuses all passages in the decoder. How do they differ in combining evidence?",
        "expanded_query": "In retrieval-augmented open-domain question answering, how do generative readers combine evidence from multiple retrieved Wikipedia documents? How does a latent-variable approach marginalize over retrieved documents by treating the document as a latent variable and combining document-conditioned answer probabilities? How does a fusion-in-decoder (FiD) architecture encode retrieved passages separately and fuse their representations through the decoder's cross-attention mechanism? How do document-level marginalization and decoder-level passage fusion differ in evidence aggregation, conditioning, information sharing and answer generation?",
        "query_construction_note": "Expanded wording supplied by the user; whether it was drafted before inspecting labels is unspecified.",
    },
    {
        "query_id": "cross_009", "dataset": "golden_cross_paper_v3.jsonl",
        "original_query": "What changes when improving a retrieval-augmented LM requires training the model's weights versus when the LM is a black box?",
        "expanded_query": "How do optimization strategies for retrieval-augmented language models differ when the underlying language model can be fine-tuned versus when it is accessible only as a black-box API? How can model weights be updated through supervised fine-tuning, joint retriever-generator training, end-to-end optimization and gradient-based learning? How can a black-box language model be improved without modifying its parameters, using prompt engineering, query rewriting, retrieval optimization, reranking, context selection and external feedback? What are the differences in optimization objectives, gradient access, trainability, controllability and performance trade-offs?",
        "query_construction_note": "Expanded wording supplied by the user; whether it was drafted before inspecting labels is unspecified.",
    },
]
BM25_K = 5
DENSE_K = 20
RRF_K = 15
REPORT_DIR = ROOT / "evals/reports/expanded_query_retrieval"
SUMMARY_PATH = ROOT / "evals/reports/expanded_query_retrieval.md"
DEBUG_LOG = ROOT / "docs/experiments/chunk-retrieval-investigations.md"


def golden_record(item: dict[str, Any]) -> dict[str, Any] | None:
    if item["dataset"] is None:
        return None
    path = DATASETS[item["dataset"]]
    matches = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line).get("query_id") == item["query_id"]
        and json.loads(line).get("query") == item["original_query"]
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one exact {item['query_id']} match in {item['dataset']}; found {len(matches)}"
        )
    return matches[0]


def retrieve_dense(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    vector = retriever.encode_query(query)
    result = retriever.client.query_points(
        collection_name=retriever.collection, query=vector, using="dense",
        query_filter=retriever._filter(), limit=DENSE_K, with_payload=True,
    )
    return [
        {"chunk_id": str(point.payload.get("chunk_id", "")), "score": float(point.score),
         "document_id": point.payload.get("document_id"),
         "section_title": point.payload.get("section_title")}
        for point in result.points
    ]


def retrieve_bm25(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    return retriever._text_search(query, BM25_K, document_id=None)


def fuse_rrf(
    bm25: list[dict[str, Any]], dense: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    totals: dict[str, float] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    records: dict[str, dict[str, Any]] = {}
    first_seen: dict[str, int] = {}
    sequence = 0
    for label, ranked in (("bm25", bm25), ("dense", dense)):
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
            amount = 1.0 / (RRF_K + rank)
            totals[chunk_id] += amount
            contributions[chunk_id].append({
                "retriever": label, "original_rank": rank, "rrf_contribution": amount,
            })
    order = sorted(totals, key=lambda cid: (-totals[cid], first_seen[cid]))[:limit]
    return [
        {**records[cid], "chunk_id": cid, "rrf_score": totals[cid],
         "rrf_contributions": contributions[cid]}
        for cid in order
    ]


def make_report(
    item: dict[str, Any], record: dict[str, Any] | None,
    retriever: Retriever, corpus_version: str,
) -> dict[str, Any]:
    gold = set(record["gold_chunk_ids"] if record else item["gold_chunk_ids"])
    query = item["expanded_query"]
    print(f"Retrieving expanded query {item['query_id']}: BM25@5 + dense@20", flush=True)
    bm25 = retrieve_bm25(retriever, query)
    dense = retrieve_dense(retriever, query)
    raw_entries = []
    for modality, results in (("bm25", bm25), ("dense", dense)):
        for rank, row in enumerate(results, 1):
            raw_entries.append({
                "query_identifier": item["query_id"], "retriever": modality,
                "original_rank": rank, "chunk_id": str(row.get("chunk_id", "")),
                "raw_score": float(row.get("score", 0.0)),
                "gold_match": str(row.get("chunk_id", "")) in gold,
                "document_id": row.get("document_id"),
                "section_title": row.get("section_title"),
            })
    candidate_set = {row["chunk_id"] for row in raw_entries if row["chunk_id"]}
    fused = fuse_rrf(bm25, dense, 30)
    ranks = {str(row["chunk_id"]): rank for rank, row in enumerate(fused, 1)}
    def at_k(k: int) -> dict[str, Any]:
        ids = {str(row["chunk_id"]) for row in fused[:k]}
        hits = ids & gold
        return {
            "k": k, "golden_found": sorted(hits), "golden_missed": sorted(gold - hits),
            "recall": len(hits) / len(gold),
            "golden_final_ranks": {cid: ranks.get(cid) for cid in sorted(gold)},
        }
    return {
        "experiment": "expanded_query_retrieval",
        "query_identifier": item["query_id"],
        "dataset_filename": item["dataset"],
        "label_provenance": (
            f"Exact query_id/query record in {item['dataset']}"
            if record else "Seven gold chunk IDs recorded in docs/experiments/chunk-retrieval-investigations.md after the earlier retrieval run; standalone query has no exact dataset record."
        ),
        "original_query": item["original_query"],
        "expanded_query": query,
        "query_construction_note": item["query_construction_note"],
        "gold_chunk_ids": sorted(gold),
        "golden_chunk_count": len(gold),
        "retrieval_configuration": {
            "corpus_version": corpus_version,
            "bm25_depth": BM25_K, "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "fusion": "Rank-only RRF over this expanded query's BM25 and dense lists; raw scores are not combined.",
            "tie_breaking": "first-seen order (BM25 list before dense list)",
            "candidate_pool_max_occurrences": BM25_K + DENSE_K,
            "top30_note": "BM25@5 plus dense@20 yield at most 25 result occurrences; unique top-30 therefore covers the full raw candidate union.",
        },
        "raw_results": raw_entries,
        "retrieval_lists": {
            "bm25_top5": {
                "results": bm25,
                "golden_found": sorted({str(x.get('chunk_id','')) for x in bm25} & gold),
            },
            "dense_top20": {
                "results": dense,
                "golden_found": sorted({str(x.get('chunk_id','')) for x in dense} & gold),
            },
        },
        "candidate_summary_before_fusion": {
            "unique_candidate_count": len(candidate_set),
            "golden_found": sorted(candidate_set & gold),
            "golden_missed": sorted(gold - candidate_set),
            "candidate_recall": len(candidate_set & gold) / len(gold),
        },
        "rrf_ranking_top30": [
            {"rank": rank, **row, "gold_match": str(row["chunk_id"]) in gold}
            for rank, row in enumerate(fused, 1)
        ],
        "recall_at_15": at_k(15),
        "recall_at_30": at_k(30),
        "golden_chunks_lost_at_15": sorted((candidate_set & gold) - set(at_k(15)["golden_found"])),
        "golden_chunks_lost_at_30": sorted((candidate_set & gold) - set(at_k(30)["golden_found"])),
    }


def render_summary(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Expanded Query Retrieval Results", "",
        "Each supplied expanded query was used as the retrieval input. Raw BM25@5 and dense@20 results are preserved. Candidate Recall is computed over their unique union. Recall@15 and Recall@30 use rank-only RRF (`k=15`) over those two lists.", "",
        "There are at most 25 raw result occurrences per expanded query (5 BM25 + 20 dense), so RRF@30 contains the full unique candidate union and Recall@30 equals candidate Recall.", "",
        "Precision is not calculated in this report. The verified gold evidence IDs define positive relevance; retrieved chunks outside the gold IDs are not positive matches.", "",
        "| Query ID | Dataset / label source | Gold count | Candidate Recall | Recall@15 | Recall@30 | Gold found by RRF@30 | Gold missed in candidates |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for report in reports:
        source = report["dataset_filename"] or "post-run gold IDs in debugging log"
        lines.append(
            f"| {report['query_identifier']} | {source} | {report['golden_chunk_count']} | "
            f"{report['candidate_summary_before_fusion']['candidate_recall']:.3f} | "
            f"{report['recall_at_15']['recall']:.3f} | {report['recall_at_30']['recall']:.3f} | "
            f"{', '.join(report['recall_at_30']['golden_found']) or '—'} | "
            f"{', '.join(report['candidate_summary_before_fusion']['golden_missed']) or '—'} |"
        )
    for report in reports:
        lines.extend([
            "", f"## {report['query_identifier']}", "",
            f"Original: {report['original_query']}", "",
            f"Expanded retrieval input: {report['expanded_query']}", "",
            f"Gold count: **{report['golden_chunk_count']}**. Label source: {report['label_provenance']}", "",
            f"BM25@5 gold: {', '.join(report['retrieval_lists']['bm25_top5']['golden_found']) or '—'}",
            f"Dense@20 gold: {', '.join(report['retrieval_lists']['dense_top20']['golden_found']) or '—'}",
            f"Candidate Recall: {report['candidate_summary_before_fusion']['candidate_recall']:.3f} "
            f"({len(report['candidate_summary_before_fusion']['golden_found'])}/{report['golden_chunk_count']}); "
            f"Recall@15: {report['recall_at_15']['recall']:.3f}; Recall@30: {report['recall_at_30']['recall']:.3f}.",
            f"Gold missed from candidates: {', '.join(report['candidate_summary_before_fusion']['golden_missed']) or 'none'}.",
            f"Gold found by RRF@15: {', '.join(report['recall_at_15']['golden_found']) or 'none'}.",
            f"Gold found by RRF@30: {', '.join(report['recall_at_30']['golden_found']) or 'none'}.",
        ])
    lines.extend(["", "## Interpretation limits", "",
                  "The first expansion is explicitly marked gold-informed. For the other user-supplied expansions, the record does not establish whether wording was created before inspecting labels. These retrieval results are evidence coverage only; they do not measure precision, answer quality, or faithfulness.", ""])
    return "\n".join(lines)


def update_debug_log(reports: list[dict[str, Any]]) -> None:
    log = DEBUG_LOG.read_text(encoding="utf-8")
    if "## Test 5 — Expanded query retrieval" in log:
        raise RuntimeError("Test 5 already exists in the debugging log; refusing to append a duplicate")
    summary_rows = "\n".join(
        f"| `{r['query_identifier']}` | {r['candidate_summary_before_fusion']['candidate_recall']:.3f} | {r['recall_at_15']['recall']:.3f} | {r['recall_at_30']['recall']:.3f} |"
        for r in reports
    )
    section = f"""
## Test 5 — Expanded query retrieval

**Why it was run:** Replace the short original wording with the seven user-supplied expanded queries and measure raw candidate coverage plus RRF chunk Recall@15 and Recall@30.

**Retrieval setup:** Each expanded query was run independently with raw BM25@5 and dense@20, without reranking or answer generation. Candidate Recall uses the unique union of those two lists. Rank-only RRF with `k=15` combines the lists for top-15 and top-30 recall. Since the raw pool contains at most 25 occurrences, top 30 covers the full candidate union.

**Results:**

| Query ID | Candidate Recall | Recall@15 | Recall@30 |
| --- | ---: | ---: | ---: |
{summary_rows}

The `cross_013` expansion is explicitly gold-informed. For the other supplied expansions, whether the wording was written before inspecting labels is unspecified. The unsupervised-versus-supervised query has no exact v3 dataset record; its seven IDs are reused from this log's Test 2 and are identified as post-run labels. Other queries use all gold IDs from their exact v3 records. Precision is not calculated in this report; the active v3 gold questions and evidence mappings have been verified.

**Artifacts:**

- Runner: [`expanded_query_retrieval.py`](../../evals/experiments/expanded_query_retrieval.py)
- Combined report: [`expanded_query_retrieval.md`](../../evals/reports/expanded_query_retrieval.md)
- Per-query raw results and rankings: [`reports directory`](../../evals/reports/expanded_query_retrieval/)
"""
    log = log.replace("## Next test\n", section + "\n## Next test\n")
    DEBUG_LOG.write_text(log, encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    records = {item["query_id"]: golden_record(item) for item in EXPANDED_QUERIES}
    print("Validating existing embedding cache and active corpus version...", flush=True)
    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), version)
    reports = []
    try:
        for item in EXPANDED_QUERIES:
            reports.append(make_report(item, records[item["query_id"]], retriever, version))
    finally:
        retriever.close()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for report in reports:
        target = REPORT_DIR / f"{report['query_identifier']}.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        json.loads(target.read_text(encoding="utf-8"))
        print(f"Validated JSON: {target}", flush=True)
    SUMMARY_PATH.write_text(render_summary(reports), encoding="utf-8")
    print(f"Wrote summary: {SUMMARY_PATH}", flush=True)
    update_debug_log(reports)
    print(f"Updated experiment log: {DEBUG_LOG}", flush=True)


if __name__ == "__main__":
    main()
