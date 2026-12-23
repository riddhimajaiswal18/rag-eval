"""Compare single-query 40/20 with LLM-decomposed full-corpus wRRF on QC44."""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evals.experiments import compare_custom_decompositions_qc44 as comparison
from evals.experiments import decomposed_retrieval_pipeline as decomposition

DATA = ROOT / "evals/reports"
DATASETS = (
    DATA / "decomposed_retrieval_grobid_633_recursive_qc44_input/single_paper_qc44_grobid633.jsonl",
    DATA / "decomposed_retrieval_grobid_633_recursive_qc44_input/cross_paper_qc44_grobid633.jsonl",
)


def union_candidate_ids(entries):
    """Deduplicate dense/BM25 hits without using rank fusion."""
    return sorted({
        str(row[0])
        for entry in entries
        for modality in ("dense", "bm25")
        for row in entry[modality]
        if row[0]
    })


def fetch_bounded(items, output_dir, cache_file=None):
    """Fetch B2 at 40/20 and each LLM subquery at 30/10."""
    import hashlib
    import os
    from retrieval import qdrant_setup
    from retrieval.search import Retriever

    collection = comparison.DEFAULT_COLLECTION
    chunks, vectors, metadata = qdrant_setup.load_and_validate_cache(
        comparison.DEFAULT_CHUNKS_DIR, comparison.DEFAULT_EMBEDDING_DIR)
    version = qdrant_setup.corpus_version(chunks, metadata)
    del vectors
    signature = hashlib.sha256(json.dumps(
        [items, collection, version, [40, 20], [30, 10]], sort_keys=True
    ).encode("utf-8")).hexdigest()
    path = cache_file or output_dir / "raw_bounded_rankings.json"
    if cache_file is not None and not path.is_file():
        raise FileNotFoundError(f"Requested retrieval cache does not exist: {path}")
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("signature") != signature:
            raise ValueError("Bounded cache settings differ. Use a new output directory.")
        return cached
    os.environ["QDRANT_COLLECTION"] = collection
    retriever = Retriever(collection, version)
    query_filter = retriever._filter(document_id=None)

    def fetch(text, dense_k, bm25_k):
        vector = retriever.encode_query(text)
        response = retriever.client.query_points(
            collection_name=collection, query=vector, using="dense",
            query_filter=query_filter, limit=dense_k, with_payload=["chunk_id"])
        dense = comparison.dedupe_scored_rows([
            [str((p.payload or {}).get("chunk_id", "")), float(p.score)]
            for p in response.points])
        hits = retriever._query_text_api({
            "query": {"text": text}, "using": "text",
            "filter": retriever._filter_json(document_id=None),
            "limit": bm25_k, "with_payload": ["chunk_id"]})
        bm25 = comparison.dedupe_scored_rows([
            [str(h.get("chunk_id", "")), float(h.get("score", 0.0))] for h in hits])
        return {"text": text, "dense": dense, "bm25": bm25}

    queries = {}
    for index, item in enumerate(items, 1):
        print(f"Fetching bounded candidates {index}/{len(items)}", flush=True)
        queries[item["query_id"]] = {
            "original": fetch(item["query"], 40, 20),
            "subqueries": [fetch(q, 30, 10) for q in item["subqueries"]],
        }
    result = {"signature": signature, "collection": collection,
              "corpus_version": version, "total_corpus_chunks": len(chunks),
              "queries": queries}
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openai", "nvidia", "gemini", "local"))
    parser.add_argument("--model")
    parser.add_argument("--decompositions-file", type=Path,
                        help="Blind LLM JSON with queries containing query_id and subqueries (strings)")
    parser.add_argument("--bounded-llm", action="store_true",
                        help="Use dense@30 and BM25@10 per LLM subquery instead of full-corpus retrieval")
    parser.add_argument("--retrieval-cache", type=Path,
                        help="Reuse an existing raw_bounded_rankings.json without querying Qdrant")
    parser.add_argument("--rerank-candidates", type=int, default=0,
                        help="Cross-encoder rerank this many fused candidates per original question")
    parser.add_argument("--bge-union", action="store_true",
                        help="Also score the entire deduplicated dense/BM25 union with BGE, without wRRF")
    parser.add_argument("--output-dir", type=Path, default=DATA / "qc44_single_vs_full_corpus_wrrf")
    args = parser.parse_args()
    if args.retrieval_cache and not args.bounded_llm:
        parser.error("--retrieval-cache requires --bounded-llm")
    if args.rerank_candidates < 0:
        parser.error("--rerank-candidates must be nonnegative")
    if args.bge_union and (not args.bounded_llm or not args.rerank_candidates):
        parser.error("--bge-union requires --bounded-llm and positive --rerank-candidates")
    if args.decompositions_file:
        if args.provider or args.model:
            parser.error("Use either --decompositions-file or --provider and --model")
    elif not args.provider or not args.model:
        parser.error("Supply --decompositions-file or both --provider and --model")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for path in DATASETS:
        for row in comparison.read_jsonl(path):
            if row["query_id"] in records or not row["gold_chunk_ids"]:
                raise ValueError("Duplicate query ID or empty gold labels")
            records[row["query_id"]] = row
    if len(records) != 44:
        raise ValueError(f"Expected QC44, found {len(records)} queries")
    spec_path = args.output_dir / "decompositions.json"
    config = {"provider": args.provider or "external_blind_llm", "model": args.model,
              "queries": {qid: row["query"] for qid, row in records.items()}}
    external = {}
    if args.decompositions_file:
        import hashlib
        raw = args.decompositions_file.read_bytes()
        config["decompositions_sha256"] = hashlib.sha256(raw).hexdigest()
        for entry in json.loads(raw.decode("utf-8-sig"))["queries"]:
            qid = entry["query_id"]
            subqueries = entry["subqueries"]
            if qid in external or not isinstance(subqueries, list) or not 2 <= len(subqueries) <= 3:
                raise ValueError(f"Invalid or duplicate decomposition: {qid}")
            if any(not isinstance(q, str) or not q.strip() for q in subqueries):
                raise ValueError(f"Empty subquery: {qid}")
            if len({q.strip().casefold() for q in subqueries}) != len(subqueries):
                raise ValueError(f"Duplicate subquery text: {qid}")
            external[qid] = subqueries
        if set(external) != set(records):
            raise ValueError("External decomposition IDs must match QC44 exactly")
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec["config"] != config:
            raise ValueError("Existing decomposition cache has different settings; use a new output directory")
    else:
        spec = {"config": config, "subqueries": dict(external)}
    local = None
    for qid, row in records.items():
        if qid in spec["subqueries"]:
            continue
        print(f"Decomposing {qid}", flush=True)
        if args.provider == "local" and local is None:
            local = decomposition.LocalDecomposer(args.model)
        items, _, _, _, _ = decomposition.decompose_with_chain(
            row["query"], [args.provider], {args.provider: args.model}, local, 90.0
        )
        spec["subqueries"][qid] = [
            item["expanded_query"] if item["expand"] else item["subquery"] for item in items
        ]
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    items = [{"query_id": qid, "query": row["query"], "subqueries": spec["subqueries"][qid]}
             for qid, row in records.items()]
    if args.bounded_llm:
        fetched = fetch_bounded(items, args.output_dir, args.retrieval_cache)
    else:
        fetched = comparison.fetch_or_load_subquery_cache(
            items, args.output_dir / "raw_full_rankings.json",
            comparison.DEFAULT_COLLECTION, comparison.DEFAULT_CHUNKS_DIR,
            comparison.DEFAULT_EMBEDDING_DIR, 2519, 2519
        )
    if fetched["total_corpus_chunks"] != 2519:
        raise ValueError("Expected the QC44 recursive GROBID corpus of 2519 chunks")
    if not args.bounded_llm:
        for qid, data in fetched["queries"].items():
            for entry in [data["original"], *data["subqueries"]]:
                if len(entry["dense"]) != fetched["total_corpus_chunks"]:
                    raise ValueError(f"Incomplete dense ranking for {qid}")
    llm_name = "llm_30_10" if args.bounded_llm else "llm_full_corpus"
    evaluations = {"single_40_20": [], llm_name: []}
    pre_rerank = {"single_40_20": [], llm_name: []}
    union_sizes = {"single_40_20": [], llm_name: []}
    if args.bge_union:
        for name in union_sizes:
            evaluations[name + "_bge_union"] = []
    if args.rerank_candidates:
        from retrieval import qdrant_setup
        from retrieval.search import rerank, RERANKER_MODEL
        chunk_text = {row["chunk_id"]: row["text"]
                      for row in qdrant_setup.load_chunks(comparison.DEFAULT_CHUNKS_DIR)}
    for item in items:
        qid = item["query_id"]
        data = fetched["queries"][qid]
        single = comparison.build_subquery_weighted_lists(
            [], 40, 20, alpha=0.65, original_entry=data["original"])
        full = comparison.build_subquery_weighted_lists(
            data["subqueries"], 30 if args.bounded_llm else None,
            10 if args.bounded_llm else None, alpha=0.65)
        for name, lists in (("single_40_20", single), (llm_name, full)):
            ranking = comparison.rrf_fuse_untruncated(lists, rrf_k=30)
            if args.rerank_candidates:
                before = comparison.score_ranking_full_and_cutoffs(ranking, records[qid]["gold_chunk_ids"])
                before["query_id"] = qid
                pre_rerank[name].append(before)
                candidates = [
                    {"chunk_id": row["chunk_id"], "text": chunk_text[row["chunk_id"]]}
                    for row in ranking[:args.rerank_candidates]
                ]
                print(f"Reranking {qid} {name}: {len(candidates)} pairs", flush=True)
                ranked = rerank(records[qid]["query"], candidates)
                ranking = [{"chunk_id": row["chunk_id"], "rank": rank}
                           for rank, row in enumerate(ranked, 1)]
            scored = comparison.score_ranking_full_and_cutoffs(ranking, records[qid]["gold_chunk_ids"])
            scored["query_id"] = qid
            evaluations[name].append(scored)
        if args.bge_union:
            for name, entries in (("single_40_20", [data["original"]]),
                                  (llm_name, data["subqueries"])):
                ids = union_candidate_ids(entries)
                union_sizes[name].append(len(ids))
                candidates = [{"chunk_id": cid, "text": chunk_text[cid]} for cid in ids]
                print(f"Reranking {qid} {name}_bge_union: {len(candidates)} pairs", flush=True)
                ranked = rerank(records[qid]["query"], candidates)
                # Match the final output cutoff of the wRRF → BGE arm.
                ranking = [{"chunk_id": row["chunk_id"], "rank": rank}
                           for rank, row in enumerate(ranked[:args.rerank_candidates], 1)]
                scored = comparison.score_ranking_full_and_cutoffs(ranking, records[qid]["gold_chunk_ids"])
                scored["query_id"] = qid
                scored["bge_input_count"] = len(candidates)
                evaluations[name + "_bge_union"].append(scored)
    summary = {name: comparison.macro_average(rows) for name, rows in evaluations.items()}
    result = {"corpus_version": fetched["corpus_version"], "config": config,
              "summary": summary, "per_query": evaluations}
    if args.rerank_candidates:
        result["reranking"] = {"model": RERANKER_MODEL, "input_k": args.rerank_candidates,
                               "query": "original"}
        result["pre_rerank_summary"] = {name: comparison.macro_average(rows)
                                        for name, rows in pre_rerank.items()}
    if args.bge_union:
        result["bge_union"] = {
            "selection": "deduplicated dense/BM25 union; no wRRF before BGE",
            "output_k": args.rerank_candidates,
            "mean_bge_input_count": {name: sum(sizes) / len(sizes) for name, sizes in union_sizes.items()},
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
