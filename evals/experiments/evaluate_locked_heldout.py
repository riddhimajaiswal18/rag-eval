"""Evaluate the locked original-plus-subqueries pipeline on Held-Out Test-30."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from evals.experiments import compare_custom_decompositions_qc44 as comparison
from evals.experiments.decomposed_retrieval_pipeline import SYSTEM_PROMPT

DATASETS = (
    ROOT / "evals/datasets/heldout_test30_single_grobid633.jsonl",
    ROOT / "evals/datasets/heldout_test30_cross_grobid633.jsonl",
)


def load_records():
    rows = [row for path in DATASETS for row in comparison.read_jsonl(path)]
    if len(rows) != 30 or len({r["query_id"] for r in rows}) != 30:
        raise ValueError("Expected 30 distinct held-out queries")
    if any(not r["gold_chunk_ids"] for r in rows):
        raise ValueError("Every held-out query must have gold chunks")
    return rows


def write_prompt(path, rows):
    if path.exists():
        raise FileExistsError(path)
    instructions = """
## Batch instructions

Apply the rules independently to each original question below. Return JSON only
with this structure
{"queries":[{"query_id":"example_id","subqueries":["subquery 1","subquery 2"]}]}

Return 2–3 distinct strings per ID, using expanded wording when appropriate.
Include every ID exactly once. The original question is already retained by
the retrieval pipeline, so do not repeat it as an additional subquery.

## Original questions
"""
    text = "# Blind held-out decomposition prompt\n\n" + SYSTEM_PROMPT + instructions
    text += "\n".join(f'- `{r["query_id"]}` {r["query"]}' for r in rows) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def aggregate(results):
    metrics = {}
    for key in ("at_10", "at_15", "at_20", "at_25"):
        metrics[key] = {
            metric: sum(row["metrics"][key][metric] for row in results) / len(results)
            for metric in ("recall", "precision", "f1", "mrr", "dcg", "ndcg")
        }
        metrics[key]["micro_gold_found"] = sum(
            row["metrics"][key]["gold_found_count"] for row in results)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-blind-prompt", type=Path)
    parser.add_argument("--decompositions-file", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "evals/reports/heldout_test30_locked")
    args = parser.parse_args()
    rows = load_records()
    if args.write_blind_prompt:
        write_prompt(args.write_blind_prompt, rows)
        print(f"Saved blind prompt to {args.write_blind_prompt}", flush=True)
        return
    if not args.decompositions_file:
        parser.error("Supply --decompositions-file or --write-blind-prompt")
    raw = args.decompositions_file.read_bytes()
    entries = json.loads(raw.decode("utf-8-sig"))["queries"]
    subqueries = {}
    for entry in entries:
        qid, sq = entry["query_id"], entry["subqueries"]
        if qid in subqueries or not isinstance(sq, list) or not 2 <= len(sq) <= 3:
            raise ValueError(f"Invalid decomposition for {qid}")
        if any(not isinstance(q, str) or not q.strip() for q in sq):
            raise ValueError(f"Empty subquery for {qid}")
        if len({q.strip().casefold() for q in sq}) != len(sq):
            raise ValueError(f"Duplicate subquery for {qid}")
        subqueries[qid] = sq
    if set(subqueries) != {r["query_id"] for r in rows}:
        raise ValueError("Decomposition IDs must match Held-Out Test-30 exactly")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory is not empty. Inspect the previous run before repeating.")
    load_dotenv(ROOT / ".env")
    from retrieval import qdrant_setup
    from retrieval.search import Retriever, rerank, RERANKER_MODEL

    chunks, vectors, metadata = qdrant_setup.load_and_validate_cache(
        comparison.DEFAULT_CHUNKS_DIR, comparison.DEFAULT_EMBEDDING_DIR)
    del vectors
    version = qdrant_setup.corpus_version(chunks, metadata)
    if len(chunks) != 2519 or not version.startswith("ec81753db989"):
        raise ValueError("Corpus does not match the locked recursive GROBID corpus")
    text_by_id = {c["chunk_id"]: c["text"] for c in chunks}
    collection = comparison.DEFAULT_COLLECTION
    os.environ["QDRANT_COLLECTION"] = collection
    retriever = Retriever(collection, version)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress = args.output_dir / "per_query.jsonl"
    pending = []
    try:
        for index, row in enumerate(rows, 1):
            qid, query = row["query_id"], row["query"]
            print(f"Evaluating {index}/{len(rows)} {qid}", flush=True)
            start = time.perf_counter()
            lists = []
            for i, text in enumerate([query, *subqueries[qid]]):
                vector = retriever.encode_query(text)
                dense = retriever.client.query_points(
                    collection_name=collection, query=vector, using="dense",
                    query_filter=retriever._filter(document_id=None), limit=30,
                    with_payload=["chunk_id"])
                ids = [str(p.payload["chunk_id"]) for p in dense.points]
                bm25 = retriever._text_search(text, 10, document_id=None)
                lists.extend([(f"{i}_dense", 0.65, ids),
                              (f"{i}_bm25", 0.35, [str(h["chunk_id"]) for h in bm25])])
            fused = comparison.rrf_fuse_untruncated(lists, rrf_k=30)[:30]
            retrieval_seconds = time.perf_counter() - start
            pending.append((row, [h["chunk_id"] for h in fused], retrieval_seconds))
    finally:
        retriever.close()
    del retriever
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    results = []
    for index, (row, ids, retrieval_seconds) in enumerate(pending, 1):
        print(f"Reranking {index}/{len(pending)} {row['query_id']}", flush=True)
        candidates = [{"chunk_id": cid, "text": text_by_id[cid]} for cid in ids]
        start = time.perf_counter()
        ranked = rerank(row["query"], candidates)[:25]
        rerank_seconds = time.perf_counter() - start
        final = [{"chunk_id": h["chunk_id"], "rank": i} for i, h in enumerate(ranked, 1)]
        scored = comparison.score_ranking_full_and_cutoffs(
            final, row["gold_chunk_ids"], cutoffs=(10, 15, 20, 25))
        scored.update(query_id=row["query_id"], retrieval_seconds=retrieval_seconds,
                      rerank_seconds=rerank_seconds, rerank_pairs=len(candidates))
        results.append(scored)
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
    summary = {"corpus_version": version, "collection": collection,
               "decompositions_sha256": hashlib.sha256(raw).hexdigest(),
               "configuration": {"dense_k": 30, "bm25_k": 10, "alpha": 0.65, "rrf_k": 30,
                                 "original_included": True, "reranker": RERANKER_MODEL,
                                 "rerank_k": 30, "output_k": 25},
               "metrics": aggregate(results)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
