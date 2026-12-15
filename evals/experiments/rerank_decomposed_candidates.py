"""Cross-encoder rerank saved decomposition candidate unions and score K=20/25."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.search import (  # noqa: E402
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL,
)

QC_PATH = ROOT / "evals/reports/golden_chunk_mapping_audit_v3_qc_50.json"
RETRIEVAL_DIR = ROOT / "evals/reports/decomposed_retrieval_qc44"
SINGLE_DATASET = ROOT / "evals/datasets/golden_single_paper_v3.jsonl"
CROSS_DATASET = ROOT / "evals/datasets/golden_cross_paper_v3.jsonl"
CHUNKS_DIR = ROOT / "preprocessing/data/chunks"
OUTPUT_DIR = ROOT / "evals/reports/decomposed_retrieval_qc44_reranked"
FINAL_KS = (20, 25)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paper_id(value: Any) -> str:
    return str(value).removeprefix("arxiv:")


def metric_values(ranking: list[dict[str, Any]], gold_chunks: set[str],
                  gold_papers: set[str], required_sets: list[list[str]], k: int) -> dict[str, Any]:
    selected = ranking[:k]
    retrieved_chunk_ids = [str(row["chunk_id"]) for row in selected]
    hits = [rank for rank, cid in enumerate(retrieved_chunk_ids, 1) if cid in gold_chunks]
    true_chunks = len(hits)
    chunk_precision = true_chunks / len(retrieved_chunk_ids) if retrieved_chunk_ids else 0.0
    chunk_recall = true_chunks / len(gold_chunks) if gold_chunks else None
    chunk_f1 = (
        2 * chunk_precision * chunk_recall / (chunk_precision + chunk_recall)
        if chunk_recall is not None and chunk_precision + chunk_recall else 0.0
    )
    dcg = sum(1.0 / math.log2(rank + 1) for rank in hits)
    ideal_hits = min(len(gold_chunks), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    retrieved_papers: list[str] = []
    for row in selected:
        pid = paper_id(row.get("document_id", ""))
        if pid and pid not in retrieved_papers:
            retrieved_papers.append(pid)
    paper_hits = len(set(retrieved_papers) & gold_papers)
    paper_precision = paper_hits / len(retrieved_papers) if retrieved_papers else 0.0
    paper_recall = paper_hits / len(gold_papers) if gold_papers else None
    required_covered = (
        any({paper_id(pid) for pid in required} <= set(retrieved_papers) for required in required_sets)
        if required_sets else None
    )
    return {
        "k": k,
        "retrieved_chunk_count": len(retrieved_chunk_ids),
        "gold_chunks_found": true_chunks,
        "gold_chunks_total": len(gold_chunks),
        "chunk_precision": chunk_precision,
        "chunk_recall": chunk_recall,
        "chunk_f1": chunk_f1,
        "chunk_hit_rate": bool(hits),
        "mrr": 1.0 / hits[0] if hits else 0.0,
        "dcg": dcg,
        "ndcg": dcg / idcg if idcg else None,
        "retrieved_papers": retrieved_papers,
        "gold_papers_found": paper_hits,
        "gold_papers_total": len(gold_papers),
        "paper_precision": paper_precision,
        "paper_recall": paper_recall,
        "required_paper_set_covered": required_covered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    print("Loading corrected QC labels, saved decomposition candidates, and chunk text...", flush=True)
    qc = json.loads(QC_PATH.read_text(encoding="utf-8"))
    labels = {
        row["question_id"]: row["corrected_recommended_set"]
        for row in qc["questions"] if row["final_status"] == "complete"
    }
    source_rows = {
        row["query_id"]: row
        for path in (SINGLE_DATASET, CROSS_DATASET)
        for row in load_jsonl(path)
    }
    chunk_text: dict[str, str] = {}
    for path in CHUNKS_DIR.glob("*_chunks.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for chunk in data.get("chunks", []):
            chunk_text[chunk["chunk_id"]] = chunk["text"]

    reports = []
    for path in sorted(RETRIEVAL_DIR.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("query_identifier") in labels:
            reports.append(report)
    report_ids = {row["query_identifier"] for row in reports}
    if report_ids != set(labels):
        raise ValueError(
            f"Expected saved retrieval reports for all {len(labels)} QC-complete queries; "
            f"missing={sorted(set(labels) - report_ids)}, extra={sorted(report_ids - set(labels))}"
        )
    if len(labels) != 44:
        raise ValueError(f"Expected 44 complete QC labels, found {len(labels)}")

    candidates_by_query: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        qid = report["query_identifier"]
        candidate_map: dict[str, dict[str, Any]] = {}
        for subquery in report.get("subqueries", []):
            for mode in ("bm25", "dense"):
                for hit in subquery.get("retrieval_lists", {}).get(mode, []):
                    cid = str(hit.get("chunk_id", ""))
                    if not cid:
                        continue
                    if cid not in candidate_map:
                        if cid not in chunk_text:
                            raise ValueError(f"Candidate {cid} has no local chunk text")
                        candidate_map[cid] = {
                            "chunk_id": cid,
                            "document_id": paper_id(hit.get("document_id") or cid.split("::", 1)[0]),
                            "section_title": hit.get("section_title"),
                            "text": chunk_text[cid],
                            "candidate_sources": [],
                        }
                    if mode not in candidate_map[cid]["candidate_sources"]:
                        candidate_map[cid]["candidate_sources"].append(mode)
        candidates_by_query[qid] = list(candidate_map.values())

    print(f"Candidate pool: {sum(map(len, candidates_by_query.values()))} unique chunks across 44 questions.", flush=True)
    print(f"Loading cached {RERANKER_MODEL} on CUDA; max length={RERANKER_MAX_LENGTH}, batch={RERANKER_BATCH_SIZE}...", flush=True)
    import torch
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The configured cross-encoder reranker requires CUDA in this pipeline.")
    cached_config = try_to_load_from_cache(RERANKER_MODEL, "config.json")
    if not isinstance(cached_config, str):
        raise RuntimeError(f"{RERANKER_MODEL} config is not available in the local Hugging Face cache.")
    model_path = Path(cached_config).parent
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float16,
    ).to("cuda").eval()

    results = []
    for index, report in enumerate(reports, 1):
        qid = report["query_identifier"]
        candidates = candidates_by_query[qid]
        query = report["original_query"]
        print(f"Reranking {qid} ({index}/{len(reports)}): {len(candidates)} candidates", flush=True)
        scores = []
        for candidate in candidates:
            inputs = tokenizer(
                query,
                candidate["text"],
                return_tensors="pt",
                truncation=True,
                max_length=RERANKER_MAX_LENGTH,
            )
            inputs = {key: value.to("cuda") for key, value in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits.reshape(-1)
            scores.append(float(logits[0].float().item()))
        ranking = [
            {**candidate, "reranker_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]
        ranking.sort(key=lambda row: row["reranker_score"], reverse=True)
        source = source_rows[qid]
        gold_chunks = set(labels[qid])
        gold_papers = {paper_id(pid) for pid in source.get("gold_paper_ids", source.get("relevant_doc_ids", []))}
        metrics = {
            str(k): metric_values(
                ranking,
                gold_chunks,
                gold_papers,
                source.get("required_doc_sets", []),
                k,
            )
            for k in FINAL_KS
        }
        candidate_ids = {candidate["chunk_id"] for candidate in candidates}
        candidate_true_positives = len(candidate_ids & gold_chunks)
        results.append({
            "query_id": qid,
            "dataset": source.get("dataset_version"),
            "original_query": query,
            "decomposition": report.get("decomposition"),
            "candidate_count": len(candidate_ids),
            "candidate_gold_found": sorted(candidate_ids & gold_chunks),
            "candidate_gold_missed": sorted(gold_chunks - candidate_ids),
            "candidate_precision": candidate_true_positives / len(candidate_ids) if candidate_ids else 0.0,
            "candidate_recall": candidate_true_positives / len(gold_chunks) if gold_chunks else None,
            "reranker_model": RERANKER_MODEL,
            "reranker_max_length": RERANKER_MAX_LENGTH,
            "metrics": metrics,
            "ranked_candidates": [
                {key: value for key, value in candidate.items() if key != "text"}
                for candidate in ranking
            ],
        })
        print(
            f"  K20 chunk P/R={metrics['20']['chunk_precision']:.3f}/"
            f"{metrics['20']['chunk_recall']:.3f}; K25="
            f"{metrics['25']['chunk_precision']:.3f}/{metrics['25']['chunk_recall']:.3f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in results:
        (args.output_dir / f"{row['query_id']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

    aggregate: dict[str, Any] = {"questions": len(results), "metrics": {}}
    for k in FINAL_KS:
        records = [row["metrics"][str(k)] for row in results]
        fields = (
            "chunk_precision", "chunk_recall", "chunk_f1", "chunk_hit_rate", "mrr", "dcg", "ndcg",
            "paper_precision", "paper_recall", "required_paper_set_covered",
        )
        aggregate["metrics"][str(k)] = {}
        for field in fields:
            values = [float(row[field]) for row in records if row[field] is not None]
            aggregate["metrics"][str(k)][field] = sum(values) / len(values) if values else None
            aggregate["metrics"][str(k)][field + "_n"] = len(values)
        aggregate["metrics"][str(k)]["chunk_precision_note"] = "Macro average; denominator is distinct returned chunks (at most K)."
        aggregate["metrics"][str(k)]["paper_precision_note"] = "Macro average; denominator is distinct papers represented among top-K chunks."
    aggregate["candidate_metrics"] = {
        key: sum(row[key] for row in results if row[key] is not None) / sum(row[key] is not None for row in results)
        for key in ("candidate_precision", "candidate_recall")
    }
    aggregate["candidate_pool_mean_unique_chunks"] = sum(row["candidate_count"] for row in results) / len(results)
    aggregate["reranker"] = {"model": RERANKER_MODEL, "max_length": RERANKER_MAX_LENGTH, "batch_size": RERANKER_BATCH_SIZE}
    aggregate["candidate_source"] = "Unique union of each saved decomposed subquery's BM25@5 and dense@20 candidates; no retrieval or decomposition rerun."
    aggregate["rerank_query"] = "Original user question for every candidate in that question's pooled candidate set."
    aggregate["gold_source"] = "Corrected recommended sets for QC status complete; 44 questions."
    (args.output_dir / "summary.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Cross-encoder reranking of decomposed QC44 candidates", "",
        "Candidate pool uses the unique union of saved BM25@5 and dense@20 results across each query's decomposed subqueries. The BAAI/bge-reranker-v2-m3 cross-encoder scores every candidate against the original question. No candidate retrieval or decomposition was rerun. Labels are the corrected QC gold chunk sets for 44 complete questions.", "",
        f"Mean candidate precision/recall: {aggregate['candidate_metrics']['candidate_precision']:.3f} / {aggregate['candidate_metrics']['candidate_recall']:.3f}. Mean unique candidate pool: {aggregate['candidate_pool_mean_unique_chunks']:.1f}.", "",
        "| K | Chunk P | Chunk R | Chunk F1 | Chunk hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required paper-set coverage |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in FINAL_KS:
        m = aggregate["metrics"][str(k)]
        lines.append(
            f"| {k} | {m['chunk_precision']:.3f} | {m['chunk_recall']:.3f} | {m['chunk_f1']:.3f} | "
            f"{m['chunk_hit_rate']:.3f} | {m['mrr']:.3f} | {m['dcg']:.3f} | {m['ndcg']:.3f} | "
            f"{m['paper_precision']:.3f} | {m['paper_recall']:.3f} | {m['required_paper_set_covered']:.3f} |"
        )
    lines += [
        "", "Metrics are macro-averaged over questions. Chunk P/R/F1 and MRR/DCG/nDCG use binary relevance from the corrected gold chunks. Paper P/R use unique papers represented in the top-K chunk ranking against `gold_paper_ids`; required-paper-set coverage is the share of questions with at least one required document set fully present. Candidate precision/recall are computed over the unique pre-reranking pool. ‘Accuracy’ is not a standard ranking metric here; required-paper-set coverage is reported explicitly instead.",
        "", "## Per-question results", "", "| Query | Candidates | Candidate P | Candidate R | K20 chunk P/R | K20 MRR | K25 chunk P/R | K25 MRR |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        a, b = row["metrics"]["20"], row["metrics"]["25"]
        lines.append(
            f"| `{row['query_id']}` | {row['candidate_count']} | {row['candidate_precision']:.3f} | "
            f"{row['candidate_recall']:.3f} | {a['chunk_precision']:.3f}/{a['chunk_recall']:.3f} | {a['mrr']:.3f} | "
            f"{b['chunk_precision']:.3f}/{b['chunk_recall']:.3f} | {b['mrr']:.3f} |"
        )
    summary_path = args.output_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Complete: reranked {len(results)} questions; wrote per-question results and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
