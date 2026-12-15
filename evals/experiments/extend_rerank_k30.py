"""Extend saved QC44 ranking metrics to K=30 and compare saved RRF order."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evals/reports/decomposed_retrieval_qc44_reranked"
RRF = ROOT / "evals/reports/decomposed_retrieval_qc44"
QC = ROOT / "evals/reports/golden_chunk_mapping_audit_v3_qc_50.json"
SINGLE = ROOT / "evals/datasets/golden_single_paper_v3.jsonl"
CROSS = ROOT / "evals/datasets/golden_cross_paper_v3.jsonl"
KS = (20, 25, 30)

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def pid(x):
    return str(x).removeprefix("arxiv:")

def metrics(ranking, chunks, papers, required, k):
    chosen = ranking[:k]
    ids = [x["chunk_id"] for x in chosen]
    hits = [i for i, x in enumerate(ids, 1) if x in chunks]
    pids = list(dict.fromkeys(pid(x.get("document_id", "")) for x in chosen if x.get("document_id")))
    nh = len(hits)
    p_hit = len(set(pids) & papers)
    dcg = sum(1 / math.log2(i + 1) for i in hits)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(chunks), k) + 1))
    return {
      "k": k, "retrieved_chunk_count": len(ids), "gold_chunks_found": nh, "gold_chunks_total": len(chunks),
      "chunk_precision": nh / len(ids) if ids else 0.0,
      "chunk_recall": nh / len(chunks) if chunks else None,
      "chunk_f1": (2 * nh / len(ids) * nh / len(chunks) / (nh / len(ids) + nh / len(chunks))) if ids and chunks and nh else 0.0,
      "chunk_hit_rate": bool(hits), "mrr": 1 / hits[0] if hits else 0.0,
      "dcg": dcg, "ndcg": dcg / idcg if idcg else None,
      "retrieved_papers": pids, "gold_papers_found": p_hit, "gold_papers_total": len(papers),
      "paper_precision": p_hit / len(pids) if pids else 0.0,
      "paper_recall": p_hit / len(papers) if papers else None,
      "required_paper_set_covered": any({pid(y) for y in s} <= set(pids) for s in required) if required else None,
    }

def mean_metrics(rows):
    fields = ("chunk_precision", "chunk_recall", "chunk_f1", "chunk_hit_rate", "mrr", "dcg", "ndcg", "paper_precision", "paper_recall", "required_paper_set_covered")
    out = {}
    for f in fields:
        vals = [float(x[f]) for x in rows if x[f] is not None]
        out[f] = sum(vals) / len(vals) if vals else None
        out[f + "_n"] = len(vals)
    return out

def main():
    qc = json.loads(QC.read_text(encoding="utf-8"))
    gold = {x["question_id"]: set(x["corrected_recommended_set"]) for x in qc["questions"] if x["final_status"] == "complete"}
    sources = {x["query_id"]: x for p in (SINGLE, CROSS) for x in read_jsonl(p)}
    reranked = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json") if p.stem not in ("summary",)}
    originals = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RRF.glob("*.json")}
    if set(gold) != set(reranked) or set(gold) != set(originals):
        raise RuntimeError(f"ID mismatch: labels={len(gold)} reranked={len(reranked)} source={len(originals)}")
    aggregate = {"questions": len(gold), "metrics": {}, "rrf_reference_metrics": {}, "candidate_metrics": {}, "candidate_pool_mean_unique_chunks": sum(x["candidate_count"] for x in reranked.values()) / len(reranked)}
    for k in KS:
        ce_rows, rrf_rows = [], []
        for qid in sorted(gold):
            source = sources[qid]
            ce = reranked[qid]
            rrf_order = originals[qid].get("rrf_ranking_top30", [])
            ce_metric = metrics(ce["ranked_candidates"], gold[qid], {pid(x) for x in source.get("gold_paper_ids", source.get("relevant_doc_ids", []))}, source.get("required_doc_sets", []), k)
            rrf_metric = metrics(rrf_order, gold[qid], {pid(x) for x in source.get("gold_paper_ids", source.get("relevant_doc_ids", []))}, source.get("required_doc_sets", []), k)
            ce["metrics"][str(k)] = ce_metric
            ce.setdefault("rrf_reference_metrics", {})[str(k)] = rrf_metric
            ce_rows.append(ce_metric); rrf_rows.append(rrf_metric)
        aggregate["metrics"][str(k)] = mean_metrics(ce_rows)
        aggregate["rrf_reference_metrics"][str(k)] = mean_metrics(rrf_rows)
    for field in ("candidate_precision", "candidate_recall"):
        aggregate["candidate_metrics"][field] = sum(x[field] for x in reranked.values()) / len(reranked)
    aggregate["reranker"] = next(iter(reranked.values()))["reranker_model"]
    aggregate["candidate_source"] = "Saved per-subquery BM25@5 and dense@20 unique union; no retrieval/decomposition rerun."
    aggregate["rrf_reference_source"] = "Saved RRF top-30 ranking on the same candidate pool; metrics at K<=30 use its corresponding prefix."
    aggregate["gold_source"] = "Corrected QC recommendations, complete subset (44 questions)."
    for qid, row in reranked.items():
        (OUT / f"{qid}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Decomposed QC44 retrieval ranking comparison", "", "The same saved candidate pool (per-subquery BM25@5 ∪ dense@20) is evaluated in two orders: the original saved RRF ranking and the BAAI/bge-reranker-v2-m3 cross-encoder ranking. K=20/25/30 are prefixes; no retrieval or model inference was rerun for this extension. Labels are the corrected QC gold chunk sets for 44 complete questions.", "", f"Mean candidate precision/recall: {aggregate['candidate_metrics']['candidate_precision']:.3f}/{aggregate['candidate_metrics']['candidate_recall']:.3f}; mean unique pool {aggregate['candidate_pool_mean_unique_chunks']:.2f}.", "", "## Cross-encoder", "", "| K | Chunk P | Chunk R | Chunk F1 | Hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required set coverage |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in KS:
        m=aggregate["metrics"][str(k)]; lines.append(f"| {k} | {m['chunk_precision']:.4f} | {m['chunk_recall']:.4f} | {m['chunk_f1']:.4f} | {m['chunk_hit_rate']:.4f} | {m['mrr']:.4f} | {m['dcg']:.4f} | {m['ndcg']:.4f} | {m['paper_precision']:.4f} | {m['paper_recall']:.4f} | {m['required_paper_set_covered']:.4f} |")
    lines += ["", "## Saved RRF reference (same candidate pools)", "", "| K | Chunk P | Chunk R | Chunk F1 | Hit rate | MRR | DCG | nDCG | Paper P | Paper R | Required set coverage |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in KS:
        m=aggregate["rrf_reference_metrics"][str(k)]; lines.append(f"| {k} | {m['chunk_precision']:.4f} | {m['chunk_recall']:.4f} | {m['chunk_f1']:.4f} | {m['chunk_hit_rate']:.4f} | {m['mrr']:.4f} | {m['dcg']:.4f} | {m['ndcg']:.4f} | {m['paper_precision']:.4f} | {m['paper_recall']:.4f} | {m['required_paper_set_covered']:.4f} |")
    lines += ["", "All values are macro-averaged over 44 questions. Chunk metrics use binary corrected-gold chunk relevance; DCG gain is 1/log2(rank+1). Paper metrics deduplicate papers in the selected chunk prefix. Required-set coverage means at least one full `required_doc_sets` alternative appears. This is not answer accuracy. Candidate and gold label limitations apply: unlabelled chunks count as non-matches. The saved RRF ranking is only available through rank 30, which suffices for these K values.", "", "Per-question JSONs include cross-encoder and RRF metrics at each K, plus the complete cross-encoder scored candidate order."]
    (OUT / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Extended saved QC44 ranking metrics to K=30 and generated matched RRF comparison.")
    for k in KS:
        c=aggregate["metrics"][str(k)]; r=aggregate["rrf_reference_metrics"][str(k)]
        print(f"K={k}: CE P/R={c['chunk_precision']:.4f}/{c['chunk_recall']:.4f}, MRR={c['mrr']:.4f}, DCG={c['dcg']:.4f}; RRF P/R={r['chunk_precision']:.4f}/{r['chunk_recall']:.4f}, MRR={r['mrr']:.4f}, DCG={r['dcg']:.4f}")

if __name__ == "__main__": main()
