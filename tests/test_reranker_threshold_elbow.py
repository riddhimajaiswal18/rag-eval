"""Pure-CPU unit tests for evals/experiments/reranker_threshold_elbow.py."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from evals.experiments import reranker_threshold_elbow as rte


class RerankerThresholdElbowTests(unittest.TestCase):
    def test_selection_policies_and_guardrails(self):
        # [chunk_id, raw_logit, sigmoid_prob, rrf_rank]
        cands = [
            ["p1::s001::a::c000", 4.0, rte._sigmoid(4.0), 3],
            ["p1::s002::b::c000", 2.0, rte._sigmoid(2.0), 1],
            ["p2::s001::c::c000", 0.0, 0.5, 5],
            ["p3::s001::d::c000", -3.0, rte._sigmoid(-3.0), 2],
        ]

        self.assertEqual(rte.select_fixed_k(cands, 2), ["p1::s001::a::c000", "p1::s002::b::c000"])

        # Sigmoid threshold tau=0.60 keeps logits 4.0 (~0.982) and 2.0 (~0.881)
        self.assertEqual(
            rte.select_sigmoid_threshold(cands, tau=0.60, min_k=1, max_k=10),
            ["p1::s001::a::c000", "p1::s002::b::c000"],
        )
        # High threshold clamps up to min_k=2; low threshold clamps down to max_k=3
        self.assertEqual(
            rte.select_sigmoid_threshold(cands, tau=0.999, min_k=2, max_k=10),
            ["p1::s001::a::c000", "p1::s002::b::c000"],
        )
        self.assertEqual(
            rte.select_sigmoid_threshold(cands, tau=0.0, min_k=1, max_k=3),
            ["p1::s001::a::c000", "p1::s002::b::c000", "p2::s001::c::c000"],
        )

        # Relative logit gap delta=2.0 keeps top_logit=4.0 and logit=2.0 (gap=2.0 <= 2.0)
        self.assertEqual(
            rte.select_logit_gap(cands, delta=2.0, min_k=1, max_k=10),
            ["p1::s001::a::c000", "p1::s002::b::c000"],
        )
        self.assertEqual(
            rte.select_logit_gap(cands, delta=4.0, min_k=1, max_k=10),
            ["p1::s001::a::c000", "p1::s002::b::c000", "p2::s001::c::c000"],
        )

    def test_score_selection_computes_exact_f1_f2_precision_recall_and_ndcg(self):
        selected = ["p1::s000::a::c000", "p2::s000::b::c000", "p3::s000::c::c000", "p4::s000::d::c000"]
        gold = ["p2::s000::b::c000", "p5::s000::e::c000"]
        m = rte.score_selection(selected, gold)
        # tp=1, k_sent=4 -> P=0.25; g=2 -> R=0.50
        self.assertAlmostEqual(m["precision"], 0.25)
        self.assertAlmostEqual(m["recall"], 0.50)
        self.assertAlmostEqual(m["f1"], 2 * 0.25 * 0.50 / 0.75)
        self.assertAlmostEqual(m["f2"], 5 * 0.25 * 0.50 / (4 * 0.25 + 0.50))
        self.assertAlmostEqual(m["mrr"], 0.50)
        expected_ndcg = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(m["ndcg"], expected_ndcg)
        self.assertAlmostEqual(m["paper_recall"], 0.50)

    def test_ensure_reranked_cache_reuses_compatible_cache_without_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "ds.jsonl"
            ds.write_text(
                json.dumps({
                    "query_id": "q1",
                    "task_type": "single_doc",
                    "query": "what is X?",
                    "gold_chunk_ids": ["p1::s000::a::c000"],
                    "gold_chunk_annotation_status": "reviewed",
                }) + "\n",
                encoding="utf-8",
            )
            cand_cache = root / "raw.json"
            cand_cache.write_text(json.dumps({"queries": {}}), encoding="utf-8")

            records, skipped = rte.load_eligible_queries([ds])
            self.assertEqual((len(records), skipped), (1, 0))

            rerank_cache = root / "reranked.json"
            payload = {
                "schema_version": rte.CACHE_SCHEMA_VERSION,
                "dataset_sha256": rte.dataset_hashes([ds]),
                "candidate_cache_sha256": rte.file_sha256(cand_cache),
                "dense_k": 40,
                "bm25_k": 20,
                "alpha": 0.65,
                "rrf_k": 30,
                "pool_k": 30,
                "reranker_model": "BAAI/bge-reranker-v2-m3",
                "queries": {
                    "q1": {
                        "query": "what is X?",
                        "task_type": "single_doc",
                        "candidates": [["p1::s000::a::c000", 3.5, rte._sigmoid(3.5), 1]],
                    }
                },
            }
            rerank_cache.write_text(json.dumps(payload), encoding="utf-8")

            # Must reuse cache cleanly without importing torch or loading any chunk files.
            loaded = rte.ensure_reranked_cache(
                dataset_paths=[ds],
                records=records,
                candidate_cache_path=cand_cache,
                chunks_dir=root / "nonexistent_chunks",
                rerank_cache_path=rerank_cache,
            )
            self.assertEqual(loaded["queries"]["q1"]["candidates"][0][0], "p1::s000::a::c000")

    def test_offline_analysis_generates_elbow_and_distribution_plots(self):
        records = []
        scored_queries = {}
        for i in range(10):
            qid = f"q{i}"
            task_type = "single_doc" if i < 5 else "cross_doc"
            gold = [f"p{i}::s000::gold::c000"] if i < 5 else [f"p{i}::s000::g1::c000", f"p{i+10}::s000::g2::c000"]
            records.append({
                "query_id": qid,
                "task_type": task_type,
                "query": f"Question {i}?",
                "gold_chunk_ids": gold,
            })
            cands = []
            for r_idx, gcid in enumerate(gold, start=1):
                logit = 4.0 - 0.5 * r_idx
                cands.append([gcid, logit, rte._sigmoid(logit), r_idx + 2])
            for d_idx in range(1, 6):
                logit = -1.5 - 0.8 * d_idx
                cands.append([f"noise{d_idx}::s000::n::c000", logit, rte._sigmoid(logit), d_idx])
            cands.sort(key=lambda x: -x[1])
            scored_queries[qid] = {"query": f"Question {i}?", "task_type": task_type, "candidates": cands}

        cache_payload = {
            "corpus_version": "test_ver_123",
            "collection": "test_col",
            "dense_k": 40,
            "bm25_k": 20,
            "alpha": 0.65,
            "rrf_k": 30,
            "pool_k": 7,
            "reranker_model": "BAAI/bge-reranker-v2-m3",
            "reranker_max_length": 2048,
            "reranker_precision": "float16",
            "queries": scored_queries,
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = rte.run_offline_analysis(
                records=records,
                cache_payload=cache_payload,
                output_dir=out_dir,
                fixed_k_grid=[1, 2, 3, 5, 7],
                tau_grid=[0.0, 0.1, 0.5, 0.9],
                delta_grid=[1.0, 3.0, 6.0],
                min_k=1,
                max_k=7,
                n_splits=5,
                seed=42,
            )
            self.assertGreater((out_dir / "reranker_elbow_curve.png").stat().st_size, 5000)
            self.assertGreater((out_dir / "reranker_score_distributions.png").stat().st_size, 5000)
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            # Perfect separation in synthetic data -> sigmoid tau=0.50 hits Recall=1.0 and Precision=1.0!
            sig_rows = {r["param"]: r for r in summary["analysis"]["policies"]["sigmoid_threshold"]["grid"]}
            self.assertAlmostEqual(sig_rows[0.5]["metrics"]["recall"]["overall_mean"], 1.0)
            self.assertAlmostEqual(sig_rows[0.5]["metrics"]["precision"]["overall_mean"], 1.0)
            self.assertAlmostEqual(sig_rows[0.5]["metrics"]["f2"]["overall_mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
