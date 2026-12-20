from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evals.experiments import rrf_heatmap_qc44 as rrf_exp


class RrfHeatmapTests(unittest.TestCase):
    def test_weighted_rrf_extremes_and_weighting(self):
        dense = [["d1", 0.9], ["shared", 0.8]]
        bm25 = [["b1", 20.0], ["shared", 10.0]]

        # alpha=1.0 ignores BM25 completely.
        self.assertEqual(rrf_exp.weighted_rrf(dense, bm25, k=15, alpha=1.0), ["d1", "shared"])
        # alpha=0.0 ignores Dense completely.
        self.assertEqual(rrf_exp.weighted_rrf(dense, bm25, k=15, alpha=0.0), ["b1", "shared"])
        # alpha=0.5 with large k=60 boosts consensus chunk 'shared' above single-list rank-1 items.
        self.assertEqual(rrf_exp.weighted_rrf(dense, bm25, k=60, alpha=0.5)[0], "shared")
        # alpha=0.8 gives Dense rank-1 higher score than BM25 rank-1.
        order = rrf_exp.weighted_rrf(dense, bm25, k=15, alpha=0.8)
        self.assertLess(order.index("d1"), order.index("b1"))

    def test_minmax_convex_combination_normalizes_disparate_scales(self):
        dense = [["d1", 0.85], ["d2", 0.80]]
        bm25 = [["b1", 25.0], ["d2", 5.0]]

        # At alpha=0.8, dense rank-1 (norm=1.0 -> 0.8) beats BM25 rank-1 (norm=1.0 -> 0.2)
        # even though BM25 raw score (25.0) is ~30x larger than cosine (0.85).
        ranked = rrf_exp.minmax_convex_combination(dense, bm25, alpha=0.8)
        self.assertEqual(ranked[0], "d1")
        # Single-item constant list does not divide by zero.
        single = rrf_exp.minmax_convex_combination([["only", 0.7]], [], alpha=0.5)
        self.assertEqual(single, ["only"])

    def test_ranking_metrics_exact_ndcg_mrr_and_recall(self):
        # Gold at ranks 1 and 5 out of 2 gold chunks:
        # DCG@10 = 1/log2(2) + 1/log2(6), IDCG@10 = 1/log2(2) + 1/log2(3)
        ranked = ["g1", "x1", "x2", "x3", "g2"]
        gold = ["g1", "g2"]
        m = rrf_exp.ranking_metrics(ranked, gold)
        expected_ndcg = (1.0 + 1.0 / math.log2(6)) / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(m["ndcg_at_10"], expected_ndcg, places=9)
        self.assertAlmostEqual(m["mrr_at_10"], 1.0, places=9)
        self.assertAlmostEqual(m["recall_at_10"], 1.0, places=9)

        # Irrelevant ranking yields zeros across all metrics.
        zero = rrf_exp.ranking_metrics(["x1", "x2"], gold)
        self.assertEqual(zero["ndcg_at_10"], 0.0)
        self.assertEqual(zero["mrr_at_10"], 0.0)
        self.assertEqual(zero["recall_at_30"], 0.0)

    def test_stratified_kfold_preserves_counts_and_disjointness(self):
        records = [
            {"query_id": f"s{i}", "task_type": "single_doc"} for i in range(10)
        ] + [
            {"query_id": f"c{i}", "task_type": "cross_doc"} for i in range(10)
        ]
        folds = rrf_exp.stratified_kfold_indices(records, n_splits=5, seed=42)
        self.assertEqual(len(folds), 5)
        all_indices = [idx for fold in folds for idx in fold]
        self.assertEqual(sorted(all_indices), list(range(20)))
        for fold in folds:
            singles = sum(1 for i in fold if records[i]["task_type"] == "single_doc")
            crosses = sum(1 for i in fold if records[i]["task_type"] == "cross_doc")
            self.assertEqual(singles, 2)
            self.assertEqual(crosses, 2)

    def test_ensure_candidate_cache_reuses_complete_cache_without_touching_qdrant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "sample.jsonl"
            ds.write_text(
                json.dumps({
                    "query_id": "q1",
                    "task_type": "single_doc",
                    "query": "test question",
                    "gold_chunk_ids": ["c1"],
                    "gold_chunk_annotation_status": "reviewed",
                }) + "\n",
                encoding="utf-8",
            )
            records, skipped = rrf_exp.load_eligible_queries([ds])
            self.assertEqual((len(records), skipped), (1, 0))

            cache_path = root / "raw_candidates.json"
            cache_payload = {
                "schema_version": rrf_exp.CACHE_SCHEMA_VERSION,
                "dataset_sha256": rrf_exp.dataset_hashes([ds]),
                "corpus_version": "ver-abc",
                "collection": "qwen3_embeddings",
                "cache_dense_depth": 40,
                "cache_bm25_depth": 20,
                "queries": {
                    "q1": {
                        "query_id": "q1",
                        "dataset": ds.name,
                        "task_type": "single_doc",
                        "dense": [["c1", 0.9]],
                        "bm25": [["c1", 12.0]],
                    }
                },
            }
            cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")

            # If ensure_candidate_cache tried to load ML/Qdrant, _encode_queries_batched would fail.
            with patch.object(rrf_exp, "_encode_queries_batched", side_effect=AssertionError("Should not encode!")):
                result = rrf_exp.ensure_candidate_cache(
                    dataset_paths=[ds],
                    records=records,
                    cache_path=cache_path,
                    cache_dense_depth=40,
                    cache_bm25_depth=20,
                )
            self.assertEqual(result["corpus_version"], "ver-abc")
            self.assertIn("q1", result["queries"])

    def test_offline_analysis_generates_valid_heatmaps_and_reports(self):
        records = []
        cached_queries = {}
        for i in range(10):
            qid = f"q{i}"
            task = "single_doc" if i < 5 else "cross_doc"
            records.append({
                "query_id": qid,
                "dataset": "mock.jsonl",
                "task_type": task,
                "query": f"question {i}",
                "gold_chunk_ids": [f"gold_{i}"],
            })
            cached_queries[qid] = {
                "query_id": qid,
                "dataset": "mock.jsonl",
                "task_type": task,
                "dense": [[f"gold_{i}", 0.9], [f"noise_{i}_1", 0.7], [f"noise_{i}_2", 0.6]],
                "bm25": [[f"noise_{i}_3", 15.0], [f"gold_{i}", 11.0]],
            }

        cache_payload = {
            "schema_version": rrf_exp.CACHE_SCHEMA_VERSION,
            "corpus_version": "ver-test-1234567890",
            "collection": "qwen3_embeddings",
            "cache_dense_depth": 40,
            "cache_bm25_depth": 20,
            "queries": cached_queries,
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = rrf_exp.run_analysis(
                records=records,
                cache_payload=cache_payload,
                output_dir=out_dir,
                dense_k=3,
                bm25_k=2,
                k_grid=[5, 15, 60],
                alpha_grid=[0.0, 0.5, 1.0],
                n_splits=5,
                seed=42,
            )
            self.assertEqual(summary["analysis"]["n_queries"], 10)
            # Pure dense ranks gold_i at #1 for all 10 queries -> nDCG@10 == 1.0.
            self.assertAlmostEqual(
                summary["analysis"]["grid"]["alpha=1.00|k=15"]["metrics"]["ndcg_at_10"]["cv_mean"],
                1.0,
                places=9,
            )
            for name in ("rrf_heatmap_ndcg10.png", "rrf_heatmap_recall30.png"):
                png_path = out_dir / name
                self.assertTrue(png_path.is_file())
                with Image.open(png_path) as im:
                    self.assertGreater(im.width, 400)
                    self.assertGreater(im.height, 300)
            self.assertTrue((out_dir / "summary.json").is_file())
            md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Graph 2 — nDCG@10 Heatmap", md_text)
            self.assertIn("Min-Max Convex Combination", md_text)


if __name__ == "__main__":
    unittest.main()
