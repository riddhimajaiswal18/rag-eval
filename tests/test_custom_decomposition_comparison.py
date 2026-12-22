from __future__ import annotations

import json
import unittest

from evals.experiments.compare_custom_decompositions_qc44 import (
    DEFAULT_DATASET,
    DEFAULT_DECOMPOSITIONS,
    DEFAULT_PREV_DECOMP_DIR,
    build_subquery_weighted_lists,
    load_prev_decomp_entry,
    read_jsonl,
    rrf_fuse_untruncated,
    score_ranking_full_and_cutoffs,
)


class TestCustomDecompositionComparison(unittest.TestCase):
    def test_untruncated_rrf_keeps_all_candidates_beyond_top30(self) -> None:
        list_a = [f"chunk_{i:03d}" for i in range(1, 36)]
        list_b = [f"chunk_{i:03d}" for i in range(20, 55)]
        fused = rrf_fuse_untruncated(
            [("sq1_dense", 1.0, list_a), ("sq2_dense", 1.0, list_b)],
            rrf_k=15,
        )
        self.assertEqual(len(fused), 54)
        scored = score_ranking_full_and_cutoffs(fused, ["chunk_001", "chunk_054"])
        self.assertEqual(scored["pool_recall"], 1.0)
        self.assertIsNotNone(scored["gold_ranks_in_pool"]["chunk_054"])
        self.assertGreater(scored["gold_ranks_in_pool"]["chunk_054"], 30)
        self.assertEqual(scored["metrics"]["at_30"]["recall"], 0.5)
        self.assertEqual(scored["metrics"]["at_all"]["recall"], 1.0)

    def test_prev_cross_006_reproduces_rank42_and_rank45_in_full_pool(self) -> None:
        sq_entries, sq_texts = load_prev_decomp_entry(DEFAULT_PREV_DECOMP_DIR, "cross_006")
        self.assertEqual(len(sq_texts), 3)
        gold_map = {r["query_id"]: r["gold_chunk_ids"] for r in read_jsonl(DEFAULT_DATASET)}
        fused = rrf_fuse_untruncated(
            build_subquery_weighted_lists(sq_entries, dense_depth=20, bm25_depth=5, alpha=None),
            rrf_k=15,
        )
        scored = score_ranking_full_and_cutoffs(fused, gold_map["cross_006"])
        self.assertEqual(scored["pool_size"], 50)
        self.assertEqual(scored["pool_recall"], 1.0)
        self.assertEqual(scored["metrics"]["at_30"]["recall"], 0.0)
        self.assertEqual(
            sorted(scored["gold_ranks_in_pool"].values()),
            [42, 45],
        )

    def test_custom_4query_json_matches_qc44_dataset(self) -> None:
        spec = json.loads(DEFAULT_DECOMPOSITIONS.read_text(encoding="utf-8"))
        gold_records = {r["query_id"]: r for r in read_jsonl(DEFAULT_DATASET)}
        self.assertEqual(len(spec["queries"]), 4)
        for item in spec["queries"]:
            qid = item["query_id"]
            self.assertIn(qid, gold_records)
            self.assertEqual(item["query"], gold_records[qid]["query"])
            self.assertEqual(len(item["subqueries"]), 3)


if __name__ == "__main__":
    unittest.main()
