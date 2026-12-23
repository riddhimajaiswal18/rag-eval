import unittest

from evals.experiments.compare_full_corpus_qc44 import union_candidate_ids


class TestUnionCandidates(unittest.TestCase):
    def test_deduplicates_across_modalities_and_subqueries(self):
        entries = [
            {"dense": [["b", 0.9], ["a", 0.8]], "bm25": [["b", 4.0], ["c", 2.0]]},
            {"dense": [["c", 0.7], ["d", 0.6]], "bm25": [["a", 1.0], ["", 0.0]]},
        ]
        self.assertEqual(union_candidate_ids(entries), ["a", "b", "c", "d"])

    def test_empty_union(self):
        self.assertEqual(union_candidate_ids([]), [])


if __name__ == "__main__":
    unittest.main()
