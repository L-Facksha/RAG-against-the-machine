import unittest

import numpy as np

from src.retrieval.hybrid import hybrid_rank


class HybridRankTests(unittest.TestCase):

    def test_lexical_weight_breaks_conflicting_rank_tie(self) -> None:
        lexical = np.array([7, 3])
        semantic = np.array([3, 7])

        ranked = hybrid_rank(
            lexical,
            semantic,
            lexical_weight=2.0,
            semantic_weight=1.0,
        )

        self.assertEqual(ranked, [7, 3])

    def test_semantic_results_are_kept_without_lexical_matches(self) -> None:
        ranked = hybrid_rank(
            np.array([], dtype=int),
            np.array([4, 2, 9]),
        )

        self.assertEqual(ranked, [4, 2, 9])

    def test_invalid_fusion_parameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            hybrid_rank(np.array([0]), np.array([0]), c=0)

        with self.assertRaises(ValueError):
            hybrid_rank(
                np.array([0]),
                np.array([0]),
                lexical_weight=0.0,
                semantic_weight=0.0,
            )


if __name__ == "__main__":
    unittest.main()
