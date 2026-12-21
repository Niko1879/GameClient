"""The unit head's loss weighs every token alike, so selection length is learned without bias (user, 21 Dec 2026)."""
import unittest

import numpy as np

from torch_training_inputs import loss_factors
from training_preparation import UNIT_TOKEN_WEIGHT, head_factor


class SelectionLossTests(unittest.TestCase):
    def test_two_equally_common_demonstrations_learn_a_fair_stop_chance(self):
        # Select tank A then END (2 tokens), or tank A then eight more then END (10 tokens), equally often. After A,
        # one row's token says stop and the other's says another: the weighted loss -w1 log p - w2 log(1 - p) is least
        # at p = w1 / (w1 + w2).
        counts = np.asarray([2, 10])
        w = head_factor('unit', {}, counts)
        self.assertAlmostEqual(float(w[0]/(w[0]+w[1])), .5)
        averaged = 1/counts  # the old per-row average
        self.assertAlmostEqual(float(averaged[0]/(averaged[0]+averaged[1])), 5/6)

    def test_other_heads_keep_their_row_average_and_weights_still_apply(self):
        np.testing.assert_allclose(head_factor('cell', {}, np.asarray([1, 0])), [1, 1])
        np.testing.assert_allclose(head_factor('unit', {'unit': 2}, np.asarray([1, 5])), [2*UNIT_TOKEN_WEIGHT]*2)

    def test_the_constant_keeps_the_heads_total_share_at_the_mean_selection(self):
        # Rows at the measured mean length contribute as much in total as the per-row average did.
        self.assertAlmostEqual(UNIT_TOKEN_WEIGHT*2.87, 1)

    def test_both_training_paths_use_the_same_factors(self):
        counts = {'unit': np.asarray([1, 3, 12]), 'cell': np.asarray([1, 0, 1])}
        factors = loss_factors({}, None, counts, ['decision', 'unit', 'cell'])
        np.testing.assert_allclose(factors['unit'][0], [UNIT_TOKEN_WEIGHT]*3)
        np.testing.assert_allclose(factors['cell'][0], [1, 1, 1])
        self.assertNotIn('decision', factors)


if __name__ == '__main__':
    unittest.main()
