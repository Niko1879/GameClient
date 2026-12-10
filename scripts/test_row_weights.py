"""train_events.RowWeights: RL row weights from game results and the critic's snapshots (GAE, 7 Dec 2026)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from train_events import RowWeights


def weights(gae_lambda, reward=-1., values=(.6, .6, .1, .1), **extra):
    document = {'human_weight': .5, **extra, 'games': {'pgo:1': {'2': {'reward': reward, 'frames': [600, 1200, 1800, 2400],
                                                               'values': list(values)}}}}
    if gae_lambda is not None:
        document['gae_lambda'] = gae_lambda
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'w.json'
        path.write_text(json.dumps(document))
        table = RowWeights(path)
    rows = [{'match_key': 'pgo:1', 'player': 2, 'frame': f} for f in (0, 600, 1300, 1800, 2500)]
    return table(rows+[{'match_key': 'pgo:9', 'player': 2, 'frame': 0}])


class RowWeightTests(unittest.TestCase):
    def test_lambda_one_is_result_minus_value_and_the_default(self):
        v = 2*np.array([.6, .6, .1, .1])-1
        expected = [-1-0, -1-v[0], -1-v[1], -1-v[2], -1-v[3], .5]  # human/unknown rows weigh human_weight
        np.testing.assert_allclose(weights(1.), expected, rtol=1e-6)
        np.testing.assert_allclose(weights(None), expected, rtol=1e-6)

    def test_lambda_zero_blames_the_drop_where_it_happens(self):
        # The value falls 0.6 -> 0.1 between the second and third snapshots (a lost dozer): only rows in that
        # interval are blamed; later rows see no change until the end (0.1 -> loss: 2*0.1-1 = -0.8 -> -1).
        w = weights(0.)
        np.testing.assert_allclose(w[:5], [.2, 0., -1., 0., -.2], atol=1e-6)

    def test_lambda_between_spreads_backwards_geometrically(self):
        w = weights(.5)
        self.assertAlmostEqual(float(w[2]), -1.+.5*(0.+.5*-.2), places=6)
        self.assertAlmostEqual(float(w[1]), 0.+.5*float(w[2]), places=6)

    def test_awr_weights_are_positive_capped_exponentials(self):
        signed = weights(0.)
        awr = weights(0., weighting='awr', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(awr[:5], np.minimum(np.exp(signed[:5]/.25), 3.), rtol=1e-6)
        self.assertTrue((awr[:5] > 0).all())
        self.assertAlmostEqual(float(awr[5]), .5)  # human rows keep human_weight

    def test_outcome_weighs_every_row_by_the_result_alone(self):
        lost = weights(0., weighting='outcome', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(lost[:5], np.exp(-1/.25), rtol=1e-6)  # no critic: the same for every row
        won = weights(0., reward=1., weighting='outcome', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(won[:5], 3., rtol=1e-6)
        self.assertAlmostEqual(float(won[5]), .5)

    def test_uniform_weighs_every_game_row_one(self):
        w = weights(0., weighting='uniform')
        np.testing.assert_allclose(w, [1., 1., 1., 1., 1., .5])

    def test_kl_covers_game_rows_only_and_needs_a_reference(self):
        document = {'human_weight': .5, 'kl_weight': 1., 'games': {'pgo:1': {'2': {'reward': 1., 'frames': [600],
                                                                                 'values': [.5]}}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'w.json'
            path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                RowWeights(path)
            path.write_text(json.dumps({**document, 'kl_reference': 'ckpt/u0/weights.npz'}))
            table = RowWeights(path)
        self.assertEqual(table.kl_weight, 1.)
        np.testing.assert_array_equal(table.game_rows([{'match_key': 'pgo:1'}, {'match_key': 'human:7'}, {}]),
                                      [1., 0., 0.])


if __name__ == '__main__':
    unittest.main()
