"""TODO #6: fast placement's fallback ranks sites by the model's own location probabilities."""
import unittest

import numpy as np

from event_policy import default_config, placement_config
from generals_policy import MAX_PLACEMENT_CANDIDATES, NeuralPolicy, placement_candidates
from test_fixtures import SMALL, fixture, observation_fixture


class PlacementCandidateTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.policy = NeuralPolicy(self.config, 5)
        self.encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        bins, n = self.config['position_bins'], self.config['map_side']
        self.fine = bins//n

    def logits(self, peaks):
        """(cell, offset) logits with the given grid squares (gx, gy): value."""
        bins, n, fine = self.config['position_bins'], self.config['map_side'], self.fine
        values = np.full((n*n, fine*fine), -10.)
        for (gx, gy), v in peaks.items():
            values[(gy//fine)*n+gx//fine, (gy % fine)*fine+gx % fine] = v
        return values

    def world(self, gx, gy, encoded=None):
        e = self.encoded if encoded is None else encoded
        normalized = (np.asarray([gx, gy])+.5)/self.config['position_bins']
        return e['low']+e['span']*(1-normalized if e['rotated'] else normalized)

    def test_the_sample_first_then_the_models_next_choices(self):
        candidates = placement_candidates(self.config, self.encoded, self.logits({(3, 3): 5., (12, 9): 4., (1, 14): 3.}), 3, 3)
        np.testing.assert_allclose(candidates[0], self.world(3, 3), atol=1e-3)
        self.assertEqual(sum(np.allclose(c, self.world(3, 3)) for c in candidates), 1)  # the sample once
        # Lattice points in the sample's own (likeliest) square, then the model's next sites, then the rest.
        far, other = (next(i for i, c in enumerate(candidates) if np.allclose(c, self.world(*square), atol=1e-3))
                      for square in ((12, 9), (1, 14)))
        square = lambda c: tuple(np.floor((np.asarray(c)-self.encoded['low'])/self.encoded['span']*16).astype(int))
        self.assertTrue(all(square(c) == (3, 3) for c in candidates[1:far]))
        self.assertEqual(other, far+1)
        self.assertLessEqual(len(candidates), MAX_PLACEMENT_CANDIDATES)
        low, high = self.encoded['low'], self.encoded['low']+self.encoded['span']
        self.assertTrue(all(low[0] <= x <= high[0] and low[1] <= y <= high[1] for x, y in candidates))

    def test_the_lattice_follows_the_model_not_distance(self):
        # Flat logits except one neighbouring square: lattice points inside it come right after the sample.
        step = self.config['build_snap_step']
        span = self.encoded['span']/self.config['position_bins']
        right = (3+int(np.ceil(2*step/span[0])), 3)
        candidates = placement_candidates(dict(self.config, build_search_sites=0), self.encoded,
                                          self.logits({right: 2.}), 3, 3)
        first = np.asarray(candidates[1])
        normalized = (first-self.encoded['low'])/self.encoded['span']
        grid = np.floor((1-normalized if self.encoded['rotated'] else normalized)*self.config['position_bins'])
        self.assertEqual(tuple(grid.astype(int)), right)

    def test_rotated_rows_map_squares_to_the_same_world_points_as_the_draw(self):
        encoded = dict(self.encoded, rotated=True)
        candidates = placement_candidates(self.config, encoded, self.logits({(10, 2): 5.}), 4, 4)
        np.testing.assert_allclose(candidates[0], self.world(4, 4, encoded), atol=1e-3)
        np.testing.assert_allclose(candidates[1], self.world(10, 2, encoded), atol=1e-3)

    def test_only_fast_new_configs_search_and_live_builds_carry_the_list(self):
        self.assertEqual(self.config.get('placement_search'), 'model')
        self.assertNotIn('placement_search', placement_config(self.config, 'full_mask'))
        rng = np.random.default_rng(0)
        for _ in range(40):
            actions, trace = self.policy.decide(self.encoded, None, rng=rng)[:2]
            for action in actions:
                if action['kind'] == 'build':
                    self.assertEqual(action['candidates'][0], [round(v, 3) for v in action['position'][:2]])
                    return
        self.skipTest('no build sampled')


if __name__ == '__main__':
    unittest.main()
