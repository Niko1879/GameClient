"""The full-state critic's data (3 Dec 2026): the privileged encoding and the winner label."""
import copy
import unittest

import numpy as np

from event_store import episode_won
from generals_policy import (Encoder, PRIVILEGED_FEATURES, PRIVILEGED_SCALARS, PRIVILEGED_SCIENCE_BUCKETS)
from test_fixtures import fixture


class PrivilegedTest(unittest.TestCase):
    def setUp(self):
        self.config, self.observation, self.terrain = fixture()
        self.encoder = Encoder(self.config)

    def encode(self, observation, home=None):
        encoded = self.encoder.encode(observation, self.terrain, 100, home_position=home)
        return encoded, self.encoder.privileged(observation, encoded, 60)

    def test_shapes_scalars_and_buckets(self):
        _, p = self.encode(self.observation)
        self.assertEqual(p['privileged_numeric'].shape, (3, PRIVILEGED_FEATURES))
        self.assertEqual(p['privileged_types'].shape, (3,))
        self.assertEqual(p['privileged_scalars'].shape, (PRIVILEGED_SCALARS,))
        # One science and one upgrade, each in one bucket of its own range.
        buckets = p['privileged_scalars'][10:]
        self.assertEqual(buckets[:PRIVILEGED_SCIENCE_BUCKETS].sum(), 1)
        self.assertEqual(buckets[PRIVILEGED_SCIENCE_BUCKETS:].sum(), 1)
        self.assertAlmostEqual(p['privileged_numeric'][2, 3], .4)  # health ratio

    def test_rotation_matches_the_policy_frame(self):
        # A player starting in the far half sees every position mirrored through the centre, motion reversed.
        near, p_near = self.encode(self.observation, home=np.asarray([100., 100.]))
        far, p_far = self.encode(self.observation, home=np.asarray([900., 900.]))
        self.assertFalse(near['rotated']); self.assertTrue(far['rotated'])
        np.testing.assert_allclose(p_far['privileged_numeric'][:, :2], 1-p_near['privileged_numeric'][:, :2])
        np.testing.assert_allclose(p_far['privileged_numeric'][:, 5:9], -p_near['privileged_numeric'][:, 5:9])

    def test_policy_encoding_ignores_the_block(self):
        without = copy.deepcopy(self.observation); del without['privileged']
        a = self.encoder.encode(self.observation, self.terrain, 100)
        b = Encoder(self.config).encode(without, self.terrain, 100)
        for name in ('numeric', 'types', 'scalars'):
            np.testing.assert_array_equal(a[name], b[name])

    def test_empty_army_and_one_enemy_only(self):
        observation = copy.deepcopy(self.observation)
        observation['privileged'][0]['entities'] = []
        _, p = self.encode(observation)
        self.assertEqual(p['privileged_numeric'].shape, (1, PRIVILEGED_FEATURES))
        observation['privileged'].append(observation['privileged'][0])
        with self.assertRaises(ValueError):
            self.encode(observation)

    def test_winner_label(self):
        decided = {'winners': [2], 'end_frame': 900, 'players': []}
        self.assertIs(episode_won(decided, 2), True)
        self.assertIs(episode_won(decided, 3), False)
        self.assertIsNone(episode_won({'winners': [], 'end_frame': 0, 'players': []}, 2))
        self.assertIsNone(episode_won(None, 2))


if __name__ == '__main__':
    unittest.main()
