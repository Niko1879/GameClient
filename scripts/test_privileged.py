"""The critic's data (3-4 Dec 2026): the enemy's own observation (Encoder.opponent) and the winner label."""
import copy
import unittest

import numpy as np

from event_store import episode_won
from generals_policy import OPPONENT_FIELDS, Encoder
from test_fixtures import fixture


class OpponentObservationTest(unittest.TestCase):
    def setUp(self):
        self.config, self.observation, self.terrain = fixture()
        self.encoder = Encoder(self.config)

    def encode(self, observation, home):
        encoded = self.encoder.encode(observation, self.terrain, 100, home_position=home)
        return encoded, self.encoder.opponent(observation, self.terrain, 100, home_position=home)

    def test_every_field_is_encoded_as_an_observation(self):
        _, opponent = self.encode(self.observation, np.asarray([100., 100.]))
        self.assertEqual(set(opponent), {'opponent_'+name for name in OPPONENT_FIELDS}
                         | {'opponent_owners', 'opponent_visible', 'opponent_entity_count'})
        # Its three objects and our dozer it can see.
        self.assertEqual(int(opponent['opponent_entity_count'][0]), 4)
        self.assertEqual(sorted(opponent['opponent_owners'].tolist()), [2, 3, 3, 3])
        self.assertEqual(int(opponent['opponent_own'].sum()), 3)
        self.assertTrue(opponent['opponent_visible'].all())

    def test_the_enemy_view_is_in_our_frame(self):
        # Our dozer (id 10) as the enemy sees it sits where our own observation puts it, on both map halves.
        for home in (np.asarray([100., 100.]), np.asarray([900., 900.])):
            encoded, opponent = self.encode(self.observation, home)
            ours = encoded['numeric'][encoded['ids'][10], :2]
            theirs = opponent['opponent_numeric'][np.flatnonzero(opponent['opponent_owners'] == 2)[0], :2]
            np.testing.assert_allclose(theirs, ours)

    def test_policy_encoding_ignores_the_block(self):
        without = copy.deepcopy(self.observation); del without['privileged']
        a = self.encoder.encode(self.observation, self.terrain, 100)
        b = Encoder(self.config).encode(without, self.terrain, 100)
        for name in ('numeric', 'types', 'scalars'):
            np.testing.assert_array_equal(a[name], b[name])

    def test_any_faction_for_the_enemy_china_for_the_policy(self):
        observation = copy.deepcopy(self.observation)
        observation['privileged'][0]['player']['faction'] = 'FactionAmerica'
        self.encode(observation, np.asarray([100., 100.]))  # the enemy may be any faction
        observation['player']['faction'] = 'FactionAmerica'
        with self.assertRaises(ValueError):  # the acting player may not
            self.encoder.encode(observation, self.terrain, 100)

    def test_exactly_one_enemy(self):
        observation = copy.deepcopy(self.observation)
        observation['privileged'].append(observation['privileged'][0])
        with self.assertRaises(ValueError):
            self.encode(observation, np.asarray([100., 100.]))

    def test_winner_label(self):
        decided = {'winners': [2], 'end_frame': 900, 'players': []}
        self.assertIs(episode_won(decided, 2), True)
        self.assertIs(episode_won(decided, 3), False)
        self.assertIsNone(episode_won({'winners': [], 'end_frame': 0, 'players': []}, 2))
        self.assertIsNone(episode_won(None, 2))


if __name__ == '__main__':
    unittest.main()
