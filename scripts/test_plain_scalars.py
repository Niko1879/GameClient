"""Config 'plain_scalars' (user, 21 Dec 2026): cash, the clock and power on plain scales beside their stored forms."""
import unittest

import numpy as np

from event_store import model_only
from generals_policy import BATTLE_PLAN_FEATURES, PLAIN_SCALARS, SCALAR_FEATURES, NeuralPolicy, scalar_input_size, scalar_inputs
from nn_numpy import no_grad
from test_fixtures import fixture
from training_preparation import scalar_inputs as prepared_inputs


class PlainScalarTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.policy = NeuralPolicy(self.config, 4)

    def encode(self, cash, frame=0, **player):
        obs = {**self.obs, 'player': {**self.obs['player'], 'cash': cash, **player}}
        return self.policy.encoder.encode(obs, self.terrain, frame)

    def test_cash_and_minutes_are_recovered_from_the_stored_logarithms(self):
        self.assertIs(self.config['plain_scalars'], True)
        for cash, expected in ((0, [0, 0]), (2500, [2.5, .5]), (12000, [5, 2.4]), (90000, [5, 5])):
            row = self.encode(cash, frame=5*3600)
            row['scalars'] = row['scalars'].astype(np.float32)  # as shards store it
            values = scalar_inputs(self.config, row)
            np.testing.assert_array_equal(values[:SCALAR_FEATURES], row['scalars'])
            np.testing.assert_allclose(values[SCALAR_FEATURES:SCALAR_FEATURES+4], [*expected, 5, .5], atol=1e-4)

    def test_the_opening_minutes_are_sharp(self):
        values = scalar_inputs(self.config, self.encode(0, frame=1800))
        np.testing.assert_allclose(values[SCALAR_FEATURES+2:SCALAR_FEATURES+4], [.5, .05], atol=1e-6)

    def test_a_unit_of_power_shows_and_a_shortage_is_flagged(self):
        for made, used, expected in ((10, 10, [0, 0]), (10, 11, [-.2, 1]), (15, 11, [.8, 0]), (5, 60, [-4, 1]), (60, 5, [4, 0])):
            row = self.encode(0, power_production=made, power_consumption=used)
            row['scalars'] = row['scalars'].astype(np.float32)  # as shards store it
            values = scalar_inputs(self.config, row)
            np.testing.assert_allclose(values[SCALAR_FEATURES+4:SCALAR_FEATURES+PLAIN_SCALARS], expected, atol=1e-6)

    def test_older_configs_keep_their_width_and_the_key_ignores_it(self):
        older = {k: v for k, v in self.config.items() if k != 'plain_scalars'}
        self.assertEqual(scalar_input_size(self.config)-scalar_input_size(older), PLAIN_SCALARS)
        self.assertEqual(len(scalar_inputs(older, self.encode(500))), SCALAR_FEATURES+BATTLE_PLAN_FEATURES)
        self.assertTrue(model_only(['plain_scalars']))
        self.assertIs(prepared_inputs, scalar_inputs)  # training and play compute them alike

    def test_battle_plans_are_known_by_owner_without_scouting(self):
        me = self.obs['player']['index']
        obs = {**self.obs, 'battle_plans': [{'owner': me+1, 'plan': 3}], 'known_nonowned_entities': []}
        row = self.policy.encoder.encode(obs, self.terrain, 0)
        np.testing.assert_array_equal(scalar_inputs(self.config, row)[-BATTLE_PLAN_FEATURES:], [0, 0, 0, 0, 0, 1])
        obs['battle_plans'] = [{'owner': me, 'plan': 1}]
        row = self.policy.encoder.encode(obs, self.terrain, 0)
        np.testing.assert_array_equal(row['battle_plans'], [1, 0, 0, 0, 0, 0])
        older = {k: v for k, v in self.config.items() if k != 'battle_plans'}
        self.assertEqual(scalar_input_size(self.config)-scalar_input_size(older), BATTLE_PLAN_FEATURES)
        self.assertTrue(model_only(['battle_plans']))
        del row['battle_plans']
        with self.assertRaisesRegex(ValueError, 're-export'):
            scalar_inputs(self.config, row)

    def test_the_network_reads_them(self):
        start = SCALAR_FEATURES
        with no_grad():
            before = np.asarray(self.policy._scalars(self.encode(1000)).data).copy()
            self.policy.parameters['scalar_in_w'].data[start:start+PLAIN_SCALARS] = 0
            after = np.asarray(self.policy._scalars(self.encode(1000)).data)
        self.assertFalse(np.array_equal(before, after))


if __name__ == '__main__':
    unittest.main()
