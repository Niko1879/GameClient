"""Config 'plain_scalars' (user, 21 Dec 2026): cash and the clock on plain scales beside their logarithms."""
import unittest

import numpy as np

from event_store import model_only
from generals_policy import PLAIN_SCALARS, SCALAR_FEATURES, NeuralPolicy, scalar_input_size, scalar_inputs
from nn_numpy import no_grad
from test_fixtures import fixture
from training_preparation import scalar_inputs as prepared_inputs


class PlainScalarTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.policy = NeuralPolicy(self.config, 4)

    def encode(self, cash, frame=0):
        obs = {**self.obs, 'player': {**self.obs['player'], 'cash': cash}}
        return self.policy.encoder.encode(obs, self.terrain, frame)

    def test_cash_and_minutes_are_recovered_from_the_stored_logarithms(self):
        self.assertIs(self.config['plain_scalars'], True)
        for cash, expected in ((0, [0, 0]), (2500, [2.5, .5]), (12000, [5, 2.4]), (90000, [5, 5])):
            row = self.encode(cash, frame=5*3600)
            row['scalars'] = row['scalars'].astype(np.float32)  # as shards store it
            values = scalar_inputs(self.config, row)
            np.testing.assert_array_equal(values[:SCALAR_FEATURES], row['scalars'])
            np.testing.assert_allclose(values[SCALAR_FEATURES:], [*expected, 5, .5], atol=1e-4)

    def test_the_opening_minutes_are_sharp(self):
        values = scalar_inputs(self.config, self.encode(0, frame=1800))
        np.testing.assert_allclose(values[-2:], [.5, .05], atol=1e-6)

    def test_older_configs_keep_their_width_and_the_key_ignores_it(self):
        older = {k: v for k, v in self.config.items() if k != 'plain_scalars'}
        self.assertEqual(scalar_input_size(self.config)-scalar_input_size(older), PLAIN_SCALARS)
        self.assertEqual(len(scalar_inputs(older, self.encode(500))), SCALAR_FEATURES)
        self.assertTrue(model_only(['plain_scalars']))
        self.assertIs(prepared_inputs, scalar_inputs)  # training and play compute them alike

    def test_the_network_reads_them(self):
        start = SCALAR_FEATURES
        with no_grad():
            before = np.asarray(self.policy._scalars(self.encode(1000)).data).copy()
            self.policy.parameters['scalar_in_w'].data[start:start+PLAIN_SCALARS] = 0
            after = np.asarray(self.policy._scalars(self.encode(1000)).data)
        self.assertFalse(np.array_equal(before, after))


if __name__ == '__main__':
    unittest.main()
