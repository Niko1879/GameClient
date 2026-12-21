"""Config 'apm_input' False (user, 21 Dec 2026): the policy never reads the player's APM; the live base rate still does."""
import os
import unittest

import numpy as np

from generals_policy import NeuralPolicy, apm_inputs, order_rate
from nn_numpy import no_grad
from test_fixtures import fixture


class ApmInputTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.assertIs(self.config['apm_input'], False)

    def outputs(self, config, apm):
        policy = NeuralPolicy(config, 4)
        encoded = policy.encoder.encode(self.obs, self.terrain, 0)
        encoded['apm'] = apm_inputs(apm)
        with no_grad():
            trunk = policy._trunk(encoded, None)
        return np.concatenate([trunk['core'].data.reshape(-1), np.asarray(trunk['value'].data).reshape(-1)]), policy, encoded

    def test_new_models_ignore_the_apm_feature(self):
        slow, _, _ = self.outputs(self.config, 20)
        fast, policy, encoded = self.outputs(self.config, 200)
        np.testing.assert_array_equal(slow, fast)
        self.assertAlmostEqual(order_rate(encoded), 200/60)  # the live base rate is still the configured APM

    def test_older_configs_still_read_it(self):
        config = {k: v for k, v in self.config.items() if k != 'apm_input'}
        slow, _, _ = self.outputs(config, 20)
        fast, _, _ = self.outputs(config, 200)
        self.assertFalse(np.array_equal(slow, fast))

    def test_the_torch_training_path_ignores_it_too(self):
        from train_events import EventLearner
        policy = NeuralPolicy(self.config, 4)
        learner = EventLearner(policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        results = []
        for apm in (20, 200):
            encoded = policy.encoder.encode(self.obs, self.terrain, 0)
            encoded['apm'] = apm_inputs(apm)
            target = policy.target(encoded, [])
            output = learner.model.teacher_heads([encoded], [target], *learner.model.events([encoded]))
            results.append(output['logp'].detach().cpu().numpy())
        np.testing.assert_array_equal(*results)

if __name__ == '__main__':
    unittest.main()
