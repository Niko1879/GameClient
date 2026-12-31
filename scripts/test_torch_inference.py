"""torch_inference: live play's body gives what the training network does, in fewer calls."""
import unittest

import torch

from generals_policy import NeuralPolicy
from policy_checkpoints import live_policy
from test_inference_server import looks
from test_network_alphastar import variant_config
from torch_inference import InferenceBody, packing
from training_preparation import encode_values


class InferenceBodyTests(unittest.TestCase):
    def test_same_outputs_as_the_training_network(self):
        for changes in ({}, {'positions': 'absolute'}):
            config, observation, terrain = variant_config('deep', effects='map')
            policy = NeuralPolicy({**config, **changes}, 6)
            model = live_policy(policy, device='cpu', dtype=torch.float64).model
            encoded = looks(policy, observation, terrain)
            encoded.append({**encoded[0], 'own': encoded[0]['own'] & False})  # a look without own units: an empty group
            with torch.inference_mode():
                values = encode_values(model, encoded)[0]
                self.assertEqual('ground_buckets' in values, not changes)
                staged = model.stager.stage({**values, **packing(values)})
                want = model.encode_inputs(staged)
                want = (model.rows_core(want['core_input']), want['features'], want['keys'], want['map'])
                for name, got, expected in zip(('core', 'features', 'keys', 'map'), InferenceBody(model)(staged), want):
                    self.assertEqual(got.shape, expected.shape)
                    self.assertLess(float((got-expected).abs().max()), 1e-9, (name, changes))


if __name__ == '__main__':
    unittest.main()
