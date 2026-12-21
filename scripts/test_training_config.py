"""A dataset's config takes the data format from policy.json and every model setting from the current defaults."""
import json
from pathlib import Path
import unittest

import numpy as np

from event_policy import check_settings, default_config, training_config
from event_store import DATA_CONFIG, feature_identity
from generals_policy import NeuralPolicy, scalar_input_slices
from nn_numpy import no_grad
from test_fixtures import fixture

POLICY = Path(__file__).resolve().parents[1]/'replay-runtime/policy.json'


@unittest.skipUnless(POLICY.exists(), 'cloud bundles do not ship policy.json')
class TrainingConfigTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads(POLICY.read_text(encoding='utf-8-sig'))
        self.config = training_config(self.policy)

    def test_model_settings_are_the_current_defaults(self):
        current = default_config(self.policy, self.policy['placement_mode'])
        for name in set(current)-DATA_CONFIG:
            self.assertEqual(self.config[name], current[name], name)
        for name in ('weapon_art', 'plain_scalars', 'remembered_counts', 'angle_bearings'):
            self.assertIs(self.config[name], True)
        self.assertEqual(self.config['positions'], 'relative')
        self.assertNotIn('argument_loss_weights', self.config)  # every head weighs 1

    def test_the_data_format_and_feature_key_are_policy_jsons(self):
        for name in DATA_CONFIG & set(self.policy):
            self.assertEqual(self.config[name], self.policy[name], name)
        self.assertEqual(*(feature_identity(NeuralPolicy(c, parameters=False)) for c in (self.config, self.policy)))

    def test_a_missing_setting_is_refused_and_unset_ones_are_named(self):
        settings = check_settings(self.config)
        self.assertIsNone(settings['network'])
        self.assertEqual(settings['angle_bins'], 120)
        self.assertNotIn('types', settings)
        with self.assertRaisesRegex(ValueError, 'positions'):
            check_settings({k: v for k, v in self.config.items() if k != 'positions'})


class RememberedCountTests(unittest.TestCase):
    def test_a_fogged_enemy_building_is_counted_apart_from_visible_ones(self):
        config, obs, terrain = fixture()
        rows = [dict(e) for e in obs['known_nonowned_entities']]
        policy = NeuralPolicy(config, 4)
        kind = config['types'].index(rows[0]['type'])
        weights = policy.parameters['scalar_in_w']
        slices = scalar_input_slices(config)
        for visible, used, unused in ((True, 'enemy_counts', 'remembered_counts'), (False, 'remembered_counts', 'enemy_counts')):
            rows[0]['visible'] = visible
            encoded = policy.encoder.encode({**obs, 'known_nonowned_entities': rows[:1]}, terrain, 0)
            with no_grad():
                base = np.asarray(policy._scalars(encoded).data).copy()
                for name, changes in ((used, True), (unused, False)):
                    row = slices[name].start+kind
                    kept = weights.data[row].copy()
                    weights.data[row] = 5.
                    self.assertEqual(not np.array_equal(np.asarray(policy._scalars(encoded).data), base), changes, name)
                    weights.data[row] = kept


if __name__ == '__main__':
    unittest.main()
