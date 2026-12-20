"""TODO #5: training freezes the live legality masks (the decision and the actors), not the stored-array superset."""
import copy
import unittest

import numpy as np

from event_policy import default_config
from generals_policy import NeuralPolicy
from test_fixtures import SMALL, entity, observation_fixture
from training_legality import build_legality


class FrozenLiveMaskTests(unittest.TestCase):
    def setUp(self):
        vocabulary, self.obs, self.terrain = observation_fixture()
        vocabulary = copy.deepcopy(vocabulary)
        # A dozer menu of two buildings, so availability (prerequisites) can differ between dozers and from the menu.
        vocabulary['templates'] = vocabulary['templates']+['ChinaCommandCenter']
        vocabulary['menus']['ChinaVehicleDozer|build'] = ['ChinaPowerPlant', 'ChinaCommandCenter']
        config = default_config(vocabulary)
        config.update(SMALL)
        self.policy = NeuralPolicy(config, 5)
        # Dozer 10 can build only the Power Plant now; dozer 11 only the Command Center.
        self.obs['own_entities'][0]['buildable_templates'] = ['ChinaPowerPlant']
        self.obs['own_entities'].append(entity(11, 'ChinaVehicleDozer', True, [140, 100, 0],
                                               buildable_templates=['ChinaCommandCenter']))

    def legality(self, template, builder):
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        target = self.policy.target(encoded, [{'kind': 'build', 'builder': builder, 'template': template,
                                               'position': [300, 300, 0], 'angle': 0.}])
        return encoded, target, build_legality(self.policy, encoded, target, 'test')

    def test_the_decision_mask_is_the_live_mask(self):
        encoded, target, legal = self.legality('ChinaPowerPlant', 10)
        np.testing.assert_array_equal(legal['action'], self.policy.live_mask(encoded))
        self.assertTrue(legal['action'][self.policy.action_choice(target)])
        # Each template some dozer can build now stays legal.
        kind = self.policy.actions[self.policy.action_choice(target)][0]
        for name in ('ChinaPowerPlant', 'ChinaCommandCenter'):
            self.assertTrue(legal['action'][self.policy.action_index[(kind, self.policy.config['templates'].index(name))]])

    def test_a_template_no_unit_can_build_is_masked(self):
        self.obs['own_entities'][-1]['buildable_templates'] = ['ChinaPowerPlant']  # nobody can build a Command Center
        encoded, target, legal = self.legality('ChinaPowerPlant', 10)
        center = self.policy.action_index[(self.policy.actions[self.policy.action_choice(target)][0],
                                           self.policy.config['templates'].index('ChinaCommandCenter'))]
        self.assertTrue(self.policy.action_mask(encoded)[center])  # the stored-array superset keeps it
        self.assertFalse(legal['action'][center])

    def test_actors_are_the_units_that_can_use_the_object(self):
        encoded, target, legal = self.legality('ChinaCommandCenter', 11)
        ids = encoded['ids']
        self.assertTrue(self.policy.actor_mask(encoded, 'build')[ids[10]])  # the kind alone allows dozer 10
        self.assertFalse(legal['actor'][ids[10]])
        self.assertTrue(legal['actor'][ids[11]])
        self.assertEqual(legal['selected'], [ids[11]])


if __name__ == '__main__':
    unittest.main()
