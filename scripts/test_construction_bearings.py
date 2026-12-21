"""TODO #7: the angle head reads bearings from the building's site; the site is drawn first."""
import copy
import math
import os
import unittest

import numpy as np

from construction_bearings import BEARING_FEATURES, PER_REFERENCE, REFERENCES, bearings, grid_square, site_point
from generals_policy import NeuralPolicy
from nn_numpy import no_grad
from test_fixtures import fixture


def block(features, name):
    k = REFERENCES.index(name)
    return features[k*PER_REFERENCE:(k+1)*PER_REFERENCE]


class BearingFeatureTests(unittest.TestCase):
    def row(self, *, known=1., supply=(), builder=(.6, .5), rotated=False):
        side = 8
        static = np.zeros((side*side, 7))
        for x, y in supply:
            static[y*side+x, 2] = .5
        numeric = np.zeros((2, 30))
        numeric[0, :2] = builder
        return {'span': np.asarray([1000., 1000.]), 'low': np.asarray([0., 0.]), 'rotated': rotated,
                'numeric': numeric, 'map_static': static,
                'references': np.asarray([.1, .1, .9, .9, known])}

    def test_each_reference_is_a_unit_direction_distance_and_valid_flag(self):
        features = bearings(self.row(supply=[(4, 0)]), np.asarray([.5, .5]), 0)
        self.assertEqual(features.shape, (BEARING_FEATURES,))
        np.testing.assert_allclose(block(features, 'builder')[[0, 1, 3]], [1, 0, 1], atol=1e-6)  # due east, 100 units
        self.assertAlmostEqual(float(block(features, 'builder')[2]), math.log1p(1)/3, places=5)
        np.testing.assert_allclose(block(features, 'own_start')[:2], [-math.sqrt(.5)]*2, atol=1e-6)
        np.testing.assert_allclose(block(features, 'enemy_start')[:2], [math.sqrt(.5)]*2, atol=1e-6)
        # Supply cell (4, 0) of 8: centre (0.5625, 0.0625), nearly due south (canonical -y).
        supply = block(features, 'supply')
        self.assertEqual(float(supply[3]), 1.)
        d = np.asarray([.0625, -.4375])
        np.testing.assert_allclose(supply[:2], d/np.hypot(*d), atol=1e-6)

    def test_missing_unknown_and_coincident_references_are_zero(self):
        features = bearings(self.row(known=0., builder=(.5, .5)), np.asarray([.5, .5]), 0)
        for name in ('builder', 'enemy_start', 'supply'):  # on the site, unscouted, no supply on the map
            self.assertFalse(block(features, name).any(), name)
        self.assertEqual(float(block(features, 'own_start')[3]), 1.)
        self.assertFalse(block(bearings(self.row(), np.asarray([.5, .5]), None), 'builder').any())

    def test_the_nearest_supply_is_measured_in_world_units(self):
        row = self.row(supply=[(7, 4), (4, 0)])
        row['span'] = np.asarray([4000., 1000.])  # x four times longer: (4, 0) is nearer in world units
        d = np.asarray([.0625*4000, -.4375*1000])  # not (7, 4): 1,751 units east against 504
        np.testing.assert_allclose(block(bearings(row, np.asarray([.5, .5]), 0), 'supply')[:2], d/np.hypot(*d), atol=1e-6)

    def test_canonical_bearings_turn_with_the_angle_target_on_rotated_rows(self):
        # Rotated rows: canonical = 1 - normalised, the angle target is the world angle + pi; so is the bearing.
        site, builder = np.asarray([.3, .4]), np.asarray([.7, .2])
        features = block(bearings(self.row(builder=builder, rotated=True), site, 0), 'builder')
        world = lambda c: 1000*(1-c)
        dx, dy = world(builder)-world(site)
        expected = math.atan2(dy, dx)+math.pi
        self.assertAlmostEqual(math.remainder(math.atan2(features[1], features[0])-expected, math.tau), 0, places=6)


class SiteFirstTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.assertTrue(self.config['angle_bearings'])
        self.policy = NeuralPolicy(self.config, 5)

    def test_live_builds_draw_the_site_then_the_angle_from_its_bearings(self):
        policy, calls = self.policy, []
        location, angle = policy._location, policy._angle_logits
        policy._location = lambda *a: (calls.append('location'), location(*a))[1]
        policy._angle_logits = lambda trunk, action, extra=None: (calls.append(('angle', extra)), angle(trunk, action, extra))[1]
        encoded = policy.encoder.encode(self.obs, self.terrain, 0)
        rng = np.random.default_rng(0)
        for _ in range(60):
            calls.clear()
            actions, trace = policy.decide(encoded, None, rng=rng)[:2]
            if any(a['kind'] == 'build' for a in actions):
                break
        else:
            self.skipTest('no build sampled')
        self.assertEqual([c if c == 'location' else c[0] for c in calls][-2:], ['location', 'angle'])
        selected = trace.get('selection') or trace.get('unit')
        extra = calls[-1][1]
        self.assertEqual(extra.shape, (BEARING_FEATURES,))
        site = site_point(self.config, trace['x'], trace['y'])
        candidates = [bearings(encoded, site, i) for i in range(len(encoded['numeric']))]+[bearings(encoded, site, None)]
        self.assertTrue(any(np.array_equal(extra, c) for c in candidates))
        np.testing.assert_array_equal(extra[PER_REFERENCE:], bearings(encoded, site, None)[PER_REFERENCE:])
        build = next(a for a in actions if a['kind'] == 'build')
        bin_angle = trace['angle']*math.tau/self.config['angle_bins']
        self.assertAlmostEqual(build['angle'], (bin_angle+(math.pi if encoded['rotated'] else 0)) % math.tau)

    def test_old_configs_keep_the_angle_first_and_its_width(self):
        config = {k: v for k, v in self.config.items() if k != 'angle_bearings'}
        old = NeuralPolicy(config, 5)
        width = self.policy.parameters['angle_w'].data.shape[0]-old.parameters['angle_w'].data.shape[0]
        self.assertEqual(width, BEARING_FEATURES if not self.config.get('head_hidden') else 0)
        from event_policy import placement_config
        self.assertNotIn('angle_bearings', placement_config(self.config, 'full_mask'))
        with self.assertRaises(ValueError):
            NeuralPolicy(dict(self.config, placement_mode='full_mask'), 5)


class TrainPlayAgreementTests(unittest.TestCase):
    def test_training_scores_the_human_site_bearings_as_play_does(self):
        from train_events import EventLearner
        config, obs, terrain = fixture()
        policy = NeuralPolicy(config, 5)
        rows = []
        for home in ([100, 100], [900, 900]):
            encoded = policy.encoder.encode(copy.deepcopy(obs), terrain, 0, home_position=home)
            target = policy.target(encoded, [{'kind': 'build', 'builder': 10, 'template': 'ChinaPowerPlant',
                                               'position': [350, 420, 0], 'angle': 5*np.pi/8}])
            rows.append({'encoded': encoded, 'target': target, 'scope': 'event'})
        from training_legality import build_legality
        from event_store import feature_identity
        key = feature_identity(policy)
        for row in rows:
            row['encoded']['_training_legality'] = build_legality(policy, row['encoded'], row['target'], key)
            x, y = grid_square(config, row['target']['cell'], row['target']['offset'])
            self.assertTrue(bearings(row['encoded'], site_point(config, x, y), 0)[3])  # the builder is a reference
        learner = EventLearner(policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        learner.model.legality_key = key
        encoded = [r['encoded'] for r in rows]
        output = learner.model.teacher_heads(encoded, [r['target'] for r in rows], *learner.model.events(encoded))
        with no_grad():
            expected = [float(policy.decide(r['encoded'], None, teacher=r['target'])[4].data) for r in rows]
        np.testing.assert_allclose(output['logp'].detach().cpu().numpy(), expected, rtol=3e-6, atol=2e-5)
        # The bearings reach the angle head: its weights over them receive gradient.
        learner.batch(rows, train=True)
        grad = learner.model.weights['angle_w' if not config.get('head_hidden') else 'angle_head_w'].grad
        self.assertGreater(float(grad[-BEARING_FEATURES:].abs().sum().cpu()), 0)


if __name__ == '__main__':
    unittest.main()
