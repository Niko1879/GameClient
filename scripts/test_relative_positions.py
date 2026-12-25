"""Relative positions (relative_positions.py, TODO #4, user 20 Dec 2026)."""
from __future__ import annotations

import copy
import unittest
import unittest.mock

import numpy as np
import torch

from generals_policy import MAP_CHANNELS, MAP_POOL, STATIC_MAP_CHANNELS, NeuralPolicy, map_planes
from relative_positions import (DISTANCE_EDGES, GROUND_BUCKETS, GROUND_FAR, MAP_DISTANCE_SCALE, RELATIVE_MAP_CHANNELS, RELATIVE_SCALE,
                                RELATIVE_STATIC_CHANNELS, _Ground, enemy_start, idle_builder_plane, pair_buckets,
                                references, relative_static, relative_view)
from test_alphagenerals import numpy_logp, observations, rows_for
from test_network_alphastar import DeepNetworkTests
from torch_policy_v3 import TorchPolicyV3


def relative_fixture(starts=True):
    """The effects fixture (entities, effects, cues) on a two-start map, relative config."""
    name, config, observation, terrain = observations()[2]
    config = {**config, 'positions': 'relative'}
    terrain = dict(terrain)
    if starts:
        low, high = np.asarray(terrain['extent_low'][:2]), np.asarray(terrain['extent_high'][:2])
        home = np.mean([e['position'][:2] for e in observation['own_entities']], axis=0)
        terrain['start_positions'] = [[*home, 0.], [*(low+high-home), 0.]]
    return config, observation, terrain


class ReferenceTests(unittest.TestCase):
    def test_enemy_start_is_the_other_of_two_starts_only(self):
        home = [100., 100.]
        self.assertEqual(enemy_start({'start_positions': [[110, 90, 0], [900, 900, 0]]}, home), [900, 900, 0])
        self.assertIsNone(enemy_start({'start_positions': [[110, 90, 0], [900, 900, 0], [100, 900, 0]]}, home))
        self.assertIsNone(enemy_start({}, home))
        self.assertIsNone(enemy_start({'start_positions': [[1, 1, 0], [2, 2, 0]]}, None))

    def test_references_use_the_canonical_frame(self):
        low, span = np.asarray([0., 0.]), np.asarray([1000., 1000.])
        plain = references([200, 300], [800, 700], low, span, False)
        np.testing.assert_allclose(plain, [.2, .3, .8, .7, 1.])
        rotated = references([800, 700], [200, 300], low, span, True)
        np.testing.assert_allclose(rotated, [.2, .3, .8, .7, 1.])
        np.testing.assert_allclose(references([200, 300], None, low, span, False), [.2, .3, 0, 0, 0])


class ViewTests(unittest.TestCase):
    def setUp(self):
        config, observation, terrain = relative_fixture()
        self.policy = NeuralPolicy(config, 5)
        self.encoded = self.policy.encoder.encode(observation, terrain, 6)

    def test_encoded_rows_carry_references(self):
        refs = self.encoded['references']
        self.assertEqual(refs[4], 1.)
        # The canonical frame puts the own start in the low half, the enemy's opposite it.
        np.testing.assert_allclose(refs[:2]+refs[2:4], [1., 1.], atol=1e-9)

    def test_entities_see_offsets_never_coordinates(self):
        e, view = self.encoded, relative_view(self.policy.config, self.encoded)
        count, span, refs = e['entity_count'] if 'entity_count' in e else len(e['entities']), e['span'], e['references']
        xy = e['numeric'][:count, :2]
        np.testing.assert_allclose(view['numeric'][:count, :2], (xy-refs[:2])*span/RELATIVE_SCALE)
        np.testing.assert_array_equal(view['numeric'][:, 2:], e['numeric'][:, 2:])
        np.testing.assert_array_equal(e['numeric'][:count, :2], xy)  # the row is unchanged
        position = view['position'][:count]
        np.testing.assert_allclose(position[:, :2], (refs[:2]-xy)*span/RELATIVE_SCALE)
        np.testing.assert_allclose(position[:, 3:5], (refs[2:4]-xy)*span/RELATIVE_SCALE)
        self.assertTrue((position[:, 6] == 1).all())
        from relative_positions import POSITION_FEATURES
        self.assertEqual(view['position'].shape[1], POSITION_FEATURES)  # no landmark columns (attention relates them)
        edge = (np.minimum(xy, 1-xy)*span).min(axis=1)/RELATIVE_SCALE
        np.testing.assert_allclose(position[:, 7], edge)
        # Ground distance on the open fixture map: between the coarse cells' centres (16 x 16 over 1000 units).
        def centre(points):
            return (np.floor(np.asarray(points)*16).clip(0, 15)+.5)/16
        expected = np.round(np.hypot(*((centre(xy)-centre(refs[None, :2]))*span).T)/2)*2/RELATIVE_SCALE
        np.testing.assert_allclose(position[:, 2], expected)

    def test_moving_the_whole_scene_leaves_entity_offsets_alone(self):
        shifted = dict(self.encoded, numeric=self.encoded['numeric'].copy(), references=self.encoded['references'].copy())
        count = len(self.encoded['entities'])
        shifted['numeric'][:count, :2] += .05
        shifted['references'][:4] += .05
        a = relative_view(self.policy.config, self.encoded)['numeric'][:count, :2]
        b = relative_view(self.policy.config, shifted)['numeric'][:count, :2]
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_rally_tasks_and_effects_are_relative(self):
        e, view = self.encoded, relative_view(self.policy.config, self.encoded)
        span, refs = e['span'], e['references']
        placed = e['effect_numeric'][:, 3] > 0
        self.assertTrue(placed.any())
        np.testing.assert_allclose(view['effect_numeric'][placed, :2], (e['effect_numeric'][placed, :2]-refs[:2])*span/RELATIVE_SCALE)
        from unit_tasks import TASKS
        flag, point = len(TASKS)+2, len(TASKS)+3
        has = e['task_numeric'][:, flag] > .5
        np.testing.assert_allclose(view['task_numeric'][has, point:point+2],
                                   (e['task_numeric'][has, point:point+2]-refs[:2])*span/RELATIVE_SCALE)
        np.testing.assert_array_equal(view['task_numeric'][~has, point:point+2], 0)

    def test_waves_separate_near_places_and_depend_only_on_the_gap(self):
        from relative_positions import WAVELENGTHS, waves
        a = np.asarray([[1000., 0.], [1100., 0.]])
        first, second = waves(a)
        k, n = list(WAVELENGTHS).index(400), len(WAVELENGTHS)
        np.testing.assert_allclose([first[k], first[2*n+k]], [0, -1], atol=1e-9)
        np.testing.assert_allclose([second[k], second[2*n+k]], [-1, 0], atol=1e-9)
        shifted = waves(a+[1234., -567.])
        self.assertAlmostEqual(first@second, shifted[0]@shifted[1])
        e, view = self.encoded, relative_view(self.policy.config, self.encoded)
        count = len(e['entities'])
        np.testing.assert_allclose(view['position'][:count, 8:],
                                   waves((e['numeric'][:count, :2]-e['references'][:2])*e['span']))
        self.assertFalse(view['position'][count:].any())  # padding stays zero

    def test_task_and_link_offsets_are_world_units_with_plain_distance(self):
        from unit_tasks import RELATIONS, STATUS, TASKS
        point, first = len(TASKS)+3, len(STATUS)
        e = dict(self.encoded, span=np.asarray([4000., 2000.]), task_numeric=self.encoded['task_numeric'].copy(),
                 task_relation_features=self.encoded['task_relation_features'].copy())
        e['task_numeric'][0, point-1:point+5] = [1, .5, .5, .075, -.2, .075**2+.2**2]  # 300, -400 units on this map
        e['task_relation_features'][:] = 0
        e['task_relation_features'][0, 1] = [0, 1, 0, .025, 0, .025**2]  # 100 units along x
        view = relative_view(self.policy.config, e)
        np.testing.assert_allclose(view['task_numeric'][0, point+2:point+5]*RELATIVE_SCALE, [300, -400, 500])
        np.testing.assert_allclose(view['task_relation_features'][0, 1], [0, 1, 0, .1, 0, .1])
        self.assertEqual(np.count_nonzero(view['task_relation_features']), 3)  # unlinked relations stay zero
        self.assertEqual(view['task_relation_features'].shape[1], len(RELATIONS))
        self.assertEqual(e['task_relation_features'][0, 1, first], .025)  # the stored row is unchanged

    def test_destinations_off_the_map_are_capped(self):
        from unit_tasks import TASKS
        point = len(TASKS)+3
        e = dict(self.encoded, span=np.asarray([4000., 4000.]), task_numeric=self.encoded['task_numeric'].copy())
        e['task_numeric'][0, point-1:point+5] = [1, -38.8, 16.1, -39.2, 15.2, 39.2**2+15.2**2]  # seen in a retail game
        view = relative_view(self.policy.config, e)
        np.testing.assert_array_equal(view['task_numeric'][0, point:point+5],
                                      [-GROUND_FAR, GROUND_FAR, -GROUND_FAR, GROUND_FAR, GROUND_FAR])

    def test_the_static_map_holds_offsets_and_the_enemy_start(self):
        static = relative_static(self.encoded)
        self.assertEqual(static.shape[1], STATIC_MAP_CHANNELS+RELATIVE_STATIC_CHANNELS)
        side = int(round(len(static)**.5))
        refs, span = self.encoded['references'], self.encoded['span']
        corner = np.asarray([.5, .5])/side
        np.testing.assert_allclose(static[0, 3:5], (corner-refs[:2])*span/RELATIVE_SCALE)
        np.testing.assert_allclose(static[0, -5:-3], (corner-refs[2:4])*span/RELATIVE_SCALE)
        self.assertTrue((static[:, -3] == 1).all())
        ground = _Ground(self.encoded)
        home = int(ground.cells(refs[None, :2])[0])
        self.assertEqual(static[:, -2].min(), 0)  # zero at the own start's cell
        # The map planes' distances are on their own, smaller scale; an entity's are not.
        self.assertAlmostEqual(static[0, -2]*MAP_DISTANCE_SCALE, ground.between([0], home)[0])
        np.testing.assert_array_equal(static[:, [0, 1, 2, 5, 6]], self.encoded['map_static'][:, [0, 1, 2, 5, 6]])
        planes = map_planes(self.encoded, MAP_POOL, self.policy.config)
        self.assertEqual(planes.shape[0], MAP_CHANNELS+RELATIVE_MAP_CHANNELS)

    def test_idle_builder_plane_is_zero_at_an_idle_dozer_and_one_without(self):
        from unit_tasks import TASKS
        config = self.policy.config
        # Broke: nothing is affordable, and the plane still shows the dozer.
        e = dict(self.encoded, task_numeric=self.encoded['task_numeric'].copy(),
                 production_ready=np.zeros_like(self.encoded['production_ready']))
        dozer = next(i for i, entity in enumerate(e['entities']) if entity['own'] and entity['type'] == 'ChinaVehicleDozer')
        other = next(i for i, entity in enumerate(e['entities']) if entity['own'] and entity['type'] != 'ChinaVehicleDozer')
        count = len(e['entities'])
        e['task_numeric'][:count, TASKS.index('idle')] = 0
        np.testing.assert_array_equal(idle_builder_plane(config, e, 16), GROUND_FAR/MAP_DISTANCE_SCALE)
        e['task_numeric'][other, TASKS.index('idle')] = 1  # an idle own object that builds nothing
        np.testing.assert_array_equal(idle_builder_plane(config, e, 16), GROUND_FAR/MAP_DISTANCE_SCALE)
        e['task_numeric'][dozer, TASKS.index('idle')] = 1
        plane = idle_builder_plane(config, e, 16)
        x, y = np.clip((e['numeric'][dozer, :2]*16).astype(int), 0, 15)
        self.assertEqual(plane[y*16+x], 0)
        self.assertLess(plane.min(), plane.max())

    def test_pair_buckets_follow_ground_and_line_distance(self):
        ground, line = pair_buckets(self.encoded)
        count = len(self.encoded['entities'])
        self.assertTrue((np.diag(ground)[:count] == 0).all())
        np.testing.assert_array_equal(ground[:count, :count], ground[:count, :count].T)
        xy = self.encoded['numeric'][:count, :2]*self.encoded['span']
        far = int(np.argmax(np.hypot(*(xy-xy[0]).T)))
        expected = np.searchsorted(DISTANCE_EDGES, np.hypot(*(xy[far]-xy[0])), side='right')
        self.assertEqual(line[0, far], expected)
        self.assertGreater(ground[0, far], 0)
        self.assertFalse(ground[count:].any() or line[:, count:].any())

    def test_line_buckets_are_the_edges_search_at_and_around_every_edge(self):
        near = np.concatenate([DISTANCE_EDGES+d for d in (-1, -1e-9, 0, 1e-9, .5)]+[[0, .3, 9000, 1e6]])
        points = np.stack([near, np.zeros(len(near))], axis=1)
        e = dict(self.encoded, entity_count=len(near), numeric=points, span=np.ones(2), cells=np.zeros(len(near), dtype=int))
        _, line = pair_buckets(e)
        distance = np.abs(near[:, None]-near)
        np.testing.assert_array_equal(line, np.searchsorted(DISTANCE_EDGES, distance, side='right'))

    def test_every_row_of_a_large_batch_gets_its_own_games_terrain(self):
        # Two rows each of more games than the caches ever held, interleaved: terrain was looked up by the address of a
        # derived array, which another game's array took over once a cache dropped it (24 Dec 2026).
        from generals_policy import pool_grid
        import training_preparation
        games = [dict(self.encoded, references=np.asarray([.1+.002*g, .2, .9-.002*g, .8, 1.])) for g in range(150)]
        spec = training_preparation.PreparationSpec(self.policy.config, 'key', reference=self.policy)
        for kept in (training_preparation.STATIC_PLANES, 7):
            with unittest.mock.patch.object(training_preparation, 'STATIC_PLANES', kept):
                rows = games+games
                values, _ = training_preparation.encode_values(spec, rows)
            planes, index = values['map_statics'][0], values['map_static_index'][0]
            self.assertEqual(len(planes), len(games))
            for row, place in zip(rows, index):
                static = relative_static(row)
                expected = pool_grid(static.T, int(round(len(static)**.5))).T.astype(np.float32)
                np.testing.assert_array_equal(planes[place], expected)

    def test_a_wall_makes_ground_far_and_its_own_bucket(self):
        from test_fixtures import ground_table
        e = dict(self.encoded, ground_key=np.frombuffer(bytes.fromhex(ground_table('00000000000000f2', walled=True)['key']),
                                                        dtype=np.uint8).copy())
        ground = _Ground(e)
        self.assertEqual(ground.between([0], 15)[0], GROUND_FAR)  # the last column is cut off
        self.assertLess(ground.between([0], 14)[0], GROUND_FAR)
        np.testing.assert_array_equal(ground.plane([14, 15]) == GROUND_FAR, False)  # the nearer of the two
        e['numeric'] = e['numeric'].copy()
        e['cells'] = np.asarray(e['cells']).copy()
        e['cells'][1] = 31  # stored 32-grid cell (31, 0): coarse (15, 0), behind the wall
        buckets, _ = pair_buckets(e)
        self.assertEqual(buckets[0, 1], GROUND_BUCKETS-1)

    def test_rotated_rows_read_the_table_in_native_order(self):
        from ground_distance import write_table
        from test_fixtures import GROUND_CACHE
        steps = np.abs(np.arange(256)[:, None]-np.arange(256))  # distance: how far apart the native cells' numbers are
        key = '00000000000000f3'
        import os
        if not os.path.exists(os.path.join(GROUND_CACHE, key+'.gd')):
            write_table(GROUND_CACHE, key, steps)
        e = dict(self.encoded, ground_key=np.frombuffer(bytes.fromhex(key), dtype=np.uint8).copy(), rotated=True)
        ground = _Ground(e)
        # Canonical cell c is native 255-c when rotated, and distances between cells stay what they are.
        np.testing.assert_allclose(ground.plane([3])*RELATIVE_SCALE/2, np.abs(np.arange(256)-3))
        np.testing.assert_allclose(ground.between(np.arange(256), 3)*RELATIVE_SCALE/2, np.abs(np.arange(256)-3))
        np.testing.assert_array_equal(ground.buckets(np.arange(256))[3], np.searchsorted(DISTANCE_EDGES, np.abs(np.arange(256)-3)*2, 'right'))

    def test_rows_without_references_are_refused(self):
        plain = {k: v for k, v in self.encoded.items() if k != 'references'}
        with self.assertRaises(ValueError):
            relative_view(self.policy.config, plain)

    def test_absolute_is_the_default_and_unknown_modes_fail(self):
        from relative_positions import relative
        self.assertFalse(relative({}))
        with self.assertRaises(ValueError):
            relative({'positions': 'polar'})


class DistanceBiasTests(unittest.TestCase):
    def test_the_lookup_and_its_gradient_equal_plain_indexing(self):
        torch.manual_seed(0)
        table = torch.randn(17*16, 4, dtype=torch.float64, requires_grad=True)
        for shape in ((3, 5, 7), (2, 0, 4)):
            buckets = torch.randint(0, len(table), shape)
            weight = torch.randn(shape[0], 4, *shape[1:], dtype=torch.float64)
            values = table[buckets].permute(0, 3, 1, 2), TorchPolicyV3.distance_bias(table, buckets)
            with self.subTest(shape=shape):
                torch.testing.assert_close(*values, rtol=0, atol=0)
                torch.testing.assert_close(*(torch.autograd.grad((value*weight).sum(), table)[0] for value in values))


class RelativeHeadAgreementTests(unittest.TestCase):
    def test_numpy_and_torch_agree_with_relative_positions(self):
        for starts in (True, False):
            config, observation, terrain = relative_fixture(starts)
            policy = NeuralPolicy(config, 5)
            # Non-zero distance biases, so their wiring counts (they start at zero).
            rng = np.random.default_rng(3)
            for name, parameter in policy.parameters.items():
                if name.endswith(('_ground_bias', '_line_bias')):
                    parameter.data[:] = rng.normal(0, 1, parameter.data.shape)
            self.assertEqual(policy.parameters['map_project'].data.shape[1],
                             MAP_CHANNELS+RELATIVE_MAP_CHANNELS+policy.parameters['map_project'].data.shape[0])
            rows = rows_for(policy, observation, terrain)
            model = TorchPolicyV3(policy, dtype=torch.float64)
            encoded = [row['encoded'] for row in rows]
            output = model.teacher_heads(encoded, [row['target'] for row in rows], *model.events(encoded))
            expected = [numpy_logp(policy, row)[0] for row in rows]
            with self.subTest(starts=starts):
                np.testing.assert_allclose(output['logp'].detach().numpy(), expected, rtol=1e-9, atol=1e-9)

    def test_relative_inputs_change_the_scores(self):
        config, observation, terrain = relative_fixture()
        absolute = NeuralPolicy({k: v for k, v in config.items() if k != 'positions'}, 5)
        relative_policy = NeuralPolicy(config, 5)
        row = rows_for(relative_policy, observation, terrain)[1]
        # Same seed, same shapes apart from map_project: the scores differ because the inputs do.
        self.assertNotAlmostEqual(numpy_logp(absolute, row)[0], numpy_logp(relative_policy, row)[0], places=6)


class AbsoluteDeepNetworkTests(DeepNetworkTests):
    """The fixtures default to relative positions (default_config): every deep-network test (learn, checkpoint,
    play through torch) again with absolute positions, the A/B control and every checkpoint before 20 Dec."""
    extra = {'effects': 'map', 'positions': 'absolute'}

    def test_positions_are_model_only(self):
        from event_store import feature_identity
        from test_network_alphastar import variant_config
        relative_policy = NeuralPolicy(variant_config('deep', effects='map')[0], parameters=False)
        self.assertEqual(relative_policy.config['positions'], 'relative')
        self.assertEqual(feature_identity(self.policy), feature_identity(relative_policy))


if __name__ == '__main__':
    unittest.main()
