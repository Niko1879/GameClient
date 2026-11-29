"""Belief pilot oracle inputs (oracle_inputs.py): frame lookup never reads ahead, and the inputs reach the network."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

import oracle_inputs
from oracle_inputs import CELLS, ORACLE_PLANES, SCALAR_NAMES, OracleSource

NAMES = np.array(['army_value', 'money_earned', 'cash', 'dozers', 'command_centers', 'barracks', 'war_factories',
                  'airfields', 'rank', 'rank_progress_milli'])


def write_match(directory, number, frames, ticks=60):
    """A two-player belief file; player 2's labels carry the snapshot index in army_value and money_earned."""
    t = len(frames)
    data = {'frames': np.asarray(frames, dtype=np.int32), 'players': np.array([2, 3], dtype=np.int8),
            'ticks_per_second': np.int16(ticks), 'type_names': np.array(['ChinaTankBattleMaster', 'NotInConfig']),
            'y_scalar_names': NAMES}
    for player in (2, 3):
        scalar = np.zeros((t, len(NAMES)), dtype=np.int32)
        scalar[:, 0] = 1000*np.arange(t)
        scalar[:, 1] = 100*np.arange(t)
        units = np.zeros((t, 3, CELLS), dtype=np.uint8)
        units[:, 1, 17] = np.arange(t)
        collect = np.zeros((t, 2), dtype=bool); collect[:, 1] = True
        p = f'p{player}_'
        data.update({p+'y_scalar': scalar, p+'y_units': units, p+'y_unknown': np.zeros((t, 7, CELLS), dtype=bool),
                     p+'y_collect': collect, p+'y_tech': np.zeros((t, 1), dtype=bool),
                     p+'pile_cells': np.array([3, 200], dtype=np.int16), p+'tech_cells': np.array([5], dtype=np.int16),
                     # (snapshot, type name index, count): 4 Battlemasters and an unknown type at snapshot 1.
                     p+'y_comp': np.array([[1, 0, 4], [1, 1, 2]], dtype=np.int32)})
    np.savez(Path(directory)/f'match_{number}.npz', **data)


CONFIG = {'types': ['<unknown>', 'ChinaTankBattleMaster', 'Other'], 'oracle': 'truth'}


class OracleSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        write_match(self.temporary.name, 7, [0, 12, 24, 36])
        self.source = OracleSource(CONFIG, self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_latest_snapshot_at_or_before_never_after(self):
        for frame, expected in ((0, 0), (11, 0), (12, 1), (35, 2), (36, 3), (100, 3)):
            scalars, _ = self.source.inputs('pgo:7', 2, frame)
            self.assertEqual(scalars[0], 1)
            self.assertAlmostEqual(scalars[1], np.log1p(expected), places=5, msg=frame)

    def test_composition_maps_type_names_and_planes_hold_the_grid(self):
        scalars, planes = self.source.inputs('pgo:7', 3, 12)
        counts = scalars[len(SCALAR_NAMES):]
        self.assertAlmostEqual(counts[1], 2.0, places=5)          # sqrt(4) Battlemasters
        self.assertAlmostEqual(counts[0], np.sqrt(2), places=5)   # unknown name -> '<unknown>'
        self.assertEqual(planes.shape, (ORACLE_PLANES, CELLS))
        self.assertAlmostEqual(planes[1, 17], np.log1p(1), places=5)
        self.assertEqual((planes[10, 200], planes[10, 3]), (1, 0))
        # Income over the last minute: 100 per 12 s snapshot -> 500 per minute, scaled by 1/1000.
        write_match(self.temporary.name, 9, list(range(0, 721*11, 720)))
        scalars, _ = self.source.inputs('pgo:9', 3, 7200)
        self.assertAlmostEqual(scalars[2], .5, places=4)
        # Under a second of history the window is one second, never a blow-up: 300 in 36 frames -> 18,000 per minute.
        scalars, _ = self.source.inputs('pgo:7', 3, 36)
        self.assertAlmostEqual(scalars[2], 18.0, places=4)

    def test_missing_rows_are_zero_with_presence_clear(self):
        stale = 36+int(oracle_inputs.STALE_SECONDS*60)+1
        for key, player, frame in (('pgo:8', 2, 12), ('pgo:7', 4, 12), ('pgo:7', 2, -1), ('pgo:7', 2, stale),
                                   ('gentool:7', 2, 12)):
            scalars, planes = self.source.inputs(key, player, frame)
            self.assertFalse(scalars.any() or planes.any(), (key, player, frame))

    def test_zero_mode_has_the_same_shapes_and_nothing_in_them(self):
        zero = OracleSource({**CONFIG, 'oracle': 'zero'}, self.temporary.name)
        truth, blank = self.source.inputs('pgo:7', 2, 36), zero.inputs('pgo:7', 2, 36)
        self.assertEqual([a.shape for a in truth], [a.shape for a in blank])
        self.assertFalse(blank[0].any() or blank[1].any())
        with self.assertRaises(ValueError):
            oracle_inputs.mode({'oracle': 'half'})


class OracleNetworkTests(unittest.TestCase):
    """network='deep', effects='map' (the current recipe) with oracle inputs: every oracle weight learns."""

    def test_oracle_inputs_reach_the_scalars_and_the_map(self):
        import torch
        from generals_policy import NeuralPolicy, scalar_input_size, scalar_input_slices
        from test_alphagenerals import rows_for
        from test_network_alphastar import variant_config
        from train_events import EventLearner
        from training_preparation import prepare_update
        config, observation, terrain = variant_config('deep', effects='map', oracle='truth')
        policy = NeuralPolicy(config, 7)
        width = oracle_inputs.scalar_width(config)
        self.assertEqual(scalar_input_slices(config)['oracle'].stop, scalar_input_size(config))
        self.assertEqual(policy.parameters['scalar_in_w'].data.shape[0],
                         scalar_input_size({k: v for k, v in config.items() if k != 'oracle'})+width)
        self.assertEqual(policy.parameters['oracle_map'].data.shape[:2], (config['widths']['scatter'], ORACLE_PLANES))
        rng = np.random.default_rng(1)
        rows = rows_for(policy, observation, terrain)
        for row in rows:
            row['encoded']['oracle_scalars'] = rng.random(width).astype(np.float32)
            row['encoded']['oracle_planes'] = rng.random((ORACLE_PLANES, CELLS)).astype(np.float32)
        learner = EventLearner(policy)
        update = prepare_update(learner.model, [{**row, 'lane': 0, 'step': step} for step, row in enumerate(rows)],
                                learner.pair_budget)
        resets = np.zeros((1, len(rows)), dtype=bool); resets[0, 0] = True
        update.update(lanes=1, steps=len(rows), resets=resets, present=np.ones((1, len(rows)), dtype=bool))
        learner.run(update, train=True)
        weights = learner.model.weights
        oracle_rows = scalar_input_slices(config)['oracle']
        self.assertTrue(weights['scalar_in_w'].grad[oracle_rows].abs().sum() > 0)
        self.assertTrue(weights['oracle_map'].grad.abs().sum() > 0)
        # Zero mode: the same parameters (the control differs only in what the inputs hold).
        zero, fresh = NeuralPolicy({**config, 'oracle': 'zero'}, 7), NeuralPolicy(config, 7)
        self.assertEqual(set(zero.parameters), set(fresh.parameters))
        self.assertTrue(all(np.array_equal(zero.parameters[k].data, v.data) for k, v in fresh.parameters.items()))


if __name__ == '__main__':
    unittest.main()
