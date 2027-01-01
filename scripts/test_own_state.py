"""own_state: what a player's own orders set in motion, in training and in live play; its weights alone can be trained."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from event_policy import EventActor, with_own_state
from generals_policy import CONSTRUCTED_COLUMN, ENTITY_FEATURES, OWN_COLUMN, NeuralPolicy
from own_state import CAPTURE_SECONDS, CONSTRUCTION_COLUMN, TARGETED_COLUMN, OwnState, active
from policy_checkpoints import live_policy
from test_alphagenerals import rows_for
from test_network_alphastar import variant_config
from torch_policy_v3 import torch_policy
from train_events import EventLearner
from training_preparation import encode_values
from unit_tasks import TASKS

CONFIG = {'types': ['<unknown>', 'AmericaPowerPlant', 'AmericaParticleCannonUplink', 'SupW_AmericaPowerPlant', 'ChinaTankDragon'],
          'commands': ['Command_DaisyCutter', 'Command_ChinaDragonTankFireWall', 'Command_Overcharge'],
          'upgrades': ['Upgrade_Other', 'SupW_Upgrade_AmericaAdvancedControlRods'], 'position_bins': 256}


def look(types, places, tasks, balance=0., built=None, targeted=()):
    count = len(types)
    numeric = np.zeros((count, ENTITY_FEATURES))
    numeric[:, :2], numeric[:, OWN_COLUMN] = places, 1
    numeric[:, CONSTRUCTED_COLUMN] = 1 if built is None else built
    numeric[list(targeted), TARGETED_COLUMN] = 1
    task = np.zeros((count, len(TASKS)+3))
    for index, name in enumerate(tasks):
        task[index, TASKS.index(name)] = 1
    return {'numeric': numeric, 'span': np.asarray([2560., 5120.]), 'task_numeric': task, 'types': np.asarray(types),
            'scalars': np.asarray([0, balance/100]), 'own': np.ones(count, dtype=bool), 'queue_upgrades': np.zeros((count, 9), dtype=int)}


class OwnStateTests(unittest.TestCase):
    def setUp(self):
        self.state = OwnState(CONFIG)

    def test_guard_place_lasts_until_another_order_or_task(self):
        encoded = look([4, 4], [[.5, .5], [.1, .1]], ['idle', 'idle'])
        self.assertFalse(any(active(self.state.view(encoded, [7, 8], 0, 64)).values()))
        self.state.order({'kind': 'guard', 'selection': [0], 'x': 153, 'y': 127}, [7, 8], 0)
        guarding = look([4, 4], [[.1, .1], [.5, .5]], ['idle', 'guard'])  # the units changed places in the list
        view = self.state.view(guarding, [8, 7], 5, 64)
        np.testing.assert_allclose(view['own_entities'][1, :3], [1, (153.5/256-.5)*2.56, (127.5/256-.5)*5.12])
        self.assertFalse(view['own_entities'][0].any())
        kept = self.state.state()
        self.assertFalse(self.state.view(look([4], [[.5, .5]], ['idle']), [7], 6, 64)['own_entities'].any())
        self.state.restore(kept)
        self.state.order({'kind': 'move', 'selection': [1], 'x': 1, 'y': 1}, [8, 7], 5)
        self.assertFalse(self.state.view(guarding, [8, 7], 6, 64)['own_entities'].any())

    def test_ability_is_named_while_carried_out(self):
        self.state.order({'kind': 'ability', 'command': 1, 'selection': [0], 'x': 1, 'y': 1}, [7], 0)
        self.state.order({'kind': 'ability', 'command': 2, 'selection': [1]}, [7, 9], 0)  # over at once: never shown
        busy = look([4, 1], [[.5, .5], [.2, .2]], ['attack', 'idle'])
        self.assertEqual(self.state.view(busy, [7, 9], 4, 64)['own_buttons'].tolist(), [2, 0])
        self.assertEqual(self.state.view(look([4], [[.5, .5]], ['idle']), [7], 5, 64)['own_buttons'].tolist(), [0])

    def test_strike_is_on_the_map_until_it_has_landed(self):
        encoded = look([4], [[.5, .25]], ['idle'])
        self.state.order({'kind': 'ability', 'command': 0, 'selection': [0], 'x': 191, 'y': 63}, [7], 10)
        view = self.state.view(encoded, [7], 12, 64)
        x, y = 191.5/256, 63.5/256
        np.testing.assert_allclose(view['own_entities'][0, 4:7], [1, (x-.5)*2.56, (y-.25)*5.12])
        self.assertEqual(view['own_strikes'].tolist(), [1])
        row, column = np.unravel_index(view['own_map'][0].argmax(), (64, 64))
        self.assertLess(abs((row+.5)/64-y), 2/64)
        self.assertLess(abs((column+.5)/64-x), 3/64)
        self.assertLess(view['own_map'][1].max(), view['own_map'][0].max())
        self.assertFalse(active(self.state.view(encoded, [7], 40, 64))['strike'])

    def test_capture_counts_from_when_it_began(self):
        for seconds in (3, 8):
            view = self.state.view(look([1], [[.5, .5]], ['idle'], targeted=[0]), [7], seconds, 64)
        np.testing.assert_allclose(view['own_entities'][0, 9:], [1, 5/CAPTURE_SECONDS])
        self.state.view(look([1], [[.5, .5]], ['idle']), [7], 9, 64)
        view = self.state.view(look([1], [[.5, .5]], ['idle'], targeted=[0]), [7], 10, 64)
        np.testing.assert_allclose(view['own_entities'][0, 9:], [1, 0])

    def test_power_once_everything_stands(self):
        encoded = look([2], [[.5, .5]], ['idle'], balance=6, built=[0])
        np.testing.assert_allclose(self.state.view(encoded, [7], 0, 64)['own_scalars'], [-.1, -.8, 1, 1])
        plant = look([2, 1], [[.5, .5], [.4, .4]], ['idle', 'idle'], balance=6, built=[0, 0])
        np.testing.assert_allclose(self.state.view(plant, [7, 8], 0, 64)['own_scalars'], [-.05, .2, 0, 0])
        rods = look([3], [[.5, .5]], ['idle'], balance=-2)
        rods['queue_upgrades'][0, 0] = 2
        np.testing.assert_allclose(self.state.view(rods, [7], 0, 64)['own_scalars'], [.15, 2.6, 0, 0])


class ModelTests(unittest.TestCase):
    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.policy = NeuralPolicy(config, 6)
        self.policy.snapshot_rate = config['snapshot_rate']
        self.added = with_own_state(self.policy)

    def encoded(self, seconds=5.):
        encoded = self.policy.encoder.encode(self.observation, self.terrain, 30)
        state, tracks = OwnState(self.added.config), list(range(len(encoded['numeric'])))
        state.guards[0], state.captures[1] = (seconds-.5, (.3, .4)), 1.
        state.strikes.append((seconds-2, (.6, .6), 0))
        encoded['numeric'] = np.array(encoded['numeric'])
        encoded['numeric'][1, TARGETED_COLUMN] = 1
        encoded['own_state'] = state.view(encoded, tracks, seconds, self.added.config['map_side']*4)
        return encoded

    def outputs(self, policy, encoded):
        model = torch_policy(policy, device='cpu', dtype=torch.float64)
        with torch.no_grad():
            return model.encode_inputs(model.stager.stage(encode_values(model, [encoded])[0]))

    def test_added_weights_play_as_before_and_then_matter(self):
        encoded = self.encoded()
        before, after = self.outputs(self.policy, encoded), self.outputs(self.added, encoded)
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]), name)
        for name in ('own_out_w', 'own_scalar_w', 'own_map_w'):
            self.added.parameters[name].data[...] = .1
        after = self.outputs(self.added, encoded)
        self.assertGreater(float((after['core_input']-before['core_input']).abs().max()), 1e-3)
        self.assertGreater(float((after['map']-before['map']).abs().max()), 0)

    def test_live_player_keeps_its_own_orders(self):
        live = EventActor(live_policy(self.added, device='cpu', dtype=torch.float64), seed=3)
        live.act(self.observation, self.terrain, 0)
        self.assertIn('own_state', live.last['encoded'])
        self.assertFalse(live.last['encoded']['own_state']['own_entities'][:, 0].any())
        encoded = live.last['encoded']
        own = int(np.flatnonzero(encoded['own'])[0])
        live.own_state.order({'kind': 'guard', 'selection': [own], 'x': 100, 'y': 100}, list(live.unit_numbers.values()), 0)
        self.assertTrue(live.own_state.guards)
        live.reset()
        self.assertFalse(live.own_state.guards)

    def test_only_the_new_weights_learn(self):
        learner = EventLearner(self.added, only='own_')
        before = {name: value.detach().clone() for name, value in learner.model.weights.items()}
        rows = rows_for(self.policy, self.observation, self.terrain)
        for row in rows:
            row['encoded']['own_state'] = self.encoded()['own_state']
            row['delay'] = 30, True
        learner.batch(rows, train=True)
        moved = {name for name, value in learner.model.weights.items() if not torch.equal(value, before[name])}
        self.assertLessEqual({'own_out_w', 'own_map_w'}, moved)
        self.assertTrue(all(name.startswith('own_') for name in moved), moved)
        with tempfile.TemporaryDirectory() as folder:
            learner.save(Path(folder)/'a.npz', {})
            saved = NeuralPolicy.load(Path(folder)/'a.npz')[0]
        for name, value in learner.model.weights.items():
            np.testing.assert_array_equal(saved.parameters[name].data, value.detach().numpy())

    def test_chosen_weights_learn_faster(self):
        moved = {}
        for factor in (1, 10):
            learner = EventLearner(self.added, lr_factors={'own_out_w': factor})
            learner.set_lr(1e-5)
            before = {name: value.detach().clone() for name, value in learner.model.weights.items()}
            rows = rows_for(self.policy, self.observation, self.terrain)
            for row in rows:
                row['encoded']['own_state'], row['delay'] = self.encoded()['own_state'], (30, True)
            learner.batch(rows, train=True)
            moved[factor] = {name: float((value-before[name]).abs().max()) for name, value in learner.model.weights.items()}
        self.assertGreater(moved[1]['own_out_w'], 0)
        self.assertAlmostEqual(moved[10]['own_out_w']/moved[1]['own_out_w'], 10, places=2)
        self.assertEqual({name: value for name, value in moved[1].items() if name != 'own_out_w'},
                         {name: value for name, value in moved[10].items() if name != 'own_out_w'})
        with self.assertRaises(ValueError):
            EventLearner(self.added, lr_factors={'own_out': 10})


if __name__ == '__main__':
    unittest.main()
