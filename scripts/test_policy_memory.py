"""The memory after the core: silent when added, the same in training, in live play and on the server, and learned with the policy."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import test_inference_server
from event_policy import EventActor
from generals_policy import NeuralPolicy
from network_alphastar import MEMORY_INPUT
from policy_checkpoints import live_policy
from policy_memory import add, army_prices, estimator, train, truths, with_memory
from test_alphagenerals import rows_for
from test_network_alphastar import variant_config
from torch_policy_v3 import torch_policy
from train_events import EventLearner

SIZE = 12


def trained(core, seed=3):
    """A memory's weights as its own training leaves them."""
    rng = np.random.default_rng(seed)
    shapes = dict(memory_in_w=(core, MEMORY_INPUT), memory_in_b=(MEMORY_INPUT,), memory_x_w=(MEMORY_INPUT, 4*SIZE),
                  memory_h_w=(SIZE, 4*SIZE), memory_gate_b=(4*SIZE,))
    return {name: rng.normal(0, .3, shape) for name, shape in shapes.items()}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.policy = NeuralPolicy(config, 6)
        self.policy.snapshot_rate = config['snapshot_rate']
        self.core = self.policy.parameters['core_res0_norm_g'].data.shape[0]
        self.added = with_memory(self.policy, trained(self.core))

    def wake(self):
        self.added.parameters['memory_out_w'].data[...] = np.random.default_rng(5).normal(0, .5, (SIZE, self.core))

    def test_added_memory_is_silent_and_then_matters(self):
        rows = rows_for(self.policy, self.observation, self.terrain)
        for awake in (False, True):
            if awake:
                self.wake()
            before, after = (live_policy(p, device='cpu', dtype=torch.float64) for p in (self.policy, self.added))
            plain, first = before._trunk(rows[0]['encoded']), after._trunk(rows[0]['encoded'])
            second = after._trunk(rows[0]['encoded'], first['state'])
            self.assertEqual(torch.equal(plain['core'], first['core']), not awake)
            self.assertEqual(torch.equal(first['core'], second['core']), not awake)
            self.assertFalse(torch.equal(first['state'][0][0], second['state'][0][0]))

    def test_lanes_step_as_one_look_after_another(self):
        self.wake()
        model = torch_policy(self.added, device='cpu', dtype=torch.float64)
        core = torch.randn(3, 5, self.core, dtype=torch.float64)
        resets = torch.zeros(3, 5, dtype=torch.bool)
        resets[:, 0] = resets[1, 3] = True
        with torch.no_grad():
            whole, last = model.remember(core, resets, None)
            head, state = model.remember(core[:, :2], resets[:, :2], None)
            tail, state = model.remember(core[:, 2:], resets[:, 2:], state)
            torch.testing.assert_close(torch.cat([head, tail], dim=1), whole)
            torch.testing.assert_close(state[0][1], last[0][1])
            fresh, _ = model.remember(core[1:2, 3:], None, None)  # A game's start empties its lane alone.
            torch.testing.assert_close(fresh[0], whole[1, 3:])
            self.assertFalse(torch.allclose(model.remember(core[:1, 3:], None, None)[0][0], whole[0, 3:]))

    def test_live_memory_steps_at_orders_only(self):
        actor = EventActor(live_policy(self.added, device='cpu', dtype=torch.float64), seed=3)
        actor.policy.snapshot_rate = 1e9  # Without a memory every look would be kept.
        decide, orders = actor.policy.decide, [False, True]
        def decided(*args, **kwargs):
            actions, *rest = decide(*args, **kwargs)
            return ([{'kind': 'stop'}] if orders.pop(0) else [], *rest)
        actor.policy.decide = decided
        actor.act(self.observation, self.terrain, 0)
        self.assertIsNone(actor.memory)
        actor.act(self.observation, self.terrain, 600)
        self.assertEqual(actor.memory[0][0].shape[-1], SIZE)

    def test_the_policy_learns_to_use_it(self):
        rows = rows_for(self.policy, self.observation, self.terrain)
        for row in rows:
            row['delay'] = 30, True
        learner = EventLearner(self.added)
        before = {name: value.detach().clone() for name, value in learner.model.weights.items() if name.startswith('memory_')}
        for _ in range(2):  # The first opens the output, the second reaches what is behind it.
            learner.batch(rows, train=True)
        for name, value in before.items():
            self.assertFalse(torch.equal(value, learner.model.weights[name]), name)

    def test_added_to_a_saved_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.policy.save(folder/'policy.npz', None)
            np.savez(folder/'memory.npz', **trained(self.core))
            add(folder/'policy.npz', folder/'memory.npz', folder/'out.npz')
            saved = NeuralPolicy.load(folder/'out.npz')[0]
        self.assertEqual(saved.config['memory'], SIZE)
        for name, parameter in self.added.parameters.items():
            np.testing.assert_allclose(saved.parameters[name].data, parameter.data, rtol=1e-6)


class TrainingTests(unittest.TestCase):
    def test_trained_weights_remember_alike_in_the_policy(self):
        config, _, _ = variant_config('deep', effects='map')
        policy = NeuralPolicy(config, 6)
        width = policy.parameters['core_res0_norm_g'].data.shape[0]
        net = estimator(width, SIZE).eval()
        model = torch_policy(with_memory(policy, net.weights()), device='cpu', dtype=torch.float32)
        core = torch.randn(2, 6, width)
        with torch.no_grad():
            x = net.input(core)
            _, (h, c) = net.lstm(torch.nn.functional.layer_norm(x, x.shape[-1:], eps=1e-5))
            _, ((got_h, got_c),) = model.remember(core, None, None)
        torch.testing.assert_close(got_h, h[0])
        torch.testing.assert_close(got_c, c[0])

    def test_truth_is_the_enemy_at_its_last_order_and_a_minute_on(self):
        army = np.asarray([[0, 0, 0], [800, 100, 0], [900, 200, 1000]], np.float32)
        found = truths(np.asarray([50, 120, 200]), np.asarray([100, 150, 3700]), army)
        np.testing.assert_array_equal(found[:, :3], army[[0, 0, 1]])
        np.testing.assert_array_equal(found[:, 3], [900, np.nan, np.nan])
        prices = army_prices(['<unknown>', 'AmericaVehicleHumvee', 'AmericaInfantryRanger', 'AmericaJetRaptor', 'AmericaVehicleDozer'])
        self.assertEqual((prices > 0).tolist(), [[False, True, False, False, False], [False, False, True, False, False],
                                                 [False, False, False, True, False]])

    def test_learns_what_was_shown_earlier(self):
        """Only the first order shows which army the enemy has; a memory must carry it."""
        draw = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            for game in range(300):
                big = game % 2
                core = draw.normal(0, .1, (12, 8)).astype(np.float16)
                core[0, 0] = 3. if big else -3.
                np.savez(Path(folder)/f'g{game}~2.npz', core=core, truth=np.full((12, 4), 20000.*big, np.float32))
            report = train(folder, Path(folder)/'memory.out', 'cpu', epochs=25)
            with np.load(Path(folder)/'memory.out') as arrays:
                self.assertEqual(arrays['memory_in_w'].shape, (8, MEMORY_INPUT))
        self.assertGreater(report['self-play']['correlation'], .95)


class ServerTests(unittest.TestCase):
    """As test_inference_server: each game's memory comes with its looks, and a batch mixes games."""
    def test_games_with_a_memory_play_through_the_server_as_alone(self):
        case = test_inference_server.BatchedInferenceTests('test_games_play_through_the_server_as_alone')
        case.setUp()
        core = case.policy.parameters['core_res0_norm_g'].data.shape[0]
        case.policy = with_memory(case.policy, trained(core))
        case.policy.parameters['memory_out_w'].data[...] = np.random.default_rng(5).normal(0, .1, (SIZE, core))
        case.memories = [None, *np.random.default_rng(2).normal(0, .5, (2, 2, SIZE)).astype(np.float32)]
        case.server_matches_alone()


if __name__ == '__main__':
    unittest.main()
