"""production.py: what a model makes apart from how it controls it, in a live mix of two models."""
import json
import os
import secrets
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from event_policy import with_own_state
from generals_policy import KINDS, SAMPLING_TEMPERATURE, NeuralPolicy, cap_logits
from inference_server import KEY_ENV, remote_policy, serve
from nn_numpy import Tensor
from policy_checkpoints import live_policy
from production import GROUPS, comparable, mix_orders, production_groups
from test_inference_server import looks
from test_network_alphastar import variant_config


def odds(logits, legal):
    found = np.where(legal, np.exp(logits/SAMPLING_TEMPERATURE), 0)
    return found/found.sum()


class GroupTests(unittest.TestCase):
    def test_all_but_unit_control_is_in_one_group_and_a_group_can_be_left_out(self):
        policy = NeuralPolicy(variant_config('deep', effects='map')[0], parameters=False)
        kinds = np.asarray(KINDS)[policy.actions[:, 0]]
        groups = production_groups(policy)
        want = dict(train=1, build=2, upgrade=3, science=4, sell=5, cancel_production=5, cancel_construction=5, resume_construction=5, rally=5)
        name = lambda kind, which: policy.config['commands'][which] if kind == 'ability' else kind
        orders = [name(kind, which) for kind, (_, which) in zip(kinds, policy.actions)]
        self.assertEqual(groups.tolist(), [5 if order == 'Command_Overcharge' else want.get(order, 0) for order in orders])
        some = production_groups(policy, ('sciences', 'units'))
        self.assertEqual(set(kinds[some == 1]), {'science'})
        self.assertEqual(set(kinds[some > 0]), {'science', 'train'})
        with self.assertRaises(ValueError):
            production_groups(policy, ('tanks',))


class MixTests(unittest.TestCase):
    def test_each_model_decides_its_part(self):
        draw = np.random.default_rng(1)
        production, control, produces = draw.normal(0, 3, 40), draw.normal(0, 3, 40), np.arange(40) < 15
        legal = draw.random(40) < .6
        mixed, first, second = (odds(x, legal) for x in (mix_orders(production, control, legal, produces).data, production, control))
        self.assertAlmostEqual(mixed.sum(), 1)
        np.testing.assert_allclose(mixed[produces], first[produces], atol=1e-12)
        np.testing.assert_allclose(mixed[~produces]/mixed[~produces].sum(), second[~produces]/second[~produces].sum(), atol=1e-12)
        for only in (produces, ~produces):  # Nothing of the other part is legal.
            legal = only & (np.arange(40) % 2 == 0)
            np.testing.assert_allclose(odds(mix_orders(production, control, legal, produces).data, legal),
                                       odds(production if only[0] else control, legal), atol=1e-12)

    @torch.inference_mode()
    def test_games_play_the_mix_through_the_server(self):
        """Orders are drawn from the mixed odds, and each one's units and places are those its own model draws."""
        config, observation, terrain = variant_config('deep', effects='map')
        config = {**config, 'delay_bins': 32}
        original, learned = NeuralPolicy(config, 6), with_own_state(NeuralPolicy(config, 7))
        self.assertTrue(comparable(learned.config, original.config))
        self.assertFalse(comparable({**config, 'delay_bins': 16}, original.config))
        encoded = looks(original, observation, terrain)
        from own_state import OwnState
        for look in encoded:
            look['own_state'] = OwnState(learned.config).view(look, list(range(len(look['numeric']))), 5., config['map_side']*4)
        with tempfile.TemporaryDirectory() as folder:
            paths, ready = [Path(folder)/'original.npz', Path(folder)/'learned.npz'], Path(folder)/'ready.json'
            for path, policy in zip(paths, (original, learned)):
                policy.save(path, None)
            os.environ[KEY_ENV] = secrets.token_hex(16)
            args = type('Args', (), dict(checkpoint=list(map(str, paths)), device='cpu', port=0, ready=str(ready)))
            threading.Thread(target=serve, args=(args,), daemon=True).start()
            while not (ready.exists() and ready.stat().st_size):
                threading.Event().wait(.1)
            address = ('127.0.0.1', json.loads(ready.read_text())['port'])
            mix = remote_policy(address, paths[1], production=remote_policy(address, paths[0]))
            units = remote_policy(address, paths[1], production=remote_policy(address, paths[0]), groups=['units'])
            with self.assertRaises(ValueError):  # Not one whose own earlier moments would have to be kept.
                remembering = remote_policy(address, paths[0])
                remembering.config['memory'] = 8
                remote_policy(address, paths[1], production=remembering)
        self.assertEqual(set(mix.actions[units.produces][:, 0]), {KINDS.index('train')})
        alone = {name: live_policy(policy, device='cpu') for name, policy in (('original', original), ('learned', learned))}
        made, drawn = production_groups(mix) > 0, Counter()
        for look in encoded:
            legal = mix.live_mask(look).copy()
            first, second = (cap_logits(Tensor(live._trunk(look)['action_logits'].numpy()), legal).data for live in alone.values())
            legal[0] = False
            trunk = mix._trunk(look)
            mixed = mix._order_logits(trunk, mix.live_mask(look))
            want = np.where(made, odds(first, legal), odds(second, legal)*odds(first, legal)[~made].sum()/odds(second, legal)[~made].sum())
            np.testing.assert_allclose(odds(mixed.data, legal), want, atol=1e-5)
            for live in alone.values():
                live._order_logits = lambda trunk, mask, mixed=mixed: mixed
            for seed in range(25):
                actions, trace, *_ = mix.decide(look, rng=np.random.default_rng(seed), snapshots=1e9)
                whose = 'original' if made[mix.action_choice(trace)] else 'learned'
                drawn[whose] += 1
                expected, other = (alone[name].decide(look, rng=np.random.default_rng(seed), snapshots=1e9) for name in (whose, 'learned'))
                self.assertEqual(*(json.dumps([{**action, 'candidates': sorted(action.get('candidates') or ())} for action in found], default=float)
                                   for found in (actions, expected[0])))
                self.assertAlmostEqual(trace['pace'], other[1]['pace'], places=4)  # When to order, and the wait after, are the learned one's.
                if 'delay_odds' in trace:
                    np.testing.assert_allclose(trace['delay_odds'], alone['learned']._delay_odds(
                        alone['learned']._trunk(look)['delay'], mix.action_choice(trace)), atol=1e-4)
        self.assertGreater(min(drawn['original'], drawn['learned']), 10, drawn)


if __name__ == '__main__':
    unittest.main()
