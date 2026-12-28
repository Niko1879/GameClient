"""inference_server: a batched pass over looks with different entity counts decides as in-process play does."""
import copy
import os
import secrets
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import torch

from generals_policy import NeuralPolicy
from inference_server import Batched, KEY_ENV, remote_policy, serve
from policy_checkpoints import live_policy
from test_alphagenerals import rows_for
from test_network_alphastar import variant_config


def torch_objects(value):
    """Every torch object inside value (nested containers and nn_numpy Tensors included)."""
    if type(value).__module__.startswith('torch'):
        return [value]
    children = (value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple))
                else [value.data] if hasattr(value, 'data') and not isinstance(value, np.ndarray) else [])
    return [found for child in children for found in torch_objects(child)]


def looks(policy, observation, terrain):
    """Encoded looks with different entity counts: the fixture's, then with own entities dropped."""
    encoded = [rows_for(policy, observation, terrain)[3]['encoded']]
    for drop in (1, 2):
        trimmed = copy.deepcopy(observation)
        trimmed['own_entities'] = trimmed['own_entities'][:-drop]
        encoded.append(rows_for(policy, trimmed, terrain)[3]['encoded'])
    return encoded


# Between them the looks draw builds, repairs and air guards (checked below).
SEEDS = range(40)


class BatchedInferenceTests(unittest.TestCase):
    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.policy = NeuralPolicy(config, 6)
        self.encoded = looks(self.policy, self.observation, self.terrain)
        self.assertGreater(len({len(e['ids']) for e in self.encoded}), 1)

    def test_live_play_keeps_only_the_looks_it_is_deciding(self):
        # 28 Dec 2026: a game's process held its last 160 looks per side (516 MB), and torch for one list of numbers.
        live = live_policy(self.policy, device='cpu', dtype=torch.float64)
        for policy in (live, live.model.reference):
            for _ in range(policy.mask_cache_rows+5):
                policy.live_mask(dict(self.encoded[0]))
            self.assertEqual(len(policy._masks.recent), policy.mask_cache_rows)
        self.assertLess(live.mask_cache_rows, self.policy.mask_cache_rows)
        import subprocess
        import sys
        code = ("import sys, event_policy, evaluate_events, inference_server; from generals_policy import delay_edges; "
                "delay_edges(32); sys.exit('torch' in sys.modules)")
        self.assertEqual(subprocess.run([sys.executable, '-B', '-c', code], cwd=Path(__file__).parent).returncode, 0)

    def test_a_batch_decides_each_look_as_it_would_alone(self):
        self.batch_matches_alone()

    def test_with_the_angle_search_too(self):
        # search_angles: the batched angle head over every candidate site (_angle_logits_many).
        self.policy.config['search_angles'] = True
        self.batch_matches_alone()

    def batch_matches_alone(self):
        live = live_policy(self.policy, device='cpu', dtype=torch.float64)
        batched = Batched(live)
        with torch.inference_mode():
            # Each look many times with different seeds; snapshots=100 makes them act, so the batch holds waits,
            # multi-unit selections, entity targets, builds (angle, placement-masked location) and positions.
            cases = [(encoded, seed) for seed in SEEDS for encoded in self.encoded]
            bodies = batched.bodies([encoded for encoded, _ in cases], [None]*len(cases))
            # Every look's heads run in lockstep, each call batched over the looks waiting on it.
            answers = batched.decide([(body, encoded, None, np.random.default_rng(seed).bit_generator.state, False,
                                       {'snapshots': 100, 'live_mask': live.live_mask(encoded)}, False, 0.)
                                      for (encoded, seed), body in zip(cases, bodies)])
            kinds = set()
            for (encoded, seed), (ok, answer) in zip(cases, answers):
                self.assertTrue(ok, answer)
                result, _ = answer
                alone = live.decide(encoded, None, rng=np.random.default_rng(seed), snapshots=100)
                kinds.add(alone[1]['kind'])
                self.assertFalse(torch_objects(result))  # A game process unpickles it without torch.
                actions, trace, _, value, logp, _ = result
                self.assertEqual(actions, alone[0])
                self.assertAlmostEqual(float(value.data), float(alone[3].data), places=9)
                self.assertAlmostEqual(float(logp.data), float(alone[4].data), places=9)
                self.assertEqual(trace.get('act_probability'), alone[1].get('act_probability'))
            self.assertGreaterEqual(kinds, {'build', 'repair', 'guard_air'})

    def test_a_game_process_plays_through_the_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'model.npz'
            self.policy.save(path, None)
            ready = Path(temporary)/'ready.json'
            os.environ[KEY_ENV] = secrets.token_hex(16)
            args = type('Args', (), dict(checkpoint=[str(path)], device='cpu', port=0, ready=str(ready)))
            threading.Thread(target=serve, args=(args,), daemon=True).start()
            for _ in range(600):
                if ready.exists() and ready.stat().st_size:
                    break
                threading.Event().wait(.1)
            import json
            port = json.loads(ready.read_text())['port']
            remote = remote_policy(('127.0.0.1', port), path)
            self.assertFalse(remote.parameters)
            rng = np.random.default_rng(3)
            got = remote.decide(self.encoded[0], None, rng=rng, snapshots=.01)
            live = live_policy(self.policy, device='cpu')
            with torch.inference_mode():
                want_rng = np.random.default_rng(3)
                want = live.decide(self.encoded[0], None, rng=want_rng, snapshots=.01)
            self.assertEqual(got[0], want[0])
            self.assertEqual(rng.bit_generator.state, want_rng.bit_generator.state)


if __name__ == '__main__':
    unittest.main()
