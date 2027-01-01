"""inference_server: games deciding through one server, their looks batched, decide as in-process play does."""
import copy
import json
import os
import secrets
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import torch

from generals_policy import NeuralPolicy
from inference_server import KEY_ENV, remote_policy, serve
from policy_checkpoints import live_policy
from test_alphagenerals import rows_for
from test_network_alphastar import variant_config
from training_preparation import encode_values, merge_values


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
    memories = [None]*3  # Per game: what its player remembers (test_policy_memory).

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

    def test_looks_prepared_alone_merge_into_the_batch(self):
        model = live_policy(self.policy, device='cpu', dtype=torch.float64).model
        encoded = self.encoded+self.encoded[1:]
        encoded[-1] = {**encoded[-1], **{name: encoded[-1][name][:0] for name in ('effect_numeric', 'effect_types', 'effect_powers')}}
        want, _ = encode_values(model, encoded)
        got = merge_values([encode_values(model, [row])[0] for row in encoded])
        self.assertEqual(set(want)-set(got), {'map_statics', 'map_static_index'})
        for name, (value, dtype) in got.items():
            np.testing.assert_array_equal(value, want[name][0], name)
            self.assertEqual((value.dtype, dtype), (want[name][0].dtype, want[name][1]), name)

    def test_games_play_through_the_server_as_alone(self):
        self.server_matches_alone()

    def test_with_the_angle_search_too(self):
        # search_angles: the batched angle head over every candidate site (_angle_logits_many).
        self.policy.config['search_angles'] = True
        self.server_matches_alone()

    def server_matches_alone(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, ready = Path(temporary)/'model.npz', Path(temporary)/'ready.json'
            self.policy.save(path, None)
            os.environ[KEY_ENV] = secrets.token_hex(16)
            args = type('Args', (), dict(checkpoint=[str(path)], device='cpu', port=0, ready=str(ready)))
            threading.Thread(target=serve, args=(args,), daemon=True).start()
            for _ in range(600):
                if ready.exists() and ready.stat().st_size:
                    break
                threading.Event().wait(.1)
            address = ('127.0.0.1', json.loads(ready.read_text())['port'])
            live, results, bias = live_policy(self.policy, device='cpu'), {}, .15
            live.pace_bias = bias

            def play(index):  # One game: its own connection, every seed of one look (snapshots=100 makes it act).
                remote = remote_policy(address, path)
                self.assertFalse(remote.parameters)
                remote.pace_bias = bias
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    look = self.encoded[(index+seed) % len(self.encoded)]
                    results[index, seed] = remote.decide(look, self.memories[index], rng=rng, snapshots=100), rng.bit_generator.state
            games = [threading.Thread(target=play, args=(index,)) for index in range(len(self.encoded))]
            for game in games:
                game.start()
            for game in games:
                game.join()
            self.assertEqual(len(results), len(games)*len(SEEDS))
            kinds = set()
            for (index, seed), ((actions, trace, _, value, logp, entropy), state) in results.items():
                rng = np.random.default_rng(seed)
                held = self.memories[index]
                held = None if held is None else [tuple(torch.as_tensor(part)[None] for part in held)]
                alone = live.decide(self.encoded[(index+seed) % len(self.encoded)], held, rng=rng, snapshots=100)
                kinds.add(alone[1]['kind'])
                # The search's ranked sites: rounding may swap two that score alike, so as a set.
                got, want = ([{**action, 'candidates': sorted(action.get('candidates') or ())} for action in found]
                             for found in (actions, alone[0]))
                self.assertEqual(json.dumps(got, default=float), json.dumps(want, default=float))
                self.assertEqual(state, rng.bit_generator.state)
                self.assertEqual(set(trace), set(alone[1]))
                for got, want in ((value.data, alone[3].data), (logp.data, alone[4].data), (entropy.data, alone[5].data),
                                  *((trace[name], alone[1][name]) for name in ('pace', 'delay_scale', 'delay_odds') if name in trace)):
                    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)
            self.assertGreaterEqual(kinds, {'build', 'repair', 'guard_air'})


if __name__ == '__main__':
    unittest.main()
