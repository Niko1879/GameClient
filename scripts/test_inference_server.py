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


class BatchedInferenceTests(unittest.TestCase):
    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.policy = NeuralPolicy(config, 6)
        self.encoded = looks(self.policy, self.observation, self.terrain)
        self.assertGreater(len({len(e['ids']) for e in self.encoded}), 1)

    def test_a_batch_decides_each_look_as_it_would_alone(self):
        live = live_policy(self.policy, device='cpu', dtype=torch.float64)
        batched = Batched(live)
        with torch.inference_mode():
            bodies = batched.bodies(self.encoded, [None]*len(self.encoded))
            for seed, (encoded, body) in enumerate(zip(self.encoded, bodies)):
                alone = live.decide(encoded, None, rng=np.random.default_rng(seed), snapshots=.01)
                state = np.random.default_rng(seed).bit_generator.state
                result, _ = batched.decide(body, encoded, None, state, False, {'snapshots': .01}, False, 0.)
                self.assertFalse(torch_objects(result))  # A game process unpickles it without torch.
                actions, trace, _, value, logp, _ = result
                self.assertEqual(actions, alone[0])
                self.assertAlmostEqual(float(value.data), float(alone[3].data), places=9)
                self.assertAlmostEqual(float(logp.data), float(alone[4].data), places=9)
                self.assertEqual(trace.get('act_probability'), alone[1].get('act_probability'))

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


def start_server(paths, directory):
    """serve() on a thread for these checkpoints: its address."""
    import json
    ready = Path(directory)/'ready.json'
    os.environ[KEY_ENV] = secrets.token_hex(16)
    args = type('Args', (), dict(checkpoint=[str(p) for p in paths], device='cpu', port=0, ready=str(ready)))
    threading.Thread(target=serve, args=(args,), daemon=True).start()
    for _ in range(1200):
        if ready.exists() and ready.stat().st_size:
            return ('127.0.0.1', json.loads(ready.read_text())['port'])
        threading.Event().wait(.1)
    raise RuntimeError('server did not start')


from test_alphagenerals import OLD_CHECKPOINTS  # noqa: E402


@unittest.skipUnless(all(path.exists() for path in OLD_CHECKPOINTS), 'old checkpoints are local only')
class OldThroughServerTests(unittest.TestCase):
    def test_the_70m_actor_plays_through_the_server(self):
        from policy_checkpoints import actor_class
        from test_fixtures import fixture
        path = OLD_CHECKPOINTS[-1]
        with tempfile.TemporaryDirectory() as temporary:
            remote = remote_policy(start_server([path], temporary), path)
            remote.rating_input = True
            actor = actor_class(remote)(remote, 3)
            self.assertEqual(type(actor).__name__, 'DelayActor')
            _, observation, _ = fixture()
            side = remote.config['map_side']*8
            terrain = {'grid_size': side, 'extent_low': [0, 0, 0], 'extent_high': [1000, 1000, 100],
                       'height': [0]*side*side, 'cliff': [0]*side*side}
            observation['visibility_grid'] = [2]*side*side
            for frame in (0, 300, 600):
                actor.next_decision_frame = 0
                actor.act(copy.deepcopy(observation), terrain, frame)
                for name in ('value', 'logp', 'entropy'):
                    self.assertTrue(np.isfinite(actor.last[name]))


if __name__ == '__main__':
    unittest.main()
