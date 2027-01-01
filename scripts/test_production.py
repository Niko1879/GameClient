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
from policy_memory import with_memory
from production import GROUPS, comparable, mix_orders, production_groups
from test_alphagenerals import rows_for
from test_inference_server import looks
from test_network_alphastar import variant_config
from test_policy_memory import trained
from torch_training_inputs import production_kl
from train_events import EventLearner, RowWeights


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


class PenaltyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.groups = torch.tensor([0]*6+[1]*4+[2]*3)
        self.mask = torch.rand(20, 13) < .7
        self.mask[:, 0] = True
        self.reference, self.current = torch.randn(2, 20, 13, dtype=torch.float64)*2

    def penalty(self, current, reference=None, mask=None):
        return production_kl(self.reference if reference is None else reference, current, self.mask if mask is None else mask, self.groups, 2)

    def test_it_is_the_kl_of_each_production_order_and_the_rest_together(self):
        found = self.penalty(self.current)
        for row, parts in enumerate(found):
            kl = 0.
            q, p = (np.exp(cap_logits(Tensor(x[row].numpy()), self.mask[row].numpy()).data)*self.mask[row].numpy() for x in (self.reference, self.current))
            q, p = q/q.sum(), p/p.sum()
            for one in [np.arange(13) < 6, *np.eye(13, dtype=bool)[6:]]:
                if q[one].sum():
                    kl += q[one].sum()*np.log(q[one].sum()/p[one].sum())
            self.assertAlmostEqual(float(parts.sum()), kl, places=5)
        self.assertGreater(float(found.min()), -1e-6)
        self.assertLess(float(self.penalty(self.reference).abs().max()), 1e-6)

    def test_control_is_free_inside_its_lump(self):
        every = torch.ones_like(self.mask)
        shuffled = torch.cat([self.current[:, torch.randperm(6)], self.current[:, 6:]], dim=1)
        torch.testing.assert_close(self.penalty(shuffled, mask=every), self.penalty(self.current, mask=every))
        self.assertLess(float(self.penalty(torch.cat([self.reference[:, torch.randperm(6)], self.reference[:, 6:]], dim=1), mask=every).abs().max()), 1e-6)

    def test_a_dropped_order_comes_back(self):
        self.reference[0, 8] = 2.
        current = self.reference[:1].clone()
        mask = torch.ones(1, 13, dtype=torch.bool)
        current[0, 8] -= 12
        current.requires_grad_()
        odds = lambda x: float(x.detach().softmax(dim=1)[0, 8])
        want, dropped = odds(self.reference[:1]), odds(current)
        self.assertLess(dropped, .01*want)
        for _ in range(1000):
            gradient, = torch.autograd.grad(self.penalty(current, self.reference[:1], mask).sum(), current)
            self.assertTrue(gradient.isfinite().all())
            current = (current-2*gradient).detach().requires_grad_()
        self.assertGreater(odds(current), .8*want)

    def test_rows_with_one_side_alone_have_a_finite_gradient(self):
        mask = torch.stack([self.groups == 0, self.groups > 0])
        current = self.current[:2].clone().requires_grad_()
        parts = self.penalty(current, self.reference[:2], mask)
        self.assertAlmostEqual(float(parts[0].detach().abs().sum()), 0, places=6)
        self.assertGreater(float(parts[1].detach().sum()), 0)
        gradient, = torch.autograd.grad(parts.sum(), current)
        self.assertTrue(gradient.isfinite().all())
        self.assertLess(float(gradient[0].abs().max()), 1e-6)


class LearnerTests(unittest.TestCase):
    """The term in an update: a policy with a memory and own_state beside an original with neither."""
    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.original = NeuralPolicy(config, 6)
        self.original.snapshot_rate = config['snapshot_rate']
        core = self.original.parameters['core_res0_norm_g'].data.shape[0]
        self.learned = with_memory(with_own_state(self.original), trained(core))
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)/'original.npz'
        self.original.save(self.path, None)

    def rows(self):
        from own_state import OwnState
        rows = rows_for(self.original, self.observation, self.terrain)
        for i, row in enumerate(rows):
            row['encoded']['own_state'] = OwnState(self.learned.config).view(row['encoded'], list(range(len(row['encoded']['numeric']))), 5.,
                                                                             self.learned.config['map_side']*4)
            row.update(delay=(30, True), match_key='g' if i % 2 else 'human', player=2, frame=100*i)
        return rows

    def learner(self, **settings):
        path = Path(self.folder.name)/'weights.json'
        path.write_text(json.dumps({'human_weight': 0., 'weighting': 'ppo', 'ppo_old': 'old', **settings,
                                    'games': {'g': {'2': {'reward': 1., 'frames': [150, 250], 'values': [.9, .2]}}}}))
        learner = EventLearner(self.learned)
        learner.row_weights = weights = RowWeights(path)
        learner.old_model = learner.model  # Ratio 1.
        if weights.production_weight > 0:
            learner.set_production_reference(weights.production_reference, weights.production_groups)
        return learner

    def drift(self, learner):
        """The current model makes fewer of every unit."""
        with torch.no_grad():
            learner.model.weights['action_b'][torch.as_tensor(production_groups(self.learned, ('units',)) > 0)] -= 3

    def test_settings_are_checked(self):
        for wrong in (dict(production_weight=1.), dict(production_weight=-1., production_reference='x'),
                      dict(production_weight=1., production_reference=str(self.path), production_groups=['tanks'])):
            with self.assertRaises(ValueError):
                self.learner(**wrong)
        for name, policy in (('memory', with_memory(self.original, trained(self.original.parameters['core_res0_norm_g'].data.shape[0]))),
                             ('other', NeuralPolicy({**self.original.config, 'delay_bins': 32}, 1))):
            policy.save(Path(self.folder.name)/f'{name}.npz', None)
            with self.assertRaises(ValueError):
                self.learner(production_weight=1., production_reference=str(Path(self.folder.name)/f'{name}.npz'))

    def test_without_it_an_update_is_what_it_was(self):
        moved = []
        for settings in ({}, dict(production_weight=0., production_reference='not there')):
            learner = self.learner(**settings)
            totals = learner.batch(self.rows(), train=True)
            self.assertFalse([name for name in totals if name.startswith('production')])
            moved.append({name: value.detach().clone() for name, value in learner.model.weights.items()})
        for name, value in moved[0].items():
            self.assertTrue(torch.equal(value, moved[1][name]), name)

    def test_it_is_nothing_at_the_original_and_pulls_back_what_drifted(self):
        learner = self.learner(production_weight=5., production_reference=str(self.path))
        learner.row_weights.games = {'g': {'2': (np.array([0]), np.array([0., 0.]))}}  # Nothing else pulls.
        learner.row_weights.mean = 0.
        rows = self.rows()
        games = sum(row['match_key'] == 'g' and row['target']['kind'] != 'wait' for row in rows)
        totals = learner.batch(rows, train=True)
        self.assertEqual(totals['production_rows'], games)
        self.assertLess(totals['production_kl'], 1e-4)
        self.drift(learner)
        sizes = []
        for _ in range(60):
            totals = learner.batch(rows, train=True)
            sizes.append(totals['production_kl'])
            self.assertAlmostEqual(sum(totals['production_kl:'+name] for name in ('control', *GROUPS)), totals['production_kl'], places=4)
        self.assertGreater(totals['production_kl:units']+totals['production_kl:control'], 0)
        self.assertGreater(sizes[0], .1)
        self.assertLess(sizes[-1], .3*sizes[0])

    def test_a_group_left_out_is_free(self):
        sizes = {}
        for groups in (['units'], ['buildings', 'sciences']):
            learner = self.learner(production_weight=1., production_reference=str(self.path), production_groups=groups)
            self.drift(learner)
            sizes[groups[0]] = learner.batch(self.rows(), train=True)
        self.assertGreater(sizes['units']['production_kl:units'], .01)
        self.assertNotIn('production_kl:units', sizes['buildings'])

    def test_the_progress_line_shows_it_per_game_row(self):
        from train_events import Progress
        clock = iter(range(0, 1000, 100))
        progress = Progress(Path(self.folder.name)/'progress.jsonl', clock=lambda: next(clock))
        progress.add(Counter(loss_sum=1., decisions=10, updates=1, production_rows=4, production_kl=2., **{'production_kl:units': 1.}), 1, 1e-4)
        line = json.loads((Path(self.folder.name)/'progress.jsonl').read_text())
        self.assertEqual((line['production_kl'], line['production_kl:units']), (.5, .25))


if __name__ == '__main__':
    unittest.main()
