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
from torch_training_inputs import control_heads, control_kl, production_kl
from train_events import EventLearner, RowWeights, summarize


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
            q, p = (x**(1/SAMPLING_TEMPERATURE) for x in (q, p))  # As play draws them.
            q, p = q/q.sum(), p/p.sum()
            for one in [np.arange(13) < 6, *np.eye(13, dtype=bool)[6:]]:
                if q[one].sum():
                    kl += q[one].sum()*np.log(q[one].sum()/p[one].sum())
            self.assertAlmostEqual(float(parts.sum()), kl, places=5)
        self.assertGreater(float(found.min()), -1e-6)
        self.assertLess(float(self.penalty(self.reference).abs().max()), 1e-6)

    def test_with_the_kl_of_control_it_is_the_kl_from_the_live_mix(self):
        control = torch.randn(20, 13, dtype=torch.float64)*2
        found = self.penalty(self.current).sum(dim=1)+control_kl(control, self.reference, self.current, self.mask, self.groups)
        for row, kl in enumerate(found.tolist()):
            legal, made = self.mask[row].numpy(), self.groups.numpy() > 0
            capped = [cap_logits(Tensor(x[row].numpy()), legal).data for x in (self.reference, control, self.current)]
            q, p = (np.where(legal, x/SAMPLING_TEMPERATURE, -1e9) for x in (mix_orders(*capped[:2], legal, made).data, capped[2]))
            q, p = (x-np.logaddexp.reduce(x) for x in (q, p))
            self.assertAlmostEqual(kl, float((np.exp(q)*(q-p))[legal].sum()), places=5)
        alone = control_kl(control[:1], self.reference[:1], self.current[:1].requires_grad_(), (self.groups > 0)[None], self.groups)
        self.assertEqual(float(alone.detach()), 0)  # No control order is legal.

    def test_a_control_order_is_scored_among_the_control_orders(self):
        kinds, actions = torch.arange(13), torch.tensor([2, 8, 3, 0])  # Two of control, one of production, no order.
        mask = torch.ones(4, 13, dtype=torch.bool)
        logits = self.current[:4].clone().requires_grad_()
        by_head = {name: torch.full((4,), -1., dtype=torch.float64) for name in ('decision', 'unit', 'delay')}
        found = control_heads(by_head, logits, {'order_rows': torch.arange(3), 'decision_mask': mask, 'actions': actions}, kinds, self.groups)
        odds = torch.tensor(np.stack([cap_logits(Tensor(x[1:].detach().numpy()), np.ones(12, dtype=bool)).data for x in logits]))[:, :5].log_softmax(dim=1)
        torch.testing.assert_close(found['decision'].detach(), torch.stack([odds[0, 1], odds[0, 0]*0, odds[2, 2], odds[0, 0]*0]))
        self.assertEqual((found['unit'].tolist(), found['delay'].tolist()), ([-1, 0, -1, -1], [-1]*4))
        gradient, = torch.autograd.grad(found['decision'].sum(), logits)
        self.assertLess(float(gradient[:, 6:].abs().max()), 1e-12)  # No production order's odds move.
        self.assertLess(float(gradient[:, :6].sum(dim=1).abs().max()), 1e-6)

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


class Learners:
    """A policy with a memory and own_state beside an original with neither."""
    extra = {}

    def setUp(self):
        config, self.observation, self.terrain = variant_config('deep', effects='map', **self.extra)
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

    def nothing_else_pulls(self, learner):
        learner.row_weights.games, learner.row_weights.mean = {'g': {'2': (np.array([0]), np.array([0., 0.]))}}, 0.

    def drift(self, learner):
        """The current model makes fewer of every unit."""
        with torch.no_grad():
            learner.model.weights['action_b'][torch.as_tensor(production_groups(self.learned, ('units',)) > 0)] -= 3


class LearnerTests(Learners, unittest.TestCase):
    """The term in an update."""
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
        self.nothing_else_pulls(learner)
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
            self.assertAlmostEqual(sum(totals['production_kl:'+name] for name in ('control', *GROUPS, 'arguments')), totals['production_kl'], places=4)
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

    def test_the_arguments_of_production_are_held_too(self):
        learner = self.learner(production_weight=5., production_reference=str(self.path))
        self.nothing_else_pulls(learner)
        with torch.no_grad():
            learner.model.weights['angle_b'].add_(torch.randn_like(learner.model.weights['angle_b'])*2)  # Buildings face elsewhere.
        rows = [{**row, 'match_key': 'g'} for row in self.rows() if row['target']['kind'] == 'build']
        learner.set_lr(3e-3)
        sizes = [learner.batch(rows, train=True) for _ in range(40)]
        self.assertGreater(sizes[0]['production_kl:arguments'], .1)
        self.assertLess(sizes[-1]['production_kl:arguments'], .3*sizes[0]['production_kl:arguments'])
        others = [{**row, 'match_key': 'g'} for row in self.rows() if row['target']['kind'] == 'attack']
        self.assertEqual(learner.batch(others, train=True)['production_kl:arguments'], 0)

    def test_the_last_model_holds_control_alone(self):
        for settings, held in (({}, True), (dict(production_weight=1., production_reference=str(self.path)), False)):
            learner = self.learner(kl_weight=1., kl_reference='last', **settings)
            learner.set_lr(0.)
            last = Path(self.folder.name)/'last.npz'
            self.drift(learner)
            learner.save(last, {})
            learner = self.learner(kl_weight=1., kl_reference=str(last), **settings)
            learner.set_kl_reference(last)
            totals = learner.batch(self.rows(), train=True)
            self.assertEqual(totals['kl_sum'] > .005, held, totals['kl_sum'])
            self.assertTrue(held or totals['kl_sum'] < 1e-6, totals['kl_sum'])

    def test_ppo_of_control_alone_learns_nothing_from_production(self):
        made, moved = production_groups(self.learned)[1:], []
        rows = [{**row, 'match_key': 'made' if made[self.learned.action_choice(row['target'])-1] else 'g'} for row in self.rows()
                if row['target']['kind'] != 'wait']
        self.assertEqual({row['match_key'] for row in rows}, {'made', 'g'})
        for only in (True, False):
            for advantage in (-1., 2.):
                learner = self.learner(production_weight=1e-9, production_reference=str(self.path), ppo_control_only=only)
                weights = learner.row_weights
                weights.mean, weights.scale = 0., 1.
                weights.games = {name: {'2': (np.array([0]), np.array([a, a]))} for name, a in (('g', 1.), ('made', advantage))}
                learner.batch(rows, train=True)
                moved.append({name: value.detach().clone() for name, value in learner.model.weights.items()})
        gap = lambda a, b: max(float((a[name]-b[name]).abs().max()) for name in a)
        self.assertLess(gap(*moved[:2]), 1e-7)
        self.assertGreater(gap(*moved[2:]), 1e-5)

    def test_the_progress_line_shows_it_per_game_row(self):
        from train_events import Progress
        clock = iter(range(0, 1000, 100))
        progress = Progress(Path(self.folder.name)/'progress.jsonl', clock=lambda: next(clock))
        progress.add(Counter(loss_sum=1., decisions=10, updates=1, production_rows=4, production_kl=2., **{'production_kl:units': 1.}), 1, 1e-4)
        line = json.loads((Path(self.folder.name)/'progress.jsonl').read_text())
        self.assertEqual((line['production_kl'], line['production_kl:units']), (.5, .25))


class MergeTests(Learners, unittest.TestCase):
    """One model taught to play as the live mix: what is made from the original, unit control from another."""
    extra = {'delay_bins': 16}

    def merging(self, learned):
        """A learner that starts as `learned`, whose every head has drifted from the original: the control to keep."""
        rng = np.random.default_rng(4)
        for name, parameter in learned.parameters.items():
            if name.startswith(('action_', 'verb_', 'unit_', 'angle_', 'delay_', 'pace_')):
                parameter.data[...] += rng.normal(0, .05, parameter.data.shape)
        control = Path(self.folder.name)/'control.npz'
        learned.save(control, None)
        path = Path(self.folder.name)/'weights.json'
        path.write_text(json.dumps({'human_weight': 0, 'weighting': 'merge', 'production_weight': 4., 'production_reference': str(self.path),
                                    'kl_weight': 1., 'kl_reference': str(control), 'delay_into_core': True, 'games': {}}))
        learner = EventLearner(learned)
        learner.row_weights = weights = RowWeights(path)
        learner.set_kl_reference(weights.kl_reference)
        learner.set_production_reference(weights.production_reference, weights.production_groups)
        learner.model.delay_shapes_core = weights.delay_into_core
        return learner

    def test_it_takes_production_back_and_keeps_control(self):
        plain = with_own_state(self.original)
        sizes = {}
        for name, learned in (('plain', plain), ('memory', self.learned)):
            learner, rows = self.merging(learned), self.rows()
            before = {name: value.detach().clone() for name, value in learner.model.weights.items()}
            held = learner.batch(rows, train=False)
            for weight, value in learner.model.weights.items():
                self.assertTrue(torch.equal(value, before[weight]), weight)  # Validation only measures.
            self.assertEqual(held['production_rows'], sum(row['target']['kind'] != 'wait' for row in rows))  # Every game, human or not.
            self.assertGreater(held['production_kl'], .01)
            self.assertLess(held['control_kl'], 1e-4)  # It starts as the model whose control it keeps.
            learner.set_lr(1e-3)
            for _ in range(80):
                totals = learner.batch(rows, train=True)
            self.assertNotIn('ppo_rows', totals)
            self.assertNotIn('kl_sum', totals)
            after = learner.batch(rows, train=False)
            self.assertLess(after['production_kl'], .1*held['production_kl'])
            self.assertLess(after['control_kl'], .1*held['production_kl'])
            self.assertAlmostEqual(sum(after['control_kl:'+part] for part in ('orders', 'arguments', 'waits')), after['control_kl'], places=5)
            report = summarize(after)['distances']
            self.assertAlmostEqual(report['production_kl'], after['production_kl']/after['production_rows'])
            self.assertIn('control_kl:waits', report)
            sizes[name] = held['production_kl']
        self.assertAlmostEqual(sizes['plain'], sizes['memory'], places=4)  # A memory that starts at zero changes nothing.

    def test_settings_are_checked(self):
        path = Path(self.folder.name)/'weights.json'
        for wrong in ({'weighting': 'merge'}, {'weighting': 'merge', 'production_weight': 1, 'production_reference': 'x'},
                      {'weighting': 'ppo', 'ppo_old': 'x', 'ppo_control_only': True}):
            path.write_text(json.dumps({'human_weight': 0, 'games': {}, **wrong}))
            with self.assertRaises(ValueError):
                RowWeights(path)


if __name__ == '__main__':
    unittest.main()
