"""The temporary comparison networks (network_alphastar.py): learn, checkpoint, play. Delete with it."""
from __future__ import annotations

from pathlib import Path
import math
import tempfile
import unittest

import numpy as np
import torch

from generals_policy import NeuralPolicy
from test_alphagenerals import check_update_is_one_backward_pass, observations, rows_for
from train_events import EventLearner


def variant_config(network='alphastar', **extra):
    name, config, observation, terrain = observations()[2]
    config = {**config, 'network': network, 'widths': {**config['widths'], 'scatter': 8, 'core': 48}, **extra}
    observation['own_entities'][0]['command_cooldowns'] = [{'command': 'Command_ArtilleryBarrage', 'ready_percent': 40.0}]
    observation['own_entities'][1]['production_queue'].append(
        {'production_id': 4, 'kind': 1, 'progress': 0.0, 'remaining_quantity': 1, 'unit_type': 'ChinaVehicleDozer'})
    return config, observation, terrain


class AlphaStarNetworkTests(unittest.TestCase):
    network = 'alphastar'
    extra = {}
    # The v13 relation weights (4 Dec) shift the draws: at seed 5 the fixture's neutral scatter units start dead.
    seed = 3
    # Parameters behind a zero-started output layer: no gradient on the first update.
    first_step_silent = set()

    def setUp(self):
        self.config, observation, terrain = variant_config(self.network, **self.extra)
        self.policy = NeuralPolicy(self.config, self.seed)
        self.rows = self.prepared(rows_for(self.policy, observation, terrain))

    def prepared(self, rows):
        return rows

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        names = set(self.policy.parameters)
        self.assertFalse({name for name in names if name.startswith('core_lstm')})
        self.assertIn('core_hidden_w', names)
        self.assertIn('verb_res15_b', names)
        self.assertEqual(self.policy.parameters['action_w'].data.shape[0], 256)
        self.assertIn('location_skip3', names)
        with self.assertRaises(ValueError):
            NeuralPolicy({**self.config, 'network': 'other'})

    def test_an_update_is_one_backward_pass_over_its_rows(self):
        check_update_is_one_backward_pass(self, self.policy, self.rows)

    def test_every_parameter_learns_and_checkpoints_round_trip_and_play(self):
        learner = EventLearner(self.policy)
        from training_preparation import prepare_update
        rows = self.rows
        update = prepare_update(learner.model, [{**row, 'lane': 0, 'step': step} for step, row in enumerate(rows)],
                                learner.pair_budget)
        resets = np.zeros((1, len(rows)), dtype=bool); resets[0, 0] = True
        update.update(lanes=1, steps=len(rows), resets=resets, present=np.ones((1, len(rows)), dtype=bool))
        learner.run(update, train=True)
        from generals_policy import location_stages
        untrained = {'value_w', 'value_b', f'location_up{len(location_stages(self.config))-1}_b'} | self.first_step_silent
        missing = [name for name, parameter in learner.model.weights.items()
                   if name not in untrained and not name.startswith('task_')
                   and (parameter.grad is None or not parameter.grad.abs().sum())]
        self.assertEqual(missing, [])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'checkpoint.npz'
            learner.save(path, {})
            from policy_checkpoints import actor_class, live_policy, load_policy
            restored, _, _ = load_policy(path)
            for name, parameter in learner.model.weights.items():
                np.testing.assert_array_equal(restored.parameters[name].data, parameter.detach().numpy().astype(np.float64))
            # No NumPy equations: it plays through the PyTorch live policy, memory-free.
            with self.assertRaises(ValueError):
                restored.decide(rows[0]['encoded'])
            # Play loads weights only (no Adam moments) and keeps one, torch, copy of them.
            played, optimizer, _ = load_policy(path, optimizer=False)
            self.assertIsNone(optimizer)
            for name, parameter in played.parameters.items():
                np.testing.assert_array_equal(parameter.data, restored.parameters[name].data)
            live = live_policy(restored, device='cpu', dtype=torch.float64)
            self.assertFalse(live.model.reference.parameters)
            self.assertIs(actor_class(live).__name__, 'EventActor')
            fresh = live.decide(rows[3]['encoded'], None, rng=np.random.default_rng(2))
            carried = live.decide(rows[3]['encoded'], live.decide(rows[0]['encoded'], None, rng=np.random.default_rng(1))[2],
                                  rng=np.random.default_rng(2))
            self.assertEqual(fresh[1], carried[1])
            self.assertAlmostEqual(float(fresh[4].data), float(carried[4].data), places=9)


class MemoryFreeNetworkTests(AlphaStarNetworkTests):
    network = 'memoryfree'

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        names = set(self.policy.parameters)
        self.assertFalse({name for name in names if name.startswith(('core_lstm', 'verb_', 'map_skip', 'location_skip'))})
        self.assertIn('core_hidden_w', names)
        self.assertEqual(self.policy.parameters['action_w'].data.shape[0], self.config['widths']['core'])


class PacedNetworkTests(AlphaStarNetworkTests):
    """network='paced': memory-free orders without a trained no-op; pace (from the delay label) sets the live rate."""
    network = 'paced'
    first_step_silent = {'pace_hidden_w', 'pace_hidden_b'}

    def prepared(self, rows):
        # A delay on every row (event_dataset sets it on order rows), some censored, and a known own pace.
        return [{**row, 'apm': 50., 'delay': (30*(step % 4), step % 3 > 0)} for step, row in enumerate(rows)]

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        names = set(self.policy.parameters)
        self.assertFalse({name for name in names if name.startswith(('core_lstm', 'verb_', 'map_skip', 'kind_', 'strategy_'))})
        self.assertTrue({'action_w', 'pace_w', 'pace_hidden_w'} <= names)
        self.assertEqual(self.policy.parameters['action_w'].data.shape[0], self.config['widths']['core'])

    def test_decision_is_scored_over_orders_only(self):
        import torch_policy_v3
        from torch_training_inputs import paced_decision
        from training_preparation import prepare_update
        learner = EventLearner(self.policy)
        part = prepare_update(learner.model, self.rows, learner.pair_budget)['microbatches'][0]
        plan, model = part['plan'], learner.model
        inputs = model.stager.stage(plan['values'])
        core = torch.randn((plan['batch'], self.config['widths']['core']), dtype=model.dtype)
        logits = model.action_logits(core)
        timing, _, decision, wait = paced_decision(model, core, logits, inputs, plan, True)
        # A command row's log p is over the orders: no-op's mass never enters it.
        mask = inputs['decision_mask'] & (model.action_kinds != 0)[None]
        row = int(plan['command_rows'][0])
        from torch_training_inputs import cap_logits
        expected = cap_logits(logits, mask).masked_fill(~mask, -torch.inf).log_softmax(dim=1)[row, inputs['decision_choices'][row]]
        self.assertAlmostEqual(float(timing[row].detach()), float(expected.detach()), places=5)
        self.assertTrue((model.action_kinds[decision] != 0).all())

    def test_every_order_is_scored_with_or_without_units(self):
        # 24 Dec 2026: only orders with selected units were, so a science purchase had no loss and no gradient.
        from training_preparation import prepare_update
        purchase, = [row for row in self.rows if row['target']['kind'] == 'science']
        for rows in (self.rows, [purchase]):  # beside other orders, and with none
            learner = EventLearner(self.policy)
            part, = prepare_update(learner.model, rows, learner.pair_budget)['microbatches']
            kinds = [row['target']['kind'] for row in part['rows']]
            output = learner.model.teacher_heads(None, None, *learner.model.events(prepared=part), plan=part['plan'])
            logp = output['by_head']['decision'].detach().numpy()
            self.assertEqual([kind for kind, value in zip(kinds, logp) if value == 0], ['wait']*kinds.count('wait'))
            (-output['by_head']['decision'][kinds.index('science')]).backward()
            bought = self.policy.action_choice(purchase['target'])
            self.assertLess(float(learner.model.weights['action_b'].grad[bought]), 0)  # descent makes it likelier

    def test_pace_sets_the_live_order_rate(self):
        from generals_policy import order_rate
        from policy_checkpoints import live_policy
        live = live_policy(self.policy, device='cpu', dtype=torch.float64)
        with torch.no_grad():
            live.model.weights['pace_b'].fill_(math.log(2))
        encoded = self.rows[3]['encoded']
        _, trace, *_ = live.decide(encoded, None, rng=np.random.default_rng(1), snapshots=.01)
        # orders/s = own rate x exp(pace); a look acts with that x its time (snapshots / snapshot rate).
        expected = order_rate(encoded)*2*.01/live.snapshot_rate
        self.assertAlmostEqual(trace['act_probability'], round(expected, 6), places=6)

    def test_delay_targets_run_to_the_next_order_capped(self):
        from event_dataset import DELAY_CAP, delay_targets
        kinds = [('wait', 30), ('move', 100), ('wait', 200), ('train', 250), ('move', 900), ('move', 900), ('move', 1000)]
        rows = [{'player': 1, 'frame': frame, 'target': {'kind': kind}} for kind, frame in kinds]
        delay_targets(rows)
        # move@100 -> 250; train@250 -> 900 is over the cap; same-tick 900 -> 900; the chunk's last order defaulted.
        self.assertEqual([row.get('delay') for row in rows],
                         [None, (150, True), None, (DELAY_CAP, False), (0, True), (100, True), (DELAY_CAP, False)])

    def test_delay_targets_censor_the_last_order_at_the_chunk_end(self):
        # 20 Dec 2026: the chunk's last order is "at least until the chunk ends", not "at least the cap".
        from event_dataset import DELAY_CAP, delay_targets
        kinds = [('move', 100), ('train', 160), ('wait', 400)]
        rows = [{'player': 1, 'frame': frame, 'target': {'kind': kind}} for kind, frame in kinds]
        delay_targets(rows, end_frame=400)
        self.assertEqual([row.get('delay') for row in rows], [(60, True), (240, False), None])
        far = [{'player': 1, 'frame': 0, 'target': {'kind': 'move'}}]
        delay_targets(far, end_frame=5000)
        self.assertEqual(far[0]['delay'], (DELAY_CAP, False))

    def test_pace_plan_and_exponential_likelihood(self):
        import torch_policy_v3
        from torch_training_inputs import pace_loglikelihood
        from training_preparation import pace_plan
        plan = {'values': {}, 'categories': {}}
        rows = [{'apm': 60., 'delay': (120, True)}, {'apm': 60., 'delay': (360, False)}, {'apm': None, 'delay': (60, True)},
                {'apm': 60., 'delay': (0, True)}]
        pace_plan(plan, rows)
        values = {k: v[0] for k, v in plan['values'].items()}
        np.testing.assert_array_equal(values['pace_rows'], [0, 1, 3])  # No own pace: no pace row.
        np.testing.assert_allclose(values['pace_delay'], [2, 6, 1/60])  # Same tick: one tick.
        np.testing.assert_array_equal(values['pace_observed'], [1, 0, 1])
        model = torch_policy_v3.torch_policy(self.policy, device='cpu', dtype=torch.float64)
        inputs = {k: torch.as_tensor(v) for k, v in values.items()}
        core = torch.zeros((4, self.config['widths']['core']), dtype=torch.float64)
        loglik = pace_loglikelihood(model, core, inputs, 4).detach().numpy()
        # Zero pace: 1 order/s. Observed 2 s: log 1 - 2; censored at 6 s: -6; no pace row: 0.
        np.testing.assert_allclose(loglik, [-2, -6, 0, -1/60], atol=1e-6)

    def test_delay_likelihood(self):
        import torch_policy_v3
        from network_alphastar import delay_edges
        from torch_training_inputs import delay_loglikelihood
        from training_preparation import pace_plan
        policy = NeuralPolicy({**self.config, 'delay_bins': 32}, self.seed)
        model = torch_policy_v3.torch_policy(policy, device='cpu', dtype=torch.float64)
        core = torch.randn((5, self.config['widths']['core']), dtype=torch.float64, requires_grad=True)
        rows = [{'apm': 60., 'delay': (60, True)}, {'apm': 60., 'delay': (360, False)}, {'apm': None, 'delay': (60, True)},
                {'apm': 60., 'delay': (0, True)}, {'apm': 300., 'delay': (360, False)}]
        plan = {'values': {}, 'categories': {}}
        pace_plan(plan, rows, delay=True)
        np.testing.assert_array_equal(plan['categories']['delay'], [0, 1, 3, 4])
        inputs = {k: torch.as_tensor(v[0]) for k, v in plan['values'].items()}
        actions = torch.arange(5) % len(policy.actions)
        logp = delay_loglikelihood(model, core, actions, inputs, 5)
        edges = np.asarray(delay_edges(32))
        upper = edges[np.searchsorted(edges, 6.)]
        above = (31-np.searchsorted(edges, 6.)+math.log(upper/6)/math.log(edges[1]/edges[0]))/32
        # Zero start: every bin 1/32. Past the last edge (6 s at 5 orders/s = 30) a censored row is certain only of its bin.
        np.testing.assert_allclose(logp.detach().numpy(), [-math.log(32), math.log(above), 0, -math.log(32), -math.log(32)], atol=1e-5)
        with torch.no_grad():
            model.weights['delay_w'].normal_()
        delay_loglikelihood(model, core, actions, inputs, 5).sum().backward()
        self.assertIsNone(core.grad)  # never shapes the core
        self.assertGreater(float(model.weights['delay_action_embedding'].grad.abs().sum()), 0)

    def rl_learner(self, folder, waits, **document):
        """(learner, rows) for a PPO update on this fixture's rows as one RL game, the delay head on the drawn waits."""
        from train_events import RowWeights
        import json
        from pathlib import Path
        policy = NeuralPolicy({**self.config, 'delay_bins': 32}, self.seed)
        policy.parameters['delay_w'].data[:] = np.random.default_rng(3).normal(0, .1, policy.parameters['delay_w'].data.shape)
        rows = [{**{k: v for k, v in row.items() if k != 'delay'}, 'match_key': 'g', 'player': 2, 'frame': 100*i, 'apm': None,
                 **({'drawn_wait': waits} if row['target']['kind'] != 'wait' else {})} for i, row in enumerate(self.rows)]
        path = Path(folder)/'rl.json'
        path.write_text(json.dumps({'human_weight': 0., 'weighting': 'ppo', 'ppo_old': 'old', 'kl_weight': 1e-6, 'kl_reference': 'ref',
                                    **document, 'games': {'g': {'2': {'reward': 1., 'frames': [150, 250], 'values': [.9, .2]}}}}))
        learner = EventLearner(policy)
        learner.row_weights = RowWeights(path)
        learner.row_weights.mean, learner.row_weights.scale = 0., 1.
        learner.row_weights.games = {'g': {'2': (np.array([0]), np.array([1., 1.]))}}  # every order was a good one
        learner.model.delay_shapes_core = learner.row_weights.delay_into_core
        from torch_policy_v3 import torch_policy
        learner.old_model, learner.kl_model = (
            torch_policy(policy, device='cpu', dtype=learner.model.dtype) for _ in range(2))
        return learner, rows

    def test_rl_makes_the_waits_it_drew_likelier(self):
        from training_preparation import prepare_update
        with tempfile.TemporaryDirectory() as folder:
            learner, rows = self.rl_learner(folder, 20)
            prepared = lambda: prepare_update(learner.model, rows, learner.pair_budget)
            part, = prepared()['microbatches']
            self.assertNotIn('pace', part['plan']['categories'])  # it draws nothing in play: no term in RL
            orders = [i for i, row in enumerate(part['rows']) if row['target']['kind'] != 'wait']
            self.assertEqual(sorted(part['plan']['categories']['delay']), orders)
            # Ratio 1, every advantage +1: the drawn bin's bias rises and the rest fall. (The odds themselves also move
            # with the core, which the other heads' terms step at the same time.)
            def step(advantage):
                learner, rows = self.rl_learner(folder, 20)
                learner.row_weights.games['g']['2'] = (np.array([0]), np.array([advantage, advantage]))
                before = learner.model.weights['delay_b'].detach().clone()
                learner.run(prepare_update(learner.model, rows, learner.pair_budget), train=True)
                return (learner.model.weights['delay_b'].detach()-before).numpy()
            for sign in (1., -1.):
                moved = step(sign)*sign
                self.assertGreater(moved[20], 0)
                self.assertTrue((np.delete(moved, 20) < 0).all())
            # And with the core held still, the drawn waits themselves.
            learner, rows = self.rl_learner(folder, 20)
            core = torch.randn((3, self.config['widths']['core']), dtype=learner.model.dtype)
            actions = torch.arange(3)
            odds = lambda: float(learner.model.delay_logits(core, actions).log_softmax(dim=1)[:, 20].detach().sum())
            before = odds()
            for _ in range(5):
                learner.run(prepare_update(learner.model, rows, learner.pair_budget), train=True)
            self.assertGreater(odds(), before)

    def test_waits_shape_the_core_only_when_asked(self):
        from training_preparation import prepare_update
        gradients = {}
        for into_core in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                learner, rows = self.rl_learner(folder, 20, delay_into_core=into_core)
                part, = prepare_update(learner.model, rows, learner.pair_budget)['microbatches']
                output = learner.model.teacher_heads(None, None, *learner.model.events(prepared=part), plan=part['plan'])
                output['by_head']['delay'].sum().backward()
                gradient = learner.model.weights['core_hidden_w'].grad if 'core_hidden_w' in learner.model.weights else \
                    learner.model.weights['core_in_w'].grad
                gradients[into_core] = 0. if gradient is None else float(gradient.abs().sum())
        self.assertEqual(gradients[False], 0)
        self.assertGreater(gradients[True], 0)

    def test_the_rate_budget_pulls_the_mean_wait_back(self):
        from training_preparation import prepare_update
        drifts = {}
        for weight in (0., 5.):
            with tempfile.TemporaryDirectory() as folder:
                learner, rows = self.rl_learner(folder, 20, rate_weight=weight, delay_into_core=True)
                learner.row_weights.games['g']['2'] = (np.array([0]), np.array([0., 0.]))  # nothing else pulls
                with torch.no_grad():
                    learner.model.weights['delay_b'][24:] += .5  # waits have drifted longer than the reference's
                drifts[weight] = []
                for _ in range(40 if weight else 8):  # Adam overshoots before it settles
                    totals = learner.run(prepare_update(learner.model, rows, learner.pair_budget), train=True)
                    drifts[weight].append(math.log(totals['expected_wait']/totals['reference_wait']))
        self.assertGreater(drifts[0.][0], .05)
        self.assertGreater(drifts[0.][-1], .8*drifts[0.][0])  # stays drifted without it
        self.assertLess(max(map(abs, drifts[5.][-4:])), .3*drifts[5.][0])

    def test_the_delay_head_leaves_every_other_weight_alone(self):
        from training_preparation import prepare_update
        plain = NeuralPolicy(self.config, self.seed)
        added = NeuralPolicy({**self.config, 'delay_bins': 32}, self.seed)
        for name, parameter in plain.parameters.items():
            added.parameters[name].data[:] = parameter.data
        learners = [EventLearner(policy) for policy in (plain, added)]
        for learner in learners:
            for _ in range(3):
                totals = learner.run(prepare_update(learner.model, self.rows, learner.pair_budget), train=True)
        self.assertGreater(totals['head:delay:rows'], 0)
        a, b = (learner.model.weights for learner in learners)
        self.assertEqual({n for n in b if n not in a}, {n for n in b if n.startswith('delay_')})
        for name in a:
            self.assertTrue(torch.equal(a[name], b[name]), name)
        self.assertGreater(float(b['delay_w'].detach().abs().sum()), 0)

    def test_live_delay_odds_are_the_training_ones(self):
        from policy_checkpoints import live_policy
        policy = NeuralPolicy({**self.config, 'delay_bins': 32}, self.seed)
        policy.parameters['delay_w'].data[:] = np.random.default_rng(3).normal(0, .1, policy.parameters['delay_w'].data.shape)
        live = live_policy(policy, device='cpu', dtype=torch.float64)
        live.pace_bias = .4
        encoded, seen = self.rows[3]['encoded'], set()
        for seed in range(12):
            actions, trace, *_ = live.decide(encoded, None, rng=np.random.default_rng(seed), snapshots=1e9)
            with torch.no_grad():
                core = live._trunk(encoded)['core']
                action = policy.action_choice(trace)
                expected = live.model.delay_logits(core, torch.tensor([action])).softmax(dim=1)[0]
                scale = float(live.model.pace(core).exp())
            seen.add(action)
            self.assertTrue(actions)
            np.testing.assert_allclose(trace['delay_odds'], expected.numpy(), atol=1e-6)
            self.assertAlmostEqual(trace['delay_scale'], scale, places=5)
        self.assertGreater(len(seen), 1)
        _, trace, *_ = live.decide(encoded, None, rng=np.random.default_rng(1), snapshots=1e-9)
        self.assertNotIn('delay_odds', trace)

    def test_validation_reports_the_pace_implied_no_op_share(self):
        from training_preparation import prepare_update
        learner = EventLearner(self.policy)
        update = prepare_update(learner.model, self.rows, learner.pair_budget)
        totals = learner.run(update, train=False)
        # Zero pace: orders at the own rate (50/min) against snapshots at the policy's rate, on every row.
        share = self.policy.snapshot_rate/(self.policy.snapshot_rate+50/60)
        self.assertAlmostEqual(totals['expected_defers'], share*len(self.rows), places=4)

    def test_pace_never_shapes_the_core(self):
        import torch_policy_v3
        model = torch_policy_v3.torch_policy(self.policy, device='cpu', dtype=torch.float64)
        core = torch.randn((2, self.config['widths']['core']), dtype=torch.float64, requires_grad=True)
        model.pace(core).sum().backward()
        self.assertIsNone(core.grad)
        self.assertIsNotNone(model.weights['pace_b'].grad)


class DeepNetworkTests(PacedNetworkTests):
    """network='deep' (user, 27-28 Nov): paced with a deep residual core and single-layer heads; every paced test
    applies, with effects on the map."""
    network = 'deep'
    extra = {'effects': 'map'}
    # Every parameter must get a gradient on one update: with the rally inputs (28 Nov) seed 6 leaves the few
    # neutral scatter units' ReLUs dead; 7 was alive. Relative positions (20 Dec) kill 7 and 8, the
    # wider add-on input (22 Dec) 9; 4 is alive.
    seed = 4

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        from network_alphastar import CORE_BLOCKS, CORE_EXPANSION
        names, p = set(self.policy.parameters), self.policy.parameters
        self.assertFalse({name for name in names if name.startswith(('core_lstm', 'core_hidden', 'verb_', 'map_skip',
                                                                     'location_skip'))})
        core = self.config['widths']['core']
        self.assertEqual(p['core_in_w'].data.shape[1], core)
        for block in range(CORE_BLOCKS):
            self.assertEqual(p[f'core_res{block}_a'].data.shape, (core, CORE_EXPANSION*core))
        self.assertTrue({'pace_w', 'effect_map_w'} <= names)
        self.assertEqual(p['action_w'].data.shape[0], core)

    def test_weight_decay_covers_matrices_and_kernels_only(self):
        from train_events import WEIGHT_DECAY
        learner = EventLearner(self.policy)
        rates = {id(p): group['weight_decay'] for group in learner.optimizer.param_groups for p in group['params']}
        self.assertEqual(len(rates), len(learner.model.weights))
        decayed = {name for name, p in learner.model.weights.items() if rates[id(p)] == WEIGHT_DECAY}
        self.assertTrue({'core_in_w', 'core_res0_a', 'core_res0_b', 'action_w', 'location_block0_b', 'location_up0'} <= decayed)
        self.assertFalse({'core_res0_b_b', 'core_res0_norm_g', 'core_res0_a_b', 'location_block0_b_b', 'family_embedding',
                          'general_embedding', 'upgrade_embedding', 'unit_end_key'} & decayed)

    def test_the_default_core_is_narrow(self):
        from generals_policy import widths
        from network_alphastar import DEEP_CORE
        self.assertEqual(widths({'network': 'deep'})['core'], DEEP_CORE)
        self.assertEqual(widths({'network': 'deep', 'core_width': 1024})['core'], 1024)
        self.assertEqual(widths({'network': 'paced'})['core'], 3840)

    def test_entity_encoder_sizes_are_model_only(self):
        from event_store import model_only
        from generals_policy import WIDTHS, widths
        plain = widths({'network': 'deep'})
        self.assertEqual({k: v for k, v in plain.items() if k != 'core'}, {k: v for k, v in WIDTHS.items() if k != 'core'})
        sizes = {'entity_width': 512, 'entity_heads': 4, 'entity_head_width': 64}
        large = widths({'network': 'deep', **sizes})
        self.assertEqual([large[k] for k in ('entity', 'ffn', 'heads', 'head_width')], [512, 2048, 4, 64])
        self.assertEqual({k for k in plain if plain[k] != large[k]}, {'entity', 'ffn', 'heads', 'head_width'})
        self.assertTrue(model_only({**sizes, 'core_width': 1536}))
        self.assertEqual(widths({'network': 'deep', 'attention_heads': 8}), plain)  # an old checkpoint's unused entry

    def test_bundle_sizes_are_the_deep_network(self):
        from cloud_bundle import SIZES
        from generals_policy import widths
        for name, core in (('medium', 1024), ('large', 1536)):
            chosen = widths(SIZES[name])
            self.assertEqual((SIZES[name]['network'], SIZES[name]['effects'], SIZES[name]['head_hidden']), ('deep', 'map', 512))
            self.assertEqual([chosen[k] for k in ('core', 'entity', 'ffn', 'heads', 'head_width')], [core, 512, 2048, 4, 64])


class DeepHeadHiddenTests(DeepNetworkTests):
    """head_hidden (user, 30 Nov): one ReLU layer in each action head; every deep test applies."""
    extra = {'effects': 'map', 'head_hidden': 16}

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        p = self.policy.parameters
        for head in ('action', 'unit', 'target', 'slot', 'angle', 'position'):
            self.assertEqual(p[head+'_head_w'].data.shape[1], 16)
        self.assertEqual(p['action_w'].data.shape[0], 16)
        self.assertEqual(p['location_query_w'].data.shape[0], 16)
        self.assertEqual(p['action_head_w'].data.shape[0], self.config['widths']['core'])

    def test_model_only_settings_keep_the_feature_key(self):
        from event_store import feature_identity
        plain = NeuralPolicy(variant_config('deep', effects='map')[0], parameters=False)
        wider = NeuralPolicy({**self.config, 'core_width': 64}, parameters=False)
        self.assertEqual(feature_identity(self.policy), feature_identity(plain))
        self.assertEqual(feature_identity(wider), feature_identity(plain))

class MovementNetworkTests(AlphaStarNetworkTests):
    """network='movement': the location head sees the selected units and every entity relative to them."""
    network = 'movement'

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        names = set(self.policy.parameters)
        self.assertFalse({name for name in names if name.startswith(('core_lstm', 'verb_', 'map_skip', 'kind_w'))})
        self.assertTrue({'relevance_q_w', 'relevance_k_w', 'location_extra', 'cell_qkv_w', 'cell_mlp_b_w', 'action_w'} <= names)

    def test_location_marks_the_selected_units_and_spreads_relevance_over_entities(self):
        import torch_policy_v3
        from network_alphastar import RELEVANCE_HEADS, entity_cells
        model = torch_policy_v3.torch_policy(self.policy, device='cpu', dtype=torch.float64)
        n = self.config['map_side']
        side = n*8//2
        pixels = torch.tensor([[0, side*side-1, 5*side+9, 0]])  # cells 0, n*n-1, (1, 2); the last is padding
        real = torch.tensor([[1., 1., 1., 0.]])
        cells = entity_cells(self.config, pixels)
        self.assertEqual(cells.tolist(), [[0, n*n-1, n+2, 0]])
        keys = torch.randn((1, 4, model.widths['key']), dtype=torch.float64)
        query = torch.randn((1, 4*n*n), dtype=torch.float64)
        context = {'cells': cells, 'real': real, 'keys': keys, 'selected': torch.tensor([[1, 2]]), 'lengths': torch.tensor([1])}
        with torch.no_grad():
            planes = model.movement_planes(query, context).reshape(1, 1+RELEVANCE_HEADS, n*n)
        # Only the first selected unit counts (length 1): log(1+1) at its cell, nothing elsewhere.
        self.assertAlmostEqual(float(planes[0, 0, n*n-1]), math.log(2))
        self.assertAlmostEqual(float(planes[0, 0].sum()), math.log(2))
        # Each relevance head spreads one unit of attention over the real entities only.
        np.testing.assert_allclose(planes[0, 1:].sum(dim=1).numpy(), 1, rtol=1e-9)
        self.assertTrue((planes[0, 1:, [0, n*n-1, n+2]].sum(dim=1) > .999).all())

    def test_live_location_reads_the_selection(self):
        from policy_checkpoints import live_policy
        from generals_policy import KINDS
        live = live_policy(self.policy, device='cpu', dtype=torch.float64)
        encoded = self.rows[3]['encoded']
        with torch.no_grad():
            trunk = live._trunk(encoded)
            move = live.action_index[(KINDS.index('move'), -1)]
            n, fine = self.config['map_side'], self.config['position_bins']//self.config['map_side']
            trunk['selected'] = [0]
            one = live._location(trunk, move, live._selection_summary(trunk, [0]))
            trunk['selected'] = [1]
            other = live._location(trunk, move, live._selection_summary(trunk, [1]))
        self.assertEqual(tuple(one.shape), (n*n, fine*fine))
        self.assertFalse(torch.equal(one, other))


class EffectsMapNetworkTests(AlphaStarNetworkTests):
    """effects='map' on memory-free: no effect tokens; effects painted on the map; units read their cell."""
    network = 'memoryfree'
    extra = {'effects': 'map'}
    # The 3-channel test map is nearly dead after its ReLU at seed 5 (units would read zeros); with the rally
    # inputs (28 Nov) seed 6 leaves the neutral scatter units dead; 7 was alive for both. Relative positions (20 Dec)
    # kill 7, the wider add-on input (22 Dec) 9; 4 is alive.
    seed = 4

    def test_parameters_replace_the_lstm_and_linear_action_layer(self):
        names = set(self.policy.parameters)
        # No effect tokens in the transformer; their pool into the core stays (heard launches without a position).
        self.assertFalse({name for name in names if 'effects' in name and not name.startswith('pool_effects')})
        self.assertTrue({'effect_w', 'effect_scatter_w', 'effect_map_w', 'unit_cell_w', 'unit_cell_key_w',
                         'pool_effects_query'} <= names)
        plain = NeuralPolicy(variant_config('memoryfree')[0], 5)
        self.assertTrue({name for name in plain.parameters if name.startswith('attn0_effects')})
        self.assertEqual(self.policy.parameters['core_in_w'].data.shape, plain.parameters['core_in_w'].data.shape)
        with self.assertRaises(ValueError):
            NeuralPolicy({**self.config, 'network': 'alphastar'})

    def test_feature_key_is_unchanged(self):
        from event_store import feature_identity
        plain = NeuralPolicy(variant_config('memoryfree')[0], parameters=False)
        self.assertEqual(feature_identity(self.policy), feature_identity(plain))

    def test_effects_are_painted_at_their_pixel_and_units_read_their_cell(self):
        import torch_policy_v3
        from generals_policy import MAP_POOL, SCATTER_SCALE
        from training_preparation import encode_values
        model = torch_policy_v3.torch_policy(self.policy, device='cpu', dtype=torch.float64)
        encoded = self.rows[0]['encoded']
        self.assertTrue(len(encoded['effect_numeric']))
        values, _ = encode_values(model, [encoded])
        inputs = model.stager.stage(values)
        side = self.config['map_side']*SCATTER_SCALE//MAP_POOL
        with torch.no_grad():
            tokens = model.entity_inputs(inputs)[1]
            image = model.effect_image(inputs, tokens)
            self.assertEqual(tuple(image.shape), (1, self.config['widths']['scatter'], side, side))
            painted = set(torch.nonzero(image[0].abs().sum(0).flatten()).flatten().tolist())
            placed = inputs['effect_placed'][0] > 0
            self.assertTrue(placed.any())
            self.assertLessEqual(painted, set(inputs['effect_pixels'][0][placed].tolist()))
            # Effects without a position are never painted.
            unplaced = inputs.copy(); unplaced['effect_placed'] = torch.zeros_like(inputs['effect_placed'])
            self.assertFalse(model.effect_image(unplaced, tokens).abs().sum())
            # Each real unit gets what the map holds at its cell; padding stays zero.
            out = model.encode_inputs(inputs)
            features, keys = model.cell_context(inputs, out['map'], torch.zeros_like(out['features']), torch.zeros_like(out['keys']))
            from network_alphastar import entity_cells
            real = inputs['real'][0] > 0
            cells = entity_cells(self.config, inputs['scatter_pixels'])[0]
            here = out['map'][0].flatten(1).T[cells]
            p = model.weights
            np.testing.assert_allclose(features[0, real].numpy(), (here @ p['unit_cell_w']+p['unit_cell_b'])[real].numpy(), atol=1e-12)
            np.testing.assert_allclose(keys[0, real].numpy(), (here @ p['unit_cell_key_w'])[real].numpy(), atol=1e-12)
            self.assertTrue(features[0, real].abs().sum() > 0)
            self.assertFalse(features[0, ~real].abs().sum())
            # A row without effects: nothing painted, an empty pool.
            plain = dict(encoded, effect_numeric=encoded['effect_numeric'][:0], effect_types=encoded['effect_types'][:0],
                         effect_powers=encoded['effect_powers'][:0])
            bare = model.stager.stage(encode_values(model, [plain])[0])
            self.assertTrue(torch.isfinite(model.encode_inputs(bare)['core_input']).all())
            # Moving every effect elsewhere changes what the units read.
            moved = inputs.copy(); moved['effect_pixels'] = (inputs['effect_pixels']+side*side//2) % (side*side)
            self.assertFalse(torch.allclose(model.encode_inputs(moved)['features'], out['features']))


if __name__ == '__main__':
    unittest.main()
