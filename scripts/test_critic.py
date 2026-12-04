"""The full-state critic (critic.py; notes/model.md "Critic"): isolation from the policy, labels, inputs, metrics."""
from __future__ import annotations

import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import critic
from generals_policy import NeuralPolicy, initial_home
from test_alphagenerals import rows_for
from test_network_alphastar import variant_config
from train_events import EventLearner, summarize
from training_preparation import prepare_update

# Small test widths; the defaults are critic.WIDTH x critic.BLOCKS.
CRITIC = {'heads': ['weighted', 'unweighted', 'fogged'], 'width': 32, 'blocks': 2}


def critic_rows(policy, observation, terrain):
    """Fixture rows with the enemy's observation encoded and a label: won, lost and unlabelled in turn."""
    rows = []
    for step, row in enumerate(rows_for(policy, observation, terrain)):
        row['encoded'].update(policy.encoder.opponent(observation, terrain, 6, home_position=initial_home(observation)))
        rows.append({**row, 'apm': 50., 'delay': (30*(step % 4), step % 3 > 0), 'frame': 3600*step,
                     'won': (True, False, None)[step % 3], 'critic_weight': 1/(1+step % 5), 'rating_gap': 50*step,
                     'end_frame': 3600*(len(rows)+20), 'matchup': ('mirror', 'vs GLA')[step % 2]})
    return rows


def update(learner, rows):
    prepared = prepare_update(learner.model, [{**row, 'lane': 0, 'step': step} for step, row in enumerate(rows)],
                              learner.pair_budget)
    resets = np.zeros((1, len(rows)), dtype=bool); resets[0, 0] = True
    prepared.update(lanes=1, steps=len(rows), resets=resets, present=np.ones((1, len(rows)), dtype=bool))
    return prepared


class CriticTests(unittest.TestCase):
    def setUp(self):
        self.config, self.observation, self.terrain = variant_config('deep', effects='map')
        self.with_critic = {**self.config, 'critic': CRITIC}
        self.policy = NeuralPolicy(self.with_critic, 7)
        self.rows = critic_rows(self.policy, self.observation, self.terrain)

    def test_the_policy_trains_exactly_as_without_the_critic(self):
        plain = NeuralPolicy(self.config, 7)
        names = set(plain.parameters)
        self.assertTrue(all(np.array_equal(plain.parameters[n].data, self.policy.parameters[n].data) for n in names))
        self.assertEqual(set(self.policy.parameters)-names, {n for n in self.policy.parameters if n.startswith('critic_')})
        learners = [EventLearner(policy) for policy in (plain, self.policy)]
        # A clip far below these gradients' norms (~1): clipping is active, so a shared norm would show here.
        import train_events
        clip, train_events.GRADIENT_CLIP = train_events.GRADIENT_CLIP, .01
        try:
            for learner in learners:
                for _ in range(2):
                    learner.run(update(learner, self.rows), train=True)
        finally:
            train_events.GRADIENT_CLIP = clip
        a, b = (learner.model.weights for learner in learners)
        for name in names:
            self.assertTrue(torch.equal(a[name], b[name]), name)
        # And the critic did learn.
        start = NeuralPolicy(self.with_critic, 7).parameters
        self.assertFalse(np.array_equal(start['critic_weighted_out_b'].data, b['critic_weighted_out_b'].detach().numpy()))

    def test_critic_loss_reaches_only_critic_weights(self):
        learner = EventLearner(self.policy)
        model = learner.model
        part = update(learner, self.rows)['microbatches'][0]
        staged = model.stager.stage(part['plan']['values'])
        inputs = model.stager.stage(part['values'])
        out = model.encode_inputs(inputs)
        loss, probabilities = critic.losses(model, out, inputs, staged, critic.norms([part]))
        loss.backward()  # Through both encoder passes: ours (detached) and the enemy's (frozen).
        for name, p in model.weights.items():
            self.assertEqual(p.grad is not None, name.startswith('critic_'), name)
        labelled = sum(row['won'] is not None for row in self.rows)
        self.assertEqual(set(probabilities), {'weighted', 'unweighted', 'fogged'})
        self.assertEqual(len(probabilities['weighted'][0]), labelled)

    def test_the_fogged_control_ignores_the_enemy_observation(self):
        learner = EventLearner(self.policy)
        model = learner.model
        part = update(learner, self.rows)['microbatches'][0]
        inputs = model.stager.stage(part['values'])
        out = model.encode_inputs(inputs)
        results = []
        for scale in (1., 0.):
            values = dict(part['plan']['values'])
            for name in ('opponent:numeric', 'opponent:scalars', 'opponent:player_flags'):
                values[name] = (values[name][0]*scale, values[name][1])
            with torch.no_grad():
                _, probabilities = critic.losses(model, out, inputs, model.stager.stage(values), critic.norms([part]))
            results.append(probabilities)
        self.assertTrue(torch.equal(results[0]['fogged'][0], results[1]['fogged'][0]))
        self.assertFalse(torch.equal(results[0]['weighted'][0], results[1]['weighted'][0]))

    def test_ratings_and_apm_never_reach_the_critic(self):
        from generals_policy import apm_inputs, rating_inputs
        config = {**self.with_critic, 'rating_input': True}
        policy = NeuralPolicy(config, 7)
        results = []
        for own, opponent, apm in ((1200., 2400., 20.), (2600., 900., 150.)):
            rows = [{**row, 'encoded': {**row['encoded'], 'ratings': rating_inputs(own, opponent), 'apm': apm_inputs(apm)}}
                    for row in self.rows]
            learner = EventLearner(policy)
            results.append(summarize(learner.run(update(learner, rows), train=False)))
        a, b = results
        self.assertNotEqual(a['mean_nll'], b['mean_nll'])  # The policy does read them...
        for head in ('weighted', 'unweighted', 'fogged'):  # ...the critic does not.
            self.assertEqual(a['critic'][head]['all']['log_loss'], b['critic'][head]['all']['log_loss'])

    def test_an_enemy_with_nothing_left(self):
        observation = copy.deepcopy(self.observation)
        observation['privileged'][0]['own_entities'] = []
        rows = critic_rows(self.policy, observation, self.terrain)[:3]
        learner = EventLearner(self.policy)
        result = summarize(learner.run(update(learner, rows), train=False))['critic']
        self.assertEqual(result['weighted']['all']['rows'], sum(row['won'] is not None for row in rows))

    def test_rows_without_the_enemy_observation_are_refused(self):
        rows = copy.deepcopy(self.rows[:1])
        del rows[0]['encoded']['opponent_numeric']
        learner = EventLearner(self.policy)
        with self.assertRaises(ValueError):
            critic.plan(learner.model, {'values': {}}, rows)

    def test_label_order_listing_engine_rule(self):
        self.assertIs(critic.label({'listing': 2, 'rule': 3}, False, 2), True)
        self.assertIs(critic.label({'listing': None, 'rule': 3}, True, 2), True)
        self.assertIs(critic.label({'listing': None, 'rule': 3}, None, 2), False)
        self.assertIsNone(critic.label(None, None, 2))

    def test_metrics_report_by_band_and_separate_auc(self):
        rows = [{'won': i % 2 == 0, 'critic_weight': .5, 'frame': 3600*i, 'rating_gap': None, 'end_frame': 3600*20,
                 'matchup': None} for i in range(20)]
        totals = Counter()
        perfect = torch.tensor([.9 if row['won'] else .1 for row in rows])
        exact = torch.tensor([critic.remaining_label(row) for row in rows])
        critic.count(totals, rows, np.arange(20), {'weighted': (perfect, exact), 'unweighted': (torch.full((20,), .5), exact+1)})
        result = summarize(totals)['critic']
        self.assertAlmostEqual(result['weighted']['all']['auc'], 1.0)
        self.assertAlmostEqual(result['unweighted']['all']['auc'], .5)
        self.assertAlmostEqual(result['unweighted']['all']['log_loss'], np.log(2), places=6)
        self.assertAlmostEqual(result['weighted']['all']['remaining_mae_seconds'], 0, places=3)
        self.assertAlmostEqual(result['unweighted']['all']['remaining_mae_log'], 1, places=5)
        self.assertEqual(set(result['weighted']) - {'all'},
                         {'minute:00-03', 'minute:03-06', 'minute:06-10', 'minute:10-15', 'minute:15+', 'gap:unknown',
                          'matchup:unknown'})
        self.assertEqual(result['weighted']['minute:15+']['rows'], 5)

    def test_checkpoint_round_trip_keeps_critic_weights(self):
        learner = EventLearner(self.policy)
        learner.run(update(learner, self.rows), train=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'c.npz'
            learner.save(path, {'event_cursor': {}})
            loaded, _, _ = NeuralPolicy.load(path)
        for name in ('critic_weighted_trunk_w', 'critic_unweighted_out_b'):
            np.testing.assert_array_equal(loaded.parameters[name].data, learner.model.weights[name].detach().numpy())

    def test_validation_reports_both_critics(self):
        learner = EventLearner(self.policy)
        totals = learner.run(update(learner, self.rows), train=False)
        result = summarize(totals)['critic']
        labelled = sum(row['won'] is not None for row in self.rows)
        self.assertEqual(result['weighted']['all']['rows'], labelled)
        self.assertEqual(result['unweighted']['all']['rows'], labelled)
        self.assertEqual(set(result['weighted']) >= {'matchup:mirror', 'matchup:vs GLA'}, True)


if __name__ == '__main__':
    unittest.main()
