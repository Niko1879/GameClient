"""train_events.RowWeights: RL row weights from game results and the critic's snapshots (GAE, 7 Dec 2026)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from train_events import RowWeights


def weights(gae_lambda, reward=-1., values=(.6, .6, .1, .1), **extra):
    document = {'human_weight': .5, **extra, 'games': {'pgo:1': {'2': {'reward': reward, 'frames': [600, 1200, 1800, 2400],
                                                               'values': list(values)}}}}
    if gae_lambda is not None:
        document['gae_lambda'] = gae_lambda
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'w.json'
        path.write_text(json.dumps(document))
        table = RowWeights(path)
    rows = [{'match_key': 'pgo:1', 'player': 2, 'frame': f} for f in (0, 600, 1300, 1800, 2500)]
    return table(rows+[{'match_key': 'pgo:9', 'player': 2, 'frame': 0}])


class RowWeightTests(unittest.TestCase):
    def test_lambda_one_is_result_minus_value_and_the_default(self):
        v = 2*np.array([.6, .6, .1, .1])-1
        expected = [-1-0, -1-v[0], -1-v[1], -1-v[2], -1-v[3], .5]  # human/unknown rows weigh human_weight
        np.testing.assert_allclose(weights(1.), expected, rtol=1e-6)
        np.testing.assert_allclose(weights(None), expected, rtol=1e-6)

    def test_lambda_zero_blames_the_drop_where_it_happens(self):
        # The value falls 0.6 -> 0.1 between the second and third snapshots (a lost dozer): only rows in that
        # interval are blamed; later rows see no change until the end (0.1 -> loss: 2*0.1-1 = -0.8 -> -1).
        w = weights(0.)
        np.testing.assert_allclose(w[:5], [.2, 0., -1., 0., -.2], atol=1e-6)

    def test_lambda_between_spreads_backwards_geometrically(self):
        w = weights(.5)
        self.assertAlmostEqual(float(w[2]), -1.+.5*(0.+.5*-.2), places=6)
        self.assertAlmostEqual(float(w[1]), 0.+.5*float(w[2]), places=6)

    def test_awr_weights_are_positive_capped_exponentials(self):
        signed = weights(0.)
        awr = weights(0., weighting='awr', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(awr[:5], np.minimum(np.exp(signed[:5]/.25), 3.), rtol=1e-6)
        self.assertTrue((awr[:5] > 0).all())
        self.assertAlmostEqual(float(awr[5]), .5)  # human rows keep human_weight

    def test_outcome_weighs_every_row_by_the_result_alone(self):
        lost = weights(0., weighting='outcome', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(lost[:5], np.exp(-1/.25), rtol=1e-6)  # no critic: the same for every row
        won = weights(0., reward=1., weighting='outcome', awr_beta=.25, awr_max=3.)
        np.testing.assert_allclose(won[:5], 3., rtol=1e-6)
        self.assertAlmostEqual(float(won[5]), .5)

    def test_uniform_weighs_every_game_row_one(self):
        w = weights(0., weighting='uniform')
        np.testing.assert_allclose(w, [1., 1., 1., 1., 1., .5])

    def test_kl_covers_game_rows_only_and_needs_a_reference(self):
        document = {'human_weight': .5, 'kl_weight': 1., 'games': {'pgo:1': {'2': {'reward': 1., 'frames': [600],
                                                                                 'values': [.5]}}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'w.json'
            path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                RowWeights(path)
            path.write_text(json.dumps({**document, 'kl_reference': 'ckpt/u0/weights.npz'}))
            table = RowWeights(path)
        self.assertEqual(table.kl_weight, 1.)
        np.testing.assert_array_equal(table.game_rows([{'match_key': 'pgo:1'}, {'match_key': 'human:7'}, {}]),
                                      [1., 0., 0.])


class PPOTests(unittest.TestCase):
    def test_ppo_rows_are_normalised_signed_advantages_and_need_the_old_policy(self):
        with self.assertRaises(ValueError):
            weights(0., weighting='ppo')
        w = weights(0., weighting='ppo', ppo_old='ckpt/u3/weights.npz')
        signed = np.array([.2, 0., -1., 0., -.2])  # the snapshot intervals' advantages (lambda 0), one row each
        np.testing.assert_allclose(w[:5], (signed-signed.mean())/signed.std(), atol=1e-6)
        self.assertAlmostEqual(float(w[5]), .5)

    def test_surrogate_clips_and_dual_clips(self):
        import torch
        from types import SimpleNamespace
        from train_events import EventLearner
        advantage = torch.tensor([1., 1., -1., -1., -1., 7.])  # the last row is human: weight .5, game 0
        games = torch.tensor([1., 1., 1., 1., 1., 0.])
        class Weights:
            ppo_clip, ppo_dual, human = .2, 3., .5
            def __call__(self, rows): return advantage.numpy()
            def game_rows(self, rows): return games.numpy()
        stager = SimpleNamespace(stage=lambda d: {k: torch.as_tensor(v, dtype=torch.float32) for k, (v, _) in d.items()})
        stub = SimpleNamespace(torch=torch, row_weights=Weights(), model=SimpleNamespace(stager=stager))
        # log ratio per row: inside, above the clip with A > 0, inside with A < 0, below the clip with A < 0,
        # far above with A < 0 (dual clip), anything for the human row
        log_ratio = torch.log(torch.tensor([1.1, 1.5, 1.1, .5, 5., 1.]))
        logp = (torch.zeros(6)+log_ratio).requires_grad_()
        losses = torch.full((6,), 2.)
        sums = []
        loss = EventLearner.ppo_loss(stub, [None]*6, losses, {'decision': logp}, {'decision': torch.zeros(6)}, {}, sums)
        loss.sum().backward()
        ratio = log_ratio.exp()
        # d(-term)/dlogp = -A*ratio where the unclipped term is chosen, else 0
        np.testing.assert_allclose(logp.grad.numpy(), [-1.1, 0., 1.1, 0., 0., 0.], atol=1e-5)
        np.testing.assert_allclose(loss.detach().numpy()[[3, 4, 5]], [.8, 3., 1.], atol=1e-5)  # clip, dual, human NLL
        rows, clipped, drift, objective = torch.stack(sums).sum(dim=0).tolist()
        self.assertEqual((rows, clipped), (5, 3))


if __name__ == '__main__':
    unittest.main()


class ShapingTests(unittest.TestCase):
    def test_shaping_lands_in_the_interval_of_its_frame(self):
        document = {'human_weight': .5, 'gae_lambda': 0., 'games': {'pgo:1': {'2': {
            'reward': -1., 'frames': [600, 1200, 1800, 2400], 'values': [.6, .6, .1, .1],
            'shaping': [[1500, -.4], [100, .3]]}}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'w.json'
            path.write_text(json.dumps(document))
            table = RowWeights(path)
        rows = [{'match_key': 'pgo:1', 'player': 2, 'frame': f} for f in (0, 600, 1300, 1800, 2500)]
        # As test_lambda_zero_blames_the_drop_where_it_happens, plus -0.4 in [1200, 1800) and +0.3 before 600.
        np.testing.assert_allclose(table(rows), [.5, 0., -1.4, 0., -.2], atol=1e-6)

    def test_dozer_shaping_is_the_capped_potential_difference(self):
        from rl_vs_ai import dozer_shaping
        timeline = [[0, 1], [300, 2], [600, 3], [900, 1], [1200, 0], [1500, 1], [1600, 2]]
        self.assertEqual(dozer_shaping({'dozer_timeline': timeline}, .15), [[300, .3], [900, -.3], [1600, .3]])
        self.assertEqual(dozer_shaping({'dozer_timeline': timeline}, 0.), [])
        self.assertEqual(dozer_shaping({}, .15), [])
