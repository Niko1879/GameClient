"""rl_generation: advantages under the time decay, and an update's files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import rl_generation
from rl_generation import TICKS_A_MINUTE, credit
from train_events import RowWeights


class CreditTests(unittest.TestCase):
    def test_a_critic_that_knows_the_result_leaves_no_credit(self):
        frames, last, decay = np.arange(0, 7200, 120), 7200, .02
        for won in (0, 1):
            shares = .5+(won-.5)*np.exp(-decay*(last-frames)/TICKS_A_MINUTE)
            np.testing.assert_allclose(credit(shares, frames, last, won, decay, .95), 0, atol=1e-9)

    def test_lambda_one_is_the_discounted_result_minus_the_value(self):
        frames, shares = np.array([0, 3600, 7200]), np.array([.5, .6, .9])
        got = credit(shares, frames, 10800, 1, .02, 1.)
        np.testing.assert_allclose(got, np.exp(-.02*np.array([3, 2, 1]))-(2*shares-1), atol=1e-12)

    def test_sitting_on_a_won_game_costs_and_finishing_it_pays(self):
        # Nothing changes for 10 minutes while the critic says as much as before: every moment is blamed a little.
        frames = np.arange(0, 36000, 120)
        idle = credit(np.full(len(frames), .95), frames, 36000, None, .02, .95)
        self.assertTrue((idle[:-1] < 0).all())
        self.assertAlmostEqual(idle[-1], 0)  # a time limit: the last score stands
        self.assertAlmostEqual(float(credit([.95], [0], 120, 1, 0., .95)[0]), .1)

    def test_both_sides_mirror(self):
        rng = np.random.default_rng(1)
        shares, frames = rng.random(50), np.arange(50)*120
        np.testing.assert_allclose(credit(shares, frames, 6000, 1, .02, .95), -credit(1-shares, frames, 6000, 0, .02, .95))


class EntriesTests(unittest.TestCase):
    def test_an_older_opponents_side_is_not_trained_on(self):
        with tempfile.TemporaryDirectory() as folder:
            run, save = Path(folder), lambda path, value: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(value)))
            save(run/'meta.json', dict(apm=60, faction_apm=False, rating=2000, opponent_rating=2000))
            games = [dict(name=name, side=1, self_play=True, own='FactionGLA', faction='FactionChina', **more)
                     for name, more in (('past', {'opponent': 'abc'}), ('self', {}))]
            save(run/'results.json', [dict(game=game) for game in games])
            for game in games:
                at = run/'games'/game['name']
                save(at/'summary.json', dict(controlled_players=[2, 3]))
                save(at/'post.json', dict(ai_player=2, manifest=f"x/{game['name']}.json", match_key=game['name']))
                save(at/'delays.json', {'2': [[1, 1, .5]], '3': [[2, 1, .5]]})
                save(run/'shards'/f"{game['name']}.json", dict(entries=[dict(match_key=game['name'])]))
            identity = mock.Mock(player_identity=lambda army: [army])
            past, own = (entry for _, entry, _ in rl_generation.entries_of(run, identity))
            self.assertEqual((set(past['drawn_waits']), past['excluded_players']), ({'3'}, ['2']))
            self.assertEqual(set(own['drawn_waits']), {'2', '3'})
            self.assertNotIn('excluded_players', own)


class PackTests(unittest.TestCase):
    def test_both_sides_get_their_own_credit_and_held_out_games_none(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            critic, frames = root/'critic', np.arange(0, 7200, 120)
            critic.mkdir()
            rng, games, arrays = np.random.default_rng(2), [], {}
            for n in range(60):
                kind = 'ai' if n < 20 else 'self' if n < 40 else 'past'
                key = f'{kind}-0~g{n}'
                games.append(dict(key=key, fold=0, kind=kind, us=2, them=3, won=[1, 0, None][n % 3]))
                arrays.update({f'timed:{key}': rng.random((len(frames), 4)), f'frames:{key}': frames, f'last:{key}': 7200})
            (critic/'games.json').write_text(json.dumps(dict(games=games)))
            np.savez(critic/'values0.npz', **arrays)

            def entries(run, identity, names):
                return [(dict(game=dict(name=name)), dict(match_key=f'{run.name}:{name}', path=f'{name}.zip', drawn_waits={
                    player: [] for player in (('2',) if run.name != 'self-0' else ('2', '3'))}), None) for name in sorted(names)]
            (root/'header.json').write_text(json.dumps(dict(entries=[1], kind='k', order_cleaning='old')))
            with mock.patch.object(rl_generation, 'entries_of', entries), mock.patch('generals_policy.NeuralPolicy'), \
                    mock.patch('policy_checkpoints.read_document', return_value=dict(config={})), \
                    mock.patch('event_dataset.EventDataset') as opened:
                report = rl_generation.pack(root/'out', [root/'ai-0', root/'self-0', root/'past-0'], critic, .02, .95, dict(
                    policy='p', header=root/'header.json', weights=dict(human_weight=0., weighting='ppo', ppo_old='old')), held_out=.2)
            opened.assert_called_once_with(root/'out'/'dataset.json')  # Packing opens it as training will.
            data, weights = (json.loads((root/'out'/name).read_text()) for name in ('dataset.json', 'weights.json'))
            self.assertNotIn('order_cleaning', data)
            split = {entry['match_key']: entry['split'] for entry in data['entries']}
            self.assertEqual(set(weights['games']), {key for key, value in split.items() if value == 'train'})
            self.assertGreater(report['validation'], 0)
            self.assertEqual((report['games'], report['self_play'], report['against_past']), (60, 20, 20))
            self.assertTrue(all(set(weights['games'][key]) == {'2'} for key in weights['games'] if key.startswith('past')))
            key = next(key for key in weights['games'] if key.startswith('self'))
            mine, theirs = (weights['games'][key][player]['advantages'] for player in '23')
            np.testing.assert_allclose(mine, -np.asarray(theirs))
            raw = arrays[f"timed:{key.replace(':', '~')}"][:, 2]
            game, = (g for g in games if g['key'] == key.replace(':', '~'))
            np.testing.assert_allclose(mine, credit(raw, frames, 7200, game['won'], .02, .95), atol=1e-5)
            # And the trainer reads them: each row the credit of the snapshot it follows, normalised over all of them.
            table = RowWeights(root/'out'/'weights.json')
            every = np.concatenate([side['advantages'] for sides in weights['games'].values() for side in sides.values()])
            rows = [dict(match_key=key, player=3, frame=frame) for frame in (0, 119, 120, 9999)]
            np.testing.assert_allclose(table(rows), (np.asarray(theirs)[[0, 0, 1, -1]]-every.mean())/every.std(), rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
