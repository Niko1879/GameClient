"""The random-army schedule of play_head_to_head.py."""
from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from generals_identity import PLAYER_FACTIONS
from play_head_to_head import MAPS, game_apm, random_army_games, random_army_summary, start_inference_servers


class ServerTests(unittest.TestCase):
    def test_a_mix_adds_a_server_only_for_a_model_b_does_not_play(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch('play_head_to_head.start_inference_server',
                                                                 side_effect=lambda args, output, models, index: index):
            files = {name: Path(folder)/name for name in ('original', 'learned', 'same')}
            for name, path in files.items():
                path.write_text('learned' if name == 'same' else name)
            args = SimpleNamespace(servers=1, b_code=None)
            start = lambda **models: start_inference_servers(args, None, {name: files[model] for name, model in models.items()})
            self.assertEqual(start(a='learned', b='original', production='original'), dict(a='a', b='b', production='b'))
            self.assertEqual(start(a='learned', b='same', production='original'), dict(pool=['a0'], production='production'))
            self.assertEqual(start(a='learned', b='same'), dict(pool=['a0']))


class RandomArmyTests(unittest.TestCase):
    def test_each_matchup_is_reversed_and_armies_are_dealt_evenly(self):
        games = random_army_games(72, PLAYER_FACTIONS, MAPS)
        self.assertEqual(len({g['name'] for g in games}), 144)
        for first, second in zip(games[::2], games[1::2]):
            self.assertEqual((first['side'], second['side']), (0, 1))
            for key in ('map', 'seed', 'matchup'):
                self.assertEqual(first[key], second[key])
            # The army of each player slot stays; the model playing it changes.
            self.assertEqual((first['a_faction'], first['b_faction']), (second['b_faction'], second['a_faction']))
        for key in ('a_faction', 'b_faction'):
            self.assertEqual(Counter(g[key] for g in games), dict.fromkeys(PLAYER_FACTIONS, 12))
        self.assertEqual(random_army_games(100, PLAYER_FACTIONS, MAPS)[:144], games)
        self.assertNotEqual(random_army_games(72, PLAYER_FACTIONS, MAPS, seed=1), games)

    def test_one_factions_armies_against_the_others(self):
        games = random_army_games(16, PLAYER_FACTIONS, MAPS, base='USA')
        self.assertEqual({PLAYER_FACTIONS[g['a_faction']][0] for g in games}, {'USA'})
        self.assertEqual({PLAYER_FACTIONS[g['b_faction']][0] for g in games}, {'China', 'GLA'})
        self.assertEqual(set(Counter(g['a_faction'] for g in games).values()), {8})
        for first, second in zip(games[::2], games[1::2]):  # The same matchup from the other player slot.
            self.assertEqual({k for k in first if first[k] != second[k]}, {'name', 'side'})

    def test_one_factions_armies_against_anothers_deal_every_pair_evenly(self):
        games = random_army_games(32, PLAYER_FACTIONS, MAPS, base='China', against='GLA')
        pairs = Counter((g['a_faction'], g['b_faction']) for g in games)
        self.assertEqual(({PLAYER_FACTIONS[a][0] for a, _ in pairs}, {PLAYER_FACTIONS[b][0] for _, b in pairs}), ({'China'}, {'GLA'}))
        self.assertEqual((len(pairs), set(pairs.values())), (16, {4}))
        for first, second in zip(games[::2], games[1::2]):
            self.assertEqual({k for k in first if first[k] != second[k]}, {'name', 'side'})

    def test_each_army_plays_at_its_factions_pace_unless_one_is_given(self):
        self.assertEqual([game_apm(f, None, True) for f in ('FactionAmericaLaserGeneral', 'FactionGLA', 'FactionChina')],
                         [75, 69, 63])
        self.assertEqual((game_apm('FactionGLA', 50, True), game_apm('FactionGLA', None, False)), (50, None))

    def test_summary_counts_matchups_and_armies(self):
        games = random_army_games(3, PLAYER_FACTIONS, MAPS)
        outcomes = ['A', 'A', 'A', 'B', 'time limit']
        summary = random_army_summary([dict(game=g, outcome=o) for g, o in zip(games, outcomes)])
        self.assertEqual(summary['matchups'], dict(A_both=1, B_both=0, other=1))
        self.assertEqual(sum(r['a'][1] for r in summary['armies'].values()), 5)
        self.assertEqual(sum(r['a'][0] for r in summary['armies'].values()), 3)
        self.assertEqual(sum(r['b'][0] for r in summary['armies'].values()), 1)


if __name__ == '__main__':
    unittest.main()
