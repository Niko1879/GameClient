"""The game lists of play_vs_hard_ai.py."""
from collections import Counter
import unittest

from play_vs_hard_ai import FACTIONS, RANKED_MAPS, ROOMY_MAPS, matchup_games, newest, our_player, tally


class MatchupTests(unittest.TestCase):
    def test_the_even_deal_never_changes(self):
        import hashlib, json
        deal = json.dumps(matchup_games(3, 3, True), sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(deal).hexdigest()[:16], '7e88b0c042216af7')  # A run goes on from its list after a restart.

    def test_short_ram_stops_the_game_that_has_played_least(self):
        self.assertEqual(newest({0: ('a', None, None, None, 50.), 7: ('b', None, None, None, 90.), 3: ('c', None, None, None, 70.)}), 7)

    def test_every_matchup_equally_often_from_both_starts(self):
        games = matchup_games(4)
        self.assertEqual(set(Counter((g['own'], g['faction']) for g in games).values()), {4})
        self.assertEqual(len({(g['own'], g['faction']) for g in games}), len(FACTIONS)**2)
        self.assertEqual(set(Counter((g['own'], g['faction'], g['side']) for g in games).values()), {2})
        maps = Counter(g['map'] for g in games)
        self.assertEqual(set(maps), set(ROOMY_MAPS))
        self.assertLessEqual(max(maps.values())-min(maps.values()), 1)
        for field in ('name', 'seed', 'match_id'):
            self.assertEqual(len({g[field] for g in games}), len(games))

    def test_a_prefix_is_balanced_and_more_rounds_only_add(self):
        games = matchup_games(2)
        self.assertEqual(matchup_games(4)[:len(games)], games)
        self.assertNotEqual(matchup_games(2, seed=1), games)
        for start in range(0, len(games), 12):
            block = games[start:start+12]
            self.assertEqual(len({g['own'] for g in block}), 12)
            self.assertEqual(len({g['faction'] for g in block}), 12)

    def test_self_play_has_games_of_its_own_on_every_ranked_map(self):
        ours, against = matchup_games(4, self_play=True), matchup_games(4)
        self.assertEqual({g['map'] for g in ours}, set(RANKED_MAPS))
        self.assertEqual(set(Counter((g['own'], g['faction']) for g in ours).values()), {4})
        for field in ('seed', 'match_id'):
            self.assertFalse({g[field] for g in ours} & {g[field] for g in against})
        # The 'own' army sits on the learning side's slot; against the script AI ours is the only controlled player.
        self.assertEqual(our_player({'side': 1, 'self_play': True}, {'controlled_players': [2, 3]}), 3)
        self.assertEqual(our_player({'side': 1}, {'controlled_players': [3]}), 3)

    def test_games_against_an_older_checkpoint_are_their_own(self):
        past, others = matchup_games(2, 1, True, 'abc'), matchup_games(2, 1, True)+matchup_games(2, 1)
        self.assertEqual({g['opponent'] for g in past}, {'abc'})
        self.assertTrue(all(g['self_play'] for g in past))
        self.assertFalse(any('opponent' in g for g in others))
        for field in ('seed', 'match_id'):
            self.assertFalse({g[field] for g in past} & {g[field] for g in others})

    def test_tally_counts_our_army_too(self):
        games = matchup_games(1)[:2]
        results = {g['name']: dict(game=g, verdict=v) for g, v in zip(games, ('win', 'loss'))}
        self.assertEqual(tally(results)['by_own'], {games[0]['own'][7:]: 'w', games[1]['own'][7:]: 'l'})


if __name__ == '__main__':
    unittest.main()
