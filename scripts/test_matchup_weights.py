"""Weighted matchups: smoothed odds, weights that favour open games and our losing sides, and the rounds dealt from them."""
import collections
import random
import unittest

import matchup_weights as mw
from play_vs_hard_ai import FACTIONS, matchup_games

USA, CHINA, GLA = (next(f for f in FACTIONS if mw.side(f) == s) for s in ('USA', 'China', 'GLA'))


class MatchupWeightsTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        self.games = [(a, b, rng.random() < (.3 if mw.side(a) == 'USA' and mw.side(b) == 'GLA' else .5), 1.)
                      for _ in range(30) for a in FACTIONS for b in FACTIONS if not (mw.side(a) == 'GLA' and mw.side(b) == 'USA')]
        self.odds = mw.matchup_odds(self.games, FACTIONS)

    def test_odds_are_antisymmetric_and_find_the_lagging_side(self):
        self.assertAlmostEqual(self.odds[USA, GLA], -self.odds[GLA, USA])
        self.assertEqual(self.odds[USA, USA], 0)
        mean = sum(self.odds[a, b] for a in FACTIONS for b in FACTIONS if (mw.side(a), mw.side(b)) == ('USA', 'GLA'))/16
        self.assertAlmostEqual(mean, -.85, delta=.25)

    def test_weights_average_one_within_bounds_and_lean_to_the_side_that_loses_to_an_older_model(self):
        for gap, both in ((.5, True), (.58, False), (.8, False)):
            found = mw.weights(self.odds, gap, both)
            self.assertAlmostEqual(sum(found.values())/144, 1, places=6)
            self.assertTrue(all(mw.LOW-1e-9 <= w <= mw.HIGH+1e-9 for w in found.values()))
            if not both:
                self.assertGreater(found[USA, GLA], found[GLA, USA])
            else:
                self.assertAlmostEqual(found[USA, GLA], found[GLA, USA])
                self.assertLess(found[USA, USA], found[USA, CHINA])

    def test_dealt_rounds_follow_the_weights_after_an_even_first_one_and_only_grow(self):
        found = mw.weights(self.odds, .8)
        names = {f'{a} v {b}': w for (a, b), w in found.items()}
        games = matchup_games(9, 4, True, 'abc', names)
        self.assertEqual(len(games), 9*144)
        self.assertEqual(games[:5*144], matchup_games(5, 4, True, 'abc', names))
        self.assertEqual(games[:144], matchup_games(1, 4, True, 'abc'))
        self.assertEqual(len({g['name'] for g in games}), len(games))
        self.assertEqual(len({g['match_id'] for g in games}), len(games))
        count = collections.Counter((g['own'], g['faction']) for g in games)
        for pair, w in found.items():
            self.assertAlmostEqual(count[pair], 1+8*w, delta=1.01)

    def test_human_odds_move_games_to_what_we_play_worse_than_people(self):
        names = {v: k for k, v in mw.PEOPLE.items()}
        rows = {f'{names[a[7:]]} v {names[b[7:]]}': [1000, 300, 700] if (mw.side(a), mw.side(b)) == ('USA', 'GLA') else
                [1000, 700, 300] if (mw.side(a), mw.side(b)) == ('GLA', 'USA') else [1000, 500, 500]
                for i, a in enumerate(FACTIONS) for b in FACTIONS[i:]}
        human = mw.human_odds(rows)
        self.assertEqual(len(human), 144)
        self.assertAlmostEqual(human[USA, GLA], -human[GLA, USA])
        same = mw.weights(human, .6, human=human)  # As good as people everywhere: only how open the game is counts.
        self.assertAlmostEqual(same[USA, USA], same[CHINA, CHINA])
        worse = mw.weights({**human, (USA, CHINA): human[USA, CHINA]-1, (CHINA, USA): human[CHINA, USA]+1}, .6, human=human)
        self.assertGreater(worse[USA, CHINA], same[USA, CHINA])
        self.assertLess(worse[CHINA, USA], same[CHINA, USA])

    def test_even_rate_counts_every_matchup_the_same(self):
        rate, error = mw.even_rate([(USA, GLA, False)]*30+[(GLA, USA, True)]*10)
        self.assertEqual(rate, .5)
        self.assertGreater(error, 0)


if __name__ == '__main__':
    unittest.main()
