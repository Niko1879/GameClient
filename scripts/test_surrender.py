"""surrender.py: when a side gives up."""
import unittest
from unittest import mock

from surrender import Referee, Rule, plays_on


class SurrenderTests(unittest.TestCase):
    def test_a_side_gives_up_after_a_whole_minute_without_hope(self):
        rule = Rule(2, 3)
        self.assertEqual([rule.look(t, .001) for t in range(0, 61, 10)], [None]*6+[2])
        self.assertEqual([Rule(2, 3).look(t, .5) for t in range(0, 200, 10)], [None]*20)

    def test_the_other_side_too_and_hope_starts_the_minute_again(self):
        rule = Rule(2, 3)
        chances = [.999, .999, .999, .99]+[.999]*7
        self.assertEqual([rule.look(10*i, chance) for i, chance in enumerate(chances)], [None]*10+[3])

    def test_the_game_stops_or_only_notes_it_and_keeps_what_it_was_worth(self):
        for play_on in (False, True):
            referee = Referee.__new__(Referee)
            referee.players, referee.opponent, referee.rate, referee.play_on = lambda: (3, 2), 1, 60, play_on
            referee.homes, referee.due, referee.series, referee.verdict = {}, 0, [], None
            referee.ask, referee.encoder, referee.reference = lambda rows: [.999, .97, .95, .93, .9], None, None
            with mock.patch('critic.encode_pair', return_value=[1, 2]), mock.patch('critic.stage_rows'), \
                    mock.patch('generals_policy.initial_home', return_value=(0, 0)):
                ends = [referee(dict(frame=frame, observations={'2': {}, '3': {}}), None) for frame in range(0, 9000, 300)]
            self.assertEqual([end for end in ends if end], [] if play_on else ['surrendered'])
            self.assertEqual(referee.result()['surrender'], dict(player=2, frame=3600, us=3, timed=[.97, .95, .93, .9]))

    def test_the_share_that_plays_on_is_fixed_by_the_seed(self):
        chosen = [plays_on(seed, .25) for seed in range(4000)]
        self.assertAlmostEqual(sum(chosen)/4000, .25, delta=.03)
        self.assertEqual(chosen, [plays_on(seed, .25) for seed in range(4000)])


if __name__ == '__main__':
    unittest.main()
