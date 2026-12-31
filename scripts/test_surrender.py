"""surrender.py: when a side gives up."""
import unittest

from surrender import Rule, plays_on


class SurrenderTests(unittest.TestCase):
    def test_a_side_gives_up_after_a_whole_minute_without_hope(self):
        rule = Rule(2, 3)
        self.assertEqual([rule.look(t, .01) for t in range(0, 61, 10)], [None]*6+[2])
        self.assertEqual([Rule(2, 3).look(t, .5) for t in range(0, 200, 10)], [None]*20)

    def test_the_other_side_too_and_hope_starts_the_minute_again(self):
        rule = Rule(2, 3)
        chances = [.99, .99, .99, .97]+[.99]*7
        self.assertEqual([rule.look(10*i, chance) for i, chance in enumerate(chances)], [None]*10+[3])

    def test_the_share_that_plays_on_is_fixed_by_the_seed(self):
        chosen = [plays_on(seed, .25) for seed in range(4000)]
        self.assertAlmostEqual(sum(chosen)/4000, .25, delta=.03)
        self.assertEqual(chosen, [plays_on(seed, .25) for seed in range(4000)])


if __name__ == '__main__':
    unittest.main()
