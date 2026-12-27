"""Which games watch_head_to_head.py lists, and under what names."""
import unittest

from watch_head_to_head import army, choose, title


def game(a, b, outcome, name='r000-a0'):
    return dict(game=dict(a_faction=a, b_faction=b, map='[RANK] Vendetta ZH v1', name=name), outcome=outcome, minutes=8.4)


TANK, AIR, USA = 'FactionChinaTankGeneral', 'FactionAmericaAirForceGeneral', 'FactionAmerica'


class WatchTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual([army(f) for f in (TANK, AIR, USA, 'FactionChina', 'FactionGLA', 'FactionGLAToxinGeneral')],
                         ['Tank', 'AirForce', 'USA', 'China', 'GLA', 'Toxin'])
        self.assertEqual(title(game(AIR, TANK, 'B')), 'Tank beat AirForce 08m Vendetta r000-a0')
        self.assertEqual(title(game(AIR, TANK, 'time limit')), 'AirForce vs Tank 08m Vendetta r000-a0')

    def test_choice(self):
        games = [game(AIR, TANK, 'B'), game(TANK, AIR, 'B'), game(USA, TANK, 'time limit'), game(AIR, AIR, 'A')]
        self.assertEqual(choose(games), games)
        self.assertEqual(choose(games, 'airforce', result='lost'), [games[0], games[3]])
        self.assertEqual(choose(games, 'AirForce', 'Tank', 'won'), [games[1]])
        self.assertEqual(choose(games, 'USA'), [games[2]])


if __name__ == '__main__':
    unittest.main()
