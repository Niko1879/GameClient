"""critic_tallies.py: what the critic is told about money."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import critic_tallies as ct


def entity(number, template, built=-1.):
    return dict(id=number, type=template, owner=2, construction_percent=built)


def seen(cash, *entities):
    return dict(player=dict(cash=cash), own_entities=list(entities))


HUMVEE, DOZER, CENTER = entity(1, 'SupW_AmericaVehicleHumvee'), entity(2, 'AmericaVehicleDozer'), entity(3, 'AmericaSupplyCenter')


class TalliesTests(unittest.TestCase):
    def test_prices_know_the_generals_and_the_technicals(self):
        self.assertEqual([ct.price(name) for name in ('SupW_AmericaVehicleHumvee', 'AmericaVehicleHumvee', 'Chem_GLAVehicleTechnicalChassisTwo',
                                                      'AmericaInfantryPilot', 'NoSuchThing')], [850, 700, 500, 0, 0])

    def test_losses_and_earnings_in_all_and_in_the_last_minute(self):
        tally = ct.Tally()
        first = dict(zip(ct.NAMES, tally.add(0, seen(5000, HUMVEE, DOZER, CENTER, entity(4, 'AmericaBarracks', 40.)), 0)))
        self.assertEqual((first['army'], first['buildings'], first['gatherers'], first['cash'], first['lost']), (850, 2000, 1000, 5000, 0))
        lost = dict(zip(ct.NAMES, tally.add(1200, seen(100, CENTER), 900)))
        self.assertEqual((lost['army'], lost['lost'], lost['lost_last_minute'], lost['earned_last_minute']), (0, 850, 850, 900))
        later = dict(zip(ct.NAMES, tally.add(5000, seen(100, CENTER), 1000)))
        self.assertEqual((later['lost'], later['lost_last_minute'], later['earned'], later['earned_last_minute']), (850, 0, 1000, 0))

    def test_a_game_written_and_read(self):
        with tempfile.TemporaryDirectory() as folder:
            game = Path(folder)/'a.jsonl.gz'
            with gzip.open(game, 'wt', encoding='utf-8') as stream:
                stream.write('{"record":"map"}\n')
                for frame, player in ((0, 2), (0, 3), (120, 2), (120, 3)):
                    stream.write('{"record":"sample",'+json.dumps(dict(frame=frame, player_index=player, money_earned=frame*10,
                                                                      observation={**seen(1000*player, HUMVEE), 'known_nonowned_entities': []}),
                                                                 separators=(',', ':'))[1:]+'\n')
            ct.write(game)
            rows = ct.read(game)
            self.assertEqual({player: sorted(frames) for player, frames in rows.items()}, {2: [0, 120], 3: [0, 120]})
            self.assertAlmostEqual(float(rows[3][120][ct.NAMES.index('cash')]), float(np.log(4)), places=5)
            self.assertFalse(list(Path(folder).glob('*.part')))


if __name__ == '__main__':
    unittest.main()
