import unittest

from strata_fetch import china_rating


def row(factions, text):
    return {'factions': factions, 'text': text}


class ChinaRatingTest(unittest.TestCase):
    def test_reads_only_the_china_side(self):
        found = row(['China', 'GLA Toxin'],
                    '79 China a -2 Seasonal: 1156 → 1154 -2 Overall: 1524 → 1522 -2 VS GLA Toxin b +2 '
                    'Seasonal: 1447 → 1449 +2 Overall: 2077 → 2079 +2 [RANK] Map 1v1')
        self.assertEqual(china_rating(found), 1524)

    def test_highest_china_side_in_a_mirror(self):
        found = row(['China Infantry', 'China Nuke'],
                    '0 China Infantry a +5 Seasonal: 1 → 2 +1 Overall: 1450 → 1455 +5 VS China Nuke b -5 '
                    'Seasonal: 1 → 2 +1 Overall: 1610 → 1605 -5')
        self.assertEqual(china_rating(found), 1610)

    def test_unrated_is_none(self):
        self.assertIsNone(china_rating(row(['USA', 'China'], '26 USA a VS China b Map 1v1')))


if __name__ == '__main__':
    unittest.main()
