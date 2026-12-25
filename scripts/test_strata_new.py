import unittest

from strata_new import CHINA, new_games


class NewGamesTest(unittest.TestCase):
    def test_games_with_one_strong_player_by_side(self):
        """Match: sides, lower and higher rating. The API returns a match when both ratings lie inside the limits."""
        games = {1: ('china', 1600, 1700), 2: ('china', 1200, 1500), 3: ('china', 1200, 1499), 4: ('usa-gla', 1100, 1900),
                 5: ('usa-gla', 1100, 1400), 6: ('mixed', 1300, 1550), 7: ('china', 900, 1800)}

        def request(query):
            side = 'china' if tuple(query['sides[]']) == CHINA else 'usa-gla'
            rows = [match for match, (sides, low, high) in games.items() if sides in (side, 'mixed')
                    and low >= query['min_elo'] and high <= query.get('max_elo', 9999)]
            start = query.get('cursor', 0)  # One match a page.
            return {'data': [{'match_id': m, 'replay_url': f'u{m}'} for m in rows[start:start+1]],
                    'next_cursor': start+1 if start+1 < len(rows) else None}
        china, others = new_games(request, 'a', 'b', delay=0)
        self.assertEqual(china, {'1': 'u1', '2': 'u2', '6': 'u6'})
        self.assertEqual(others, {'4': 'u4'})


if __name__ == '__main__':
    unittest.main()
