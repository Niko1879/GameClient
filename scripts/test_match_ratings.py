import json
import tempfile
import unittest
from pathlib import Path

import match_ratings


def lines(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')


class MatchRatingsTests(unittest.TestCase):
    def test_every_source_is_joined_and_experts_are_marked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            estimate = dict(raw_estimate=None, collection='vanilla-china', name_rating=None, split='train',
                            archive=None, clean=True)
            lines(root/'est.jsonl', [
                dict(estimate, match_key='pgo:1', player_index=2, name='a', faction='China', rating=1800,
                     style_estimate=1700, estimate=1700, identity='go:a'),
                dict(estimate, match_key='pgo:1', player_index=3, name='b', faction='China', rating=None,
                     style_estimate=1400, estimate=1400, identity='go:b')])
            lines(root/'metrics.jsonl', [
                dict(match_key='pgo:2', archive=None, path='replays/strata-1500/x/m.rep', players=[
                    dict(player_index=2, rating=dict(overall=2100)), dict(player_index=3, rating=None)]),
                dict(match_key='pgo:1', archive=None, path='replays/vanilla-china/x/m.rep', players=[
                    dict(player_index=2, rating=dict(overall=9999))]),
                dict(match_key='game:s', archive='special', path='replays/special/dl/Expert/g.rep', players=[]),
                dict(match_key='pgo:bad', error='unreadable')])
            lines(root/'special.jsonl', [
                dict(match_key='game:s', player_index=2, name='Ex^', faction='China', style_estimate=2600),
                dict(match_key='game:s', player_index=3, name='other', faction='China', style_estimate=1450),
                dict(match_key='pgo:1', player_index=2, name='a', faction='China', style_estimate=1000)])
            (root/'accounts.csv').write_text('folder,recorded_as,use_rating\nExpert,Ex^ (12); ex (3),2150\n',
                                             encoding='utf-8')
            ratings, experts = match_ratings.player_ratings(root/'est.jsonl', root/'metrics.jsonl',
                                                            root/'special.jsonl', root/'accounts.csv')
        self.assertEqual(ratings['pgo:1'], {'2': {'rating': 1800, 'estimated': False},
                                            '3': {'rating': 1400, 'estimated': True}})  # estimates file wins
        self.assertEqual(ratings['pgo:2'], {'2': {'rating': 2100, 'estimated': False}})  # late GO, ladder only
        self.assertEqual(ratings['game:s'], {'2': {'rating': 2150.0, 'estimated': False},
                                             '3': {'rating': 1450, 'estimated': True}})
        self.assertEqual(experts, {('game:s', '2')})


if __name__ == '__main__':
    unittest.main()
