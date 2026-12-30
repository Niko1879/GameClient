import gzip
import json
import tempfile
import unittest
from pathlib import Path

from critic_crossfit import by_group, prepare


class CrossfitTest(unittest.TestCase):
    def run_folder(self, root, name, self_play):
        run, results = Path(root)/name, []
        (run/'critic').mkdir(parents=True)
        for i in range(12):
            game = dict(name=f'g{i}', own='FactionChina', faction='FactionGLA', side=i % 2,
                        **({'self_play': True} if self_play else {}))
            outcome = ('win', 'loss', 'time limit')[i % 3]
            results.append(dict(game=game, outcome=outcome, minutes=10.))
            folder = run/'games'/game['name']
            folder.mkdir(parents=True)
            players = [2, 3] if self_play else [2+i % 2]
            (folder/'summary.json').write_text(json.dumps(dict(controlled_players=players, rewards={'2': 0, '3': 0})))
            with gzip.open(run/'critic'/f'g{i}.jsonl.gz', 'wt') as stream:
                stream.write('{}\n')
        (run/'results.json').write_text(json.dumps(results))
        return run

    def test_folds_never_train_on_their_own_games(self):
        with tempfile.TemporaryDirectory() as root:
            runs = [self.run_folder(root, 'ai-0', False), self.run_folder(root, 'self-0', True)]
            games = {g['key']: g for g in prepare(Path(root)/'out', runs, 3)}
            self.assertEqual(len(games), 24)  # the same names in two runs stay apart
            seen = []
            for fold in range(3):
                rows = [json.loads(line) for line in (Path(root)/'out'/f'fold{fold}.jsonl').read_text().splitlines()]
                seen += [row['match_key'] for row in rows]
                for row in rows:
                    game = games[row['match_key']]
                    self.assertNotEqual(game['fold'], fold)
                    self.assertIsNotNone(game['won'])
                    # Against the AI: our side; self-play: either side.
                    self.assertEqual(row.get('ours'), game['us'] if game['kind'] == 'ai' else None)
                    self.assertEqual(game['us'], 2+int(row['match_key'].split('g')[-1]) % 2)
                    self.assertEqual(row['won'][str(game['us'])], game['won'])
                    self.assertEqual(sum(row['won'].values()), 1)
            decided = [key for key, game in games.items() if game['won'] is not None]
            self.assertEqual(sorted(seen), sorted(decided*2))  # each decided game trains the two other critics

    def test_who_plays_each_side_and_older_runs_only_train(self):
        with tempfile.TemporaryDirectory() as root:
            old = self.run_folder(root, 'self-0', True)
            runs = [self.run_folder(root, 'ai-1', False), self.run_folder(root, 'self-1', True)]
            games = {g['key']: g for g in prepare(Path(root)/'out', runs, 3, [old])}
            self.assertEqual({key.split('~')[0] for key in games}, {'ai-1', 'self-1'})
            for key, game in games.items():
                self.assertEqual(game['who'], {str(game['us']): 1, str(game['them']): 4 if game['kind'] == 'ai' else 1})
            for fold in range(3):
                rows = [json.loads(line) for line in (Path(root)/'out'/f'fold{fold}.jsonl').read_text().splitlines()]
                older = [row for row in rows if row['match_key'].startswith('self-0~')]
                self.assertEqual(len(older), 8)  # every decided one, in every fold
                self.assertEqual({who for row in older for who in row['who'].values()}, {2})

    def test_groups_leave_time_limits_out(self):
        games = [dict(won=1, kind='ai', own='A', enemy='B'), dict(won=None, kind='ai', own='A', enemy='B')]
        groups = by_group({0: ([0, 20000], 20000, [.5, .9]), 1: ([0], 0, [.1])}, games)
        self.assertEqual(groups['kind ai']['games'], 1)
        self.assertEqual(groups['ai: as A']['first_minutes'], .5)


if __name__ == '__main__':
    unittest.main()
