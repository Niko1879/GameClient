"""Data-parallel ranks (train_events --world-size) compute the single-process run.

CPU gloo ranks on this host; the CUDA/NCCL path differs only in backend.
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from event_dataset import EventDataset
from event_training_batches import assemble, lane_parts, prepare_part
from generals_policy import NeuralPolicy
from train_events import EventLearner, global_lanes, launch, rank_lanes, train
from training_preparation import PreparationSpec


def settings(data, output, **changes):
    return {**dict(dataset=str(data.path), output=str(output), resume=None, device='cpu', epochs=2, max_updates=0,
                   seed=123, lr=3e-4, threads=1, lanes=6, unroll=2, part_lanes=1, pair_budget=2_000_000, cache_mib=1,
                   checkpoint_seconds=600, min_free_ram_mib=256, max_private_mib=16384, min_free_disk_gib=1,
                   early_stopping_patience=0, min_delta=0.0, validations_per_epoch=2, prefetch_batches=0,
                   reader_processes=1), **changes}


def weights(path):
    policy, optimizer, document = NeuralPolicy.load(path)
    return policy, optimizer, document['metadata']


class DistributedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_event_policy import EventTests
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        fixture = EventTests('setUp'); fixture.setUp()
        cls.data = fixture.shard_dataset(cls.root/'data', validation=True)
        # Six games for the six lanes: several full updates per epoch, with lane state carried between them.
        fixture.shard_dataset(cls.root/'six', validation=True)
        path = cls.root/'six'/'dataset.json'
        document = json.loads(path.read_text())
        game = next(entry for entry in document['entries'] if entry['split'] == 'train')
        document['entries'] += [{**game, 'match_key': f'test:copy{number}'} for number in range(5)]
        path.write_text(json.dumps(document))
        cls.six = EventDataset(path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def single(self, name, data=None, **changes):
        with redirect_stdout(io.StringIO()):
            report = train(SimpleNamespace(**settings(data or self.six, self.root/name, **changes)))
        return report, *weights(report['checkpoint'])

    def ranks(self, name, world, data=None, **changes):
        args = SimpleNamespace(**settings(data or self.six, self.root/name, **changes))
        report = launch(args, world)
        return report, *weights(report['checkpoint'])

    def assert_close_runs(self, left, right):
        (a_report, a, a_opt, _), (b_report, b, b_opt, _) = left, right
        self.assertEqual(a_report['optimizer_updates'], b_report['optimizer_updates'])
        self.assertEqual(a_opt.parameter_steps, b_opt.parameter_steps)  # Same parameters touched per update.
        for name in a.parameters:
            np.testing.assert_allclose(b.parameters[name].data, a.parameters[name].data, rtol=1e-4, atol=1e-6,
                                       err_msg=name)
        for one, other in zip(a_report['history'], b_report['history']):
            for split in ('train', 'validation'):
                for key in ('decisions', 'correct', 'commands', 'defers', 'updates', 'microbatches'):
                    if key in one[split] and not (key == 'microbatches'):
                        self.assertEqual(one[split][key], other[split][key], f'{split}.{key}')
                self.assertAlmostEqual(one[split]['mean_nll'], other[split]['mean_nll'], places=4)
        self.assertEqual(len(a_report['history']), len(b_report['history']))

    def test_two_and_three_ranks_match_one_process_on_the_same_global_batches(self):
        reference = self.single('one')
        self.assertGreater(reference[0]['optimizer_updates'], 2)
        self.assert_close_runs(reference, self.ranks('two', 2))
        # Three ranks and a reader process per rank: two of the six lanes each.
        self.assert_close_runs(reference, self.ranks('three', 3, prefetch_batches=1))

    def test_a_rank_with_an_empty_share_still_joins_the_update(self):
        # One training episode on two lanes of 11 steps: lane 1 has no episode, so rank 1's part is empty.
        self.assertEqual(len(self.data.episodes('train')), 1)
        self.assert_close_runs(self.single('one-11', self.data, lanes=2, unroll=11, epochs=1),
                               self.ranks('two-11', 2, self.data, lanes=2, unroll=11, epochs=1))

    def test_ranks_match_one_process_under_rl_with_what_is_made_held_to_an_original(self):
        path, games = self.root/'deep.json', self.root/'six'/'deep.json'
        document = json.loads((self.root/'six'/'dataset.json').read_text())
        document['config'].update(network='deep')
        games.write_text(json.dumps(document))
        data = EventDataset(games)
        for name, seed in (('original', 1), ('start', 2)):
            policy = NeuralPolicy(data.config, seed)
            policy.snapshot_rate = data.snapshot_rate
            policy.save(self.root/f'{name}.npz', None)
        original, start = (str(self.root/f'{name}.npz') for name in ('original', 'start'))
        side = {'reward': 1., 'frames': [0, 60], 'values': [.6, .9]}
        path.write_text(json.dumps(dict(human_weight=0., weighting='ppo', ppo_old=start, kl_weight=.15, kl_reference=start, production_weight=1.,
                                        production_reference=original, games={entry['match_key']: {str(player): side for player in range(8)}
                                                                              for entry in document['entries']})))
        options = dict(data=data, init=start, advantages=str(path), epochs=1)
        one, two = self.single('held-one', **options), self.ranks('held-two', 2, **options)
        self.assert_close_runs(one, two)
        sizes = [report[0]['history'][0]['train'] for report in (one, two)]
        self.assertGreater(sizes[0]['production_kl'], 0)
        self.assertEqual(sizes[0]['production_rows'], sizes[1]['production_rows'])
        for name in sizes[0]:
            if name.startswith('production_kl'):
                self.assertAlmostEqual(sizes[0][name], sizes[1][name], places=3)

    def test_ranks_match_one_process_in_a_merge_of_two_models(self):
        path, games = self.root/'merge.json', self.root/'six'/'merge.json'
        document = json.loads((self.root/'six'/'dataset.json').read_text())
        document['config'].update(network='deep')
        games.write_text(json.dumps(document))
        data = EventDataset(games)
        for name, seed in (('made', 1), ('controls', 2)):
            policy = NeuralPolicy(data.config, seed)
            policy.snapshot_rate = data.snapshot_rate
            policy.save(self.root/f'{name}.npz', None)
        made, controls = (str(self.root/f'{name}.npz') for name in ('made', 'controls'))
        path.write_text(json.dumps(dict(human_weight=0., weighting='merge', production_weight=4., production_reference=made, kl_weight=1.,
                                        kl_reference=controls, games={})))
        options = dict(data=data, init=controls, advantages=str(path), epochs=1)
        one, two = self.single('merge-one', **options), self.ranks('merge-two', 2, **options)
        self.assert_close_runs(one, two)
        for split in ('train', 'validation'):
            sizes = [report[0]['history'][0][split]['distances'] for report in (one, two)]
            self.assertGreater(sizes[0]['production_kl'], 0)
            for name, value in sizes[0].items():
                self.assertAlmostEqual(value, sizes[1][name], places=4)

    def test_ranked_resume_matches_an_uninterrupted_ranked_run(self):
        full = self.ranks('full', 2)
        partial = self.ranks('resumed', 2, max_updates=2)
        self.assertEqual(partial[0]['status'], 'update_limit')
        resumed = self.ranks('resumed', 2, resume=partial[0]['checkpoint'])
        self.assertEqual(resumed[0]['status'], 'completed')
        self.assertEqual(full[0]['optimizer_updates'], resumed[0]['optimizer_updates'])
        self.assertEqual([h['train'] for h in full[0]['history']], [h['train'] for h in resumed[0]['history']])
        for name in full[1].parameters:
            np.testing.assert_array_equal(full[1].parameters[name].data, resumed[1].parameters[name].data)
            np.testing.assert_array_equal(full[2].m[name], resumed[2].m[name])

    def test_a_run_goes_on_with_other_gpus_and_chunks(self):
        # One process, then three ranks from its checkpoint, and the other way round, with other parts and pair budgets.
        full = self.single('whole')
        self.assertGreater(full[0]['optimizer_updates'], 2)
        partial = self.single('one-then-three', max_updates=2)
        self.assert_same_end(full, self.ranks('one-then-three', 3, resume=partial[0]['checkpoint'], pair_budget=200))
        partial = self.ranks('three-then-one', 3, max_updates=2)
        self.assert_same_end(full, self.single('three-then-one', resume=partial[0]['checkpoint'], part_lanes=3))

    def assert_same_end(self, full, resumed):
        self.assertEqual(resumed[0]['status'], 'completed')
        self.assert_close_runs(full, resumed)

    def test_resume_refuses_changed_code_unless_it_is_named(self):
        partial = self.single('code-change', max_updates=1)
        path = partial[0]['checkpoint']
        policy, optimizer, metadata = weights(path)
        metadata['event_code']['torch_policy_v3.py'] = 'another version'
        policy.save(path, optimizer, metadata)
        with self.assertRaisesRegex(ValueError, r'implementation changed \(torch_policy_v3.py\)'):
            self.single('code-change', resume=path)
        with self.assertRaisesRegex(ValueError, 'implementation changed'):
            self.single('code-change', resume=path, accept_code_change=['train_events.py'])
        report = self.single('code-change', resume=path, accept_code_change=['torch_policy_v3.py'])[0]
        self.assertEqual(report['status'], 'completed')

    def test_resume_refuses_a_different_batch(self):
        partial = self.single('batch-change', max_updates=1)
        with self.assertRaisesRegex(ValueError, 'identical data, sampler'):
            self.single('batch-change', resume=partial[0]['checkpoint'], unroll=1)

    def test_a_failing_rank_stops_the_others(self):
        with self.assertRaisesRegex(RuntimeError, 'exited with code'):
            launch(SimpleNamespace(**settings(self.data, self.root/'broken', lanes=1)), 2)

    def test_nccl_ranks_match_one_gpu_strict_and_with_the_compiled_encoder(self):
        import torch
        if torch.version.hip is not None or torch.cuda.device_count() < 2:
            self.skipTest('needs two NVIDIA GPUs (the cloud instance)')
        self.assert_close_runs(self.single('gpu-one', device='cuda'), self.ranks('gpu-two', 2, device='cuda'))
        # BF16 + compile: dynamic shapes per rank, so only the trajectory is compared, loosely.
        fast = dict(device='cuda', precision='bf16', compile=True, prefetch_batches=1)
        one, two = self.single('fast-one', **fast), self.ranks('fast-two', 2, **fast)
        self.assertEqual(one[0]['optimizer_updates'], two[0]['optimizer_updates'])
        for left, right in zip(one[0]['history'], two[0]['history']):
            self.assertAlmostEqual(left['validation']['mean_nll'], right['validation']['mean_nll'], delta=.02)

    def test_shares_partition_each_update_and_scale_by_the_global_rows(self):
        spec = PreparationSpec(self.data.config, self.data.key, device_type='cpu')
        options = dict(seed=123, epoch=0, lanes=3, steps=5, part_lanes=1)

        def update(share):
            parts = [prepare_part(spec, self.data, 'train', item, 2_000_000, 1 << 20)
                     for item in lane_parts(self.data, 'train', share=share, **options) if item[0] == 0]
            return assemble(parts, options['steps'])
        whole = update(None)
        shares = [update((rank, 3)) for rank in range(3)]
        self.assertEqual([share['lanes'] for share in shares], [1, 1, 1])
        self.assertEqual({share['global_rows'] for share in shares}, {whole['rows']})
        self.assertEqual(sum(share['rows'] for share in shares), whole['rows'])
        frames = sorted(row['frame'] for share in shares for part in share['microbatches'] for row in part['rows'])
        self.assertEqual(frames, sorted(row['frame'] for part in whole['microbatches'] for row in part['rows']))
        # A rank's lanes are numbered locally; its resets are its parts' rows.
        np.testing.assert_array_equal(np.concatenate([share['resets'] for share in shares]), whole['resets'])
        # An empty share is a valid update input: it contributes nothing, but takes part.
        empty = [share for share in shares if not share['rows']]
        learner = EventLearner(NeuralPolicy(self.data.config, 5), device='cpu')
        for share in empty:
            self.assertEqual(learner.run(share, train=False, split='validation')['decisions'], 0)
        self.assertEqual(learner.run(whole, train=True)['decisions'], whole['rows'])

    def test_lane_states_gather_to_global_order_and_split_back(self):
        lanes = {'lane_h0': np.arange(12.)[:, None], 'lane_c0': -np.arange(12.)[:, None]}
        shares = [rank_lanes(lanes, 2, rank, 3) for rank in range(3)]
        np.testing.assert_array_equal(shares[1]['lane_h0'][:, 0], [2, 3, 8, 9])
        merged = global_lanes(shares, 2)
        for name in lanes:
            np.testing.assert_array_equal(merged[name], lanes[name])


if __name__ == '__main__':
    unittest.main()
