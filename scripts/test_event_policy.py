"""Event timing, causal selection, portable data and numerical continuation."""
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from event_policy import EventActor
from event_schedule import native_deadline, step_ticks
from event_dataset import EventDataset
from event_store import feature_identity, write_shard
from generals_env import coast_ticks
from generals_policy import KINDS, NeuralPolicy, Unrepresentable
from nn_numpy import Tensor
from prepared_io import _write_json
from replay_events import decisions, encoded_events
from test_fixtures import RECORDING, fixture, raw_row
from train_events import EventLearner, memorised, train


class EventTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.policy = NeuralPolicy(self.config, 5)

    def test_feature_identity_invalidates_after_any_feature_source_edit(self):
        import event_store
        digest, original = event_store._digest, feature_identity(self.policy)
        for name in event_store.FEATURE_SOURCES:
            with self.subTest(source=name), patch('event_store._digest',
                    side_effect=lambda path, name=name: 'edited' if Path(path).name == name else digest(path)):
                self.assertNotEqual(feature_identity(self.policy), original)
        getsource = event_store.inspect.getsource
        for obj in event_store.FEATURE_CODE:
            def edited(item, obj=obj):
                return getsource(item)+('\n# A subsequent edit.\n' if item is obj else '')
            # A process reads the feature code once; each new process sees an edit.
            with self.subTest(code=obj.__qualname__), patch('event_store.inspect.getsource', side_effect=edited), \
                    patch('event_store._FEATURE_CODE', []):
                self.assertNotEqual(feature_identity(self.policy), original)

    def test_ui_bookkeeping_is_never_a_row_and_does_not_reset_history(self):
        rows = [raw_row(0, self.obs), raw_row(6, self.obs, ui=True),
                raw_row(30, self.obs, [{'kind': 'move', 'units': [10], 'position': [200, 300, 0]}]),
                raw_row(36, self.obs, ui=True), raw_row(60, self.obs, [{'kind': 'stop', 'units': [10]}])]
        counts = Counter()
        chosen = list(decisions(rows, self.config, counts))
        # No no-op rows (26 Nov): only the two commands.
        self.assertEqual([r['source']['frame'] for r in chosen], [30, 60])
        self.assertEqual(counts['ui_only_messages'], 2)

    def test_orders_on_one_tick_become_one_row_each_in_source_order(self):
        move = {'kind': 'move', 'units': [10], 'position': [200, 300, 0]}
        stop = {'kind': 'stop', 'units': [10]}
        rows = [raw_row(30, self.obs, [move, stop]), raw_row(60, self.obs, [stop])]
        counts = Counter()
        chosen = list(decisions(rows, self.config, counts))
        self.assertEqual([(r['source']['frame'], r['actions'][0]['kind']) for r in chosen], [(30, 'move'), (30, 'stop'), (60, 'stop')])
        self.assertEqual(counts['split_ticks'], 1)
        game = {'rows': rows, 'map': self.terrain, 'source_ticks_per_second': 60, 'player': 2, 'replay_sha256': RECORDING}
        encoded = list(encoded_events(self.policy, game, Counter()))
        self.assertEqual([r['target']['kind'] for r in encoded], ['move', 'stop', 'stop'])
        np.testing.assert_array_equal(encoded[0]['encoded']['numeric'], encoded[1]['encoded']['numeric'])

    def test_a_click_off_the_map_is_clamped_to_the_edge(self):
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 30)
        bins = self.config['position_bins']
        far = encoded['low'] + encoded['span']*np.array([1.5, -.2])
        target = self.policy.target(encoded, [{'kind': 'move', 'units': [10], 'position': [*far, 0]}])
        x, y = target['x'], target['y']
        if encoded['rotated']:
            x, y = bins-1-x, bins-1-y
        self.assertEqual((x, y), (bins-1, 0))

    def test_stop_is_for_mobile_units_only(self):
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 30)
        mask = self.policy.actor_mask(encoded, 'stop')
        mobile = self.policy.mobile_types
        self.assertTrue(all(mask[i] == (e['type'] in mobile) for i, e in enumerate(encoded['entities']) if e['own']))
        self.policy.target(encoded, [{'kind': 'stop', 'units': [10]}])
        building = next(e['id'] for e in self.obs['own_entities'] if e['type'] not in mobile)
        with self.assertRaises(Unrepresentable):
            self.policy.target(encoded, [{'kind': 'stop', 'units': [building]}])

    def test_unsupported_events_are_neither_commands_nor_no_ops(self):
        stop = [{'kind': 'stop', 'units': [10]}]
        rows = [raw_row(0, self.obs, stop), raw_row(42, self.obs, unsupported=True), raw_row(84, self.obs, stop)]
        counts = Counter()
        chosen = list(decisions(rows, self.config, counts))
        self.assertEqual([r['source']['frame'] for r in chosen], [0, 84])
        self.assertEqual(counts['excluded:unsupported'], 1)

    def test_future_command_time_changes_neither_inputs_nor_target(self):
        def convert(frame):
            # The first order's row must not depend on when the next order comes.
            rows = [raw_row(0, self.obs, [{'kind': 'stop', 'units': [10]}]), raw_row(frame, self.obs, [{'kind': 'stop', 'units': [10]}])]
            game = {'rows': rows, 'map': self.terrain, 'source_ticks_per_second': 60, 'player': 2, 'replay_sha256': RECORDING}
            return list(encoded_events(self.policy, game, Counter()))
        a, b = convert(30), convert(70)
        for name in ('scalars', 'numeric', 'extra_numeric', 'map_visibility'):
            np.testing.assert_array_equal(a[0]['encoded'][name], b[0]['encoded'][name])
        self.assertEqual(a[0]['target'], b[0]['target'])

    def test_structural_failure_does_not_commit_history(self):
        stop = [{'kind': 'stop', 'units': [10]}]
        bad = [{'kind': 'attack', 'units': [10], 'target': 123456}]
        rows = [raw_row(0, self.obs, stop), raw_row(30, self.obs, bad), raw_row(40, self.obs, stop)]
        game = {'rows': rows, 'map': self.terrain, 'source_ticks_per_second': 60, 'player': 2, 'replay_sha256': RECORDING}
        counts = Counter()
        chosen = list(encoded_events(self.policy, game, counts))
        self.assertEqual([row['frame'] for row in chosen], [0, 40])
        self.assertEqual(counts['structural_exclusions'], 1)
        expected = self.policy.encoder.encode(self.obs, self.terrain, 40)
        np.testing.assert_array_equal(chosen[1]['encoded']['scalars'], expected['scalars'])

    def test_clock_rounding_multi_actor_deadlines_and_no_early_inference(self):
        actor = EventActor(self.policy, deterministic=True)
        actor.configure_clock(30)
        actor.configure_look(1000*8/60)
        self.assertEqual(native_deadline(7, 30), 4)
        trace = ([], {'kind': 'wait'}, None, Tensor(0), Tensor(0), Tensor(0))
        with patch.object(self.policy, 'decide', return_value=trace), patch.object(
                self.policy.encoder, 'encode', wraps=self.policy.encoder.encode) as encoder:
            actor.act(self.obs, self.terrain, 0)
            self.assertEqual(step_ticks([actor], 3, 6, 30), 1)
            actor.act(self.obs, self.terrain, 3)
            self.assertEqual(encoder.call_count, 1)
            actor.act(self.obs, self.terrain, 4)
            self.assertEqual(encoder.call_count, 2)
        other = EventActor(self.policy)
        other.next_decision_frame = 5
        self.assertEqual(step_ticks([actor, other], 4, 6, 30), 1)
        first, second = min(actor.next_deadline_native, other.next_deadline_native), 4
        self.assertEqual(coast_ticks([actor, other], second), max(1, first-second))
        self.assertEqual(coast_ticks([actor], actor.next_deadline_native), 1)  # overdue: the next tick
        self.assertEqual(coast_ticks([actor], actor.next_deadline_native-5000), 600)

    def test_uncapped_events_retain_fast_commands_and_causal_history(self):
        stop = [{'kind': 'stop', 'units': [10]}]
        rows = [raw_row(0, self.obs), *[raw_row(f, self.obs, stop) for f in (1, 2, 3)],
                raw_row(6, self.obs)]
        counts = Counter()
        game = {'rows': rows, 'map': self.terrain, 'source_ticks_per_second': 60, 'player': 2, 'replay_sha256': RECORDING}
        chosen = list(encoded_events(self.policy, game, counts))
        self.assertEqual([r['frame'] for r in chosen], [1, 2, 3])
        self.assertEqual(counts['commands'], 3)
        expected = self.policy.encoder.encode(self.obs, self.terrain, 3)
        np.testing.assert_array_equal(chosen[-1]['encoded']['scalars'], expected['scalars'])

    def test_actor_conditions_on_a_rated_opponent_by_default(self):
        from generals_policy import PLAY_RATING, rating_inputs
        actor = EventActor(self.policy)
        rated = rating_inputs(PLAY_RATING, PLAY_RATING)
        # Per side (value, rated, estimated): live play conditions on two rated sides.
        self.assertEqual(rated[1::3].tolist(), [1, 1])
        self.assertEqual(rated[2::3].tolist(), [0, 0])
        np.testing.assert_array_equal(actor.ratings, rated)
        actor.configure_ratings(1500, None)
        np.testing.assert_array_equal(actor.ratings, rating_inputs(1500, None))
        actor.reset()  # run_episode resets every actor at game start
        np.testing.assert_array_equal(actor.ratings, rating_inputs(1500, None))
        actor.configure_ratings()
        np.testing.assert_array_equal(actor.ratings, rated)
        actor.reset()
        np.testing.assert_array_equal(actor.ratings, rated)
        trace = ([], {'kind': 'wait'}, None, Tensor(0), Tensor(0), Tensor(0))
        # The rating input is off by default (config rating_input): the model then plays unrated.
        with patch.object(self.policy, 'decide', return_value=trace) as decide:
            actor.act(self.obs, self.terrain, 0)
        self.assertFalse(decide.call_args[0][0]['ratings'].any())
        actor.reset()
        with patch.object(self.policy, 'decide', return_value=trace) as decide, \
                patch.dict(self.policy.config, rating_input=True):
            actor.act(self.obs, self.terrain, 0)
        np.testing.assert_array_equal(decide.call_args[0][0]['ratings'], rated)
        # A model trained with GENERALS_RATING_INPUT=1 has no config key; its loader flags the policy instead.
        actor.reset()
        with patch.object(self.policy, 'decide', return_value=trace) as decide, \
                patch.object(self.policy, 'rating_input', True, create=True):
            actor.act(self.obs, self.terrain, 0)
        np.testing.assert_array_equal(decide.call_args[0][0]['ratings'], rated)

    def test_the_model_buys_sciences_it_can_afford(self):
        science = self.policy.config['sciences'][0]
        obs = copy.deepcopy(self.obs)
        obs['player'].update(sciences=[], purchasable_sciences=[science])
        encoded = self.policy.encoder.encode(obs, self.terrain, 0)
        teacher = self.policy.target(encoded, [{'kind': 'science', 'science': science}])
        self.assertEqual(teacher, {'kind': 'science', 'science': self.policy.science_index[science]})
        mask = self.policy.live_mask(encoded)
        rows = self.policy.actions[:, 0] == KINDS.index('science')
        self.assertEqual([self.policy.config['sciences'][i] for i in self.policy.actions[mask & rows][:, 1]], [science])
        actions, trace, *_ = self.policy.decide(encoded, teacher=teacher)
        self.assertEqual((actions, trace['kind']), ([{'kind': 'science', 'science': science}], 'science'))
        # Nothing to buy: the action is masked and a purchase is unrepresentable.
        obs['player'].update(purchasable_sciences=[])
        encoded = self.policy.encoder.encode(obs, self.terrain, 0)
        self.assertFalse((self.policy.live_mask(encoded) & rows).any())
        with self.assertRaises(Unrepresentable):
            self.policy.target(encoded, [{'kind': 'science', 'science': science}])

    def test_actor_looks_at_its_interval_after_acceptance_or_rejection(self):
        for look, gap in ((3, 6), (12, 12)):  # At most ten orders a second, however often it looks.
            for accepted in (False, True):
                with self.subTest(look=look, accepted=accepted):
                    actor = EventActor(self.policy)
                    actor.configure_look(1000*look/60)
                    trace = ([{'kind': 'stop', 'units': [10]}], {'kind': 'stop'}, None, Tensor(0), Tensor(0), Tensor(0))
                    with patch.object(self.policy, 'decide', return_value=trace) as decide:
                        actor.act(self.obs, self.terrain, 0)
                        actor.feedback([{'accepted': accepted}])
                        self.assertEqual(actor.next_deadline_native, gap)
                        actor.act(self.obs, self.terrain, gap-1)
                        self.assertEqual(decide.call_count, 1)
                        actor.act(self.obs, self.terrain, gap)
                        self.assertEqual(decide.call_count, 2)

    def test_looks_back_off_while_waiting_and_start_again_at_an_order(self):
        actor = EventActor(self.policy)
        actor.configure_look(200, longest=1000)
        values = None, Tensor(0), Tensor(0), Tensor(0)
        order, wait = ([{'kind': 'stop', 'units': [10]}], {'kind': 'stop'}, *values), ([], {'kind': 'wait'}, *values)
        with patch.object(self.policy, 'decide', side_effect=[order, order, wait, wait, wait, wait, order, wait]):
            gaps = []
            for _ in range(8):
                frame = actor.next_decision_frame
                actor.act(self.obs, self.terrain, frame)
                gaps.append(actor.next_decision_frame-frame)
        self.assertEqual(gaps, [12, 12, 24, 48, 60, 60, 12, 24])
        for bad in (dict(longest=100), dict(longest=1100)):
            with self.assertRaises(ValueError):
                actor.configure_look(200, **bad)

    def test_action_delay_sleeps_to_the_drawn_order_and_keeps_the_pace(self):
        def decide(encoded, memory=None, *, snapshots, **_):
            acts = snapshots > 1
            return ([{'kind': 'stop', 'units': [10]}] if acts else [], {'kind': 'stop' if acts else 'wait', 'pace': pace},
                    None, Tensor(0), Tensor(0), Tensor(0))
        for pace, cap, steadiness in ((0., 1000, 1), (0., 6000, 1), (-1., 500, 1), (0., 1000, 4), (-1., 500, 16)):
            with self.subTest(pace=pace, cap=cap, steadiness=steadiness):
                actor = EventActor(self.policy, seed=4)
                actor.configure_apm(60)
                actor.configure_delay(cap, steadiness)
                orders, gaps, frame = [], [], 0
                with patch.object(self.policy, 'decide', side_effect=decide), \
                        patch.object(actor, '_encode', return_value={'apm': actor.apm}), patch.object(actor, '_decided'):
                    for _ in range(6000):
                        if actor.act(self.obs, self.terrain, frame):
                            orders.append(frame)
                        self.assertEqual(actor.act(self.obs, self.terrain, frame+5), [])  # asleep
                        gaps.append(actor.next_decision_frame-frame)
                        frame = actor.next_decision_frame
                if steadiness == 1:
                    self.assertEqual(min(gaps), 15)
                self.assertEqual(max(gaps), cap*60//1000)
                # Gamma: its spread is the mean over the root of the shape, also across the looks without an order.
                between = np.diff(orders)
                self.assertAlmostEqual(between.std()/between.mean()*steadiness**.5, 1, delta=.15)
                # Orders a second: 60 APM x exp(pace) (a hair less: never two within 250 ms), whatever the cap.
                self.assertAlmostEqual(len(orders)/(frame/60)/np.exp(pace), 1, delta=.06)
        for bad in (200, 6100):
            with self.assertRaises(ValueError):
                actor.configure_delay(bad)

    def test_lag_brings_every_order_late_and_moves_no_look(self):
        def play(lag):
            values = None, Tensor(0), Tensor(0), Tensor(0)
            count = iter(range(1000))
            def decide(encoded, memory=None, *, snapshots, **_):
                if snapshots > 1:
                    return [{'kind': 'stop', 'units': [next(count)]}], {'kind': 'stop', 'pace': 1.5}, *values
                return [], {'kind': 'wait', 'pace': 1.5}, *values
            actor = EventActor(self.policy, seed=4)
            actor.configure_apm(60)
            actor.configure_delay(1000)
            actor.configure_lag(lag)
            looks, got, frame = [], [], 0
            with patch.object(self.policy, 'decide', side_effect=decide), \
                    patch.object(actor, '_encode', return_value={'apm': actor.apm}), patch.object(actor, '_decided'):
                while frame < 6000:
                    before = actor.last_look
                    got += [(frame, a['units'][0]) for a in actor.act(self.obs, self.terrain, frame)]
                    if actor.last_look != before:
                        looks.append(frame)
                    frame = actor.next_deadline_native
            return looks, got
        looks, orders = play(0)
        self.assertGreater(len(orders), 100)
        for lag in (100, 500):  # 500 ms: up to two orders on the way at once
            late_looks, late = play(lag)
            ticks = lag*60//1000
            self.assertEqual(late_looks, looks)
            self.assertEqual(late, [(f+ticks, i) for f, i in orders if f+ticks < 6000])
        with self.assertRaises(ValueError):
            EventActor(self.policy).configure_lag(2001)

    def test_action_delay_draws_from_the_delay_heads_odds(self):
        from network_alphastar import delay_edges
        edges, bins = delay_edges(32), (12, 20)
        odds = [0.]*32
        odds[bins[0]], odds[bins[1]] = .75, .25
        bias = .3
        def decide(encoded, memory=None, *, snapshots, **_):
            acts = snapshots > 1
            trace = {'kind': 'stop' if acts else 'wait', 'pace': -.5+bias}
            if acts:
                trace.update(delay_odds=list(odds), delay_scale=np.exp(-.5))
            return [{'kind': 'stop', 'units': [10]}] if acts else [], trace, None, Tensor(0), Tensor(0), Tensor(0)
        actor = EventActor(self.policy, seed=4)
        actor.configure_apm(30)
        actor.configure_delay(1000)
        orders, frame = [], 0
        with patch.object(self.policy, 'decide', side_effect=decide), \
                patch.object(actor, '_encode', return_value={'apm': actor.apm}), patch.object(actor, '_decided'):
            for _ in range(4000):
                if actor.act(self.obs, self.terrain, frame):
                    orders.append(frame)
                frame = actor.next_decision_frame
        # RL's record: one draw for every order, at its frame, with the odds of its bin.
        self.assertEqual([row[0] for row in actor.delays], orders)
        self.assertEqual({tuple(row[1:]) for row in actor.delays}, {(bins[0], .75), (bins[1], .25)})
        # Every wait is one of the two bins, at 0.5 orders/s x exp(bias), over looks at the 1 s cap too.
        waits = np.diff(orders)[1:]/60*.5*np.exp(bias)
        short = waits < edges[15]
        self.assertAlmostEqual(short.mean(), .75, delta=.03)
        slack = 1.5/60*.5*np.exp(bias)
        floor = .25*.5*np.exp(bias)
        for chosen, bin_ in ((waits[short], bins[0]), (waits[~short], bins[1])):
            self.assertGreaterEqual(chosen.min(), edges[bin_-1]-slack)
            self.assertLessEqual(chosen.max(), max(edges[bin_], floor)+slack)

    def test_event_queues_are_uncapped_and_follow_engine_availability(self):
        producer = self.obs['own_entities'][1]
        producer['production_queue'] = [{'unit_type': 'ChinaVehicleDozer', 'progress': 0,
                                         'remaining_quantity': 4}]
        producer['trainable_templates'] = ['ChinaVehicleDozer']
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        self.assertTrue(self.policy.actor_mask(encoded, 'train')[encoded['ids'][20]])
        self.policy.target(encoded, [{'kind': 'train', 'producer': 20, 'template': 'ChinaVehicleDozer'}])
        # Genuine availability still applies when the game says training is unavailable.
        producer['trainable_templates'] = []
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        self.assertFalse(self.policy.actor_mask(encoded, 'train')[encoded['ids'][20]])

    def shard_dataset(self, root, *, validation=False):
        rows = [raw_row(0, self.obs)]
        rows += [raw_row(f, self.obs, [{'kind': 'stop', 'units': [10]}]) for f in range(30, 331, 30)]
        game = {'rows': rows, 'map': self.terrain, 'source_ticks_per_second': 60, 'player': 2, 'replay_sha256': RECORDING}
        shard = root/'shards/a.zip'
        result = write_shard(shard, [game], self.policy, {'match_key': 'test:1', 'path': 'absent-export'})
        document = {'kind': 'generals_event_dataset', 'schema': 1, 'config': self.config,
                    'entries': [{**result, 'path': 'shards/a.zip', 'match_key': 'test:1', 'split': 'train'}]}
        if validation:
            heldout = write_shard(root/'shards/b.zip', [game], self.policy, {'match_key': 'test:2'})
            document['entries'].append({**heldout, 'path': 'shards/b.zip', 'match_key': 'test:2', 'split': 'validation'})
        _write_json(root/'dataset.json', document)
        return EventDataset(root/'dataset.json')

    def test_players_below_the_rating_floor_are_not_supervised(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(list(self.shard_dataset(root).chunks('train')))
            document = json.loads((root/'dataset.json').read_text())
            document['entries'][0]['excluded_players'] = ['2']
            _write_json(root/'dataset.json', document)
            self.assertEqual(list(EventDataset(root/'dataset.json').chunks('train')), [])

    def test_portable_columns_cursor_and_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = self.shard_dataset(root/'original')
            shutil.copytree(root/'original', root/'portable')
            shutil.rmtree(root/'original')
            data = EventDataset(root/'portable/dataset.json')
            all_batches = list(data.batches('train', seed=3, epoch=0, batch_size=3))
            resumed = list(data.batches('train', seed=3, epoch=0, batch_size=3, cursor=all_batches[0][1]))
            expected = [[r['frame'] for r in batch] for batch, _ in all_batches[1:]]
            self.assertEqual([[r['frame'] for r in batch] for batch, _ in resumed], expected)
            from contextlib import closing
            from event_training_batches import batches as prefetched
            with closing(prefetched(data, 'train', seed=3, epoch=0, batch_size=3,
                                   cursor=all_batches[0][1])) as stream:
                self.assertEqual([[r['frame'] for r in batch] for batch, _ in stream], expected)
            self.assertEqual(sum(len(batch) for batch, _ in all_batches), 11)  # Commands only (no no-op rows).
            rows = all_batches[0][0]
            learner = EventLearner(self.policy)
            learner.batch(rows, train=True)
            path = root/'portable/shards/a.zip'
            with path.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaises(ValueError):
                list(data.batches('train', seed=3, epoch=0))

    def test_reduced_precisions_need_cuda_and_take_finite_updates(self):
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        rows = [{'encoded': encoded, 'target': self.policy.target(encoded, [{'kind': 'stop', 'units': [10]}])}]
        for precision in ('tf32', 'bf16', 'fp16'):
            with self.subTest(precision=precision):
                with self.assertRaises(ValueError):
                    EventLearner(NeuralPolicy(self.config, 5), precision=precision)
                if os.environ.get('TEST_TORCH_DEVICE') != 'cuda':
                    continue
                learner = EventLearner(NeuralPolicy(self.config, 5), device='cuda', precision=precision)
                totals = learner.batch(rows, train=True)
                self.assertTrue(np.isfinite(totals['loss_sum']))
                self.assertEqual(totals['updates'], 1)

    def test_optimizer_checkpoint_continuation_is_exact(self):
        encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        rows = [{'encoded': encoded, 'target': self.policy.target(encoded, [])}]
        left = EventLearner(NeuralPolicy(self.config, 5), device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        right = EventLearner(NeuralPolicy(self.config, 5), device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        left.batch(rows, train=True); right.batch(rows, train=True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'checkpoint.npz'
            right.save(path, {'cursor': [0, 1]})
            policy, optimizer, document = NeuralPolicy.load(path)
            right = EventLearner(policy, optimizer, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
            right.restore_rng(document['metadata'])
            # New command heads receive their first gradient after resuming.
            command = [{'encoded': encoded, 'target': self.policy.target(encoded,
                       [{'kind': 'stop', 'units': [10]}])}]
            left.batch(command, train=True); right.batch(command, train=True)
            for name in left.model.weights:
                np.testing.assert_array_equal(left.model.weights[name].detach().cpu().numpy(),
                                              right.model.weights[name].detach().cpu().numpy())
                a, b = left.optimizer.state.get(left.model.weights[name]), right.optimizer.state.get(right.model.weights[name])
                if a:
                    self.assertEqual(a['step'].item(), b['step'].item())
                    np.testing.assert_array_equal(a['exp_avg'].cpu().numpy(), b['exp_avg'].cpu().numpy())

    def test_model_width_does_not_invalidate_features(self):
        # Only data-shaping entries (event_store.DATA_CONFIG) change the key: widths, the live no-op rate and the
        # network do not; a test model's 'widths', a target grid or the clock do.
        config = copy.deepcopy(self.config); config['map_hidden'] = 2*config['map_hidden']
        config['snapshot_rate'] = .25; config['variant_l2'] = .5; config['network'] = 'memoryfree'
        self.assertEqual(feature_identity(self.policy), feature_identity(NeuralPolicy(config, parameters=False)))
        wider = copy.deepcopy(self.config); wider['widths'] = {**wider['widths'], 'core': 2*wider['widths']['core']}
        self.assertNotEqual(feature_identity(self.policy), feature_identity(NeuralPolicy(wider, parameters=False)))
        for key, value in (('angle_bins', 2*self.config['angle_bins']), ('event_observation_ms', 50)):
            changed = {**copy.deepcopy(self.config), key: value}
            self.assertNotEqual(feature_identity(self.policy), feature_identity(NeuralPolicy(changed, parameters=False)), key)

    def test_low_memory_preflight_prevents_dataset_and_model_allocation(self):
        resources = {'free_disk_bytes': 100*1024**3, 'available_ram_bytes': 3*1024**3}
        with tempfile.TemporaryDirectory() as temporary, patch('train_events.snapshot', return_value=resources), \
                patch('train_events.EventDataset') as dataset:
            args = SimpleNamespace(output=temporary, min_free_ram_mib=4096, max_private_mib=8192)
            with self.assertRaisesRegex(RuntimeError, 'resource reserve'):
                train(args)
            dataset.assert_not_called()

    def test_training_loop_resume_matches_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch('train_events.within_budget', return_value=True):
            root = Path(temporary)
            data = self.shard_dataset(root/'data')
            settings = dict(dataset=str(data.path), resume=None, device='cpu', epochs=1, max_updates=0,
                seed=123, lr=3e-4, threads=1, lanes=1, unroll=3, part_lanes=1, pair_budget=2_000_000,
                cache_mib=1, checkpoint_seconds=600, min_free_ram_mib=4096, max_private_mib=8192)
            full = train(SimpleNamespace(**settings, output=str(root/'full')))
            stop_file = root/'stop.json'
            stop_file.write_text('{}')
            stopped = train(SimpleNamespace(**settings, output=str(root/'stopped'), stop_file=str(stop_file)))
            self.assertEqual(stopped['status'], 'interrupted')
            self.assertEqual(stopped['optimizer_updates'], 0)
            self.assertEqual(stopped['cursor'], {'epoch':0, 'position':0, 'validations':0})
            stop_file.unlink()
            continued = train(SimpleNamespace(**{**settings, 'resume': stopped['checkpoint']},
                output=str(root/'stopped'), stop_file=str(stop_file)))
            self.assertEqual(continued['history'][0]['train'], full['history'][0]['train'])
            partial = train(SimpleNamespace(**{**settings, 'max_updates': 2}, output=str(root/'resumed')))
            self.assertEqual(partial['status'], 'update_limit')
            # A setting that only changes the speed may differ, as on another machine; any other may not.
            with self.assertRaisesRegex(ValueError, 'identical data, sampler'):
                train(SimpleNamespace(**{**settings, 'unroll': 2, 'resume': partial['checkpoint']}, output=str(root/'resumed')))
            resumed = train(SimpleNamespace(**{**settings, 'cache_mib': 2, 'resume': partial['checkpoint']},
                                            output=str(root/'resumed')))
            self.assertEqual(resumed['status'], 'completed')
            self.assertEqual(full['history'][0]['train'], resumed['history'][0]['train'])
            self.assertEqual(full['optimizer_updates'], resumed['optimizer_updates'])
            a, a_opt, _ = NeuralPolicy.load(full['checkpoint'])
            b, b_opt, _ = NeuralPolicy.load(resumed['checkpoint'])
            self.assertEqual(a_opt.parameter_steps, b_opt.parameter_steps)
            for name in a.parameters:
                np.testing.assert_array_equal(a.parameters[name].data, b.parameters[name].data)
                np.testing.assert_array_equal(a_opt.m[name], b_opt.m[name])
                np.testing.assert_array_equal(a_opt.v[name], b_opt.v[name])

    def test_outliers_name_their_match_and_split_the_loss_by_head(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch('train_events.within_budget', return_value=True), patch('train_events.OUTLIER_NLL', -1.0):
            root = Path(temporary)
            data = self.shard_dataset(root/'data')
            result = train(SimpleNamespace(dataset=str(data.path), resume=None, device='cpu', epochs=1, max_updates=0,
                seed=123, lr=3e-4, threads=1, lanes=2, unroll=3, part_lanes=1, pair_budget=2_000_000,
                cache_mib=1, checkpoint_seconds=600, min_free_ram_mib=4096, max_private_mib=8192,
                output=str(root/'run')))
            records = [json.loads(line) for line in (root/'run'/'outliers.jsonl').read_text().splitlines()]
            history = result['history'][0]
            self.assertEqual(len(records), history['train']['decisions']+history['validation'].get('decisions', 0))
            self.assertEqual(history['train']['outliers'], history['train']['decisions'])
            keys = {entry['match_key'] for entry in data.entries}
            for record in records:
                self.assertIn(record['match_key'], keys)
                self.assertIn(record['split'], ('train', 'validation'))
                self.assertIsNotNone(record['player'])
                self.assertAlmostEqual(sum(record['terms'].values()), record['nll'], places=4)
                self.assertIn('kind', record['target'])

    def test_the_probe_scores_training_matches_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch('train_events.within_budget', return_value=True):
            root = Path(temporary)
            data = self.shard_dataset(root/'data', validation=True)
            settings = dict(dataset=str(data.path), resume=None, device='cpu', epochs=2, max_updates=0,
                seed=123, lr=3e-4, threads=1, lanes=2, unroll=3, part_lanes=1, pair_budget=2_000_000,
                cache_mib=1, checkpoint_seconds=600, min_free_ram_mib=4096, max_private_mib=8192)
            plain = train(SimpleNamespace(**settings, output=str(root/'plain')))
            probed = train(SimpleNamespace(**settings, probe=True, output=str(root/'probed')))
            self.assertEqual(len(probed['history']), 2)
            for before, after in zip(plain['history'], probed['history']):
                self.assertEqual((before['train'], before['validation']), (after['train'], after['validation']))
                self.assertNotIn('probe', before)
                # Both matches of the fixture are the same game: scored alike, they leave nothing memorised.
                self.assertEqual(after['probe']['decisions'], after['validation']['decisions'])
                self.assertEqual(after['memorised'], {'all': 0, 'China': 0})
            one, _, _ = NeuralPolicy.load(plain['checkpoint'])
            two, _, _ = NeuralPolicy.load(probed['checkpoint'])
            for name in one.parameters:
                np.testing.assert_array_equal(one.parameters[name].data, two.parameters[name].data)

    def test_memorised_compares_the_losses_by_base_faction(self):
        def summary(mean, **generals):
            return {'mean_nll': mean, 'by_general': {name.replace('_', ' '): {'decisions': n, 'mean_nll': loss}
                                                     for name, (n, loss) in generals.items()}}
        held = summary(8.6, China_Tank=(100, 8.), China_vanilla=(300, 9.), GLA_Toxin=(100, 8.))
        met = summary(8.5, China_Tank=(200, 8.), China_vanilla=(200, 9.), America_Laser=(50, 7.))
        # China: (100 x 8 + 300 x 9)/400 against (200 x 8 + 200 x 9)/400; the other two have no counterpart.
        self.assertEqual(memorised(held, met), {'all': .1, 'China': .25})

    def test_init_starts_from_checkpoint_weights_with_a_fresh_optimizer(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch('train_events.within_budget', return_value=True):
            root = Path(temporary)
            data = self.shard_dataset(root/'data')
            settings = dict(dataset=str(data.path), resume=None, device='cpu', epochs=1, max_updates=0,
                seed=123, lr=3e-4, threads=1, lanes=2, unroll=3, part_lanes=1, pair_budget=2_000_000,
                cache_mib=1, checkpoint_seconds=600, min_free_ram_mib=4096, max_private_mib=8192)
            base = train(SimpleNamespace(**settings, output=str(root/'base')))
            tuned = train(SimpleNamespace(**{**settings, 'lr': 1e-4, 'max_updates': 1, 'init': base['checkpoint'],
                                             'select_on': '1400+'}, output=str(root/'tuned')))
            start, start_opt, document = NeuralPolicy.load(root/'tuned'/'initial.npz')
            trained, _, _ = NeuralPolicy.load(base['checkpoint'])
            self.assertEqual(start_opt.step_count, 0)
            self.assertIn('init_sha256', document['metadata']['event_settings'])
            for name in trained.parameters:
                np.testing.assert_array_equal(start.parameters[name].data, trained.parameters[name].data)
            self.assertEqual(tuned['optimizer_updates'], 1)
            # --validate-only scores the --init weights once, with no update; by_general splits the score.
            held = self.shard_dataset(root/'held', validation=True)
            scored = train(SimpleNamespace(**{**settings, 'dataset': str(held.path), 'init': base['checkpoint'], 'validate_only': True,
                                              'select_on': 'all'}, output=str(root/'scored')))
            self.assertEqual((scored['status'], scored['optimizer_updates'], len(scored['history'])), ('validated', 0, 1))
            validation = scored['history'][0]['validation']
            self.assertGreater(validation['decisions'], 0)
            self.assertEqual(sum(g['decisions'] for g in validation['by_general'].values()), validation['decisions'])
            self.assertEqual(list(validation['by_general']), ['China vanilla'])
            with self.assertRaises(ValueError):
                train(SimpleNamespace(**{**settings, 'dataset': str(held.path), 'validate_only': True}, output=str(root/'noinit')))
            # Resuming a fine-tune needs the same --init.
            with self.assertRaises(ValueError):
                train(SimpleNamespace(**{**settings, 'lr': 1e-4, 'select_on': '1400+',
                                         'resume': tuned['checkpoint']}, output=str(root/'tuned')))
            document = json.loads(Path(data.path).read_text())
            document['config'] = {**document['config'], 'widths': {**document['config']['widths'], 'core': 32}}
            wider = Path(data.path).with_name('wider.json')
            wider.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                train(SimpleNamespace(**{**settings, 'dataset': str(wider), 'init': base['checkpoint']},
                                      output=str(root/'wider')))


class MicrobatchTests(unittest.TestCase):
    def test_microbatches_cover_each_row_once_within_pair_budget(self):
        from training_preparation import MICROBATCH_ROWS, microbatches
        sizes = np.random.default_rng(3).integers(1, 60, 200)
        rows = [{'id': str(i), 'encoded': {'numeric': np.zeros((int(size), 1))}} for i, size in enumerate(sizes)]
        rows.append({'id': 'large', 'encoded': {'numeric': np.zeros((120, 1))}})
        groups = list(microbatches(rows, 4000))
        self.assertEqual(sorted(r['id'] for g in groups for r in g), sorted(r['id'] for r in rows))
        for group in groups:
            largest = max(len(r['encoded']['numeric']) for r in group)
            self.assertTrue(len(group) == 1 or len(group)*largest*largest <= 4000)
        self.assertEqual([len(g) for g in groups if any(r['id'] == 'large' for r in g)], [1])
        self.assertEqual(list(microbatches(rows[:1], 4000)), [rows[:1]])
        # Small observations under a generous budget: rows are capped, not only pairs (v11 big OOM, 17 Nov).
        small = [{'id': str(i), 'encoded': {'numeric': np.zeros((20, 1))}} for i in range(512)]
        groups = list(microbatches(small, 8_000_000))
        self.assertEqual(sum(map(len, groups)), 512)
        self.assertLessEqual(max(map(len, groups)), MICROBATCH_ROWS)


if __name__ == '__main__':
    unittest.main()
