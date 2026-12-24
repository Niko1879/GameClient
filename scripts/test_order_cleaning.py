"""Repeat-order cleaning (order_cleaning.py): each rule on hand-built rows, and real changes survive."""
from __future__ import annotations

from collections import Counter
import unittest

import numpy as np

import order_cleaning
from generals_policy import EXTRA_ENTITY_FEATURES, KINDS
from unit_tasks import NUMERIC, TASKS

CONFIG = {'position_bins': 256, 'map_side': 16, 'types': ['<unknown>', 'ChinaVehicleDozer', 'ChinaTankBattleMaster'],
          'commands': ['Command_Other', order_cleaning.DISARM]}
DEST = len(TASKS)+2
SPAN = 2560.  # one click pixel = 10 world units


def pixel(world):
    return int(world/SPAN*CONFIG['position_bins'])


def row(frame, kind, selection, *, units, x=None, y=None, **target):
    """units: [(type, (x, y) world, task, destination world or None, attacking index or None, constructed, rally)]."""
    n = len(units)
    numeric, task = np.zeros((n, 23)), np.zeros((n, NUMERIC))
    relations, valid, extra = np.zeros((n, 2), dtype=np.int64), np.zeros((n, 2), dtype=bool), np.zeros((n, EXTRA_ENTITY_FEATURES))
    for i, (_, place, kind_, destination, attacking, constructed, rally) in enumerate(units):
        numeric[i, :2] = np.asarray(place)/SPAN
        numeric[i, 8] = constructed
        numeric[i, 5] = 1  # own
        task[i, TASKS.index(kind_)] = 1
        if destination is not None:
            task[i, DEST] = 1
            task[i, DEST+1:DEST+3] = np.asarray(destination)/SPAN
        if attacking is not None:
            relations[i, 0], valid[i, 0] = attacking, True
        if rally is not None:
            extra[i, 2] = 1
            extra[i, 3:5] = np.asarray(rally)/SPAN
    goal = {'kind': kind, 'selection': list(selection), **target}
    if x is not None:
        order_cleaning._set_click(CONFIG, goal, pixel(x), pixel(y))
    legal = {'verb': np.ones(len(KINDS), dtype=bool), 'cell': np.ones(256, dtype=bool), 'offset': np.ones(256, dtype=bool),
             'teacher': goal}
    encoded = {'numeric': numeric, 'task_numeric': task, 'task_relations': relations, 'task_relation_valid': valid,
               'extra_numeric': extra, 'types': np.asarray([u[0] for u in units]), 'low': np.zeros(2),
               'span': np.full(2, SPAN), '_training_legality': legal}
    return {'frame': frame, 'player': 2, 'target': goal, 'encoded': encoded}


def tank(place, task='idle', destination=None, attacking=None):
    return (2, place, task, destination, attacking, 1, None)


def clean(rows):
    counts = Counter()
    return order_cleaning.clean(rows, CONFIG, counts), counts


class MovementTests(unittest.TestCase):
    def test_a_click_near_where_the_units_go_is_dropped_however_late(self):
        first = row(0, 'move', [0], units=[tank((100, 100))], x=1000, y=1000)
        # 20 s later, still on the way to (1000, 1000): no time window.
        again = row(1200, 'move', [0], units=[tank((500, 500), 'move', (1000, 1000))], x=1030, y=1010)
        kept, counts = clean([first, again])
        self.assertEqual(kept, [first])
        self.assertEqual(counts['same_destination'], 1)

    def test_a_new_direction_or_a_first_order_is_kept(self):
        idle = row(0, 'move', [0], units=[tank((100, 100))], x=1000, y=1000)
        turn = row(60, 'move', [0], units=[tank((200, 200), 'move', (1000, 1000))], x=200, y=1500)
        attack_move = row(90, 'move', [0], units=[tank((200, 200), 'attack_move', (1000, 1000))], x=1000, y=1000)
        kept, counts = clean([idle, turn, attack_move])
        self.assertEqual(len(kept), 3)  # attack-move to the point is a different task than a move there
        self.assertFalse(counts)

    def test_a_chain_moves_the_first_click_to_the_far_point(self):
        first = row(0, 'move', [0, 1], units=[tank((100, 100)), tank((120, 100))], x=600, y=600)
        further = row(60, 'move', [0, 1], units=[tank((200, 200), 'move', (590, 600)), tank((220, 200), 'move', (610, 600))],
                      x=1400, y=1420)
        kept, counts = clean([first, further])
        self.assertEqual(kept, [first])
        self.assertEqual(counts['chain'], 1)
        self.assertEqual((first['target']['x'], first['target']['y']), (pixel(1400), pixel(1420)))
        self.assertIs(first['encoded']['_training_legality']['teacher'], first['target'])
        fine = CONFIG['position_bins']//CONFIG['map_side']
        t = first['target']
        self.assertEqual(((t['cell'] % 16)*fine+t['offset'] % fine, (t['cell']//16)*fine+t['offset']//fine), (t['x'], t['y']))

    def test_a_chain_without_its_first_order_in_the_chunk_is_kept(self):
        further = row(60, 'move', [0], units=[tank((200, 200), 'move', (600, 600))], x=1400, y=1400)
        kept, _ = clean([further])
        self.assertEqual(kept, [further])

    def test_an_illegal_far_point_keeps_both(self):
        first = row(0, 'move', [0], units=[tank((100, 100))], x=600, y=600)
        first['encoded']['_training_legality']['cell'][:] = False
        first['encoded']['_training_legality']['cell'][first['target']['cell']] = True
        further = row(60, 'move', [0], units=[tank((200, 200), 'move', (600, 600))], x=1400, y=1400)
        kept, _ = clean([first, further])
        self.assertEqual(len(kept), 2)
        self.assertEqual(first['target']['x'], pixel(600))


class OtherRuleTests(unittest.TestCase):
    def test_attacking_what_they_already_attack_is_dropped(self):
        units = [tank((0, 0), 'attack', attacking=2), tank((10, 0), 'attack', attacking=2), tank((500, 500))]
        same = row(0, 'attack', [0, 1], units=units, target=2)
        units = [tank((0, 0), 'attack', attacking=2), tank((10, 0), 'idle'), tank((500, 500))]
        partly = row(10, 'attack', [0, 1], units=units, target=2)
        kept, counts = clean([same, partly])
        self.assertEqual(kept, [partly])
        self.assertEqual(counts['same_target'], 1)

    def test_repeat_rallies_are_dropped_but_scaffold_rallies_kept(self):
        building = lambda constructed, rally: [(0, (500, 500), 'idle', None, None, constructed, rally)]
        scaffold = row(0, 'rally', [0], units=building(0, None), x=2000, y=2000)
        repeat = row(10, 'rally', [0], units=building(1, (1000, 1000)), x=1050, y=1000)
        moved = row(20, 'rally', [0], units=building(1, (1000, 1000)), x=1500, y=1000)
        kept, counts = clean([scaffold, repeat, moved])
        self.assertEqual(kept, [scaffold, moved])
        self.assertEqual(dict(counts), {'rally_repeat': 1})

    def test_unfinished_structures_lose_their_rallies_and_cancels_across_chunks(self):
        late = 10*60*30
        dozer = (1, (100, 100), 'idle', None, None, 1, None)
        site = ((pixel(1000)+.5)*10, (pixel(1000)+.5)*10)
        scaffold, barracks = (0, site, 'idle', None, None, 0, None), (0, site, 'idle', None, None, 1, None)
        place = lambda f: row(f, 'build', [0], units=[dozer, scaffold], x=1000, y=1000, template=1)
        rally = lambda f: row(f, 'rally', [1], units=[dozer, scaffold], x=2000, y=2000)
        cancel = lambda f: row(f, 'cancel_construction', [1], units=[dozer, scaffold])
        stop = lambda f, building: row(f, 'stop', [0], units=[dozer, building])

        # Rallied, then cancelled late and slowly in a later chunk: rallies, build and cancel all go.
        trick = [[place(late), rally(late+30), rally(late+60)], [stop(late+90, scaffold), cancel(late+900)]]
        drops = order_cleaning.episode_drops(CONFIG, trick)
        self.assertEqual(drops, [{0: 'cancelled_structure', 1: 'unfinished_rally', 2: 'unfinished_rally'},
                                 {1: 'cancelled_structure'}])
        counts = Counter()
        kept = [order_cleaning.clean(rows, CONFIG, counts, d) for rows, d in zip(trick, drops)]
        self.assertEqual(kept, [[], [trick[1][0]]])

        # A rally on a scaffold that completes in the next chunk stays; one destroyed (gone) does not.
        finished = [[place(late), rally(late+30)], [stop(late+900, barracks)]]
        self.assertEqual(order_cleaning.episode_drops(CONFIG, finished), [{}, {}])
        destroyed = [[place(late), rally(late+30)], [row(late+900, 'stop', [0], units=[dozer])]]
        self.assertEqual(order_cleaning.episode_drops(CONFIG, destroyed), [{1: 'unfinished_rally'}, {}])

        # Unrallied: cancelled within 2 s, or before 2:00, goes; a slow late cancel stays.
        quick = [[place(late), cancel(late+order_cleaning.CANCEL_QUICK_TICKS)]]
        early = [[place(600), cancel(900)]]
        slow = [[place(late), cancel(late+order_cleaning.CANCEL_QUICK_TICKS+1)]]
        both = {0: 'cancelled_structure', 1: 'cancelled_structure'}
        self.assertEqual(order_cleaning.episode_drops(CONFIG, quick), [both])
        self.assertEqual(order_cleaning.episode_drops(CONFIG, early), [both])
        self.assertEqual(order_cleaning.episode_drops(CONFIG, slow), [{}])

    def test_queue_then_cancel_drops_both_but_a_late_cancel_stays(self):
        building = [(0, (500, 500), 'idle', None, None, 1, None)]
        train, cancel = row(0, 'train', [0], units=building, template=3), row(60, 'cancel_production', [0], units=building, slot=0)
        later_train = row(1000, 'train', [0], units=building, template=3)
        late_cancel = row(1000+order_cleaning.QUEUE_CANCEL_TICKS+1, 'cancel_production', [0], units=building, slot=0)
        kept, counts = clean([train, cancel, later_train, late_cancel])
        self.assertEqual(kept, [later_train, late_cancel])
        self.assertEqual(counts['queue_cancel'], 2)

    def test_dozer_disarm_becomes_a_move_but_not_with_other_units(self):
        dozer = (1, (100, 100), 'idle', None, None, 1, None)
        alone = row(0, 'ability', [0], units=[dozer], x=900, y=900, command=1)
        mixed = row(100, 'ability', [0, 1], units=[dozer, tank((120, 100))], x=900, y=900, command=1)
        kept, counts = clean([alone, mixed])
        self.assertEqual(len(kept), 2)
        self.assertEqual(alone['target']['kind'], 'move')
        self.assertNotIn('command', alone['target'])
        self.assertEqual(mixed['target']['kind'], 'ability')
        self.assertEqual(counts['disarm_as_move'], 1)

    def test_duplicates_within_half_a_second_but_never_trains(self):
        units = [tank((100, 100))]
        stop, again, later = (row(f, 'stop', [0], units=units) for f in (0, 20, 20+order_cleaning.DUPLICATE_TICKS+1))
        trains = [row(f, 'train', [0], units=[(0, (500, 500), 'idle', None, None, 1, None)], template=3) for f in (40, 45)]
        kept, counts = clean([stop, again, later, *trains])
        self.assertEqual(kept, [stop, later, *trains])
        self.assertEqual(counts['duplicate'], 1)

    def test_an_order_right_after_a_science_purchase_is_kept(self):
        # 24 Dec 2026: comparing with the purchase, which has no units, raised a KeyError in annotation and live play.
        bought = {**row(0, 'science', [], units=[tank((100, 100))]), 'target': {'kind': 'science', 'science': 0}}
        for kind in ('stop', 'scatter', 'ability', 'science'):
            after = row(10, kind, [0], units=[tank((100, 100))])
            if kind == 'science':
                after['target'] = {'kind': 'science', 'science': 1}
            kept, counts = clean([bought, after])
            self.assertEqual((len(kept), sum(counts.values())), (2, 0))
            self.assertIsNone(order_cleaning.redundant(CONFIG, [bought], after))

    def test_live_guard_blocks_what_training_dropped_but_sends_a_chain(self):
        going = [tank((200, 200), 'move', (600, 600))]
        recheck = row(60, 'move', [0], units=going, x=610, y=600)
        further = row(60, 'move', [0], units=going, x=1400, y=1400)
        self.assertEqual(order_cleaning.redundant(CONFIG, [], recheck), 'same_destination')
        self.assertIsNone(order_cleaning.redundant(CONFIG, [], further))
        stop = row(0, 'stop', [0], units=[tank((100, 100))])
        self.assertEqual(order_cleaning.redundant(CONFIG, [stop], row(10, 'stop', [0], units=[tank((100, 100))])), 'duplicate')
        self.assertIsNone(order_cleaning.redundant(CONFIG, [], {'frame': 0, 'target': {'kind': 'wait'}, 'encoded': {}}))

    def test_live_dozer_moves_become_disarm(self):
        encoded = {'entities': [{'id': 7, 'type': 'ChinaVehicleDozer'}, {'id': 8, 'type': 'ChinaTankBattleMaster'}]}
        move = {'kind': 'move', 'units': [7], 'position': [1, 2, 0]}
        self.assertEqual(order_cleaning.dozer_disarm(CONFIG, encoded, move),
                         {**move, 'kind': 'ability', 'command': order_cleaning.DISARM})
        mixed = {**move, 'units': [7, 8]}
        self.assertIs(order_cleaning.dozer_disarm(CONFIG, encoded, mixed), mixed)

    def test_off_unless_the_config_asks(self):
        self.assertFalse(order_cleaning.enabled({}))
        self.assertTrue(order_cleaning.enabled({'order_cleaning': True}))


if __name__ == '__main__':
    unittest.main()
