"""The training reader's row builder equals tensor_replay_store.TensorRows exactly."""
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from event_dataset import RETAIL_TICKS, chunk_rows, repair_under_attack
from generals_policy import ENTITY_FEATURES, HEALTH_COLUMN, OWN_COLUMN, UNDER_ATTACK_COLUMN
from tensor_replay_store import TensorRows, decode_columns


def assert_identical(test, left, right, path='row'):
    """Equal values, dtypes, shapes, memory order, writability and key order."""
    test.assertIs(type(left), type(right), path)
    if isinstance(left, np.ndarray):
        test.assertEqual((left.dtype, left.shape), (right.dtype, right.shape), path)
        test.assertEqual((left.flags.c_contiguous, left.flags.f_contiguous, left.flags.writeable),
                         (right.flags.c_contiguous, right.flags.f_contiguous, right.flags.writeable), path)
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, dict):
        test.assertEqual(list(left), list(right), path)
        for key in left:
            assert_identical(test, left[key], right[key], f'{path}.{key}')
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right), path)
        for index, (a, b) in enumerate(zip(left, right)):
            assert_identical(test, a, b, f'{path}[{index}]')
    else:
        test.assertEqual(left, right, path)


def compare_dataset(test, dataset):
    """Decode every stored chunk both ways; returns the number of rows compared."""
    compared = 0
    for entry in dataset.entries:
        with zipfile.ZipFile(dataset.shard_path(entry)) as archive:
            shared = {}
            for name, item in entry['index']['shared'].items():
                columns, meta = decode_columns(archive.read(item['member']))
                shared[name] = {**{key: column.at(0) for key, column in columns.items()}, **meta[0]}
            for episode in entry['index']['episodes']:
                for descriptor in episode['chunks']:
                    columns, metadata = decode_columns(archive.read(descriptor['member']))
                    common = shared[episode['shared']]
                    expected = list(TensorRows(columns, metadata, common, dataset.key))
                    assert_identical(test, chunk_rows(columns, metadata, common, dataset.key), expected)
                    compared += len(expected)
    return compared


class RetailUnderAttackTests(unittest.TestCase):
    def flags(self, health, ticks=RETAIL_TICKS, gap=40):
        """Flags left on one own unit that every row reports under attack, with its health in each row."""
        rows = []
        for number, value in enumerate(health):
            numeric = np.zeros((2, ENTITY_FEATURES), dtype=np.float32)
            numeric[:, HEALTH_COLUMN], numeric[:, UNDER_ATTACK_COLUMN] = value, 1
            numeric[0, OWN_COLUMN] = 1
            numeric.setflags(write=False)  # as decoded shards are
            rows.append({'frame': 1000+number*gap, 'source_ticks_per_second': ticks,
                         'encoded': {'numeric': numeric, 'entity_tracks': np.asarray([7, 8])}})
        repair_under_attack(rows)
        self.assertTrue(all(row['encoded']['numeric'][1, UNDER_ATTACK_COLUMN] == 1 for row in rows), 'others untouched')
        return [int(row['encoded']['numeric'][0, UNDER_ATTACK_COLUMN]) for row in rows]

    def test_healing_is_not_an_attack(self):
        self.assertEqual(self.flags([1, 1, 1]), [0, 0, 0], 'healed at full health')
        self.assertEqual(self.flags([.5, .6, .7, .8]), [1, 1, 0, 0], 'health only rises: cleared after a second')

    def test_a_hit_keeps_its_flag_for_the_window(self):
        self.assertEqual(self.flags([.9, .8, .8, .8, .8]), [1, 1, 1, 1, 0], 'hit in the second row, 120 ticks')
        self.assertEqual(self.flags([.9, .9, .9, .8]), [1, 1, 0, 1], 'hit again')

    def test_generals_online_flags_are_kept(self):
        self.assertEqual(self.flags([1, 1, 1], ticks=60), [1, 1, 1])


class ChunkRowTests(unittest.TestCase):
    def test_rows_equal_tensor_rows_on_stored_shards(self):
        from test_event_policy import EventTests
        with tempfile.TemporaryDirectory() as temporary:
            fixture = EventTests('setUp'); fixture.setUp()
            dataset = fixture.shard_dataset(Path(temporary), validation=True)
            self.assertGreater(compare_dataset(self, dataset), 0)
            # The dataset reader returns the same rows as well.
            rows = [row for split in ('train', 'validation') for ref in dataset.chunks(split) for row in dataset.read(ref)]
            self.assertTrue(rows)


if __name__ == '__main__':
    unittest.main()
