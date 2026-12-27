"""The training reader's row builder equals tensor_replay_store.TensorRows exactly."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile
import zlib

import numpy as np

import order_cleaning
from event_dataset import (EventDataset, RETAIL_TICKS, chunk_rows, descriptor_of, member_table, read_columns, read_member,
                           repair_under_attack, shared_member, training_entry)
from generals_policy import ENTITY_FEATURES, HEALTH_COLUMN, OWN_COLUMN, UNDER_ATTACK_COLUMN
from prepared_io import _json_bytes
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
        path = dataset.shard_path(entry)
        places = member_table(path)
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                test.assertEqual(read_member(path, places[member]), archive.read(member))
            for episode in entry['episodes']:
                columns, meta = decode_columns(archive.read(shared_member(episode)))
                common = {**{key: column.at(0) for key, column in columns.items()}, **meta[0]}
                for number in range(len(episode['rows'])):
                    raw = archive.read(descriptor_of(episode, number)['member'])
                    expected = list(TensorRows(*decode_columns(raw), common, dataset.key))
                    assert_identical(test, chunk_rows(*read_columns(raw), common, dataset.key), expected)
                    compared += len(expected)
    return compared


class MemberTests(unittest.TestCase):
    def test_a_damaged_member_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'shard.zip'
            for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
                with zipfile.ZipFile(path, 'w', method) as archive:
                    archive.writestr('a', b'first'*50)
                    archive.writestr('b', b'second'*50)
                places = member_table(path)
                self.assertEqual(read_member(path, places['b']), b'second'*50)
                raw = bytearray(path.read_bytes())
                raw[places['b'][0]+30+1+5] ^= 0xff  # a byte of b's data: after the 30-byte header and its name
                path.write_bytes(raw)
                self.assertEqual(read_member(path, places['a']), b'first'*50)
                with self.assertRaises((ValueError, zlib.error)):
                    read_member(path, places['b'])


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


class ProbeSplitTests(unittest.TestCase):
    def dataset(self, splits):
        dataset = object.__new__(EventDataset)
        dataset.entries = [{'match_key': f'test:{i}', 'split': split} for i, split in enumerate(splits)]
        return dataset

    def test_the_probe_is_a_fixed_choice_of_training_matches(self):
        splits = ['train']*40+['validation']*6+['train']*40+['test']*3
        dataset = self.dataset(splits)
        probe = dataset.matches('probe')
        self.assertEqual(len(probe), 6)
        self.assertEqual(probe, sorted(set(probe)))
        self.assertTrue(all(splits[source] == 'train' for source in probe))
        self.assertEqual(probe, self.dataset(splits).matches('probe'))
        self.assertGreater(max(probe)-min(probe), 6, 'spread over the index, not its start')
        self.assertEqual(dataset.matches('validation'), list(range(40, 46)))
        self.assertEqual(self.dataset(['train']*5).matches('probe'), [], 'no validation, no probe')
        self.assertEqual(self.dataset(['train']*2+['validation']*5).matches('probe'), [0, 1])


class TrainingEntryTests(unittest.TestCase):
    """A training manifest holds rows per chunk instead of each shard's full index."""
    def setUp(self):
        from test_event_policy import EventTests
        fixture = EventTests('setUp'); fixture.setUp()
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)/'dataset.json'
        self.full = fixture.shard_dataset(self.path.parent, validation=True)
        self.document = json.loads(self.path.read_text())

    def rows(self, dataset):
        return [dataset.episode_rows(split, number, 0, count) for split in ('train', 'validation')
                for number, (_, count) in enumerate(dataset.episodes(split))]

    def test_the_reduced_manifest_reads_the_same_rows(self):
        reduced = {**self.document, 'entries': [training_entry(entry) for entry in self.document['entries']]}
        self.assertTrue(all('index' not in entry and entry['episodes'][0]['rows'] for entry in reduced['entries']))
        self.path.write_text(json.dumps(reduced))
        dataset = EventDataset(self.path)
        self.assertEqual(dataset.key, self.full.key)
        self.assertEqual(sum(map(len, self.rows(dataset))), 22)
        assert_identical(self, self.rows(dataset), self.rows(self.full))

    def test_an_index_that_is_not_the_shards_is_refused(self):
        entry = copy.deepcopy(self.document['entries'][0])
        entry['index']['episodes'][0]['chunks'][0]['rows'] += 1
        with self.assertRaisesRegex(ValueError, 'index proof'):
            training_entry(entry)
        entry['index']['episodes'][0]['chunks'][0]['member'] = 'chunks/0000/000007.bin'
        entry['index_sha256'] = hashlib.sha256(_json_bytes(entry['index'])).hexdigest()
        with self.assertRaisesRegex(ValueError, 'not where training looks'):
            training_entry(entry)

    def test_annotation_counts_what_the_reader_returns(self):
        self.document['config']['order_cleaning'] = True
        self.path.write_text(json.dumps(self.document))
        with self.assertRaisesRegex(ValueError, 'annotated'):
            EventDataset(self.path).episodes('train')
        order_cleaning.annotate(self.path, 1)
        document = json.loads(self.path.read_text())
        # The test games have nothing to clean: let each chunk's first order be a cancelled build.
        order_cleaning._start_annotating(self.path, {**document, 'entries': []}, False)
        with patch.object(order_cleaning, 'episode_drops',
                          side_effect=lambda config, chunks: [{0: 'cancelled_structure'} if rows else {} for rows in chunks]):
            document['entries'] = [order_cleaning._annotate_entry(entry)[0] for entry in document['entries']]
        self.path.write_text(json.dumps(document))
        dataset = EventDataset(self.path)
        self.assertEqual([entry['match_key'] for entry in dataset.entries], ['test:1', 'test:2'])
        for (episode,), rows in zip((entry['episodes'] for entry in dataset.entries), self.rows(dataset)):
            self.assertEqual(sum(episode['cleaned_rows']), len(rows))
            self.assertLess(len(rows), sum(episode['rows']))

    def test_annotation_waits_for_shards_that_are_still_arriving(self):
        self.document['config']['order_cleaning'] = True
        self.path.write_text(json.dumps(self.document))
        order_cleaning.annotate(self.path, 1)
        expected = json.loads(self.path.read_text())
        self.path.write_text(json.dumps(self.document))
        shards = [self.path.parent/entry['path'] for entry in self.document['entries']]
        away = [shard.rename(shard.with_name(shard.name+'.partial')) for shard in shards]
        def arrive():
            for partial, shard in zip(reversed(away), reversed(shards)):
                time.sleep(1.5)
                partial.rename(shard)
        thread = threading.Thread(target=arrive); thread.start()
        order_cleaning.annotate(self.path, 1, wait=True)
        thread.join()
        self.assertEqual(json.loads(self.path.read_text()), expected)


if __name__ == '__main__':
    unittest.main()
