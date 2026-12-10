import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

from binary_replay import BLOCK, MAGIC, Frame, ObjectView, DeferredObservation, load_block, materialize, records, trim_export
from replay_training import audit
from test_replay_training import fixture


def write_fixture(path, rows):
    """Independent test encoder; production bytes are written by the engine."""
    strings, schemas = [], []
    with Path(path).open('wb') as stream:
        stream.write(MAGIC)
        for row in rows:
            before_strings, before_schemas = len(strings), len(schemas)
            tags, values = [], []
            def intern(text):
                if text not in strings:
                    strings.append(text)
                return strings.index(text)
            def encode(value, index):
                tag, bits = 0, 0
                if value is None:
                    pass
                elif isinstance(value, bool):
                    tag = 2 if value else 1
                elif isinstance(value, int):
                    tag, bits = (3 if value < 0 else 4), value & ((1 << 64)-1)
                elif isinstance(value, float):
                    tag, bits = 5, struct.unpack('<Q', struct.pack('<d', value))[0]
                elif isinstance(value, str):
                    tag, bits = 6, intern(value)
                else:
                    children = list(value.values()) if isinstance(value, dict) else value
                    layout = [intern(key) for key in value] if isinstance(value, dict) else None
                    if layout is not None and layout not in schemas:
                        schemas.append(layout)
                    tag = 8 if layout is not None else 7
                    first = len(tags)
                    bits = first | ((schemas.index(layout) if layout is not None else len(value)) << 32)
                    tags.extend([0]*len(children)); values.extend([0]*len(children))
                    for offset, child in enumerate(children):
                        encode(child, first+offset)
                tags[index], values[index] = tag, bits
            if 'observation' in row:
                tags.append(0); values.append(0)
                encode(row['observation'], 0)
            envelope = dict(record={k:v for k,v in row.items() if k != 'observation'},
                strings=strings[before_strings:], schemas=schemas[before_schemas:])
            metadata = json.dumps(envelope, ensure_ascii=False).encode()
            raw = bytes(tags)+struct.pack('<'+'Q'*len(values), *values)
            body = zlib.compress(raw, 1) if raw else b''
            flags = int(len(body) < len(raw))
            if not flags:
                body = raw
            stream.write(BLOCK.pack(b'BLK1',len(metadata),len(tags),len(raw),len(body),
                zlib.crc32(raw,zlib.crc32(metadata)),flags))
            stream.write(metadata); stream.write(body)


class BinaryReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)/'test.training.bin'

    def test_complete_record_roundtrip_and_audit(self):
        rows = fixture()
        write_fixture(self.path, rows)
        self.assertEqual(list(records(self.path)), rows)
        reference = self.path.with_suffix('.jsonl')
        reference.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        for level in ('integrity', 'full'):
            self.assertEqual(audit(self.path, level=level), audit(reference, level=level))

    def test_lazy_ids_do_not_decode_unrequested_task_data(self):
        rows = fixture()
        entity = rows[2]['observation']['known_nonowned_entities'][0]
        entity['unrequested'] = dict(large=list(range(10000)))
        write_fixture(self.path, rows)
        sample = list(records(self.path,lazy=True))[2]
        self.assertIsInstance(sample['observation'], ObjectView)
        calls = []
        original = Frame.value
        def decode(frame,node):
            calls.append(node)
            return original(frame,node)
        with patch.object(Frame,'value',decode):
            self.assertEqual([e['id'] for e in sample['observation']['known_nonowned_entities']],[10])
        self.assertEqual(len(calls),1)
        self.assertEqual(materialize(sample['observation']),rows[2]['observation'])

    def test_shared_schemas_optional_fields_strings_and_exact_numbers(self):
        rows = fixture()
        extra = dict(none=None, yes=True, no=False, signed=-(1 << 63), unsigned=(1 << 64)-1,
                     negative_zero=-0.0, precise=1.2345678901234567, text='你好 / café',
                     empty_list=[], empty_dict={}, mixed=[1,2.5,None,dict(value='repeat')])
        rows[2]['observation']['extra'] = extra
        rows[3]['observation']['different'] = dict(text='repeat', position=[1.0,2.0,3.0])
        write_fixture(self.path,rows)
        actual=list(records(self.path))
        self.assertEqual(actual,rows)
        self.assertEqual(struct.pack('<d',actual[2]['observation']['extra']['negative_zero']),struct.pack('<d',-0.0))

    def test_vector_ids_and_types_equal_materialized_values(self):
        rows=fixture()
        entity=copy.deepcopy(rows[2]['observation']['known_nonowned_entities'][0])
        entity['type']='ChinaTank'; entity['visible']=False;entity['id']=20
        rows[2]['observation']['known_nonowned_entities'][0]['type']='ChinaDozer'
        rows[2]['observation']['known_nonowned_entities'].append(entity)
        write_fixture(self.path,rows)
        sample=list(records(self.path,lazy=True))[2]
        table=sample['observation']['known_nonowned_entities']
        with patch.object(Frame,'value',side_effect=AssertionError('ID/type lookup decoded an entity')):
            self.assertEqual(table.ids(),{10,20})
            self.assertEqual(table.ids(visible_only=True),{10})
            self.assertEqual(table.field_values('type'),['ChinaDozer','ChinaTank'])

    def test_changed_hidden_sighting_and_missing_build_result_rejected(self):
        rows=fixture()
        rows[3]['observation']['known_nonowned_entities'][0]['position'][0]+=1
        write_fixture(self.path,rows)
        with self.assertRaisesRegex(ValueError,'Hidden sighting changed'):
            audit(self.path,level='full')
        rows=fixture()
        rows[2]['actions'].append(dict(name='MSG_DOZER_CONSTRUCT',arguments=[]))
        write_fixture(self.path,rows)
        with self.assertRaisesRegex(ValueError,'Missing engine construction outcome'):
            audit(self.path)

    def test_player_filter_applies_dictionary_updates_from_other_players(self):
        rows=fixture()
        other=copy.deepcopy(rows[2]); other['player_index']=2
        other['observation']['unique']={'other_player_only':'new string'}
        rows.insert(2,other)
        rows[3]['observation']['shared']={'other_player_only':'new string'}
        write_fixture(self.path,rows)
        actual=list(records(self.path,player=3))
        self.assertEqual(actual,[row for row in rows if row.get('record')!='sample' or row['player_index']==3])

    def test_live_stream_decodes_only_wanted_players_lazily_and_equal(self):
        from binary_replay import LiveObservation, LiveObservationStream
        rows=[row for row in fixture() if row.get('record')=='sample'][:1]  # one state: one sample per player
        other=copy.deepcopy(rows[0]); other['player_index']=2
        other['observation']['unique']={'other_player_only':'new string'}
        rows.insert(0,other)
        rows[1]['observation']['shared']={'other_player_only':'new string'}
        write_fixture(self.path,rows)
        data=self.path.read_bytes()
        eager=LiveObservationStream().read(data)
        lazy=LiveObservationStream().read(data,{rows[1]['player_index']})
        self.assertEqual(sorted(lazy),[rows[1]['player_index']])
        observation=lazy[rows[1]['player_index']]
        self.assertIsInstance(observation,LiveObservation)
        self.assertIsNone(observation.plain)
        self.assertEqual(observation.view['shared'],{'other_player_only':'new string'})
        self.assertIsNone(observation.plain)  # a field through the view builds nothing
        self.assertEqual(dict(observation),eager[rows[1]['player_index']])

    def test_all_float_slots_checked_including_untouched_fields(self):
        rows=fixture()
        rows[2]['observation']['unused']={'value':float('inf')}
        write_fixture(self.path,rows)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            list(records(self.path,lazy=True,check_finite=True))

    def test_verified_views_defer_bodies_but_full_audit_never_does(self):
        rows=fixture();write_fixture(self.path,rows)
        with patch('binary_replay.load_block',wraps=load_block) as loading:
            result=list(records(self.path,lazy=True,validated=True))
            self.assertIsInstance(result[2]['observation'],DeferredObservation)
            self.assertFalse(any(call.args[2] for call in loading.call_args_list))
            self.assertEqual(materialize(result[2]['observation']),rows[2]['observation'])
            self.assertEqual(sum(bool(call.args[2]) for call in loading.call_args_list),1)
        rows[3]['observation']['unused']=float('inf');write_fixture(self.path,rows)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            list(records(self.path,lazy=True,validated=True,check_finite=True))

    def test_bulk_numeric_arrays_preserve_types_and_float_bits(self):
        rows=fixture()
        rows[2]['observation']['columns']=dict(
            signed=[-(1 << 63),-1,0,1]*8,unsigned=[(1 << 64)-1,0,1]*8,
            floats=[-0.0,0.0,1.2345678901234567]*8,mixed=[1,2.5]*16)
        write_fixture(self.path,rows)
        actual=list(records(self.path))[2]['observation']['columns']
        self.assertEqual(actual,rows[2]['observation']['columns'])
        self.assertTrue(all(type(value) is float for value in actual['floats']))
        self.assertEqual(struct.pack('<d',actual['floats'][0]),struct.pack('<d',-0.0))

    def test_truncation_signature_and_checksum_are_rejected(self):
        write_fixture(self.path,fixture())
        original=self.path.read_bytes()
        for raw in (b'badmagic'+original[8:], original[:-1], original[:12], original[:30]):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                list(records(self.path))
        raw=bytearray(original); raw[-1]^=1
        self.path.write_bytes(raw)
        with self.assertRaises(ValueError):
            list(records(self.path))

    def test_building_a_frame_equals_decoding_each_node(self):
        rows = fixture()
        rows[2]['observation']['extra'] = dict(none=None, yes=True, no=False, signed=-(1 << 63), unsigned=(1 << 64)-1,
            negative_zero=-0.0, precise=1.2345678901234567, text='café', empty_list=[], empty_dict={},
            long=list(range(40)), floats=[.5]*40, mixed=[1, 2.5, None, dict(value='repeat', inner=[[], [True]])])
        write_fixture(self.path, rows)
        view = list(records(self.path, lazy=True))[2]['observation']
        frame = view.frame

        def same(left, right):
            self.assertIs(type(left), type(right))
            if isinstance(left, dict):
                self.assertEqual(list(left), list(right))
                for key in left:
                    same(left[key], right[key])
            elif isinstance(left, list):
                self.assertEqual(len(left), len(right))
                for a, b in zip(left, right):
                    same(a, b)
            elif isinstance(left, float):
                self.assertEqual(struct.pack('<d', left), struct.pack('<d', right))
            else:
                self.assertEqual(left, right)
        built = frame.build()
        for node in range(len(frame.tags)):
            same(built[node], frame.value(node))
        same(materialize(view), rows[2]['observation'])

    def test_trusted_blocks_skip_checks_only_after_an_audit_could_read_them(self):
        rows = fixture()
        write_fixture(self.path, rows)
        self.assertEqual([r.get('observation') and materialize(r['observation']) for r in records(self.path, lazy=True, validated=True)],
                         [r.get('observation') for r in rows])
        # A corrupted block fails every reader that may be first to see it.
        data = bytearray(self.path.read_bytes())
        data[-1] ^= 0xff
        self.path.write_bytes(data)
        with self.assertRaises(ValueError):
            list(records(self.path, lazy=True))

    def diverged(self):
        rows = fixture()
        late = copy.deepcopy(rows[2])
        late.update(frame=18, delta_ticks=6, time_seconds=0.3)
        rows.insert(4, late)
        rows[-1].update(valid=False, playback_completed=False, crc_mismatch=True, final_frame=19,
                        samples=3, commands=2, recorded_crc_messages_seen=2,
                        recorded_crc_messages_compared=2, replay_stream_eof=False,
                        last_recorded_command_frame=18, observed_sighting_removals=[9])
        failed = self.path.with_name(self.path.name+'.failed')
        write_fixture(failed, rows)
        with self.assertRaisesRegex(ValueError, 'not training eligible'):
            audit(failed.rename(failed.with_suffix('.bin')))
        failed.with_suffix('.bin').rename(failed)
        return rows, failed

    def test_trimming_a_diverged_export_keeps_the_verified_rows_and_passes_audit(self):
        rows, failed = self.diverged()
        kept = [r for r in rows if r['record'] != 'sample' or r['frame'] <= 12]
        trim_export(failed, self.path, 12, 1)
        self.assertFalse(failed.exists())
        summary = audit(self.path)
        self.assertEqual((summary['samples'], summary['commands'], summary['wait_samples']), (2, 1, 1))
        self.assertEqual((summary['final_frame'], summary['verified_through_frame']), (12, 12))
        self.assertEqual(summary['recorded_crc_messages_compared'], 1)
        self.assertNotIn('observed_sighting_removals', summary)
        back = list(records(self.path))
        self.assertEqual([r.get('frame') for r in back[:-1]], [r.get('frame') for r in kept[:-1]])
        self.assertEqual(back[2]['observation'], kept[2]['observation'])
        self.assertTrue(back[-1]['crc_mismatch'])

    def test_trimming_keeps_rows_on_the_verified_frame_and_refuses_clean_exports(self):
        _, failed = self.diverged()
        trim_export(failed, self.path, 18, 1)
        self.assertEqual(audit(self.path)['samples'], 3)
        write_fixture(failed, fixture())
        with self.assertRaisesRegex(ValueError, 'Only a CRC-diverged'):
            trim_export(failed, self.path, 6, 1)

    def test_malformed_typed_ranges_and_unknown_tags_are_rejected(self):
        for tags, values in (([8],[1 << 32]), ([8,7],[1, (1 << 32)|1]), ([8,9],[1,0])):
            raw=bytes(tags)+struct.pack('<'+'Q'*len(values),*values)
            with self.assertRaises(ValueError):
                Frame(raw,len(tags),[],[{'field':0}])


if __name__=='__main__':
    unittest.main()
