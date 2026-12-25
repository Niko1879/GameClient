"""Bundles carry no shards: the uploader streams them from the bundle's shard source."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import types
import unittest

import cloud_storage
import cloud_upload
import unpack_shards


class CloudUploadTests(unittest.TestCase):
    def bundle(self, root, shards=('b.zip', 'a.zip', 'c.zip')):
        source, bundle = root/'training-data', root/'bundle'
        source.mkdir(); (bundle/'code').mkdir(parents=True); (bundle/'data').mkdir()
        for name in shards:
            (source/name).write_bytes(name.encode()*10)
        (bundle/'code/train_events.py').write_text('code')
        (bundle/'train.sh').write_text('#!/bin/sh')
        (bundle/'bundle.json').write_text(json.dumps({'shard_source': str(source)}))
        (bundle/'data/dataset.json').write_text(json.dumps({'entries': [{'path': name} for name in shards]}))
        return bundle, source

    def test_manifest_part_comes_first_and_shard_parts_name_source_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, source = self.bundle(Path(temporary))
            self.assertEqual(cloud_upload.shard_source(bundle), source)
            manifest, *shards = cloud_upload.parts(bundle, 2)
            self.assertEqual(manifest, ['bundle.json', 'train.sh', 'code/train_events.py', 'data/dataset.json'])
            self.assertEqual(shards, [['a.zip', 'b.zip'], ['c.zip']])
            self.assertTrue(all((source/name).is_file() for part in shards for name in part))
            self.assertFalse(any((bundle/'data'/name).exists() for part in shards for name in part))
            # Resume markers name the shards' place on the instance, data/<file>.
            self.assertEqual(cloud_upload.part_id(['a.zip']), cloud_upload.part_id(['a.zip']))
            self.assertNotEqual(cloud_upload.part_id(['a.zip']), cloud_upload.part_id(['b.zip']))

    def tables(self, bundle, names):
        folder = bundle/'replay-runtime/ground-distance'
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            (folder/name).write_bytes(name.encode()*100)

    def test_the_ground_distance_tables_are_shipped_apart_from_the_code(self):
        """24 Dec 2026: bundles held the tables but neither upload path sent them; training would have failed at its first read."""
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _ = self.bundle(Path(temporary))
            self.tables(bundle, ('b.gd', 'a.gd'))
            self.assertEqual(cloud_upload.ground_tables(bundle),
                             ['replay-runtime/ground-distance/a.gd', 'replay-runtime/ground-distance/b.gd'])
            self.assertFalse(any('ground' in name for name in cloud_upload.parts(bundle, 2).__next__()))

    def test_only_the_bundles_shards_are_unpacked_and_each_is_checked(self):
        """25 Dec 2026: stored parts also hold superseded exports and dropped games, more than the instance's disk was rented for."""
        with tempfile.TemporaryDirectory() as temporary:
            root, stored = Path(temporary), {name: name.encode()*500_000 for name in ('a.zip', 'old.zip', 'b.zip')}
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode='w|', bufsize=1 << 20) as archive:
                for name, data in stored.items():
                    member = tarfile.TarInfo(name); member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            stream.write(bytes(3 << 20))  # Padding the reader must still take, or the program feeding it fails.
            (root/'shards.txt').write_text(''.join(f'{hashlib.sha256(stored[n]).hexdigest()}  {n}\n' for n in ('a.zip', 'b.zip')))
            wanted = unpack_shards.listing(root/'shards.txt')
            (root/'data').mkdir()
            self.assertEqual(unpack_shards.missing(wanted, root/'data'), ['a.zip', 'b.zip'])
            stream.seek(0)
            self.assertEqual(unpack_shards.unpack(stream, wanted, root/'data'), 2)
            self.assertEqual(stream.read(), b'')
            self.assertEqual({p.name: p.read_bytes() for p in (root/'data').iterdir()},
                             {name: stored[name] for name in ('a.zip', 'b.zip')})
            self.assertEqual(unpack_shards.missing(wanted, root/'data'), [])
            (root/'again').mkdir(); stream.seek(0)
            with self.assertRaisesRegex(ValueError, 'b.zip'):
                unpack_shards.unpack(stream, {**wanted, 'b.zip': '0'*64}, root/'again')
            self.assertEqual(unpack_shards.missing(wanted, root/'again'), ['b.zip'])

    def test_packed_parts_unpack_into_a_whole_bundle(self):
        """pack writes every file the instance needs; pull extracts bundle and ground parts into '.', the rest into data/."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, source = self.bundle(root)
            self.tables(bundle, ('a.gd', 'b.gd'))
            manifest = bundle/'data/dataset.json'
            document = json.loads(manifest.read_text())
            document['entries'].append({'path': 'z.zip', 'offloaded': 'r2:bucket/part-9.tar.zst'})
            manifest.write_text(json.dumps(document))
            args = types.SimpleNamespace(bundle=str(bundle), output=str(root/'parts'), part_gib=4., workers=0)
            cloud_storage.pack(args)
            names = (root/'parts/parts.txt').read_text().split()
            ground = [name for name in names if name.startswith('ground-')]
            self.assertEqual((names[0], len(ground), names[-1]), ('bundle.tar.zst', 1, 'r2:bucket/part-9.tar.zst'))
            there = root/'instance'
            for name in names[:-1]:
                target = there if name == 'bundle.tar.zst' or name.startswith('ground-') else there/'data'
                with tarfile.open(root/'parts'/name, 'r:zst') as stream:
                    stream.extractall(target, filter='data')
            for path in bundle.rglob('*'):
                if path.is_file():
                    self.assertEqual((there/path.relative_to(bundle)).read_bytes(), path.read_bytes())
            self.assertEqual({p.name for p in (there/'data').glob('*.zip')}, {p.name for p in source.iterdir()})
            # A rebuilt bundle with the same tables reuses the part, also once it was uploaded and deleted here.
            (root/'parts'/ground[0]).unlink(); (root/'parts/bundle.tar.zst').unlink()
            cloud_storage.pack(args)
            self.assertFalse((root/'parts'/ground[0]).exists())
            self.assertEqual((root/'parts/parts.txt').read_text().split(), names)
            # Other tables: another part.
            self.tables(bundle, ('c.gd',))
            cloud_storage.pack(args)
            self.assertNotIn(ground[0], (root/'parts/parts.txt').read_text().split())

    def test_a_missing_shard_stops_before_anything_is_sent(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, source = self.bundle(Path(temporary))
            (source/'b.zip').unlink()
            with self.assertRaisesRegex(SystemExit, 'b.zip'):
                cloud_upload.shard_source(bundle)


if __name__ == '__main__':
    unittest.main()
