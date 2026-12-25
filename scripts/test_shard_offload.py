"""shard_offload: pack, upload, verify, record, then delete; resume and the account cap (user, 21 Dec 2026)."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import threading
import unittest

from replay_catalog import connect
import shard_offload as so


class FolderRemote:
    """A local folder standing in for the rclone remote."""
    def __init__(self, root, account_bytes=0, md5=True):
        self.root, self.path, self.extra, self.has_md5 = Path(root), 'r2:training-data/test', account_bytes, md5
        self.puts, self.downloads, self.fail_put = [], 0, False

    def put(self, local, name):
        if self.fail_put:
            raise RuntimeError('network down')
        (self.root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, self.root/name)
        self.puts.append(name)

    def md5(self, name):
        path = self.root/name
        return hashlib.md5(path.read_bytes()).hexdigest() if self.has_md5 and path.exists() else ''

    def size(self, name):
        path = self.root/name
        return path.stat().st_size if path.exists() else None

    def verify_by_download(self, local, name):
        self.downloads += 1
        if Path(local).read_bytes() != (self.root/name).read_bytes():
            raise RuntimeError('differs')

    def account_bytes(self):
        return self.extra+sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())


class OffloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data, self.bucket = self.tmp/'training-data', self.tmp/'bucket'
        self.data.mkdir(); self.bucket.mkdir()
        self.db = connect(self.tmp/'catalog.sqlite3')
        self.db.execute("INSERT INTO catalog_document VALUES ('d', 0, x'', 'now')")
        self.db.execute("INSERT INTO prepared_profile VALUES ('p', 'K', 'd')")
        self.shards = [self.shard(i) for i in range(5)]
        self.shard(9, key='OTHER')
        self.remote = FolderRemote(self.bucket)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp)

    def shard(self, i, key='K'):
        body = bytes([i])*(1000+i)
        sha = hashlib.sha256(body).hexdigest()
        path = self.data/(sha+'.zip')
        path.write_bytes(body)
        path.with_suffix('.json').write_text('{}')
        self.db.execute('INSERT INTO prepared_shard VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                        (sha, f'm{i}', 'r', 'e', 'eng', key, 'i', str(path), len(body), 1, 'p', 'd'))
        self.db.commit()
        return sha

    def offloader(self, **kw):
        return so.Offloader(self.db, self.remote, 'K', data=self.data, stage=self.tmp/'stage', log=lambda _: None,
                            workers=1, level=3, **{'part_gib': 2500/2**30, **kw})

    def test_parts_go_up_verified_and_the_local_files_go(self):
        off = self.offloader()
        self.assertTrue(off.step())  # 1000+1001+... reaches 2,500 bytes at the third shard
        self.assertFalse(off.step())  # two shards left: below a part, wait for more
        self.assertTrue(off.step(flush=True))
        self.assertFalse(off.step(flush=True))
        offloaded = dict(self.db.execute('SELECT archive_sha256, part FROM offloaded_shard'))
        self.assertEqual(set(offloaded), set(self.shards))  # the other feature key's shard stays
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), sorted([self.shard_name(9), self.shard_json(9)]))
        for part in set(offloaded.values()):
            with tarfile.open(self.bucket/part, 'r:zst') as stream:
                names = stream.getnames()
            index = json.loads((self.bucket/'index'/part.replace('.tar.zst', '.json')).read_text())
            self.assertEqual(sorted(names), sorted(n for s in index['shards'] for n in (s['name'], s['name'][:-4]+'.json')))
            self.assertEqual(index['sha256'], hashlib.sha256((self.bucket/part).read_bytes()).hexdigest())
        # The converter's test: available is the file, converted is available or offloaded.
        self.assertEqual(self.db.execute("SELECT count(*) FROM prepared_shard WHERE available=1").fetchone()[0], 1)

    def shard_name(self, i):
        return hashlib.sha256(bytes([i])*(1000+i)).hexdigest()+'.zip'

    def shard_json(self, i):
        return self.shard_name(i)[:-4]+'.json'

    def test_an_interrupted_upload_resumes_the_same_part_and_keeps_the_files(self):
        off = self.offloader()
        self.remote.fail_put = True
        with self.assertRaises(RuntimeError):
            off.step()
        self.assertEqual(len(list(self.data.glob('*.zip'))), 6)  # nothing deleted
        self.assertEqual(self.db.execute('SELECT count(*) FROM offloaded_shard').fetchone()[0], 0)
        part = json.loads(off.journal.read_text())['part']
        self.shard(7)  # a new shard sorting anywhere must not change the journalled part
        self.remote.fail_put = False
        self.assertTrue(self.offloader().step())
        self.assertEqual(self.remote.puts[0], part)

    def test_the_next_part_is_compressed_during_the_upload(self):
        for i in (10, 11, 12):
            self.shard(i)
        off = self.offloader()
        put, seen = self.remote.put, []
        packed = threading.Event()
        pack = off.pack

        def pack_and_tell(group):
            part = pack(group)
            if off.ahead.exists():
                packed.set()
            return part

        def put_after_the_next_part(local, name):
            if not name.startswith('index/') and not seen:  # the first upload lasts until the next part is there
                seen.append(packed.wait(20))
            put(local, name)
        off.pack, self.remote.put = pack_and_tell, put_after_the_next_part
        self.assertTrue(off.step())
        self.assertEqual(seen, [True])
        ahead = json.loads(off.ahead.read_text())
        self.assertTrue((off.stage/ahead['part']).is_file())
        sent = {s for (s,) in self.db.execute('SELECT archive_sha256 FROM offloaded_shard')}
        self.assertFalse(sent & {s['archive_sha256'] for s in ahead['shards']})
        for i in range(20, 30):  # shards sorting anywhere, also before it, leave the compressed part as it is
            self.shard(i)
        self.assertTrue(self.offloader().step())  # also after a restart
        self.assertEqual([n for n in self.remote.puts if not n.startswith('index/')][1], ahead['part'])
        while self.offloader().step(flush=True):
            pass
        names = [n for part in self.bucket.glob('*.tar.zst') for n in self.members(part) if n.endswith('.zip')]
        self.assertEqual(len(names), len(set(names)))  # every shard once
        self.assertEqual(len(names), 18)
        self.assertEqual([p.name for p in self.data.glob('*.zip')], [self.shard_name(9)])
        self.assertEqual(list(off.stage.iterdir()), [])

    def members(self, part):
        with tarfile.open(part, 'r:zst') as stream:
            return stream.getnames()

    def test_a_failure_in_the_next_part_leaves_the_current_one_alone(self):
        for i in (10, 11, 12):
            self.shard(i)
        off = self.offloader()
        first = {s['archive_sha256'] for s in off.group(off.journal, False)['shards']}
        broken = next(p for p in sorted(self.data.glob('*.zip')) if p.stem not in first and p.name != self.shard_name(9))
        body = broken.read_bytes()
        broken.write_bytes(b'x'*len(body))
        self.assertTrue(off.step())
        self.assertEqual({s for (s,) in self.db.execute('SELECT archive_sha256 FROM offloaded_shard')}, first)
        self.assertFalse(off.ahead.exists())
        with self.assertRaisesRegex(ValueError, 'changed on disk'):
            off.step()  # now it is the current part, and says so
        broken.write_bytes(body)
        self.assertTrue(off.step())

    def test_an_interrupted_upload_keeps_the_part_packed_ahead(self):
        for i in (10, 11, 12):
            self.shard(i)
        off = self.offloader()
        self.remote.fail_put = True
        with self.assertRaises(RuntimeError):
            off.step()
        current, ahead = (json.loads(j.read_text())['part'] for j in (off.journal, off.ahead))
        self.assertEqual(self.db.execute('SELECT count(*) FROM offloaded_shard').fetchone()[0], 0)
        self.assertEqual(len(list(self.data.glob('*.zip'))), 9)  # nothing deleted
        self.remote.fail_put = False
        self.assertTrue(self.offloader().step())
        self.assertTrue(self.offloader().step())
        self.assertEqual([n for n in self.remote.puts if not n.startswith('index/')], [current, ahead])

    def test_a_stop_after_recording_deletes_on_the_next_start(self):
        off = self.offloader()
        off.delete_local = lambda names: None
        off.step()
        self.assertEqual(len(list(self.data.glob('*.zip'))), 6)
        self.assertEqual(self.offloader().cleanup(), 3)
        self.assertEqual(len(list(self.data.glob('*.zip'))), 3)

    def test_a_changed_shard_is_never_packed(self):
        (self.data/self.shard_name(0)).write_bytes(b'x'*1000)
        with self.assertRaisesRegex(ValueError, 'changed on disk'):
            self.offloader().step()

    def test_the_cap_refuses_an_upload(self):
        self.remote.extra = 10**9
        with self.assertRaises(SystemExit):
            self.offloader(cap_gb=1.0).step()
        self.assertEqual(len(list(self.data.glob('*.zip'))), 6)

    def test_no_stored_md5_falls_back_to_a_download_check(self):
        self.remote.has_md5 = False
        self.assertTrue(self.offloader().step())
        self.assertEqual(self.remote.downloads, 1)


if __name__ == '__main__':
    unittest.main()
