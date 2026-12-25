"""Stream prepared shards to object storage while the converter writes them, then delete them here.

User, 21 Dec 2026: keep local disk manageable and skip the hours-long upload after an export. This runs beside
the converter as its own process (the converter never waits on it). Whenever --part-gib of one feature key's new
shards are on disk, it:
  1. hashes each shard against its catalogued archive_sha256,
  2. packs them with their sidecars into one zstd tar part, the format cloud_storage.py pull extracts,
  3. uploads the part with the user's verified rclone and checks the stored MD5 against the local one,
  4. uploads the part's index (index/<part>.json: every shard's name, hash and size) beside it,
  5. records it in the catalogue (offloaded_part, offloaded_shard), and only then deletes the local files.
The converter counts offloaded shards as converted (replay_conversion), so it never exports them again.

Crash-safe: the group being packed is journalled first, so a rerun finishes that same part; local files of shards
the catalogue already holds as offloaded are deleted on start. Before each upload the account's buckets are sized
and an upload that would pass --cap-gb is refused (the user's 1 TB rule).

  python -B scripts/shard_offload.py --feature-key <key> --remote r2:training-data/shards-<name>
  ... --flush   # also send the last, partial part (run once the converter has finished), then exit
  ... --once    # one pass, no waiting
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from engine_runtime import disable_power_throttling

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'training-data'
STAGE = ROOT/'.cache/shard-offload'


def utc_now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class Remote:
    """One rclone folder (e.g. r2:training-data/shards-x) and the account it lives in."""

    def __init__(self, path, rclone, bwlimit=None):
        self.path, self.rclone, self.bwlimit = path.rstrip('/'), str(rclone), bwlimit

    def run(self, *args):
        process = subprocess.Popen([self.rclone, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        disable_power_throttling(int(process._handle))
        out, err = process.communicate()
        if process.returncode:
            raise RuntimeError(f'rclone {args[0]} failed ({process.returncode}): {err.strip()[-500:]}')
        return out

    def put(self, local, name):
        self.run('copyto', str(local), f'{self.path}/{name}', '--retries', '5', '--low-level-retries', '20',
                 *(['--bwlimit', self.bwlimit] if self.bwlimit else []))

    def md5(self, name):
        """The stored MD5 (rclone records it for multipart uploads too), or '' when the backend has none."""
        line = self.run('md5sum', f'{self.path}/{name}').strip()
        return line.split()[0] if line else ''

    def size(self, name):
        listing = json.loads(self.run('lsjson', f'{self.path}/{name}'))
        return listing[0]['Size'] if listing else None

    def verify_by_download(self, local, name):
        self.run('check', str(Path(local).parent), self.path, '--one-way', '--download',
                 '--include', '/'+Path(local).name)

    def account_bytes(self):
        """Bytes in every bucket of this remote's account: the 1 TB rule counts them all."""
        account = self.path.split(':', 1)[0]+':'
        buckets = [b['Path'] for b in json.loads(self.run('lsjson', account, '--dirs-only'))]
        return sum(json.loads(self.run('size', account+b, '--json'))['bytes'] for b in buckets)


def digests(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, 'rb') as stream:
        while chunk := stream.read(1 << 22):
            sha.update(chunk); md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


class Offloader:
    def __init__(self, db, remote, feature_key, *, engine=None, data=DATA, stage=STAGE, part_gib=4.0,
                 cap_gb=950.0, workers=4, level=19, log=lambda line: print(line, flush=True)):
        self.db, self.remote, self.feature_key, self.engine = db, remote, feature_key, engine
        self.data, self.part_bytes, self.cap = Path(data).resolve(), int(part_gib*2**30), int(cap_gb*1e9)
        self.workers, self.level, self.log = workers, level, log
        self.stage = Path(stage)/hashlib.sha256(remote.path.encode()).hexdigest()[:12]
        self.stage.mkdir(parents=True, exist_ok=True)
        self.journal, self.ahead = self.stage/'pending.json', self.stage/'next.json'
        self.used = None

    def pending(self):
        """This feature key's shards that are here and not yet offloaded, oldest name first."""
        sql = '''SELECT archive_sha256,storage_path,bytes FROM prepared_shard p WHERE feature_key=? AND available=1
                 AND NOT EXISTS (SELECT 1 FROM offloaded_shard o WHERE o.archive_sha256=p.archive_sha256)'''
        params = [self.feature_key]
        if self.engine:
            sql += ' AND engine_sha256=?'; params.append(self.engine)
        rows = []
        for sha, stored, size in self.db.execute(sql+' ORDER BY storage_path', params):
            path = Path(stored) if Path(stored).is_absolute() else ROOT/stored
            if path.parent.resolve() == self.data and path.is_file() and path.stat().st_size == size:
                rows.append(dict(archive_sha256=sha, name=path.name, bytes=size))
        return rows

    def group(self, journal, flush, skip=frozenset()):
        if journal.exists():  # an interrupted part: finish exactly that one
            return json.loads(journal.read_text(encoding='utf-8'))
        chosen, total = [], 0
        for row in self.pending():
            if row['archive_sha256'] in skip:
                continue
            chosen.append(row); total += row['bytes']
            if total >= self.part_bytes:
                break
        if not chosen or (total < self.part_bytes and not flush):
            return None
        key = hashlib.sha256('\n'.join(sorted(r['archive_sha256'] for r in chosen)).encode()).hexdigest()[:16]
        group = dict(part=f'shards-{key}.tar.zst', shards=chosen)
        journal.write_text(json.dumps(group), encoding='utf-8')
        return group

    def files(self, shard):
        sidecar = Path(shard['name']).with_suffix('.json').name
        return [shard['name'], *([sidecar] if (self.data/sidecar).is_file() else [])]

    def pack(self, group):
        from cloud_storage import tar
        from prepared_io import _digest
        part = self.stage/group['part']
        if not part.exists():
            for shard in group['shards']:
                if _digest(self.data/shard['name']) != shard['archive_sha256']:
                    raise ValueError('Shard changed on disk before offload: '+shard['name'])
            names = [name for shard in group['shards'] for name in self.files(shard)]
            tar(self.data, names, part, self.workers, self.level)
        return part

    def check_cap(self, size):
        if self.used is None:
            self.used = self.remote.account_bytes()
        if self.used+size > self.cap:
            self.used = self.remote.account_bytes()  # recount before refusing
            if self.used+size > self.cap:
                raise SystemExit(f'Offload stopped: the account holds {self.used/1e9:.1f} GB and this part would '
                                 f'pass the {self.cap/1e9:.0f} GB cap')

    def upload(self, group, part):
        sha, md5 = digests(part)
        size = part.stat().st_size
        if self.remote.size(group['part']) != size or self.remote.md5(group['part']) != md5:
            self.check_cap(size)
            self.remote.put(part, group['part'])
            stored = self.remote.md5(group['part'])
            if not stored:
                self.remote.verify_by_download(part, group['part'])
            elif stored != md5:
                raise RuntimeError(f'Uploaded part differs (MD5 {stored} != {md5}): {group["part"]}')
            if self.remote.size(group['part']) != size:
                raise RuntimeError('Uploaded part has the wrong size: '+group['part'])
            self.used += size
        index = self.stage/(group['part'][:-len('.tar.zst')]+'.json')
        index.write_text(json.dumps(dict(part=group['part'], sha256=sha, bytes=size, feature_key=self.feature_key,
                                         shards=group['shards'])), encoding='utf-8')
        self.remote.put(index, 'index/'+index.name)
        return sha, size, index

    def record(self, group, sha, size):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO offloaded_part VALUES (?,?,?,?,?,?)',
                            (self.remote.path, group['part'], sha, size, len(group['shards']), utc_now()))
            self.db.executemany('INSERT OR REPLACE INTO offloaded_shard VALUES (?,?,?,?)',
                                [(s['archive_sha256'], self.remote.path, group['part'], s['name'])
                                 for s in group['shards']])
            self.db.executemany('UPDATE prepared_shard SET available=0 WHERE archive_sha256=?',
                                [(s['archive_sha256'],) for s in group['shards']])

    def delete_local(self, names):
        for name in names:
            for file in (name, Path(name).with_suffix('.json').name):
                (self.data/file).unlink(missing_ok=True)

    def cleanup(self):
        """Local copies of shards already offloaded (a run stopped between recording and deleting)."""
        names = [n for (n,) in self.db.execute('SELECT name FROM offloaded_shard WHERE remote=?', (self.remote.path,))
                 if (self.data/n).exists()]
        self.delete_local(names)
        return len(names)

    def pack_ahead(self, current, flush):
        """Compress the next part while the current one uploads: packing first left a 20 Mbit/s line idle for 6 of
        every 25 minutes (25 Dec 2026). A failure here only means the next step packs, and reports, it itself."""
        try:
            group = self.group(self.ahead, flush, {s['archive_sha256'] for s in current['shards']})
            if group is not None:
                self.pack(group)
        except Exception:
            self.ahead.unlink(missing_ok=True)

    def step(self, flush=False):
        if self.ahead.exists() and not self.journal.exists():
            self.ahead.replace(self.journal)
        group = self.group(self.journal, flush)
        if group is None:
            return False
        part = self.pack(group)
        with ThreadPoolExecutor(1) as line:  # upload() leaves the catalogue alone: its connection is this thread's
            sent = line.submit(self.upload, group, part)
            self.pack_ahead(group, flush)
            sha, size, index = sent.result()
        self.record(group, sha, size)
        self.delete_local([s['name'] for s in group['shards']])
        self.journal.unlink()  # first: without the part, a rerun could not finish this journal
        part.unlink(); index.unlink()
        self.log(json.dumps(dict(part=group['part'], shards=len(group['shards']), mib=round(size/2**20, 1),
                                 raw_mib=round(sum(s['bytes'] for s in group['shards'])/2**20, 1),
                                 account_gb=round(self.used/1e9, 1) if self.used is not None else None,
                                 utc=utc_now())))
        return True


def below_normal_priority():
    """Packing runs zstd beside the converter's workers: let them go first."""
    if os.name == 'nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def main():
    from cloud_storage import RCLONE
    from replay_catalog import connect
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--feature-key', required=True, help="The export's feature key: only its shards move")
    parser.add_argument('--engine', help='Only shards exported by this engine sha256')
    parser.add_argument('--remote', required=True, help='rclone folder, e.g. r2:training-data/shards-v17')
    parser.add_argument('--part-gib', type=float, default=4.0, help='Raw shard GiB per part (cloud_storage default)')
    parser.add_argument('--cap-gb', type=float, default=950.0, help='Refuse uploads past this account total')
    parser.add_argument('--workers', type=int, default=4, help='zstd threads')
    parser.add_argument('--level', type=int, default=19, help='zstd level (cloud_storage.ZSTD_LEVEL)')
    parser.add_argument('--bwlimit', help="rclone --bwlimit, e.g. 4M while something else needs the uplink")
    parser.add_argument('--interval', type=int, default=300, help='Seconds between checks for new shards')
    parser.add_argument('--rclone', type=Path, default=RCLONE)
    parser.add_argument('--flush', action='store_true', help='Send the last partial part too, then exit')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    disable_power_throttling()
    below_normal_priority()
    db = connect()
    offloader = Offloader(db, Remote(args.remote, args.rclone, args.bwlimit), args.feature_key, engine=args.engine,
                          part_gib=args.part_gib, cap_gb=args.cap_gb, workers=args.workers, level=args.level)
    print(json.dumps(dict(start=utc_now(), remote=args.remote, feature_key=args.feature_key,
                          deleted_already_offloaded=offloader.cleanup())), flush=True)
    while True:
        try:
            while offloader.step(flush=args.flush):
                pass
        except Exception:  # a lock or network failure: the journal lets the next pass finish the same part
            if args.once or args.flush:
                raise
            print(json.dumps(dict(error=traceback.format_exc()[-1500:], utc=utc_now())), flush=True)
        if args.once or args.flush:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
