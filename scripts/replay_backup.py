"""Back up every raw replay to object storage, a few hundred MiB at a time; rerun it to add only what is new.

User, 22 Dec 2026: the replays are the one thing that cannot be rebuilt if this PC dies. Everything else can.
Replays compress to ~28%, so ~25 GB of loose files is ~7 GB in the cloud.

  python -B scripts/replay_backup.py --remote r2:training-data/replay-backup --pack-only   # no network
  python -B scripts/replay_backup.py --remote r2:training-data/replay-backup [--bwlimit "00:30,2M 08:00,1M"]
  python -B scripts/replay_backup.py --remote r2:training-data/replay-backup --status

The scheduled task GeneralsAI-Cloud-Backup runs it every 6 hours with --folder for the notes and settings and --log.

Each part is a zstd tar with paths relative to the folder holding GameClient (GameClient/replays/..., replays/...),
so a restore is: rclone copy <remote> somewhere, then extract every parts/*.tar.zst in name order into that folder.
index/<part>.json lists each file with size, mtime and SHA-256. A file is backed up when an uploaded index has its
path, size and mtime. Every part is read back and re-hashed before upload, and its stored MD5 checked after.
Files that are empty or all zeros (what a crash leaves) are reported and never packed.
The crawler databases go as consistent snapshots under databases/, newest copy only. Not included:
replays/catalog (20 GB, derived) and the browser profile the downloader keeps in ..\\replays.
"""
from __future__ import annotations

import argparse
from compression import zstd
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tarfile
import time

from cloud_storage import RCLONE
from engine_runtime import disable_power_throttling
from shard_offload import Remote, below_normal_priority, digests, utc_now

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
STAGE = ROOT/'.cache/replay-backup'
SKIP_FOLDERS = {'catalog'}
# Outside the repo only recordings and the downloader's status tables: that folder also holds a browser profile.
INSIDE = {'.rep', '.json', '.csv', '.tsv', '.txt', '.jsonl', '.ini', '.log'}
OUTSIDE = {'.rep', '.tsv', '.jsonl'}
CAP = 950_000_000_000  # the user's 1 TB rule, as shard_offload


def files():
    """{path relative to BASE: (size, mtime_ns)}"""
    found = {}
    pending = [(ROOT/'replays', INSIDE), (BASE/'replays', OUTSIDE), (BASE/'replays2', OUTSIDE)]
    while pending:
        folder, kinds = pending.pop()
        if not folder.is_dir():
            continue
        for entry in os.scandir(folder):
            if entry.is_symlink() or entry.name.startswith('.'):
                continue
            if entry.is_dir():
                if not (folder == ROOT/'replays' and entry.name in SKIP_FOLDERS):
                    pending.append((Path(entry.path), kinds))
            elif os.path.splitext(entry.name)[1].lower() in kinds:
                stat = entry.stat()
                found[Path(entry.path).relative_to(BASE).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    for path in BASE.glob('*.zip'):  # the players' replay packs
        found[path.name] = (path.stat().st_size, path.stat().st_mtime_ns)
    return found


def drop_damaged(folder):
    """A crash can leave a just-written index zeroed. Without it its part is unusable here: the cloud's copy of the
    index comes back with the sync, and files whose part was never uploaded are packed again."""
    for index in folder.glob('*.json'):
        try:
            json.loads(index.read_text(encoding='utf-8'))['files']
        except (ValueError, KeyError):
            index.unlink(); index.with_suffix('.tar.zst').unlink(missing_ok=True)
            print(json.dumps(dict(dropped_damaged_index=index.name)), flush=True)


def copy_folder(remote, name, folder):
    """Small folders (notes, settings), as they are. Replaced versions move to <name>-history/<time>, so a file a
    crash zeroed here can never destroy the good copy."""
    if not Path(folder).is_dir():
        raise RuntimeError(f'Not a folder: {folder}')
    bucket = remote.path.rsplit('/', 1)[0]
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    remote.run('copy', str(folder), f'{bucket}/{name}', '--max-depth', '1',
               '--backup-dir', f'{bucket}/{name}-history/{stamp}')
    remote.run('check', str(folder), f'{bucket}/{name}', '--one-way', '--max-depth', '1')
    print(json.dumps(dict(folder=name, utc=utc_now())), flush=True)


def held(folder):
    known = {}
    for index in folder.glob('*.json'):
        for path, size, mtime, _ in json.loads(index.read_text(encoding='utf-8'))['files']:
            known[path] = (size, mtime)
    return known


def read_all(names, threads=8, ahead=256):
    """(name, stat, bytes) in order, read in parallel: opening one small file takes ~5 ms, mostly waiting."""
    def read(name):
        path = BASE/name
        try:
            return name, path.stat(), path.read_bytes()
        except FileNotFoundError:
            return name, None, None
    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(names), ahead):
            yield from pool.map(read, names[start:start+ahead])


def pack(names, output, workers):
    """Write one part; returns its index rows and the damaged files left out."""
    rows, damaged = [], []
    # Level 12 (22 Dec 2026, 261 MB of replays, 4 threads): 0.302 of size at 43 MB/s; 9 0.306, 15 0.299 at 15.
    options = {zstd.CompressionParameter.compression_level: 12, zstd.CompressionParameter.nb_workers: workers,
               zstd.CompressionParameter.enable_long_distance_matching: 1}
    partial = output.with_name(output.name+'.partial')
    with tarfile.open(partial, 'w:zst', options=options, format=tarfile.PAX_FORMAT) as stream:
        for name, stat, data in read_all(names):
            if stat is None:
                continue  # moved since the scan
            if name.lower().endswith(('.rep', '.json')) and not any(data):
                damaged.append(name); continue
            info = tarfile.TarInfo(name); info.size = len(data); info.mtime = stat.st_mtime
            stream.addfile(info, io.BytesIO(data))
            rows.append([name, len(data), stat.st_mtime_ns, hashlib.sha256(data).hexdigest()])
    with tarfile.open(partial, 'r|zst') as stream:
        count = 0
        for row, member in zip(rows, stream):
            if member.name != row[0] or hashlib.sha256(stream.extractfile(member).read()).hexdigest() != row[3]:
                raise RuntimeError('Packed part does not read back: '+row[0])
            count += 1
    if count != len(rows):
        raise RuntimeError('Packed part is short')
    partial.replace(output)
    return rows, damaged


def upload(remote, local, name):
    _, md5 = digests(local)
    remote.put(local, name)
    stored = remote.md5(name)
    if stored != md5 or remote.size(name) != local.stat().st_size:
        raise RuntimeError(f'Uploaded copy differs: {name} ({stored} != {md5})')


def databases(remote, stage):
    for source in sorted((ROOT/'replays').glob('*/harvest.sqlite3')):
        copy = stage/(source.parent.name+'.sqlite3')
        copy.unlink(missing_ok=True)
        reader = sqlite3.connect(f'file:{source.as_posix()}?mode=ro', uri=True); writer = sqlite3.connect(copy)
        reader.backup(writer); reader.close()
        if writer.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise RuntimeError('Database snapshot failed its check: '+str(source))
        writer.close()
        packed = stage/(copy.name+'.zst')
        packed.write_bytes(zstd.compress(copy.read_bytes(), 10)); copy.unlink()
        upload(remote, packed, 'databases/'+packed.name); packed.unlink()
        print(json.dumps(dict(database=source.parent.name, utc=utc_now())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--remote', required=True)
    parser.add_argument('--part-gib', type=float, default=2.0, help='Raw GiB per part')
    parser.add_argument('--workers', type=int, default=4, help='zstd threads')
    parser.add_argument('--bwlimit')
    parser.add_argument('--pack-only', action='store_true', help='Prepare the parts without uploading')
    parser.add_argument('--status', action='store_true', help='What the cloud holds and what is missing')
    parser.add_argument('--folder', action='append', default=[], metavar='NAME=PATH',
                        help='Also copy this small folder (its own files only) to NAME beside the remote; repeatable')
    parser.add_argument('--log', type=Path, help='Append output here (for the scheduled task, which has no console)')
    args = parser.parse_args()
    if args.log:
        sys.stdout = sys.stderr = open(args.log, 'a', encoding='utf-8', buffering=1)
    disable_power_throttling(); below_normal_priority()
    remote = Remote(args.remote, RCLONE, args.bwlimit)
    done, staged = STAGE/'index', STAGE/'staged'
    done.mkdir(parents=True, exist_ok=True); staged.mkdir(exist_ok=True)
    drop_damaged(done); drop_damaged(staged)
    if not (args.pack_only or args.status):  # first: small, and the replays may take a while
        for item in args.folder:
            copy_folder(remote, *item.split('=', 1))
    if not args.pack_only:  # the cloud's own indexes decide what is backed up
        try:
            remote.run('sync', remote.path+'/index', str(done))
        except RuntimeError as error:
            if 'not found' not in str(error):
                raise
    current, known = files(), held(done)
    if args.status:
        missing = [n for n, key in current.items() if known.get(n) != key]
        print(json.dumps(dict(files=len(current), backed_up=len(current)-len(missing), missing=len(missing),
                              missing_mb=round(sum(current[n][0] for n in missing)/1e6, 1), examples=missing[:5]), indent=1))
        return
    known.update(held(staged))
    new = sorted(n for n, key in current.items() if known.get(n) != key)
    groups, size = [[]], 0
    for name in new:
        if size >= args.part_gib*2**30:
            groups.append([]); size = 0
        groups[-1].append(name); size += current[name][0]
    print(json.dumps(dict(start=utc_now(), files=len(current), new=len(new), parts=len(groups) if new else 0)), flush=True)
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    for number, names in enumerate(groups if new else ()):
        part = staged/f'replays-{stamp}-{number:03}.tar.zst'
        rows, damaged = pack(names, part, args.workers)
        index = part.with_name(part.name[:-len('.tar.zst')]+'.json')
        temporary = index.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(part=part.name, sha256=digests(part)[0], files=rows)), encoding='utf-8'); temporary.replace(index)
        print(json.dumps(dict(packed=part.name, files=len(rows), raw_mb=round(sum(r[1] for r in rows)/1e6),
                              mb=round(part.stat().st_size/1e6), damaged=damaged, utc=utc_now())), flush=True)
    if args.pack_only:
        return
    used = remote.account_bytes()
    for index in sorted(staged.glob('*.json')):
        part = index.with_suffix('.tar.zst')
        used += part.stat().st_size
        if used > CAP:
            raise SystemExit(f'Stopped: this part would take the account to {used/1e9:.0f} GB, past the cap')
        if digests(part)[0] != json.loads(index.read_text(encoding='utf-8'))['sha256']:
            raise SystemExit(f'{part} was damaged after packing: delete it and its .json, then rerun')
        upload(remote, part, 'parts/'+part.name)
        upload(remote, index, 'index/'+index.name)  # after the part: an index means the part is there
        index.replace(done/index.name); part.unlink()
        print(json.dumps(dict(uploaded=part.name, account_gb=round(used/1e9, 1), utc=utc_now())), flush=True)
    databases(remote, STAGE)
    print(json.dumps(dict(finished=utc_now())), flush=True)


if __name__ == '__main__':
    sys.exit(main())
