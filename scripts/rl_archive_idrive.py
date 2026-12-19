"""Move old run data to IDrive (r2:training-data): copy, verify (rclone check --one-way), then delete the heavy parts
locally. Small files (results.json, meta.json, logs) stay so old results can still be analysed."""
import shutil, subprocess, sys, json, time
from pathlib import Path

ROOT = Path(r'C:\repos\GeneralsAI\GameClient')
RCLONE = str(ROOT/'rclone-v1.76.0-windows-amd64'/'rclone.exe')
CACHE = ROOT/'.cache'
HEAVY = ('critic', 'games', 'shards', 'ckpt', 'runtime', 'post-profiles', 'checkpoint.npz', 'updates')
LOG = CACHE/'archive-idrive.jsonl'


def log(**event):
    event['time'] = time.strftime('%H:%M:%S')
    with open(LOG, 'a') as f:
        f.write(json.dumps(event)+'\n')
    print(json.dumps(event), flush=True)


def archive(local, remote):
    if not local.exists():
        return
    copy = subprocess.run([RCLONE, 'copy', str(local), remote, '--transfers', '4', '--checkers', '4', '--bwlimit', '4M'],  # 16 Dec: unthrottled it starved the inference tunnel (collection 2.5x slower)
                          capture_output=True, text=True)
    if copy.returncode:
        log(folder=str(local), error='copy', detail=copy.stderr[-500:]); return
    check = subprocess.run([RCLONE, 'check', str(local), remote, '--one-way', '--size-only'],
                           capture_output=True, text=True)
    if check.returncode or ' 0 differences found' not in check.stderr:
        log(folder=str(local), error='check', detail=check.stderr[-500:]); return
    freed = 0
    for name in HEAVY:
        path = local/name
        if path.is_dir():
            freed += sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file():
            freed += path.stat().st_size; path.unlink()
    for path in [*local.glob('profile-*')]:
        shutil.rmtree(path, ignore_errors=True)
    (local/'ARCHIVED').write_text(remote+'\n')
    log(folder=str(local), remote=remote, freed_gb=round(freed/2**30, 2))


jobs = [(CACHE/'rl-ai'/'ai7'/f'c{j}', f'r2:training-data/rl-ai7/c{j}') for j in range(0, int(sys.argv[1])+1)]
jobs += [(CACHE/'rl-ai'/name, f'r2:training-data/rl-archive/{name}') for name in ('ai1', 'ai2', 'ai3', 'ai4', 'ai5', 'ai6', 'abl')]
jobs += [(CACHE/'vs-ai'/name, f'r2:training-data/vs-ai-archive/{name}')
         for name in ('money-qual-a', 'money-qual-b', 'money-qual-b50', 'money-qual-b80', 'v16-hard-ai', 'v16-hard-ai-200ms',
                      'v16-advanced-ai', 'b8-fixed-ai', 'nocc-u26', 'v11-final', 'maps-smoke')]
for local, remote in jobs:
    if not (local/'ARCHIVED').exists():
        archive(local, remote)
# The ai7 critic fine-tune export: hard links into archived collections' critic/ folders (labels stay).
export = CACHE/'critic-export-ai7'/'games'
if export.exists():
    sources = {p.name.split('~')[0] for p in export.iterdir()}
    if all((CACHE/'rl-ai'/'ai7'/s/'ARCHIVED').exists() for s in sources):
        shutil.rmtree(export, ignore_errors=True)
        log(folder=str(export), removed='hard links to archived collections', collections=sorted(sources))
    else:
        log(folder=str(export), kept='links to collections not archived yet',
            collections=sorted(s for s in sources if not (CACHE/'rl-ai'/'ai7'/s/'ARCHIVED').exists()))
log(done=True)
