"""Critic export (7 Dec 2026): both players' own observations of the 1500+ Generals Online matches.

The win/loss critic (a copy of the policy network with a win head) reads our observation and the opponent's own
observation (AlphaStar's value input; the opponent is any faction). The policy export observes China players only;
this plays the same replays on the pinned main engine with -trainingAllPlayers, every 10 s plus each decision
(-trainingInterval 10000, every quiet tick observed: no scheduled capture), and keeps the engine's raw binary trajectory
(GOBS1, zlib) with its validation proof. Encoding into critic tensors is a later, cheap pass (the encoder's China
vocabularies, e.g. sciences, must first widen to every faction), so a wrong encoding never costs a replay replay.

Matches: the policy export's Generals Online set (conversion pipeline 4c927b21: 51,379 done pgo matches). Retail
(game:) matches need the retail engine, which lacks -trainingAllPlayers (a later VC6 build).

Output .cache/critic-export/: bin/<replay_sha256>.training.bin (+ its manifest), done.jsonl (one row per finished
match: match_key, replay, status, seconds, bytes, error), workers/N (runtime copy + profile). Resumable: done.jsonl
rows are skipped. Stop: create STOP in the output folder (workers finish their replay).

    python -B scripts/critic_export.py run --workers 18 [--limit N]
    python -B scripts/critic_export.py status
    python -B scripts/critic_export.py ai --runs .cache/rl-ai/ai1/c5 ... [--workers 12]
    python -B scripts/critic_export.py ai-labels --runs .cache/rl-ai/ai1/c0 ... --output LABELS.jsonl

ai (8 Dec 2026): the decided games of play_vs_hard_ai / rl_vs_ai collections (our policy against Advanced AI) on a
runtime with the Advanced AI mod's INI and skirmish scripts, into .cache/critic-export-ai/games/<run>~<game>.jsonl.gz;
done.jsonl rows add run, game, outcome and our_player (the engine player index, as the snapshots' player_index).
For comparing the learned critic with the hand-crafted one (critic_compare.py) and a later fine-tune on AI games.
ai-labels: critic_train's labels file for the exported games of the given runs only (so held-out test runs stay out):
won = {our_player: 1/0, the AI: 0/1}.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
OUT = ROOT/'.cache/critic-export'
AI_OUT = ROOT/'.cache/critic-export-ai'
MOD = ROOT/'advanced AI/community-patch-port'
PIPELINE = '4c927b2108e33e49a6d1b6bd1bf90bd0575f728c69cd951d8b01ef19457c22b2'
INTERVAL_MS = 10_000
TIMEOUT = 2400


def matches():
    db = sqlite3.connect(f"file:{ROOT/'replays/catalog/replay-catalog.sqlite3'}?mode=ro", uri=True)
    rows = db.execute("SELECT match_key, replay_sha256, source_path FROM conversion_job WHERE pipeline=? AND "
                      "status='done' AND match_key LIKE 'pgo:%' ORDER BY rowid", (PIPELINE,)).fetchall()
    db.close()
    return [dict(match_key=k, replay_sha256=s, source=p) for k, s, p in rows]


def ai_matches(runs):
    """Decided games of the given collections with a replay: (key, source, outcome, our_player, ...)."""
    jobs = []
    for run in runs:
        run = Path(run).resolve()
        label = '-'.join(run.relative_to(ROOT/'.cache').parts[1:]) if run.is_relative_to(ROOT/'.cache') else run.name
        for r in json.loads((run/'results.json').read_text(encoding='utf-8')):
            source = run/'games'/r['game']['name']/'episode.rep'
            if r['outcome'] not in ('win', 'loss') or not source.exists():
                continue
            jobs.append(dict(match_key=f"{label}~{r['game']['name']}", replay_sha256=f"{label}~{r['game']['name']}",
                             source=str(source), run=str(run), game=r['game']['name'], outcome=r['outcome'],
                             our_player=r['critic']['our_player'], match_id=r['game']['match_id']))
    return jobs


def ai_labels(runs, output):
    keep = {str(Path(run).resolve()) for run in runs}
    rows = [row for row in finished(AI_OUT).values() if row['status'] == 'exported' and row.get('run') in keep]
    with open(output, 'w', encoding='utf-8') as stream:
        for row in sorted(rows, key=lambda r: r['match_key']):
            ours, won = row['our_player'], int(row['outcome'] == 'win')
            other, = [int(i) for i in row['snapshots'] if int(i) != ours]
            stream.write(json.dumps(dict(match_key=row['match_key'], replay_sha256=row['replay_sha256'],
                                         won={str(ours): won, str(other): 1-won}))+'\n')
    print(f'{len(rows)} labelled games ({sum(r["outcome"] == "win" for r in rows)} wins) -> {output}')


def finished(out=OUT):
    path = out/'done.jsonl'
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row['replay_sha256']] = row
    return rows


def export_one(job, runtime, profile, work):
    """Play one replay; returns the done.jsonl row."""
    import replay_conversion as rc
    from harvest_china_replays import parse_replay
    from replay_bootstrap import data_pack
    from replay_storage import manifest_path
    from replay_training import export, ExportPlaybackError, file_sha256
    source = Path(job['source'])
    if file_sha256(source) != job['replay_sha256']:
        raise ValueError('replay hash changed')
    header = parse_replay(source.read_bytes())
    sidecar = source.with_suffix('.json')
    metadata = json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.exists() else {}
    pack = data_pack(dict(replay=str(source), header=header, metadata=metadata), rc.RULES, False)
    rc.stage_maps(header, profile)
    if work.exists():
        shutil.rmtree(work)
    try:
        proof = export(SimpleNamespace(
            exe=runtime/rc.ENGINE.name, replay=source, output=work, user_data=profile, data_pack=pack,
            interval_ms=INTERVAL_MS, timeout=TIMEOUT, ticks_per_second=rc.GENERALS_ONLINE['ticks_per_second'],
            storage='binary', placement_mode='fast', audit_level='integrity', quiet_capture='all',
            capture_policy=None, replay_logic=rc.replay_logic(header['exe_crc']), engine_session=None,
            all_players=True))
    except ExportPlaybackError as error:
        return dict(status='rejected', error=str(error)[:300])
    trajectory = Path(proof['trajectory'])
    kept = snapshots(trajectory, OUT/'games'/(job['replay_sha256']+'.jsonl.gz'), header['exe_crc'])
    manifest = manifest_path(trajectory)
    proof_copy = {k: proof[k] for k in ('replay_sha256', 'engine_sha256', 'trajectory_sha256', 'compatibility_evidence')
                  if k in proof}
    (OUT/'games'/(job['replay_sha256']+'.proof.json')).write_text(json.dumps(proof_copy))
    shutil.rmtree(work, ignore_errors=True)
    return dict(status='exported', bytes=(OUT/'games'/(job['replay_sha256']+'.jsonl.gz')).stat().st_size, **kept)


def export_ai_one(job, runtime, profile, work):
    """Play one of our games against Advanced AI (allow_ai, the mod runtime, its map staged in a fresh profile)."""
    from engine_runtime import isolation_profile
    from harvest_china_replays import parse_replay
    from replay_training import ExportPlaybackError
    source = Path(job['source'])
    header = parse_replay(source.read_bytes(), allow_ai=True)
    shutil.rmtree(profile, ignore_errors=True)
    isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=[header['map']])
    replay = profile/'Replays'/'episode.rep'
    shutil.copy2(source, replay)
    (profile/'Replays'/'episode.json').write_text(json.dumps({'match_id': job['match_id']}))
    destination = AI_OUT/'games'/(job['replay_sha256']+'.jsonl.gz')
    try:
        kept = ai_snapshots(runtime, profile, replay, destination, header['exe_crc'], work)
    except ExportPlaybackError as error:
        return dict(status='rejected', error=str(error)[:300])
    return dict(status='exported', bytes=destination.stat().st_size, run=job['run'], game=job['game'],
                outcome=job['outcome'], our_player=job['our_player'], **kept)


def ai_snapshots(runtime, profile, replay, destination, exe_crc, work):
    """Both players' 10 s snapshots of a game against the AI (the replay staged in profile/Replays with its
    episode.json, runtime: the AI mod's runtime) into destination; {snapshots per player, minutes}. Also the RL
    post-game job's critic pass (play_vs_hard_ai --critic-snapshots)."""
    if work.exists():
        shutil.rmtree(work)
    try:
        return snapshots(playback_export(runtime, profile, replay, work), destination, exe_crc)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def playback_export(runtime, profile, replay, work, interval_ms=INTERVAL_MS, engine=None):
    """The critic's export of a replay against the AI on the runtime's engine (default: the pinned one): its trajectory path under work."""
    import replay_conversion as rc
    from replay_training import export
    proof = export(SimpleNamespace(
        exe=runtime/(engine or rc.ENGINE.name), replay=replay, output=work, user_data=profile, data_pack=None, interval_ms=interval_ms,
        timeout=TIMEOUT, ticks_per_second=60, storage='binary', placement_mode='fast', audit_level='integrity',
        quiet_capture='all', capture_policy=None, replay_logic='current', engine_session=None, allow_ai=True,
        all_players=True))
    return Path(proof['trajectory'])


def live_snapshots(trajectory, destination, exe_crc):
    """ai_snapshots from the critic's export the game's engine wrote live (self-play reset's critic_export):
    audited whole first (a complete, valid live capture), no playback."""
    from replay_training import audit
    if not audit(trajectory, any_faction=True).get('live_capture'):
        raise ValueError('Not a live critic export')
    return snapshots(trajectory, destination, exe_crc)


def snapshots(trajectory, destination, exe_crc):
    """Keep the header, the map and every player's 10 s snapshot (frame % cadence == 0: all players share those
    frames, so ours and the opponent's pair up), gzip JSON lines; the per-decision samples are dropped. The file is read
    back, and written again if it differs (30 Dec 2026: one flipped bit in this PC's memory made a line unreadable)."""
    for _ in range(3):
        kept, written = write_snapshots(trajectory, destination, exe_crc)
        if read_back(destination) == written:
            return kept
        print(f'{destination.name}: read back differently, writing it again', flush=True)
    destination.unlink()
    raise ValueError(f'{destination.name}: damaged on every write')


def read_back(path):
    """(lines, CRC-32) of a gzip JSON lines file, None if it does not read or parse."""
    import gzip
    import zlib
    lines, crc = 0, 0
    try:
        with gzip.open(path, 'rb') as stream:
            for line in stream:
                json.loads(line)
                lines, crc = lines+1, zlib.crc32(line, crc)
    except (ValueError, OSError, EOFError, zlib.error):
        return None
    return lines, crc


def write_snapshots(trajectory, destination, exe_crc):
    """snapshots() once: (what it kept, (lines, CRC-32) of the text it meant to write)."""
    import gzip
    import zlib
    from replay_training import records
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix('.part')
    counts, ticks, frames, lines, crc = {}, None, 0, 0, 0
    with gzip.open(partial, 'wb', compresslevel=6) as out:
        for record in records(trajectory, lazy=False):
            kind = record['record']
            if kind == 'header':
                ticks = record['ticks_per_second']
                # The export's own interval (10 s, or the RL critic's finer live snapshots)
                cadence = max(1, (record.get('interval_ms', INTERVAL_MS)*ticks+999)//1000)
            elif kind == 'sample':
                frames = max(frames, record['frame'])
                if record['frame'] % cadence or record.get('light') or 'observation' not in record:
                    continue
                counts[record['player_index']] = counts.get(record['player_index'], 0)+1
            line = (json.dumps(record, separators=(',', ':'))+'\n').encode('utf-8')
            lines, crc = lines+1, zlib.crc32(line, crc)
            out.write(line)
    if len(counts) < 2:
        partial.unlink()
        raise ValueError(f'snapshots for {len(counts)} players')
    partial.replace(destination)
    return dict(snapshots=counts, minutes=round(frames/ticks/60, 1)), (lines, crc)


def worker(slot, jobs, results, ai=False):
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    import replay_conversion as rc
    from engine_runtime import clone_file, disable_power_throttling, isolation_profile
    from replay_training import file_sha256
    disable_power_throttling()
    directory = (AI_OUT if ai else OUT)/'workers'/str(slot)
    directory.mkdir(parents=True, exist_ok=True)
    runtime, profile = directory/'runtime', directory/'profile'
    if not runtime.exists():
        def ignore(parent, names):
            return [n for n in names if (Path(n).suffix.lower() == '.exe' and n != rc.ENGINE.name)
                    or Path(n).suffix.lower() in ('.log', '.dmp', '.tmp')]
        shutil.copytree(rc.ENGINE.parent, runtime, copy_function=clone_file, ignore=ignore)
        if ai:  # Advanced AI: the mod's skirmish scripts and INI over the engine's (as play_vs_hard_ai's runtime)
            scripts = runtime/'Data/Scripts/SkirmishScripts.scb'
            scripts.unlink()
            shutil.copyfile(MOD/'SkirmishScripts.scb', scripts)
            for path in (MOD/'INI').rglob('*'):
                if path.is_file():
                    target = runtime/'Data'/path.relative_to(MOD)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.unlink(missing_ok=True)
                    shutil.copyfile(path, target)
    if file_sha256(runtime/rc.ENGINE.name) != rc.ENGINE_SHA:
        raise ValueError('staged engine differs')
    if not ai:
        isolation_profile(ROOT/'replay-runtime/profile', profile, maps=[])
    os.environ['GENERALS_AI_USER_DATA'] = str(profile)
    while True:
        job = jobs.get()
        if job is None:
            return
        start = time.time()
        try:
            row = (export_ai_one if ai else export_one)(job, runtime, profile, directory/'work')
        except Exception as error:  # noqa: BLE001 - recorded per replay, the run continues
            row = dict(status='failed', error=repr(error)[:300])
        results.put(dict(match_key=job['match_key'], replay_sha256=job['replay_sha256'], replay=job['source'],
                         seconds=round(time.time()-start, 1), **row))


def run(args):
    ai = args.command == 'ai'
    out = AI_OUT if ai else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out/'STOP').unlink(missing_ok=True)
    done = finished(out)
    todo = [m for m in (ai_matches(args.runs) if ai else matches()) if m['replay_sha256'] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{len(done)} done, {len(todo)} to export, {args.workers} workers', flush=True)
    jobs, results = mp.Queue(), mp.Queue()
    procs = [mp.Process(target=worker, args=(i, jobs, results, ai), daemon=True) for i in range(args.workers)]
    for p in procs:
        p.start()
    queued = 0
    for job in todo[:args.workers*2]:
        jobs.put(job)
        queued += 1
    received = 0
    with open(out/'done.jsonl', 'a', encoding='utf-8') as log:
        while received < queued:
            row = results.get()
            received += 1
            log.write(json.dumps(row)+'\n')
            log.flush()
            if queued < len(todo) and not (out/'STOP').exists():
                jobs.put(todo[queued])
                queued += 1
    for _ in procs:
        jobs.put(None)
    for p in procs:
        p.join(60)
    print('finished', received, flush=True)


def status():
    from collections import Counter
    rows = list(finished().values())
    c = Counter(r['status'] for r in rows)
    exported = [r for r in rows if r['status'] == 'exported']
    print(dict(c), 'of', len(matches()))
    if exported:
        print(f"mean {sum(r['seconds'] for r in exported)/len(exported):.0f} s/replay/worker, "
              f"{sum(r['bytes'] for r in exported)/len(exported)/2**20:.2f} MiB/replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'status', 'ai', 'ai-labels'))
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--runs', nargs='+', default=[], help='ai: play_vs_hard_ai / rl_vs_ai collection folders')
    parser.add_argument('--output', help='ai-labels: the labels file to write')
    args = parser.parse_args()
    if args.command == 'ai-labels':
        return ai_labels(args.runs, args.output)
    run(args) if args.command in ('run', 'ai') else status()


if __name__ == '__main__':
    main()
