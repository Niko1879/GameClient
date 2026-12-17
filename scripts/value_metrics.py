"""Hand-crafted value metrics vs the winner (2 Dec 2026): how well do they predict who wins from a given moment?

play: Generals Online replays through headless playback with -exportStats (the engine's stats exporter, plus the
GeneralsAI value-weighted damage counter and kill victim costs; no training export), on the converter's playback
setup (pinned runtime with the build-under-test exe, release data pack, replay logic). One stats .json.gz per replay
in .cache/value-metrics/stats/<match>.json.gz.
measure: per player and every 10 s of game time, the metrics as (player - opponent) differences, against the winner
(replays/catalog/match-results.jsonl); logistic fits per metric and combined, scored on held-out matches by minute.

  python -B scripts/value_metrics.py play --keys FILE --workers 3
  python -B scripts/value_metrics.py measure
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
WORK = ROOT/'.cache/value-metrics'
STATS = WORK/'stats'
# GENERALS_STATS_BUILD: another build under test (a new engine's qualification batch, its own output folder).
BUILD = Path(os.environ.get('GENERALS_STATS_BUILD', ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe'))
EXE = 'engine-stats.exe'


def runtime():
    """A cloned copy of the converter runtime with the build-under-test exe (the pinned engine stays untouched)."""
    from engine_runtime import clone_file
    import replay_conversion as rc
    target = WORK/'runtime'
    if not target.exists():
        shutil.copytree(rc.ENGINE.parent, target, copy_function=clone_file,
                        ignore=lambda d, names: [n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp'))])
    shutil.copy2(BUILD, target/EXE)
    return target


def play_one(job):
    """(match key, replay path, slot) -> result dict; never raises."""
    key, path, slot = job
    from engine_runtime import PROFILE_ENV
    from harvest_china_replays import parse_replay
    from replay_bootstrap import data_pack
    from scheduled_capture import run_engine
    import replay_conversion as rc
    out = STATS/(key.replace(':', '_')+'.json.gz')
    if out.exists():
        return dict(key=key, status='cached')
    try:
        source = Path(path)
        header = parse_replay(source.read_bytes())
        profile = WORK/'profiles'/str(slot)
        rc.stage_maps(header, profile)
        replays = profile/'Replays'
        replays.mkdir(parents=True, exist_ok=True)
        for old in replays.iterdir():
            old.unlink()
        shutil.copy2(source, replays/source.name)
        sidecar = source.with_suffix('.json')
        metadata = json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.exists() else {}
        pack = data_pack(dict(replay=str(source), header=header, metadata=metadata), rc.RULES, False)
        command = [str(WORK/'runtime'/EXE), '-headless', '-replay', source.name, '-exportStats']
        if pack is not None:
            command += ['-disableCommunityDataPatch', '-mod', str(pack)]
        logic = rc.replay_logic(header['exe_crc'])
        if logic != 'current':
            command += ['-replayLogic', logic]
        os.environ[PROFILE_ENV] = str(profile)
        started = time.time()
        run_engine(command, cwd=WORK/'runtime', log_path=profile/'engine.log', timeout=1800,
                   creationflags=subprocess.CREATE_NO_WINDOW)
        written = [p for p in replays.glob('*.gz')]
        if len(written) != 1:
            return dict(key=key, status='failed', message=f'{len(written)} stats files')
        STATS.mkdir(parents=True, exist_ok=True)
        shutil.move(str(written[0]), out)
        return dict(key=key, status='played', seconds=round(time.time()-started, 1))
    except Exception as error:
        return dict(key=key, status='failed', message=repr(error))


def _init():
    from engine_runtime import disable_power_throttling
    disable_power_throttling()


def play(args):
    import multiprocessing as mp
    import sqlite3
    import run_prepared_training as rp
    runtime()
    keys = [k.strip() for k in Path(args.keys).read_text().split() if k.strip()]
    db = sqlite3.connect('file:'+str(rp.CATALOG)+'?mode=ro', uri=True, timeout=60)
    jobs = []
    for i, key in enumerate(keys):
        row = db.execute('SELECT source_path FROM conversion_job WHERE match_key=? LIMIT 1', (key,)).fetchone()
        if row:
            jobs.append((key, row[0], i % args.workers))
    db.close()
    log = (WORK/'play.jsonl').open('a', encoding='utf-8')
    # One profile per worker slot: jobs are dealt to workers by slot so two never share a profile.
    by_slot = [[j for j in jobs if j[2] == s] for s in range(args.workers)]
    with mp.Pool(args.workers, initializer=_init) as pool:
        for result in pool.imap_unordered(_play_slot, by_slot):
            for line in result:
                log.write(json.dumps(line)+'\n')
            log.flush()


def _play_slot(jobs):
    return [play_one(job) for job in jobs]


# Builders: the units that place structures. Economy units (not army): builders, gatherers, hackers.
BUILDERS = ('Dozer', 'InfantryWorker')
ECONOMY = BUILDERS + ('SupplyTruck', 'Chinook', 'InfantryHacker', 'SupplyHelix')
STEP_SECONDS, WINDOW_SECONDS, FPS = 10, 60, 60
METRICS = ('income', 'army', 'structures', 'damage', 'damage_rate', 'kills', 'can_build', 'xp', 'cash')
BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 60))
# "Dozer hunted" (user, 7 Dec 2026): the meta sells the command centre early, so losing every builder locks a player
# out of building for good (GLA can still train workers at a supply stash). Per side, not differences, from the
# stats engine's counted builders/builderSources series (present since 7 Dec; absent in older stats files):
# builders (dozers, workers; 0, 1, 2, 3+), has a builder source, one builder left and no source (one kill from
# lockout), locked out (neither): each step of a dozer hunt gets its own weight (user, 7 Dec).
BUILDER_CAP = 3
BUILDER_FEATURES = ('my_builders', 'my_builder_source', 'my_last_builder', 'my_locked_out',
                    'their_builders', 'their_builder_source', 'their_last_builder', 'their_locked_out')


def _is(name, parts):
    return any(p in name for p in parts)


def game_rows(stats, winner_slot, header_names):
    """Per player and every STEP_SECONDS: metric differences (player - opponent) and whether the player won."""
    import bisect
    players = stats['players']
    if len(players) != 2:
        return []
    # Stats index -> header slot, by display name (both come from the replay's lobby).
    slot = {}
    for p in players:
        matches = [s for s, n in header_names.items() if n == p.get('displayName')]
        if len(matches) != 1:
            return []
        slot[p['index']] = matches[0]
    series = {p['index']: p for p in stats['timeSeries']['players']}
    frames = [i*stats['game']['snapshotInterval'] for i in range(len(next(iter(series.values()))['money']))]
    builds, kills = stats['buildEvents'], stats['killEvents']
    structure = lambda b: b['producer'] == '' or _is(b['producer'], BUILDERS)
    skill = {}
    for e in stats.get('skillPointsEvents', []):
        skill.setdefault(e.get('player', e.get('playerIndex')), []).append((e['frame'], e['skillPoints']))
    end = stats['game']['frameCount']
    # Cumulative per-player event totals, evaluated at each snapshot by bisection.
    kinds = {idx: {'structure': {b['object'] for b in builds if b['player'] == idx and structure(b)},
                   'unit': {b['object'] for b in builds if b['player'] == idx and not structure(b)}} for idx in series}
    events = {idx: [] for idx in series}  # (frame, army, structures, builders, centres, kills)
    for b in builds:
        if b['player'] in events:
            army = b['cost'] if not structure(b) and not _is(b['object'], ECONOMY) else 0
            events[b['player']].append((b['frame'], army, b['cost'] if structure(b) else 0,
                                        int(_is(b['object'], BUILDERS)), int('CommandCenter' in b['object']), 0))
    for k in kills:
        own = kinds.get(k['victimPlayer'])
        if own is not None:
            army = -k['victimCost'] if k['victim'] in own['unit'] and not _is(k['victim'], ECONOMY) else 0
            events[k['victimPlayer']].append((k['frame'], army, -k['victimCost'] if k['victim'] in own['structure'] else 0,
                                              -int(_is(k['victim'], BUILDERS)), -int('CommandCenter' in k['victim']), 0))
        if k['killerPlayer'] in events:
            events[k['killerPlayer']].append((k['frame'], 0, 0, 0, 0, k['victimCost']))
    cumulative = {}
    for idx, ev in events.items():
        ev.sort(key=lambda e: e[0])
        totals, running = [], [0]*5
        for e in ev:
            running = [r+v for r, v in zip(running, e[1:])]
            totals.append(running)
        cumulative[idx] = ([e[0] for e in ev], totals)
    rows = []
    for t in range(STEP_SECONDS*FPS, end, STEP_SECONDS*FPS):
        i = min(bisect.bisect_right(frames, t)-1, len(frames)-1)
        j = max(bisect.bisect_right(frames, t-WINDOW_SECONDS*FPS)-1, 0)
        value = {}
        for idx, s in series.items():
            ev_frames, totals = cumulative[idx]
            n = bisect.bisect_right(ev_frames, t)
            army, structures, builders, centres, killed = totals[n-1] if n else [0]*5
            points = [v for f, v in skill.get(idx, []) if f <= t]
            value[idx] = dict(
                income=(s['moneyEarned'][i]-s['moneyEarned'][j])/max((frames[i]-frames[j])/FPS/60, 1/60),
                army=army, structures=structures,
                damage=s['damageValue'][i], damage_rate=(s['damageValue'][i]-s['damageValue'][j]),
                kills=killed, can_build=float(builders > 0 or centres > 0), xp=points[-1] if points else 0,
                cash=s['money'][i])
        builder = {}
        for idx, s in series.items():
            if 'builders' in s:
                count, source = s['builders'][i], s['builderSources'][i]
                builder[idx] = (min(count, BUILDER_CAP), float(source > 0), float(count == 1 and source == 0),
                                float(count == 0 and source == 0))
        a, b = sorted(value)
        for me, them in ((a, b), (b, a)):
            extra = dict(zip(BUILDER_FEATURES, builder[me]+builder[them])) if builder else {}
            rows.append(dict(minute=t/FPS/60, won=float(slot[me] == winner_slot),
                             **{m: value[me][m]-value[them][m] for m in METRICS}, **extra))
    return rows


def _fit(x, y, l2=1e-3, steps=50):
    """Logistic regression by Newton's method (standardised features, intercept last)."""
    import numpy as np
    x = np.column_stack([x, np.ones(len(x))])
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1/(1+np.exp(-np.clip(x @ w, -30, 30)))
        g = x.T @ (p-y) + l2*w
        h = (x*(p*(1-p))[:, None]).T @ x + l2*np.eye(len(w))
        w -= np.linalg.solve(h, g)
    return w


def _score(x, y, w):
    import numpy as np
    x = np.column_stack([x, np.ones(len(x))])
    p = np.clip(1/(1+np.exp(-np.clip(x @ w, -30, 30))), 1e-6, 1-1e-6)
    loss = float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean())
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p)+1)
    pos = y == 1
    auc = float((ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/max(pos.sum()*(~pos).sum(), 1))
    return loss, auc


def measure(args):
    import gzip
    import hashlib
    import sqlite3
    import numpy as np
    import run_prepared_training as rp
    from harvest_china_replays import parse_replay
    winners = json.loads((WORK/'winners.json').read_text())
    # Source replay paths: one catalogue scan (match_key is not indexed), cached for later runs.
    cache = WORK/'sources.json'
    if not cache.exists():
        db = sqlite3.connect('file:'+str(rp.CATALOG)+'?mode=ro', uri=True, timeout=60)
        wanted = {p.name[:-len('.json.gz')].replace('_', ':', 1) for p in STATS.glob('*.json.gz')}
        found = {}
        for key, source in db.execute('SELECT match_key, source_path FROM conversion_job'):
            if key in wanted:
                found.setdefault(key, source)
        db.close()
        cache.write_text(json.dumps(found))
    sources = json.loads(cache.read_text())
    data, skipped, games = [], 0, 0
    for path in sorted(STATS.glob('*.json.gz')):
        key = path.name[:-len('.json.gz')].replace('_', ':', 1)
        source = sources.get(key)
        if key not in winners or not source:
            skipped += 1; continue
        names = {p['slot']: p['name'] for p in parse_replay(Path(source).read_bytes())['players']}
        rows = game_rows(json.load(gzip.open(path)), winners[key], names)
        if not rows:
            skipped += 1; continue
        fold = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5
        data.extend(dict(r, fold=fold) for r in rows)
        games += 1
    print(f'games {games}; snapshot rows {len(data)}; skipped games {skipped}')
    minute = np.array([r['minute'] for r in data]); y = np.array([r['won'] for r in data]); fold = np.array([r['fold'] for r in data])
    X = {m: np.array([r[m] for r in data], dtype=float) for m in METRICS}
    sets = [(m, [m]) for m in METRICS] + [('all', list(METRICS)), ('all but kills', [m for m in METRICS if m != 'kills']),
                                          ('all but damage', [m for m in METRICS if m not in ('damage', 'damage_rate')])]
    print('Held-out (5-fold by match) log-loss / AUC per game-minute band; coin flip = 0.693 / 0.50')
    print('%-16s' % 'features' + ''.join('%16s' % f'{lo}-{hi} min' for lo, hi in BINS))
    print('%-16s' % 'rows' + ''.join('%16d' % ((minute >= lo) & (minute < hi)).sum() for lo, hi in BINS))
    for name, features in sets:
        cells = []
        for lo, hi in BINS:
            band = (minute >= lo) & (minute < hi)
            losses, aucs = [], []
            for k in range(5):
                tr, te = band & (fold != k), band & (fold == k)
                if te.sum() < 20 or tr.sum() < 50:
                    continue
                x = np.column_stack([X[f] for f in features])
                mu, sd = x[tr].mean(0), x[tr].std(0)+1e-9
                w = _fit((x[tr]-mu)/sd, y[tr])
                l, a = _score((x[te]-mu)/sd, y[te], w)
                losses.append(l*te.sum()); aucs.append(a*te.sum())
            n = sum(((band) & (fold == k)).sum() for k in range(5) if ((band) & (fold == k)).sum() >= 20)
            cells.append('%16s' % (f'{sum(losses)/n:.3f} / {sum(aucs)/n:.2f}' if n else '-'))
        print('%-16s' % name + ''.join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('play'); p.add_argument('--keys', required=True); p.add_argument('--workers', type=int, default=3)
    sub.add_parser('measure')
    args = parser.parse_args()
    if args.command == 'play':
        play(args)
    else:
        measure(args)


if __name__ == '__main__':
    main()
