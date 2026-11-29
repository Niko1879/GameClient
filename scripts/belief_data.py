"""Belief-network data: export a replay with every player and every snapshot, extract per-player inputs and
privileged labels on the policy's canonical 16x16 grid, keep a compressed .npz, delete the raw export.

notes/README.md, "Belief network". Inputs are what the player sees right now (anonymous: types and cells, never
ids): visible enemy entities per category per cell, structure ghosts, the vision map, and per-type visible counts.
Labels come from the opponent's own observation at the same frame (ids only build labels).

Grid: positions normalised by the map extent and mirrored through the centre when the player starts in the far
half, exactly as generals_policy.Encoder (initial_home, rotated); cell = floor(x*16), floor(y*16), flat y*16+x.

Usage:
  belief_data.py run --replays list.txt --out belief-data [--workers 6] [--engine EXE]
  belief_data.py extract <raw.training.bin> <out.npz>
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'.cache/belief-export'
ENGINE_BUILD = ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe'
SIDE = 16
INTERVAL_MS = 200

# Unit categories (army: not dozers, not supply collectors). Index order is the label/input channel order.
UNIT_CATEGORIES = ('infantry', 'vehicle', 'air')
STRUCTURE_CATEGORIES = ('production', 'defence', 'economy', 'power', 'tech', 'superweapon', 'other')
# Input channels: visible enemy units, workers, collectors, structures; then ghosts (fogged known structures);
# then visible enemy-owned tech buildings (derricks etc.).
INPUT_CHANNELS = (*UNIT_CATEGORIES, 'dozer', 'collector', *STRUCTURE_CATEGORIES,
                  *(f'ghost_{c}' for c in STRUCTURE_CATEGORIES), 'captured_tech')
PRODUCTION_CLASSES = ('FS_BARRACKS', 'FS_WARFACTORY', 'FS_AIRFIELD')
ECONOMY = {'FS_SUPPLY_CENTER', 'CASH_GENERATOR', 'FS_SUPPLY_DROPZONE', 'FS_INTERNET_CENTER', 'FS_BLACK_MARKET'}


class Kinds:
    """Categories of each template, from the header's template_info (KindOf names, build cost)."""

    def __init__(self, info):
        self.info = info
        self._cache = {}

    def of(self, name):
        found = self._cache.get(name)
        if found is None:
            entry = self.info.get(name) or {'kindof': [], 'cost': 0}
            k = set(entry['kindof'])
            structure = 'STRUCTURE' in k
            unit = None
            if not structure:
                if 'DOZER' in k:
                    unit = 'dozer'
                elif 'HARVESTER' in k:
                    unit = 'collector'
                elif 'SCORE' in k or 'SCORE_CREATE' in k:
                    unit = 'air' if 'AIRCRAFT' in k else 'infantry' if 'INFANTRY' in k else 'vehicle' if 'VEHICLE' in k else None
            category = None
            if structure:
                category = ('superweapon' if 'FS_SUPERWEAPON' in k else 'production' if 'FS_FACTORY' in k and 'COMMANDCENTER' not in k
                            else 'defence' if 'FS_BASE_DEFENSE' in k else 'economy' if k & ECONOMY
                            else 'power' if 'FS_POWER' in k else 'tech' if {'FS_TECHNOLOGY', 'FS_ADVANCED_TECH'} & k
                            else 'other')
            production = next((i for i, c in enumerate(PRODUCTION_CLASSES) if c in k), None)
            found = self._cache[name] = dict(structure=structure, unit=unit, category=category,
                                             production=production, cc='COMMANDCENTER' in k,
                                             tech_building='TECH_BUILDING' in k, cost=int(entry['cost']))
        return found


def canonical(low, high, rotated):
    span = high-low

    def cell(position):
        xy = (np.asarray(position[:2], dtype=float)-low)/span
        if rotated:
            xy = 1-xy
        gx, gy = np.clip((xy*SIDE).astype(int), 0, SIDE-1)
        return int(gy*SIDE+gx)
    return cell


def vision_planes(grid, rotated):
    """(3, 256): share of the 8x8 fine cells in each coarse cell that are clear / fogged / unseen."""
    side = int(round(len(grid)**.5))
    v = np.asarray(grid, dtype=np.uint8).reshape(side, side)
    if rotated:
        v = v[::-1, ::-1]
    f = side//SIDE
    blocks = v.reshape(SIDE, f, SIDE, f)
    return np.stack([(blocks == c).sum(axis=(1, 3)).reshape(-1) for c in range(3)]).astype(np.uint8)


class PlayerArrays:
    """One player's per-snapshot inputs and labels, appended frame by frame."""

    def __init__(self, me, enemy, rotated, cell, piles, techs):
        self.me, self.enemy, self.rotated, self.cell = me, enemy, rotated, cell
        self.piles, self.techs = piles, techs
        self.x_grid, self.x_vision, self.y_units, self.y_unknown = [], [], [], []
        self.y_scalar, self.y_collect, self.y_tech, self.own = [], [], [], []
        self.x_types, self.y_comp = [], []  # (t, type, count)
        self.faction = self.enemy_faction = None


def extract(path):
    """Arrays for every exported player: inputs from its own view, labels from its opponent's.

    Streams: a frame is processed once both players' snapshots are in, then dropped."""
    sys.path.insert(0, str(ROOT/'scripts'))
    from binary_replay import records, materialize
    header = terrain = kinds = None
    cadence = None
    pending = {}  # frame -> {player: (record, observation)}
    state = {}    # player -> PlayerArrays, set up at the first complete frame
    frames = []
    type_names = {}
    channel = {name: i for i, name in enumerate(INPUT_CHANNELS)}
    structure_channel = {c: i for i, c in enumerate(STRUCTURE_CATEGORIES)}
    unit_channel = {c: i for i, c in enumerate(UNIT_CATEGORIES)}

    def type_id(name):
        return type_names.setdefault(name, len(type_names))

    def setup(snaps):
        players = sorted(snaps)
        low = np.asarray(terrain['extent_low'][:2], dtype=float)
        high = np.asarray(terrain['extent_high'][:2], dtype=float)
        piles = {s['id']: n for n, s in enumerate(terrain.get('supply_sources', ()))}
        techs = {t['id']: n for n, t in enumerate(terrain.get('tech_buildings', ()))}
        for me in players:
            first = snaps[me][1]
            home = np.mean([e['position'][:2] for e in first['own_entities']], axis=0)
            h = (home-low)/(high-low)-.5
            rotated = bool(h[int(np.argmax(abs(h)))] > 0)
            state[me] = PlayerArrays(me, players[1-players.index(me)], rotated, canonical(low, high, rotated), piles, techs)

    def process(frame, snaps):
        if not state:
            setup(snaps)
        t = len(frames)
        frames.append(frame)
        for me, s in state.items():
            mine_rec, mine = snaps[me]
            theirs_rec, theirs = snaps[s.enemy]
            add(s, t, mine_rec, mine, theirs_rec, theirs)

    def add(s, t, mine_rec, mine, theirs_rec, theirs):
        me, enemy, cell, rotated = s.me, s.enemy, s.cell, s.rotated
        pile_index, tech_index = s.piles, s.techs
        s.faction, s.enemy_faction = mine['player']['faction'], theirs['player']['faction']
        x_grid = np.zeros((len(INPUT_CHANNELS), SIDE*SIDE), dtype=np.uint8)
        y_units = np.zeros((len(UNIT_CATEGORIES), SIDE*SIDE), dtype=np.uint8)
        y_unknown = np.zeros((len(STRUCTURE_CATEGORIES), SIDE*SIDE), dtype=bool)
        y_collect = np.zeros(len(pile_index), dtype=bool)
        y_tech = np.zeros(len(tech_index), dtype=bool)
        s.x_vision.append(vision_planes(mine['visibility_grid'], rotated))
        s.own.append((mine['player']['cash'], mine_rec.get('money_earned', 0)))
        known = set()
        seen_types = {}
        for e in mine['known_nonowned_entities']:
            if e['owner'] != enemy:
                continue
            known.add(e['id'])  # labels only: which enemy structures this player already knows
            k = kinds.of(e['type'])
            c = cell(e['position'])
            if e['visible']:
                seen_types[e['type']] = seen_types.get(e['type'], 0)+1
                name = ('captured_tech' if k['tech_building'] else k['category'] if k['structure'] else k['unit'])
                if name is not None:
                    x_grid[channel[name], c] = min(255, int(x_grid[channel[name], c])+1)
            elif k['structure'] and not k['tech_building']:
                g = channel['ghost_'+k['category']]
                x_grid[g, c] = min(255, int(x_grid[g, c])+1)
        s.x_types.extend((t, type_id(n), v) for n, v in seen_types.items())
        army_value = dozers = ccs = 0
        production = [0, 0, 0]
        comp = {}
        for e in theirs['own_entities']:
            k = kinds.of(e['type'])
            c = cell(e['position'])
            if k['structure']:
                if k['cc']:
                    ccs += 1
                if k['production'] is not None and e.get('construction_percent', -1) < 0:
                    production[k['production']] += 1
                if k['tech_building']:
                    if e['id'] in tech_index:
                        y_tech[tech_index[e['id']]] = True
                elif e['id'] not in known:
                    y_unknown[structure_channel[k['category']], c] = True
                continue
            if k['unit'] == 'dozer':
                dozers += 1
            if k['unit'] in ('dozer', 'collector'):
                task = e.get('task') or {}
                target = (task.get('target') or {}).get('id')
                if task.get('kind') == 'collect' and target in pile_index:
                    y_collect[pile_index[target]] = True
            if k['unit'] in unit_channel:
                u = unit_channel[k['unit']]
                y_units[u, c] = min(255, int(y_units[u, c])+1)
                army_value += k['cost']
                comp[e['type']] = comp.get(e['type'], 0)+1
        s.y_comp.extend((t, type_id(n), v) for n, v in comp.items())
        p = theirs['player']
        s.y_scalar.append((army_value, theirs_rec.get('money_earned', 0), p['cash'], dozers, ccs, *production,
                           p['rank'], int(round(1000*p.get('rank_progress', 0.0)))))
        s.x_grid.append(x_grid); s.y_units.append(y_units); s.y_unknown.append(y_unknown)
        s.y_collect.append(y_collect); s.y_tech.append(y_tech)

    for rec in records(path, lazy=False):
        kind = rec['record']
        if kind == 'header':
            header = rec
            if header.get('controlled_faction') != 'all' or 'template_info' not in header:
                raise ValueError('Not a belief export (-trainingAllPlayers)')
            kinds = Kinds(header['template_info'])
            cadence = max(1, (header['interval_ms']*header['ticks_per_second']+999)//1000)
        elif kind == 'map':
            terrain = materialize(rec)
        elif kind == 'sample' and rec.get('observation') is not None and rec['frame'] % cadence == 0:
            # Command frames between snapshots are skipped: the clock is the cadence.
            snaps = pending.setdefault(rec['frame'], {})
            snaps[rec['player_index']] = ({k: v for k, v in rec.items() if k != 'observation'},
                                          materialize(rec['observation']))
            if len(snaps) > 2:
                raise ValueError(f'Belief data needs a 1v1, found players {sorted(snaps)}')
            if len(snaps) == 2:
                for frame in sorted(f for f in pending if f <= rec['frame']):
                    done = pending.pop(frame)
                    if len(done) == 2:
                        process(frame, done)
    if not state:
        raise ValueError('No frame with both players')
    T = len(frames)
    out = dict(frames=np.asarray(frames, dtype=np.int32), players=np.asarray(sorted(state), dtype=np.int8),
               ticks_per_second=np.int16(header['ticks_per_second']))
    for me, s in state.items():
        tag = f'p{me}_'
        def triples(rows):
            return np.asarray(rows, dtype=np.int32).reshape(-1, 3)
        out.update({tag+'enemy': np.int8(s.enemy), tag+'rotated': np.bool_(s.rotated),
                    tag+'faction': np.str_(s.faction), tag+'enemy_faction': np.str_(s.enemy_faction),
                    tag+'x_grid': np.stack(s.x_grid), tag+'x_vision': np.stack(s.x_vision),
                    tag+'x_types': triples(s.x_types), tag+'own': np.asarray(s.own, dtype=np.int32),
                    tag+'y_units': np.stack(s.y_units), tag+'y_unknown': np.stack(s.y_unknown),
                    tag+'y_comp': triples(s.y_comp), tag+'y_scalar': np.asarray(s.y_scalar, dtype=np.int32),
                    tag+'y_collect': np.stack(s.y_collect).reshape(T, -1), tag+'y_tech': np.stack(s.y_tech).reshape(T, -1),
                    tag+'pile_cells': np.asarray([s.cell(x['position']) for x in terrain.get('supply_sources', ())], dtype=np.int16),
                    tag+'tech_cells': np.asarray([s.cell(x['position']) for x in terrain.get('tech_buildings', ())], dtype=np.int16)})
    out['type_names'] = np.asarray(list(type_names), dtype=np.str_)
    out['y_scalar_names'] = np.asarray(['army_value', 'money_earned', 'cash', 'dozers', 'command_centers',
                                        'barracks', 'war_factories', 'airfields', 'rank', 'rank_progress_milli'])
    out['input_channels'] = np.asarray(INPUT_CHANNELS)
    return out


# ---- export ----------------------------------------------------------------------------------------------

def stage_runtime(slot, engine):
    sys.path.insert(0, str(ROOT/'scripts'))
    import replay_conversion as rc
    from engine_runtime import clone_file, isolation_profile
    directory = WORK/'workers'/str(slot)
    runtime, profile = directory/'runtime', directory/'profile'
    if not runtime.exists():
        def ignore(parent, names):
            return [n for n in names if Path(n).suffix.lower() in ('.exe', '.log', '.dmp', '.tmp')]
        shutil.copytree(rc.ENGINE.parent, runtime, copy_function=clone_file, ignore=ignore)
    exe = runtime/'engine-belief.exe'
    if not exe.exists() or exe.stat().st_size != Path(engine).stat().st_size or exe.stat().st_mtime < Path(engine).stat().st_mtime:
        shutil.copy2(engine, exe)
    isolation_profile(rc.ROOT/'replay-runtime/profile', profile, maps=[])
    return directory, exe, profile


def export_one(replay, directory, exe, profile, timeout=900):
    """Raw belief export of one replay; returns its path (caller deletes it) or raises."""
    import replay_conversion as rc
    from harvest_china_replays import parse_replay
    from replay_bootstrap import data_pack
    from scheduled_capture import run_engine
    source = Path(replay).resolve()
    header = parse_replay(source.read_bytes())
    if header['desync']:
        raise ValueError('desync flagged in header')
    backend = rc.GENERALS_ONLINE
    sidecar = source.with_suffix('.json')
    metadata = json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.exists() else {}
    pack = (None if header['ini_crc'] == backend['native_ini_crc']
            else data_pack(dict(replay=str(source), header=header, metadata=metadata), rc.RULES, False))
    rc.stage_maps(header, profile)
    logic = rc.replay_logic(header['exe_crc'])
    out = directory/'export'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    command = [str(exe), '-headless', '-replay', os.path.relpath(source, profile/'Replays'), '-exportTraining', str(out),
               '-trainingInterval', str(INTERVAL_MS), '-trainingPlacement', 'fast', '-trainingFormat', 'binary',
               '-trainingAllPlayers']
    if pack is not None:
        command += ['-disableCommunityDataPatch', '-mod', str(pack)]
    if logic != 'current':
        command += ['-replayLogic', logic]
    code = run_engine(command, cwd=exe.parent, log_path=directory/'engine.log', timeout=timeout,
                      creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    files = list(out.rglob('*.training.bin'))
    failed = list(out.rglob('*.training.bin.failed'))
    if code != 0 and not files and len(failed) == 1:
        # As the converter does (replay_training.export): a CRC-diverged playback keeps its verified prefix.
        from replay_training import verified_crc_frame
        from binary_replay import trim_export
        log_text = (directory/'engine.log').read_text(encoding='utf-8', errors='replace')
        rows = [json.loads(line[len('ReplayValidation '):]) for line in log_text.splitlines()
                if line.startswith('ReplayValidation ')]
        native = rows[-1] if rows else None
        through = verified_crc_frame(native, header, log_text) if native and native.get('crc_mismatch') else None
        if through is not None:
            target = Path(str(failed[0])[:-len('.failed')])
            trim_export(failed[0], target, through, native['crc_comparisons']-1)
            files, code = [target], 0
    if code != 0 or len(files) != 1:
        tail = (directory/'engine.log').read_text(errors='replace').splitlines()[-3:]
        raise RuntimeError(f'engine exit {code}, {len(files)} exports: {" | ".join(tail)}')
    return files[0]


def worker(slot, engine, jobs, results):
    sys.path.insert(0, str(ROOT/'scripts'))
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    directory, exe, profile = stage_runtime(slot, engine)
    os.environ['GENERALS_AI_USER_DATA'] = str(profile)
    while True:
        job = jobs.get()
        if job is None:
            break
        replay, target = job
        started = time.perf_counter()
        try:
            raw = export_one(replay, directory, exe, profile)
            exported = time.perf_counter()
            arrays = extract(raw)
            partial = Path(str(target)+'.part.npz')
            np.savez_compressed(partial, **arrays)
            os.replace(partial, target)
            results.put(dict(replay=replay, status='done', export_s=round(exported-started, 1),
                             extract_s=round(time.perf_counter()-exported, 1), bytes=Path(target).stat().st_size,
                             snapshots=int(len(arrays['frames']))))
        except Exception as error:  # noqa: BLE001 - one bad replay must not stop the run
            results.put(dict(replay=replay, status='failed', error=f'{type(error).__name__}: {error}'[:400]))
        finally:
            shutil.rmtree(directory/'export', ignore_errors=True)


def run(args):
    import multiprocessing as mp
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    replays = [line.strip() for line in Path(args.replays).read_text().splitlines() if line.strip()]
    log_path = out/'run.jsonl'
    finished = set()
    if log_path.exists():
        finished = {json.loads(line)['replay'] for line in log_path.read_text().splitlines() if line.strip()}
    todo = [(r, out/(Path(r).stem+'.npz')) for r in replays if r not in finished]
    print(f'{len(todo)} to do ({len(finished)} already logged)', flush=True)
    ctx = mp.get_context('spawn')
    jobs, results = ctx.Queue(), ctx.Queue()
    for job in todo:
        jobs.put(job)
    for _ in range(args.workers):
        jobs.put(None)
    # Each worker opts itself (and run_engine each engine) out of EcoQoS.
    procs = [ctx.Process(target=worker, args=(slot, args.engine, jobs, results)) for slot in range(args.workers)]
    for p in procs:
        p.start()
    done = failed = 0
    started = time.time()
    with log_path.open('a', encoding='utf-8') as log:
        for _ in todo:
            result = results.get()
            log.write(json.dumps(result)+'\n'); log.flush()
            done += result['status'] == 'done'
            failed += result['status'] != 'done'
            if (done+failed) % 25 == 0 or done+failed == len(todo):
                rate = (done+failed)/max(time.time()-started, 1)*60
                print(f'{time.strftime("%H:%M:%S")} {done} done, {failed} failed of {len(todo)} ({rate:.1f}/min)', flush=True)
    for p in procs:
        p.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--replays', required=True, help='Text file, one replay path per line')
    r.add_argument('--out', required=True)
    r.add_argument('--workers', type=int, default=6)
    r.add_argument('--engine', default=str(ENGINE_BUILD))
    e = sub.add_parser('extract')
    e.add_argument('raw')
    e.add_argument('out')
    args = parser.parse_args()
    if args.command == 'run':
        run(args)
    else:
        started = time.perf_counter()
        arrays = extract(args.raw)
        np.savez_compressed(args.out, **arrays)
        print(f'{len(arrays["frames"])} snapshots, {Path(args.out).stat().st_size/1e6:.2f} MB, '
              f'{time.perf_counter()-started:.1f} s')


if __name__ == '__main__':
    main()
