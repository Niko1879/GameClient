"""Watch a play_vs_hard_ai run's replays (the benchmark or an RL collection) in a window.

The replays play back only on the engine and AI files that recorded them, so this builds replay-watch/vs-ai: a
runtime (the engine that played the games, its SkirmishScripts.scb and --mod INI overrides, checked against the run's
meta.json; 19 Dec: with binary observations, every RL collection, play_vs_hard_ai plays on its stats engine, not the
pinned one: the pinned engine greyed the replays out and desynced them)
and a private profile whose Replays/ holds the finished games, named so the in-game list groups them by AI general,
then result, then length: "GLAToxinGeneral L 08m m12 a1 t7900617" (AI general, H/L/T/W = hunted/loss/time limit/win,
minutes, map, our side, game). The in-game list shows only about 50-100 replays, so by default each general gets
--per-general games (half wins, half the rest, spread over game length); --result and --general narrow the choice
(19 Dec: sorted result-first, a run's ~360 hunted games filled the whole list before any other).
Only games at one AI money scale (--money-scale, default full money) are listed: the engine reads the scale from
GENERALS_AI_MONEY_SCALE at start, so one session plays back one scale.
Rerun with another run folder to replace them. Your own Generals profile is not used or changed.

  python -B scripts/watch_vs_ai.py .cache/vs-ai/v16-advanced-ai [--mod "advanced AI/community-patch-port"] [--no-launch]
      [--windowed] [--money-scale 1.0] [--result HLTW] [--general TEXT] [--per-general 6 (0: all)]
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
WATCH = ROOT/'replay-watch/vs-ai'


def main():
    import cycle_runtime as cycle
    import run_prepared_training as runner
    from engine_runtime import isolation_profile
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--mod', type=Path, default=ROOT/'advanced AI/community-patch-port',
                        help='The mod folder the run used (checked against meta.json; ignored for a run without one)')
    parser.add_argument('--no-launch', action='store_true')
    parser.add_argument('--money-scale', type=float, default=1.0,
                        help="List only games at this AI money scale (the session's GENERALS_AI_MONEY_SCALE)")
    parser.add_argument('--result', default='HLTW', help='Results to list: letters of H(unted) L(oss) T(ime limit) '
                                                            'W(in), e.g. W or HL')
    parser.add_argument('--per-general', type=int, default=6, help='Games per AI general (half wins), 0 = all: the '
                                                                   'in-game list shows only ~50-100')
    parser.add_argument('--general', default='', help="List only AI generals whose name contains this, e.g. Toxin")
    parser.add_argument('--own', default='', help='List only our generals whose name contains this, e.g. GLA')
    parser.add_argument('--windowed', action='store_true', help='A 1600x900 window (default: full screen at the '
                                                                'primary screen\'s resolution)')
    args = parser.parse_args()
    run = args.run.resolve()
    meta = json.loads((run/'meta.json').read_text(encoding='utf-8'))
    if cycle.digest(runner.ENGINE) != meta['engine_sha256']:
        raise SystemExit('The run was recorded on another engine than replay-runtime/game has pinned now')
    mod = args.mod.resolve()
    overrides = {name: mod/name for name in meta.get('mod_ini_sha256', {})}
    for name, path in overrides.items():
        if cycle.digest(path) != meta['mod_ini_sha256'][name]:
            raise SystemExit(f'{path} differs from the run\'s {name}')
    scripts = mod/'SkirmishScripts.scb' if overrides else ROOT/'SkirmishScripts.scb'
    if cycle.digest(scripts) != meta['scripts_sha256']:
        raise SystemExit(f'{scripts} differs from the run\'s scripts')
    recorder = runner.ENGINE
    if meta.get('observation_format', 'json') != 'json':  # play_vs_hard_ai's live engine is then its stats engine
        candidates = [run/'runtime/engine-stats.exe', *sorted((ROOT/'.cache/engines').glob('*/*.exe')),
                      ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe',
                      *sorted(ROOT.glob('.cache/rl-ai/*/c*/runtime/engine-stats.exe'))]
        recorder = next((p for p in candidates if p.exists() and cycle.digest(p) == meta['stats_engine_sha256']), None)
        if recorder is None:
            raise SystemExit(f"No engine here matches the one that played the run ({meta['stats_engine_sha256'][:12]})")
    runtime, profile = WATCH/'runtime', WATCH/'profile'
    shutil.rmtree(runtime, ignore_errors=True)
    keep = lambda d, names: [n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp', '.jsonl'))
                             and n != runner.ENGINE.name]
    shutil.copytree(runner.ENGINE.parent, runtime, copy_function=cycle.clone_file, ignore=keep)
    target = runtime/'Data/Scripts/SkirmishScripts.scb'
    target.unlink()  # break the hard link before writing: never touch the shared original
    shutil.copyfile(scripts, target)
    for name, path in overrides.items():
        destination = runtime/'Data'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)
        shutil.copyfile(path, destination)
    engine = runtime/runner.ENGINE.name
    if recorder != runner.ENGINE:
        engine = runtime/'engine-watch.exe'
        shutil.copy2(recorder, engine)
    results = json.loads((run/'results.json').read_text(encoding='utf-8'))
    isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=sorted({r['game']['map'] for r in results}))
    replays = profile/'Replays'
    for old in replays.glob('*.rep'):
        old.unlink()
    other_scales = 0
    chosen = []
    for r in results:
        source = run/'games'/r['game']['name']/'episode.rep'
        if not source.exists():
            continue
        if r['game'].get('money_scale', 1.0) != args.money_scale:
            other_scales += 1
            continue
        if r['verdict'][0].upper() not in args.result.upper() or args.general.lower() not in r['game']['faction'].lower():
            continue
        if args.own.lower() not in r['game'].get('own', 'FactionChina').lower():
            continue
        chosen.append(r)
    if args.per_general:
        def spread(games, n):  # n games evenly over length, shortest to longest
            games = sorted(games, key=lambda r: r['minutes'])
            return games if len(games) <= n else [games[round(i*(len(games)-1)/max(n-1, 1))] for i in range(n)]
        picked = []
        for general in sorted({r['game']['faction'] for r in chosen}):
            games = [r for r in chosen if r['game']['faction'] == general]
            wins, rest = [r for r in games if r['verdict'] == 'win'], [r for r in games if r['verdict'] != 'win']
            half = args.per_general//2
            take_rest = spread(rest, max(args.per_general-min(half, len(wins)), 0))
            picked += spread(wins, args.per_general-len(take_rest))+take_rest
        chosen = picked
    for r in chosen:
        source = run/'games'/r['game']['name']/'episode.rep'
        g = r['game']
        tag = g['name'].split('-')[-1]
        numbered = re.search(r'-m(\d+)-', g['name'])
        if numbered:
            name = f"{g['faction'][7:]} {r['verdict'][0].upper()} {r['minutes']:02.0f}m m{numbered.group(1)} a{g['side']} {tag}"
        else:  # --matchups: our army varies too
            name = f"{g['own'][7:]} {r['verdict'][0].upper()} v AI {g['faction'][7:]} {r['minutes']:02.0f}m {tag}"
        shutil.copy2(source, replays/f'{name}.rep')
    print(f'{len(list(replays.glob("*.rep")))} replays in {replays} (engine {recorder.name}, money scale '
          f'{args.money_scale}; {other_scales} at other scales left out)')
    if not args.no_launch:
        import os
        env = dict(os.environ, GENERALS_AI_USER_DATA=str(profile), GENERALS_AI_MONEY_SCALE=str(args.money_scale))
        if args.windowed:
            size = ['-win', '-xres', '1600', '-yres', '900']
        else:
            import ctypes
            user32 = ctypes.windll.user32
            user32.SetProcessDPIAware()  # the real pixel size, not a scaled one
            size = ['-xres', str(user32.GetSystemMetrics(0)), '-yres', str(user32.GetSystemMetrics(1))]
        subprocess.Popen([str(engine), *size, '-quickstart', '-noshellmap'], cwd=runtime, env=env)


if __name__ == '__main__':
    main()
