"""Watch a play_vs_hard_ai run's replays (the benchmark or an RL collection) in a window.

The replays play back only on the engine and AI files that recorded them, so this builds replay-watch/vs-ai: a
runtime (the run's engine, its SkirmishScripts.scb and --mod INI overrides, checked against the run's meta.json)
and a private profile whose Replays/ holds every finished game, named so the in-game list sorts losses first and
shortest first: "L 08m GLAToxinGeneral m1 a1 s0" (W/L/T result, minutes, AI general, map, our side, seed).
Rerun with another run folder to replace them. Your own Generals profile is not used or changed.

  python -B scripts/watch_vs_ai.py .cache/vs-ai/v16-advanced-ai [--mod "advanced AI/community-patch-port"] [--no-launch]
      [--windowed]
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
    results = json.loads((run/'results.json').read_text(encoding='utf-8'))
    isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=sorted({r['game']['map'] for r in results}))
    replays = profile/'Replays'
    for old in replays.glob('*.rep'):
        old.unlink()
    for r in results:
        source = run/'games'/r['game']['name']/'episode.rep'
        if not source.exists():
            continue
        g = r['game']
        tag = g['name'].split('-')[-1]
        map_number = re.search(r'-m(\d+)-', g['name']).group(1)
        name = f"{r['verdict'][0].upper()} {r['minutes']:02.0f}m {g['faction'][7:]} m{map_number} a{g['side']} {tag}"
        shutil.copy2(source, replays/f'{name}.rep')
    print(f'{len(list(replays.glob("*.rep")))} replays in {replays}')
    if not args.no_launch:
        import os
        env = dict(os.environ, GENERALS_AI_USER_DATA=str(profile))
        if args.windowed:
            size = ['-win', '-xres', '1600', '-yres', '900']
        else:
            import ctypes
            user32 = ctypes.windll.user32
            user32.SetProcessDPIAware()  # the real pixel size, not a scaled one
            size = ['-xres', str(user32.GetSystemMetrics(0)), '-yres', str(user32.GetSystemMetrics(1))]
        subprocess.Popen([str(runtime/runner.ENGINE.name), *size, '-quickstart', '-noshellmap'], cwd=runtime, env=env)


if __name__ == '__main__':
    main()
