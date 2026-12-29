"""Watch a play_head_to_head run's replays (or play_vs_hard_ai --self-play's) in a window, as an observer.

Builds replay-watch/head-to-head: a runtime with the engine that played the run (checked against its meta.json) and a
private profile whose Replays/ holds the games, named by result: "Tank beat AirForce 12m Vendetta r012-a0" (or
"Tank vs AirForce 25m ..." at the time limit). In the game: Load Replay, pick one. Your own Generals profile is not used
or changed. Rerun with other choices to replace the list; the in-game list shows only about 50-100 replays.

  python -B scripts/watch_head_to_head.py .cache/v18-h2h/all-new [--army AirForce] [--versus Tank] [--lost | --won]
      [--most 60] [--windowed] [--no-launch]
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
WATCH = ROOT/'replay-watch/head-to-head'


def army(faction):
    """'FactionAmericaAirForceGeneral' -> 'AirForce'; the plain armies are 'USA', 'China' and 'GLA'."""
    name = re.sub(r'^Faction|General$', '', faction)
    return {'America': 'USA'}.get(name) or re.sub(r'^(America|China|GLA)(?=.)', '', name)


def two_sided(r):
    """A play_vs_hard_ai self-play result as a play_head_to_head one: 'own' is A."""
    g = r['game']
    if 'a_faction' in g:
        return r
    if not g.get('self_play'):
        raise SystemExit('Games against the AI: scripts/watch_vs_ai.py')
    return dict(r, game=dict(g, a_faction=g['own'], b_faction=g['faction']),
                outcome={'win': 'A', 'loss': 'B'}.get(r['outcome'], r['outcome']))


def choose(results, own='', versus='', result=''):
    """The games with an army `own` (and `versus` on the other side); result 'won' or 'lost': how `own` did."""
    chosen = []
    for r in results:
        for side, other in ('ab', 'ba'):
            mine, theirs = (army(r['game'][s+'_faction']).lower() for s in (side, other))
            verdict = {side.upper(): 'won', other.upper(): 'lost'}.get(r['outcome'], 'neither')
            if own.lower() in ('', mine) and versus.lower() in ('', theirs) and result in ('', verdict):
                chosen.append(r)
                break
    return chosen


def title(r):
    a, b = army(r['game']['a_faction']), army(r['game']['b_faction'])
    text = {'A': f'{a} beat {b}', 'B': f'{b} beat {a}'}.get(r['outcome'], f'{a} vs {b}')
    place = re.sub(r'^\[RANK\] | ZH v\d+$', '', r['game']['map'])
    return re.sub(r'[^\w .-]', '', f"{text} {r['minutes']:02.0f}m {place} {r['game']['name']}")


def main():
    import cycle_runtime as cycle
    import run_prepared_training as runner
    from engine_runtime import isolation_profile
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--army', default='', help='Only games with this army: Tank, Nuke, Infantry, China, AirForce, '
                                                   'Laser, SuperWeapon, USA, Toxin, Stealth, Demolition, GLA')
    parser.add_argument('--versus', default='', help='And this one on the other side')
    outcome = parser.add_mutually_exclusive_group()
    outcome.add_argument('--lost', dest='result', action='store_const', const='lost', default='', help='--army lost')
    outcome.add_argument('--won', dest='result', action='store_const', const='won', help='--army won')
    parser.add_argument('--minutes', type=float, nargs=2, default=(0, 1e9), metavar=('FROM', 'TO'), help='Only games this long')
    parser.add_argument('--one-each', action='store_true', help='One game per matchup, the longest')
    parser.add_argument('--without', default='', help='No games with this army')
    parser.add_argument('--most', type=int, default=60, help='At most this many games, the newest matchups dropped')
    parser.add_argument('--windowed', action='store_true', help='A 1600x900 window (default: full screen)')
    parser.add_argument('--no-launch', action='store_true')
    args = parser.parse_args()
    if args.result and not args.army:
        parser.error('--won and --lost need --army')
    run = args.run.resolve()
    meta = json.loads((run/'meta.json').read_text(encoding='utf-8'))
    recorder = next((p for p in (*([Path(meta['engine'])] if 'engine' in meta else []), run/'runtime/engine-stats.exe', runner.ENGINE) if p.exists()
                     and cycle.digest(p) == meta['engine_sha256']), None)
    if recorder is None:
        raise SystemExit('The engine that played this run is not here any more')
    results = [two_sided(r) for r in json.loads((run/'results.json').read_text(encoding='utf-8'))]
    chosen = [r for r in choose(results, args.army, args.versus, args.result)
              if (run/'games'/r['game']['name']/'episode.rep').exists() and args.minutes[0] <= r['minutes'] <= args.minutes[1]
              and args.without.lower() not in [army(r['game'][s+'_faction']).lower() for s in 'ab']]
    if args.one_each:
        chosen = list({frozenset((r['game']['a_faction'], r['game']['b_faction'])): r
                       for r in sorted(chosen, key=lambda r: r['minutes'])}.values())
    chosen = chosen[:args.most]
    if not chosen:
        raise SystemExit('No game fits')
    runtime, profile = WATCH/'runtime', WATCH/'profile'
    shutil.rmtree(runtime, ignore_errors=True)
    shutil.copytree(runner.ENGINE.parent, runtime, copy_function=cycle.clone_file, ignore=lambda d, names: [
        n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp', '.jsonl'))])
    engine = runtime/'engine-watch.exe'
    shutil.copy2(recorder, engine)
    isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=sorted({r['game']['map'] for r in chosen}))
    replays = profile/'Replays'
    replays.mkdir(exist_ok=True)
    for old in replays.glob('*.rep'):
        old.unlink()
    for r in chosen:
        shutil.copy2(run/'games'/r['game']['name']/'episode.rep', replays/(title(r)+'.rep'))
    print(f'{len(chosen)} replays in {replays}')
    if args.no_launch:
        return
    size = ['-win', '-xres', '1600', '-yres', '900']
    if not args.windowed:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()  # the real pixel size, not a scaled one
        size = ['-xres', str(user32.GetSystemMetrics(0)), '-yres', str(user32.GetSystemMetrics(1))]
    subprocess.Popen([str(engine), *size, '-quickstart', '-noshellmap'], cwd=runtime,
                     env=dict(os.environ, GENERALS_AI_USER_DATA=str(profile)))


if __name__ == '__main__':
    main()
