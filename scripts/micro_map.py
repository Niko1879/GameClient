"""A micro test (user, 27 Dec 2026): loaded Humvees against endless waves of Quads and Gattlings, played by a kiting bot
that gives ONE order at a time (all Humvees move) and must then wait a delay drawn like the policy's. Can those delays kite?

The bot sees every unit and kites as players do (user, 27 Dec: a click close behind a Humvee reverses it): it stands facing
the enemy while its Missile Defenders shoot, and reverses by just enough to stay outside the enemy's range until its next
order. Enemies always chase the nearest Humvee; each wave starts once the last is dead and the Humvees are back.

  python scripts/micro_map.py --delay recorded:.cache/v18-h2h/micro-gaps.json#"side A" [--humvees 2 --wave 4 --games 8]
      --delay fixed:0.68 | exponential:0.88 | gamma:0.88,4 | recorded:FILE#KEY
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
BUILD = ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe'
HUMVEE, RIDER = 'AmericaVehicleHumvee', 'AmericaInfantryMissileDefender'
ENEMIES = 'GLAVehicleQuadCannon', 'ChinaTankGattling'
# Centre to centre, measured in duels at a standstill: weapon ranges (175, 150) run between the units' edges:
# ours 198, theirs 182.
THEIR_SPEED = 40.
REVERSE = 70.  # a goal behind and nearer than this is reversed to, no turn (5 x the Humvee's geometry radius)
FLOOR = .25


def delays(spec, rng):
    """A function drawing the seconds to the next order."""
    kind, value = spec.split(':', 1)
    if kind == 'fixed':
        return lambda: float(value)
    if kind == 'exponential':
        return lambda: max(FLOOR, rng.exponential(float(value)))
    if kind == 'gamma':  # mean,shape: 1 is as random as exponential, higher is steadier
        mean, shape = map(float, value.split(','))
        return lambda: max(FLOOR, rng.gamma(shape, mean/shape))
    path, key = value.rsplit('#', 1)
    gaps = np.maximum(json.loads(Path(path).read_text(encoding='utf-8'))[key], FLOOR)
    return lambda: float(rng.choice(gaps))


def kite(mine, facing, foes, gap, aim, centre):
    """One order as a player gives it: the displacement for the Humvees, or None to stop (stand facing them and shoot).

    Far enemies: a nudge towards them, so that the retreat is a straight reverse. Near ones: back off by what keeps the
    nearest at `aim` once `gap` seconds have passed, never past REVERSE, where the engine turns the Humvee round."""
    here = mine.mean(0)
    each = np.linalg.norm(foes[:, None]-mine[None], axis=-1)
    nearest = each.min()
    # Away from the enemies that are, or will soon be, in range: the nearer the more.
    weight = np.exp(-(each.min(1)-nearest)/20)
    toward = (weight[:, None]*(foes-here)).sum(0)
    toward = toward/max(np.linalg.norm(toward), 1e-6)
    if nearest > 260:
        turned = np.cos(facing-math.atan2(toward[1], toward[0])).mean()
        return toward*20 if turned < .95 else None
    back = aim-(nearest-THEIR_SPEED*gap)
    # Far out, bend the retreat back towards the middle (by under 45 degrees: still a reverse).
    way, out = -toward, centre-here
    if np.linalg.norm(out) > 300:
        way = way+.9*out/np.linalg.norm(out)*(way@out < .7*np.linalg.norm(out))
        way = way/max(np.linalg.norm(way), 1e-6)
    return way*min(max(back, 15), REVERSE-3) if back > 0 else None


def game(job):
    from engine_runtime import PROFILE_ENV, isolation_profile
    from generals_env import GeneralsEnv
    args, seed = job
    rng = np.random.default_rng(seed)
    draw = delays(args.delay, rng)
    sample = np.array([draw() for _ in range(2000)])
    gap = float(np.quantile(sample, args.quantile))
    folder = Path(tempfile.mkdtemp(prefix='micro-'))
    try:
        profile = isolation_profile(ROOT/'replay-runtime/gameplay-profile', folder/'profile', maps=[args.map])
        os.environ[PROFILE_ENV] = str(profile)
        path = next((profile/'Maps').rglob('*.map'))
        engine = ROOT/'replay-runtime/game'/f'engine-micro-{os.getpid()}.exe'
        shutil.copy2(BUILD, engine)
        with GeneralsEnv(engine, log_path=folder/'log', observation_format='binary') as env:
            return play(env, path, args, seed, rng, draw, gap)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        engine.unlink(missing_ok=True)


def play(env, path, args, seed, rng, draw, gap):
    state = env.reset(str(path), seed=seed, max_frames=int((args.minutes+1)*3600), opponent_kind='policy',
                      policy_factions=['FactionAmerica', 'FactionGLA'])
    us, them = env.players
    centre = np.array(args.centre, float)
    low, high = (np.array(state['map'][k][:2])+m for k, m in (('extent_low', 30), ('extent_high', -30)))
    side = lambda s, p, kinds: {e['id']: e for e in s['observations'][str(p)]['own_entities']
                                if e['type'] in kinds and e['health'] > 0}
    place = lambda p, template, at, **more: dict(player=p, template=template, position=[float(v) for v in at], **more)
    start = [centre+[40*(i-(args.humvees-1)/2), 0] for i in range(args.humvees)]
    state = env.step({}, ticks=6, reveal=[us, them],
                     spawn=[place(us, HUMVEE, p, riders=[RIDER]*args.riders) for p in start])
    sent, begin, order_at = 0, state['frame'], state['frame']
    lost_at, orders, gaps, foes_seen = [], 0, [], set()
    while not env.done and (state['frame']-begin)/3600 < args.minutes:
        ours, foes = side(state, us, (HUMVEE,)), side(state, them, ENEMIES)
        kills = len(foes_seen-set(foes))
        while len(lost_at) < args.humvees-len(ours):
            lost_at.append(kills)
        if not ours or kills >= args.kills:
            break
        spawn, actions, mine = [], {}, np.array([e['position'][:2] for e in ours.values()])
        if not foes:
            # Back to the middle first; then the next wave, together, from a random side.
            home = centre-mine.mean(0)
            if np.linalg.norm(home) > 60:
                if (state['frame']-begin) % 60 < 6:
                    actions[us] = [dict(kind='move', units=list(ours), position=[float(v) for v in centre])]
                state = env.step(actions, ticks=6)
                continue
            angle = rng.uniform(0, 2*math.pi)
            for i in range(args.wave):
                a = angle+(i-(args.wave-1)/2)*.12
                spawn.append(place(them, ENEMIES[int(rng.integers(2)) if args.enemy == 'both' else args.enemy == 'gattling'],
                                   mine.mean(0)+330*np.array([math.cos(a), math.sin(a)]), angle=a+math.pi))
        else:
            chase = []
            for i, e in foes.items():
                near = min(ours.values(), key=lambda o: math.dist(o['position'][:2], e['position'][:2]))
                chase.append(dict(kind='attack', units=[i], target=near['id']))
            if (state['frame']-begin) % 30 < 6:
                actions[them] = chase[:16]
            if state['frame'] >= order_at:
                wait = draw()
                step = kite(mine, np.array([e['facing'] for e in ours.values()]),
                            np.array([e['position'][:2] for e in foes.values()]), wait if args.known else gap, args.aim, centre)
                goal = np.clip(mine.mean(0)+(0 if step is None else step), low, high)
                actions[us] = [dict(kind='stop', units=list(ours)) if step is None else
                               dict(kind='move', units=list(ours), position=[float(v) for v in goal])]
                gaps.append(wait)
                order_at = state['frame']+round(wait*60)
                orders += 1
        state = env.step(actions, ticks=6, spawn=spawn or None)
        for refused in (f for f in state['action_feedback'] if not f['accepted'] and f['player'] == us):
            raise RuntimeError(f'Refused order: {refused}')
        foes_seen |= set(state.get('spawned') or ()) if spawn else set()
    minutes = (state['frame']-begin)/3600
    ours, foes = side(state, us, (HUMVEE,)), side(state, them, ENEMIES)
    return dict(seed=seed, kills=len(foes_seen-set(foes)), lost=args.humvees-len(ours), lost_at=lost_at, minutes=minutes,
                orders=orders, health=sum(e['health'] for e in ours.values())/(240*args.humvees), mean_gap=statistics.mean(gaps))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--delay', required=True)
    parser.add_argument('--humvees', type=int, default=2)
    parser.add_argument('--riders', type=int, default=5)
    parser.add_argument('--wave', type=int, default=4)
    parser.add_argument('--enemy', choices=('both', 'quad', 'gattling'), default='both')
    parser.add_argument('--kills', type=int, default=200, help='Stop at this many')
    parser.add_argument('--minutes', type=float, default=10)
    parser.add_argument('--aim', type=float, default=191., help='Distance the bot keeps to the nearest enemy')
    parser.add_argument('--quantile', type=float, default=.8, help='The delay it allows for: this share are shorter')
    parser.add_argument('--known', action='store_true', help='The bot knows each delay before it orders')
    parser.add_argument('--games', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--map', default='Tournament Desert')
    parser.add_argument('--centre', type=float, nargs=2, default=(996, 1761),
                        help='Open ground: here every direction is clear for 440')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.parallel) as pool:
        results = list(pool.map(game, [(args, s) for s in range(args.seed, args.seed+args.games)]))
    kills, lost = sum(r['kills'] for r in results), sum(r['lost'] for r in results)
    first = [r['lost_at'][0] if r['lost_at'] else r['kills'] for r in results]
    print(f"{args.delay} | {args.humvees} Humvees v waves of {args.wave} {args.enemy} | {len(results)} games: {kills} kills, "
          f"{lost} Humvees lost ({kills/max(lost, 1):.1f} kills each) | kills before the first loss: median "
          f"{statistics.median(first):.0f} (each game {sorted(first)}) | no loss in {sum(not r['lost'] for r in results)} | "
          f"orders a minute {sum(r['orders'] for r in results)/sum(r['minutes'] for r in results):.0f}, mean gap {statistics.mean(r['mean_gap'] for r in results):.2f} s")
    if args.output:
        args.output.write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}, results=results)), encoding='utf-8')


if __name__ == '__main__':
    main()
