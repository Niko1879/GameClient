"""Head to head between two checkpoints: China mirror, both sides, both evaluation maps, sampled play.

Each game is evaluate_events.py --opponent-kind policy. Checkpoint A is the learning
side; side 1 reverses the actors, so A holds controlled_players[side]. Rerun to
continue: games with a finished summary.json are kept. Each worker slot gets its
own private profile. Refuses to start a game below 3 GiB available and stops all
games below 1 GiB.

  python -B scripts/play_head_to_head.py --a A.npz --b B.npz --output DIR
      [--a-rating 2000 --b-rating 1730 --rating-view mirror]
  All armies: --random-armies 72 plays 72 random matchups on random maps, each twice with the armies swapped.
  An older champion as B, on its own code (foreign_player.py): --b-code replay-runtime/players/78449ead5/scripts
"""
import argparse
import gzip
import json
import os
import random
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cycle_runtime as cycle
from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile, preflight
from pipeline_resources import tree
import rl_engine
import run_prepared_training as runner

MAPS = {'[RANK] TD NoBugsCars ZH v1': 'ed468fe5a5cb4e2145fa0b37bc5d2a1d4eec58b55fba58395deebe9f17dbd083',
        'Tournament Desert': 'db429b884bc593971feb9d545ada1f1d0aea114f2262b052fe46d81f9f034d01',
        # The top-10k training set's commonest map (10.6% of its matches; the TD maps are 3.5%).
        '[RANK] Vendetta ZH v1': 'bb57fdd9ae1a876d3a1296690ae452dadc35b76b8dd4f741ca1bf2231dda5ab4',
        # The ranked 1v1 pool (15 Dec, user: random draws from the whole pool, not Tournament Desert): every 2-start
        # [RANK] map of replay-runtime/profile/Maps (Muddy Madness and Wastelands Dust have 8 starts).
        '[RANK] AKAs Magic ZH v1': 'f395eabdb91b49a4a67393aef70e8b57f3b86030c9a58ee552089a1b38917a7e',
        '[RANK] Arctic Arena ZH v1': '2eb85558096903966136455360519e0a471cc92969c16d64183f37a6eb905235',
        '[RANK] Arctic Lagoon ZH v2': 'd5b03d5b1e181a48683b6b0fced4c9b4933aa43bab7042cefcce8cd16b73c28b',
        '[RANK] Barren Badlands Balanced ZH v2': 'f01daf622b9ecba68e2971cbf64915edb643b34483b44cf1fce13549f6bcab09',
        '[RANK] Battle Plan ZH v1': '89c251dcba4896519fc32eef23c33ef75de98511bf77b6078f52983ed00de559',
        '[RANK] Black Hell ZH v1': '7a577ce06b3b09b82865d24103b0a9aed1efb8a83e6d150dfd0eb7852363160f',
        '[RANK] Blossoming Valley ZH v1': '136a7ef90c87da6e286e8f8c60e7f6e9cddbe69a81fb0d6cf26efe13c85ffba3',
        '[RANK] Blue Hole ZH v1': 'ce59a2d05499a71e3cc6cf8e55f0134d66cc348b76a6304d9c95184e23866fb2',
        '[RANK] Canyon of the Dead ZH v2': '6b4c5940fc74ff154ad3793b0494409250dd2fa6c281d9a53b7a4cf42013ea2f',
        '[RANK] Dammed Scorpion ZH v1': '4682a3a5cdf648129aa2558f5081b989452902470a8640fd5f2b92ee30c59deb',
        '[RANK] Desolated District ZH v1': '78c3ae8a91745bac44749d9350229acbb6eb551ac4e0da8194043ced3571ebe8',
        '[RANK] Drallim Desert ZH v2': 'ad63ae1581a28ec35f9f807918c5ed5c31c0c082c4021d101dfbb7b3baa12cca',
        '[RANK] Egyptian Oasis ZH v1': '5652f588cabe1c49df48695508823d9d69a36e23273702bbfcab51b834636c78',
        '[RANK] Farmlands of the Fallen ZH v1': '729308f4a77a06523039afbd1674e18b8258f2e1997454a70e42d159f6d4545b',
        '[RANK] Hanamura Temple ZH v1': '203157c811528ecbfa35654af9fbc5ce5ff0aa2a882be4add53a5d96e6f91169',
        '[RANK] Imminent Victory ZH v2': 'fcc13e1132044aafa606973bc901e7a72cae17466af54d379d37ecac1ffa29d7',
        '[RANK] Liquid Gold ZH v2': '5528436940ac4673b45473c4bcdcbba31054af09d4ddf097175f09d54cea1e19',
        '[RANK] Mountain Mayhem v2': 'da1c50f2466491185504a153c8899c2ba7d65d94f8e9980a84798981c2666ef0',
        '[RANK] Natural Threats ZH v4': 'c3c1eb638f00acbb3d7c72af567288802b586d18a1122383acd33a535c13076f',
        '[RANK] Sakura Forest II ZH v1': 'd1643108553d93eb5ec4b2b18a33ae8a982bba5f4e502095d7feac210aa0fede',
        '[RANK] Sand Scorpion': '19de5251fcc5c0d43532e462281b13c3ece302e8c4e9e360bc3b6ea59431964e',
        '[RANK] Snowy Drought ZH v5': '56e57f666291ece7ef16c6110329d4e8016dbcf3e6d6c7473e507212beb2e1cf',
        '[RANK] Sovereignty ZH v1': 'e0be856bb23ab941889896cb7c89ddb211554c711112c936385b1eefe22ee13c',
        '[RANK] ZH Carrier is Over v2': '4961257f40d2bd6b9a2fdb11bc4a032e75f2ec39a62ff39f2c9999703dc6d5c7',
}
DEFAULT_MAPS = ('[RANK] TD NoBugsCars ZH v1', 'Tournament Desert')
START_RAM, STOP_RAM = 3*1024**3, 1024**3
FPS = 60


def games(seeds, maps=DEFAULT_MAPS):
    out = []
    # Seed outer, map inner: a run stopped early (DRAIN) has still played every map.
    for s in range(seeds):
        for name in maps:
            m = list(MAPS).index(name)
            for side in (0, 1):
                out.append(dict(name=f'm{m}-s{s}-a{side}', map=name, side=side, seed=902000+100*m+s))
    return out


def random_army_games(matchups, armies, maps, seed=0, base=None, against=None):
    """Random armies with a reverse game (user, 26 Dec): A's X against B's Y, then B's X against A's Y, the armies
    keeping their player slots, map and game seed, so neither model gains from an army, matchup or slot.
    Every 12 matchups deal each army twice; maps are drawn the same way. More matchups only add to the list.

    base ('USA', 'China', 'GLA'): A always plays that faction's armies and B the others', each matchup once from each
    player slot. Two runs with the same seed play the same games, to compare two settings of A.
    against: with base, B plays only this faction's armies, and every pair of armies comes up equally often."""
    from generals_identity import base_players
    own = armies if base is None else base_players(base)
    pairs = against and [(x, y) for x in own for y in base_players(against)]
    rng, out, decks = random.Random(seed), [], {}

    def draw(kind, values):
        if not decks.get(kind):
            decks[kind] = rng.sample(sorted(values), len(values))
        return decks[kind].pop()

    for k in range(matchups):
        if pairs:
            x, y = draw('pair', pairs)
        else:
            x = draw('x', own)
            y = draw('y', [f for f in armies if base is None or f not in own])
        name = draw('map', maps)
        for side in (0, 1):
            out.append(dict(name=f'r{k:03}-a{side}', map=name, side=side, seed=950000+1000*seed+k, matchup=k,
                            a_faction=(x, y)[side and base is None], b_faction=(y, x)[side and base is None]))
    return out


# The APM input for each faction's armies: the mean of its confirmed 2000+ players over every order (27 Dec 2026), well
# inside what the model met in training. One number for all (50) had USA play at two thirds of its players' pace.
FACTION_APM = {'USA': 75, 'GLA': 69, 'China': 63}


def game_apm(faction, given, by_faction):
    """A side's APM input: the one given, else its faction's with --faction-apm, else None (the play default)."""
    from generals_identity import PLAYER_FACTIONS
    return FACTION_APM[PLAYER_FACTIONS[faction][0]] if given is None and by_faction else given


def random_army_summary(results):
    """Finished matchups by result (both games to one model, or shared), and each army's [wins, games] per model."""
    pairs, armies = {}, {}
    for r in results:
        game = r['game']
        pairs.setdefault(game['matchup'], []).append(r['outcome'])
        for key in ('a', 'b'):
            record = armies.setdefault(game[key+'_faction'], dict(a=[0, 0], b=[0, 0]))[key]
            record[0] += r['outcome'] == key.upper()
            record[1] += 1
    done = [sorted(p) for p in pairs.values() if len(p) == 2]
    a, b = done.count(['A', 'A']), done.count(['B', 'B'])
    return dict(matchups=dict(A_both=a, B_both=b, other=len(done)-a-b), armies=dict(sorted(armies.items())))


def side_stats(path, player):
    """Per-player stats (game_stats.SideStats) from a recorded trajectory (--trajectories)."""
    from game_stats import SideStats
    stats = SideStats(player)
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('record') == 'transition':
                stats.update(row['observations'], row['next_observations'], row['next_frame'], row['action_feedback'],
                             row['actions'])
    return stats.result()


def finish(game, output, label):
    """The game's result. evaluate_events gathers the side stats as it plays (summary['side_stats']) unless
    the game kept its trajectory (--trajectories), which they are then read from."""
    summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    packed = output/'episode.jsonl.gz'
    controlled = summary.get('controlled_players') or json.loads(gzip.open(packed, 'rt').readline())['controlled_players']
    a, b = controlled[game['side']], controlled[1-game['side']]
    ra = summary['rewards'][str(a)]
    outcome = 'time limit' if summary['truncated'] else ('A' if ra > 0 else 'B' if ra < 0 else 'draw')
    stats = summary.get('side_stats') or {str(p): side_stats(packed, p) for p in (a, b)}
    return dict(game=game, outcome=outcome, minutes=summary['frame']/FPS/60,
                a_player=a, b_player=b, a=stats[str(a)], b=stats[str(b)],
                scheduling=summary.get('event_scheduling'), labels=label)


def start_inference_servers(args, output, frozen):
    """One inference_server.py per checkpoint, serving every game: {'a': (process, log, address), 'b': ...}.
    A GPU body pass costs about the same for 1 look as for 32 (28 Nov, RX 6750 XT: ~30-50 ms per pass), so
    each model's looks from all games batch together, and the two models run in parallel."""
    import secrets
    from inference_server import KEY_ENV
    os.environ[KEY_ENV] = secrets.token_hex(16)  # inherited by the servers and every game
    if cycle.digest(frozen['a']) == cycle.digest(frozen['b']):
        # Self-play: both sides of a game on one server, so their looks share each batch (frozen['b'] then names
        # a's file). A server is one CPU thread for each look's heads and unpickling (6 Dec: ~170 looks/s at batch 7,
        # idle 0.3%), so --servers N runs N of them and deals games out by worker slot.
        frozen['b'] = frozen['a']
        servers = {'pool': [start_inference_server(args, output, [frozen['a']], f'a{i}') for i in range(args.servers)]}
    else:
        servers = {key: start_inference_server(args, output, [frozen[key]], key) for key in ('a', 'b')}
    if 'production' in frozen:  # A mix (--a-production) whose other half plays B asks B's server.
        shared = 'b' in servers and not args.b_code and cycle.digest(frozen['production']) == cycle.digest(frozen['b'])
        if shared:
            frozen['production'] = frozen['b']
        servers['production'] = servers['b'] if shared else start_inference_server(args, output, [frozen['production']], 'production')
    return servers


def start_inference_server(args, output, checkpoints, index):
    """One inference_server.py for these checkpoints: (process, log, address). B's is its own code's (--b-code)."""
    scripts = Path(args.b_code).resolve() if index == 'b' and args.b_code else ROOT/'scripts'
    ready = output/f'inference-ready-{index}.json'
    ready.unlink(missing_ok=True)
    # The GPU needs the ROCm torch build; the CPU server uses this interpreter.
    python = ROOT/'.venv-torch-rocm/Scripts/python.exe' if args.inference_device == 'cuda' else Path(sys.executable)
    log = (output/'logs'/f'inference-server-{index}.log').open('w', encoding='utf-8')
    command = [str(python), '-B', str(scripts/'inference_server.py'), '--device', args.inference_device,
               '--ready', str(ready)]
    for checkpoint in checkpoints:
        command += ['--checkpoint', str(checkpoint)]
    if getattr(args, 'surrender_critic', None) and index.startswith('a'):
        command += ['--critic', str(Path(args.surrender_critic).resolve()), '--critic-init', str(Path(args.surrender_init).resolve())]
    process = subprocess.Popen(command, cwd=scripts.parent, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    disable_power_throttling(int(process._handle))
    deadline = time.monotonic()+300
    while not (ready.exists() and ready.stat().st_size):
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            raise SystemExit(f'Inference server did not start; see {log.name}')
        time.sleep(1)
    port = json.loads(ready.read_text(encoding='utf-8'))['port']
    print(json.dumps({'event': 'inference_server', 'index': index, 'device': args.inference_device, 'port': port}),
          flush=True)
    return process, log, f'127.0.0.1:{port}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--a', required=True)
    parser.add_argument('--b', required=True)
    parser.add_argument('--a-production', metavar='CHECKPOINT', help='A is a mix: this model decides all but unit control, which is --a\'s '
                        '(production.py); with --inference-device or --inference-address')
    from production import GROUPS
    parser.add_argument('--a-production-groups', nargs='+', choices=tuple(GROUPS), help='Only these from --a-production (default: all)')
    parser.add_argument('--b-code', metavar='DIR', help="B plays on this older checkout's scripts folder (foreign_player.py)")
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, default=5, help='Seeds per map; each seed is played from both sides')
    parser.add_argument('--parallel', type=int, default=4,
                        help='Games at once to start with. OUTPUT/parallel.txt holds the live count, reread every few '
                             'seconds (play_vs_hard_ai.py parallel FILE N): lowering it lets running games finish')
    parser.add_argument('--observation-format', choices=('json', 'binary', 'both'), default='json',
                        help="The engine's observations (evaluate_events): binary costs far less CPU; both checks them equal")
    parser.add_argument('--maps', nargs='+', choices=sorted(MAPS),
                        help='Maps to play (default: the two Tournament Desert evaluation maps; with --random-armies all)')
    parser.add_argument('--random-armies', type=int, metavar='N', help='Instead of --seeds and the factions: N random '
                        'army matchups on random maps, each played twice with the armies swapped between A and B')
    parser.add_argument('--random-armies-seed', type=int, default=0, help='Another draw of armies and maps')
    parser.add_argument('--a-base-faction', choices=('China', 'USA', 'GLA'), help="With --random-armies: A plays only this "
                        "faction's armies and B only the others', without the swap")
    parser.add_argument('--b-base-faction', choices=('China', 'USA', 'GLA'), help="With --a-base-faction: B plays only this one's armies, "
                        'every pair of armies equally often (exactly so at a multiple of 16)')
    parser.add_argument('--minutes', type=float, default=20)
    parser.add_argument('--stagger', type=float, default=20,
                        help='Seconds between game starts: loading two checkpoints peaks well above a running game, '
                             'and simultaneous starts tripped the 1 GiB guard (12 Nov)')
    parser.add_argument('--a-rating', type=float, help='Rating input of A (default: the live play rating)')
    parser.add_argument('--b-rating', type=float, help='Rating input of B (default: the live play rating)')
    parser.add_argument('--rating-view', choices=('true', 'mirror'), default='true',
                        help="Opponent rating each side conditions on: the other's (true) or its own (mirror)")
    parser.add_argument('--a-apm', type=float, help='Pace of A (evaluate_events --apm)')
    parser.add_argument('--b-apm', type=float, help='Pace of B')
    parser.add_argument('--faction-apm', action='store_true', help='A side without its own --a-apm or --b-apm plays at '
                        'its army\'s: '+', '.join(f'{k} {v}' for k, v in FACTION_APM.items()))
    parser.add_argument('--a-constant-pace', action='store_true', help='A acts at its APM rate, never no-op (evaluate_events --constant-pace)')
    parser.add_argument('--b-constant-pace', action='store_true', help='The same for B')
    parser.add_argument('--a-pace-bias', type=float, default=0., help='Paced A: order rate x exp(bias) in every state, '
                        'APM input unchanged (evaluate_events --pace-bias)')
    parser.add_argument('--b-pace-bias', type=float, default=0., help='The same for B')
    parser.add_argument('--look-ms', type=float, help='Game time between looks of both sides (evaluate_events --look-ms)')
    parser.add_argument('--b-look-ms', type=float, help='Another look interval for B')
    for side in 'ab':
        parser.add_argument(f'--{side}-longest-look-ms', type=float,
                            help='This side doubles its look interval with every wait, up to this (--longest-look-ms)')
        parser.add_argument(f'--{side}-delay-cap-ms', type=float,
                            help='This side plays with action delay, asleep at most this long (--delay-cap-ms)')
        parser.add_argument(f'--{side}-delay-steadiness', type=float,
                            help='Its delays are less random the higher this is, at the same mean (--delay-steadiness)')
    parser.add_argument('--a-choice-floor', type=float, help='A never takes a choice less than this share as likely as the likeliest '
                        '(evaluate_events --choice-floor)')
    parser.add_argument('--a-place-top-p', type=float, help="A's places come from the likeliest ones (evaluate_events --place-top-p)")
    parser.add_argument('--a-lag-ms', type=float, default=0., help="A's orders reach the game this late (evaluate_events --lag-ms)")
    parser.add_argument('--a-rating-input', action='store_true',
                        help='A was trained with the rating input (its run directory holds RATING_INPUT)')
    parser.add_argument('--b-rating-input', action='store_true', help='B was trained with the rating input')
    from generals_identity import PLAYER_FACTIONS
    parser.add_argument('--a-faction', choices=tuple(PLAYER_FACTIONS), default='FactionChina', help='Faction of A')
    parser.add_argument('--b-faction', choices=tuple(PLAYER_FACTIONS), default='FactionChina', help='Faction of B')
    parser.add_argument('--device', help='Torch inference device passed to evaluate_events (cuda needs the ROCm '
                        'venv); default: the NumPy policy on the CPU')
    parser.add_argument('--no-replays', dest='record_replays', action='store_false',
                        help='Skip the viewable games/<name>/episode.rep (~30 KB) each game keeps by default '
                             '(evaluate_events --record-replay); a replay can be watched or re-exported later')
    parser.add_argument('--critic-snapshots', action='store_true', help="Keep every player's view each 2 s, as the RL games do "
                        '(critic/<name>.jsonl.gz, ~4 MB a game): what was made, where it was and how long it lived')
    parser.add_argument('--inference-device', choices=('cpu', 'cuda'),
                        help='One batched inference server (inference_server.py) for every game, on this device (cuda = '
                             'the ROCm GPU): games load no weights or torch, so more fit; --device is then unused')
    parser.add_argument('--servers', type=int, default=1,
                        help='Self-play (A and B the same checkpoint) with --inference-device: inference servers to run')
    parser.add_argument('--inference-address', action='append', default=[],
                        help='Inference servers already running (HOST:PORT, repeatable; e.g. a cloud GPU through an '
                             'SSH tunnel), each serving both checkpoints; their key in GENERALS_INFERENCE_KEY')
    parser.add_argument('--trajectories', action='store_true',
                        help='Keep each game\'s full trajectory (games/<name>/episode.jsonl.gz, ~0.5 GB per 2 game minutes '
                             'before compression); by default the side stats are gathered during play and none is written')
    args = parser.parse_args()
    if args.random_armies is not None and (args.random_armies < 1 or (args.a_faction, args.b_faction) != ('FactionChina',)*2):
        raise SystemExit('--random-armies needs a positive count and no --a-faction or --b-faction')
    if args.a_base_faction and not args.random_armies:
        raise SystemExit('--a-base-faction needs --random-armies')
    if args.b_base_faction and not args.a_base_faction:
        raise SystemExit('--b-base-faction needs --a-base-faction')
    if args.critic_snapshots and not (args.record_replays and args.observation_format == 'binary'):
        raise SystemExit('--critic-snapshots needs replays and --observation-format binary')
    if not args.maps:
        args.maps = list(MAPS if args.random_armies else DEFAULT_MAPS)
    if args.a_production and not (args.inference_device or args.inference_address):
        raise SystemExit('--a-production needs --inference-device or --inference-address')
    if args.a_production_groups and not args.a_production:
        raise SystemExit('--a-production-groups needs --a-production')
    disable_power_throttling()
    models = {'a': args.a, 'b': args.b, **({'production': args.a_production} if args.a_production else {})}
    for key, model in models.items():
        side = 'b' if key == 'b' else 'a'
        marked = (Path(model).parent/'RATING_INPUT').exists()
        if marked != getattr(args, side+'_rating_input'):
            raise SystemExit(f'{model}: RATING_INPUT marker {"present" if marked else "absent"}; '
                             f'pass --{side}-rating-input exactly when the model was trained with the rating input')
    engine_path = rl_engine.ENGINE
    output = Path(args.output).resolve()
    (output/'logs').mkdir(parents=True, exist_ok=True)
    frozen = {}
    for key, model in models.items():
        frozen[key] = output/f'{key}.npz'
        if not frozen[key].exists():
            shutil.copy2(model, frozen[key])
    meta = dict(a=str(Path(args.a).resolve()), b=str(Path(args.b).resolve()),
                a_sha256=cycle.digest(frozen['a']), b_sha256=cycle.digest(frozen['b']),
                **({'b_code': str(Path(args.b_code).resolve())} if args.b_code else {}),
                **({'a_production': dict(sha256=cycle.digest(frozen['production']), groups=args.a_production_groups)} if args.a_production else {}),
                engine=str(engine_path), engine_sha256=cycle.digest(engine_path), minutes=args.minutes,
                **({'maps': list(args.maps)} if tuple(args.maps) != DEFAULT_MAPS else {}),
                **({'factions': dict(a=args.a_faction, b=args.b_faction)}
                   if (args.a_faction, args.b_faction) != ('FactionChina', 'FactionChina') else {}),
                **({'random_armies_seed': args.random_armies_seed} if args.random_armies else {}),
                **({'a_base_faction': args.a_base_faction} if args.a_base_faction else {}),
                **({'b_base_faction': args.b_base_faction} if args.b_base_faction else {}),
                ratings=dict(a=args.a_rating, b=args.b_rating, view=args.rating_view,
                             **({'a_input': True} if args.a_rating_input else {}),
                             **({'b_input': True} if args.b_rating_input else {})),
                **({'apm': dict(a=args.a_apm, b=args.b_apm)} if (args.a_apm, args.b_apm) != (None, None) else {}),
                **({'faction_apm': FACTION_APM} if args.faction_apm else {}),
                **({'look_ms': args.look_ms} if args.look_ms is not None else {}),
                **({'looks': dict(b=args.b_look_ms, a_longest=args.a_longest_look_ms, b_longest=args.b_longest_look_ms)}
                   if (args.b_look_ms, args.a_longest_look_ms, args.b_longest_look_ms) != (None,)*3 else {}),
                **({'delay_cap_ms': dict(a=args.a_delay_cap_ms, b=args.b_delay_cap_ms)}
                   if args.a_delay_cap_ms or args.b_delay_cap_ms else {}),
                **({'delay_steadiness': dict(a=args.a_delay_steadiness, b=args.b_delay_steadiness)}
                   if (args.a_delay_steadiness, args.b_delay_steadiness) != (None, None) else {}),
                **({'a_lag_ms': args.a_lag_ms} if args.a_lag_ms else {}),
                **({'a_choices': dict(floor=args.a_choice_floor, place_top_p=args.a_place_top_p)} if args.a_choice_floor or args.a_place_top_p else {}),
                **({'constant_pace': dict(a=args.a_constant_pace, b=args.b_constant_pace)}
                   if args.a_constant_pace or args.b_constant_pace else {}),
                **({'pace_bias': dict(a=args.a_pace_bias, b=args.b_pace_bias)}
                   if args.a_pace_bias or args.b_pace_bias else {}))
    previous = cycle.load(output/'meta.json')
    if previous and (any(previous.get(k) != meta.get(k) for k in ('a_sha256', 'b_sha256', 'b_code', 'engine_sha256', 'minutes', 'maps', 'random_armies_seed', 'a_base_faction', 'b_base_faction', 'apm', 'faction_apm', 'a_lag_ms', 'look_ms', 'looks', 'delay_cap_ms', 'delay_steadiness', 'constant_pace', 'pace_bias', 'a_choices', 'a_production'))
                     or previous.get('ratings', dict(a=None, b=None, view='true')) != meta['ratings']):
        raise SystemExit('Output directory holds a different matchup; use a new --output')
    cycle.save(output/'meta.json', meta)

    runtime = output/'runtime'
    if not runtime.exists():
        rl_engine.stage(runtime)
    engine = runtime/engine_path.name
    assert cycle.digest(engine) == meta['engine_sha256']
    profiles = {}

    def profile_for(slot):
        """Slot's private profile, made when the slot first plays (the game count can rise while running)."""
        if slot not in profiles:
            profile = output/f'profile-{slot}'
            if not (profile/'Maps').is_dir():
                isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=list(args.maps))
            for name, sha in ((n, MAPS[n]) for n in args.maps):
                assert cycle.digest(profile/'Maps'/name/(name+'.map')) == sha
            rl_engine.write_settings(profile, runtime)
            preflight(engine, profile, output/'logs'/f'preflight-{slot}.log', 120)
            profiles[slot] = profile
        return profiles[slot]

    from play_vs_hard_ai import read_parallel, set_parallel
    parallel_file = output/'parallel.txt'
    set_parallel(parallel_file, args.parallel)
    wanted = args.parallel
    profile_for(0)  # A broken engine or profile stops the run here, before the servers load.

    results_path = output/'results.json'
    results = {r['game']['name']: r for r in (cycle.load(results_path) or [])}
    planned = (random_army_games(args.random_armies, PLAYER_FACTIONS, args.maps, args.random_armies_seed, args.a_base_faction,
                                 args.b_base_faction)
               if args.random_armies else games(args.seeds, args.maps))
    todo = [g for g in planned if g['name'] not in results]
    failures = {}  # game name -> failed attempts; a failed game is retried later, not fatal for the others
    running = {}  # slot -> (game, process, family, log, start)
    frames = str(round(args.minutes*60*FPS))
    if args.inference_address:
        # Games name models by sha256, so one server can hold both checkpoints (inference_server --checkpoint A
        # --checkpoint B; 7 Dec: u4 vs v16 on the rented GPU).
        if cycle.digest(frozen['a']) == cycle.digest(frozen['b']):
            frozen['b'] = frozen['a']
        servers = {'pool': [(None, None, address) for address in args.inference_address]}
    else:
        servers = start_inference_servers(args, output, frozen) if args.inference_device and todo else {}
    try:
        while todo or running:
            if todo and (output/'DRAIN').exists():
                todo.clear()  # Finish the games under way, start no more (RL actors swapping checkpoints).
                print(json.dumps({'event': 'draining', 'running': len(running)}), flush=True)
            available = tree().get('available_ram_bytes', 0)
            if available < STOP_RAM:
                raise SystemExit('Under 1 GiB of RAM available; stopped. Rerun to continue.')
            wanted = read_parallel(parallel_file, wanted)
            for slot in range(wanted):
                # A count, not slot numbers: after lowering it, games in higher slots finish before new ones start.
                if slot in running or not todo or len(running) >= wanted or tree().get('available_ram_bytes', 0) < START_RAM:
                    continue
                game = todo.pop(0)
                folder = output/'games'/game['name']
                if folder.exists():
                    shutil.rmtree(folder)  # an unfinished earlier attempt
                folder.parent.mkdir(exist_ok=True)
                profile = profile_for(slot)
                # A game killed mid-recording (abort, crash) leaves its Last Replay behind, and
                # evaluate_events --record-replay then finds more than one (13 Nov): clear them first.
                for stale in (profile/'Replays').glob('00000000*.rep'):
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                map_path = profile/'Maps'/game['map']/(game['map']+'.map')
                command = [sys.executable, '-B', str(ROOT/'scripts/evaluate_events.py'),
                           '--checkpoint', str(frozen['a']), '--opponent', str(frozen['b']),
                           '--exe', str(engine), '--mod-ini-crc', str(rl_engine.INI_CRC),
                           '--map', str(map_path), '--opponent-kind', 'policy',
                           '--learning-side', str(game['side']), '--seed', str(game['seed']),
                           '--max-frames', frames, '--ticks', '6', '--output', str(folder),
                           '--rating-view', args.rating_view, '--observation-format', args.observation_format,
                           '--faction', game.get('a_faction', args.a_faction),
                           '--opponent-policy-faction', game.get('b_faction', args.b_faction)]
                if args.b_code:
                    command += ['--opponent-code', str(Path(args.b_code).resolve())]
                if args.a_rating is not None:
                    command += ['--rating', str(args.a_rating)]
                if args.b_rating is not None:
                    command += ['--opponent-rating', str(args.b_rating)]
                for flag, side in (('--apm', 'a'), ('--opponent-apm', 'b')):
                    apm = game_apm(game.get(side+'_faction', getattr(args, side+'_faction')), getattr(args, side+'_apm'),
                                   args.faction_apm)
                    if apm is not None:
                        command += [flag, str(apm)]
                if args.look_ms is not None:
                    command += ['--look-ms', str(args.look_ms)]
                for flag, value in (('--opponent-look-ms', args.b_look_ms), ('--longest-look-ms', args.a_longest_look_ms),
                                    ('--opponent-longest-look-ms', args.b_longest_look_ms),
                                    ('--delay-cap-ms', args.a_delay_cap_ms), ('--opponent-delay-cap-ms', args.b_delay_cap_ms),
                                    ('--delay-steadiness', args.a_delay_steadiness),
                                    ('--choice-floor', args.a_choice_floor), ('--place-top-p', args.a_place_top_p),
                                    ('--opponent-delay-steadiness', args.b_delay_steadiness)):
                    if value is not None:
                        command += [flag, str(value)]
                if args.a_lag_ms:
                    command += ['--lag-ms', str(args.a_lag_ms)]
                if args.a_constant_pace:
                    command += ['--constant-pace']
                if args.b_constant_pace:
                    command += ['--opponent-constant-pace']
                if args.a_pace_bias:
                    command += ['--pace-bias', str(args.a_pace_bias)]
                if args.b_pace_bias:
                    command += ['--opponent-pace-bias', str(args.b_pace_bias)]
                if args.record_replays:
                    command += ['--record-replay']
                if args.critic_snapshots:
                    command += ['--critic-export', '--critic-interval-ms', '2000',
                                '--critic-snapshots', str(output/'critic'/(game['name']+'.jsonl.gz'))]
                if not args.trajectories:
                    command += ['--no-trajectory']
                if servers:
                    a, b = ((servers['pool'][slot % len(servers['pool'])],)*2 if 'pool' in servers
                            else (servers['a'], servers['b']))
                    command += ['--inference-server', a[2], '--opponent-inference-server', b[2]]
                    if args.a_production:
                        command += ['--production', str(frozen['production']), '--production-server', servers.get('production', a)[2]]
                        if args.a_production_groups:
                            command += ['--production-groups', *args.a_production_groups]
                if args.device:
                    command += ['--device', args.device]
                if args.a_rating_input:
                    command += ['--rating-input']
                if args.b_rating_input:
                    command += ['--opponent-rating-input']
                os.environ[PROFILE_ENV] = str(profile.resolve())
                log = (output/'logs'/(game['name']+'.log')).open('w', encoding='utf-8')
                process, family = runner.spawn_owned_python(command, log)
                running[slot] = (game, process, family, log, time.monotonic())
                print(json.dumps({'event': 'started', 'game': game['name'], 'slot': slot}), flush=True)
                # The next start sees this one's load peak in available RAM; with the server, games load no models.
                time.sleep(2 if servers else args.stagger)
            for slot, (game, process, family, log, start) in list(running.items()):
                if process.poll() is None:
                    continue
                family.close()
                log.close()
                del running[slot]
                folder = output/'games'/game['name']
                if process.returncode:
                    failures[game['name']] = failures.get(game['name'], 0)+1
                    print(json.dumps({'event': 'game_failed', 'game': game['name'], 'attempt': failures[game['name']],
                                      'log': log.name}), flush=True)
                    if failures[game['name']] < 3:
                        todo.append(game)  # retried after the others
                    continue
                raw = folder/'episode.jsonl'
                if args.trajectories:
                    with raw.open('rb') as source, gzip.open(folder/'episode.jsonl.gz', 'wb', compresslevel=6) as target:
                        shutil.copyfileobj(source, target, 1024*1024)
                    raw.unlink()
                result = finish(game, folder, None)
                result['wall_seconds'] = time.monotonic()-start
                results[game['name']] = result
                cycle.save(results_path, sorted(results.values(), key=lambda r: r['game']['name']))
                print(json.dumps({'event': 'finished', 'game': game['name'], 'outcome': result['outcome'],
                                  'minutes': round(result['minutes'], 1)}), flush=True)
            time.sleep(3)
    finally:
        for game, process, family, log, start in running.values():
            family.close()
            if process.poll() is None:
                process.kill()
            log.close()
        for process, log, _ in [*servers.pop('pool', ()), *servers.values()]:
            if process is not None:  # not the --inference-address servers, which this run did not start
                process.kill(); process.wait(); log.close()
    tally = {}
    for r in results.values():
        tally[r['outcome']] = tally.get(r['outcome'], 0)+1
    summary = {'random_armies': random_army_summary(results.values())} if args.random_armies else {}
    print(json.dumps({'event': 'all_games_done', 'tally': tally, **summary, 'results': str(results_path)}), flush=True)


if __name__ == '__main__':
    main()
