"""Launch a windowed game with the locally trained Zero Hour policy.

By default on the playtest engine (preset win32-vcpkg-playtest: GeneralsOnline's widescreen camera, refuses -headless)
in its own runtime, replay-runtime/playtest, which has the real Miles mss32.dll (the shared runtime's is a silent
stub). Playtesting only: exports and simulations never use either. --training-engine plays on the training build.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime

import ground_distance
from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile
from evaluate_events import evaluate, make_parser
from event_policy import DECISION_LOG_ENV
from event_schedule import step_ticks
from generals_env import EngineClosed, placement_options
from generals_policy import OBSERVATION_VERSION
from prepared_io import _digest
from replay_bootstrap import check_live_rules

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.cache'
GAME = ROOT/'replay-runtime/game'
PROFILE = ROOT/'replay-runtime/gameplay-profile'
CHECKPOINT = CACHE/'rl18/update1/u1-a/latest.npz'  # the newest generation that won its tests
BUILD = ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe'
PLAYTEST_BUILD = ROOT/'build/win32-vcpkg-playtest/GeneralsMD/Release/GeneralsOnlineZH.exe'
PLAYTEST_GAME = ROOT/'replay-runtime/playtest'
# Generals Online's current official release with our AI (branch ai-genonline-play, 28 Dec 2026): its game logic is that
# release's, so its recordings play back on the official client. A new release that changes the logic needs a new port.
OFFICIAL_RELEASE = '366BD4F4'  # genonline_conversion.RELEASES: v2026.12.5
OFFICIAL_BUILD = ROOT.parent/'genonline-play/build/win32-vcpkg-playtest/GeneralsMD/Release/genonline_zerohour.exe'
OFFICIAL_GAME = ROOT/'replay-runtime/genonline-play'
OFFICIAL_REPLAYS = ROOT/'replay-watch/official'
SKIRMISH_REPLAYS = ROOT/'replay-watch/skirmish'
# The retail install's Miles Sound System DLL (the shared runtime ships a silent stub).
REAL_MSS = Path(r'C:\Program Files\EA Games\Command and Conquer Generals Zero Hour\Command and Conquer Generals Zero Hour\mss32.dll')
DEFAULT_MAP = PROFILE/'Maps/Tournament Desert/Tournament Desert.map'


def configure_gpu_cache():
    os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
    for variable, name in (('MIOPEN_USER_DB_PATH', 'user-db'), ('MIOPEN_CUSTOM_CACHE_DIR', 'kernels')):
        path = CACHE/'miopen'/name
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(path))


def playtest_runtime():
    """replay-runtime/playtest: a linked copy of the game runtime with sound (a real, unlinked mss32.dll)."""
    from engine_runtime import clone_file
    marker = PLAYTEST_GAME/'PLAYTEST_ONLY.txt'
    if not marker.exists():
        shutil.copytree(GAME, PLAYTEST_GAME, copy_function=clone_file, dirs_exist_ok=True,
                        ignore=lambda d, names: [n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp', '.jsonl'))])
        target = PLAYTEST_GAME/'mss32.dll'
        target.unlink(missing_ok=True)  # a hard link to the shared stub: never write through it
        shutil.copyfile(REAL_MSS, target)
        marker.write_text('Playtest runtime (scripts/play_headed.py): headed play only, never exports or simulations.' + chr(10))
    return PLAYTEST_GAME


def official_runtime():
    """replay-runtime/genonline-play: the official release's data packs and libraries, with sound. Headed play only."""
    import genonline_conversion as go
    source = go.engine_path(OFFICIAL_RELEASE).parent
    if not (OFFICIAL_GAME/'PLAYTEST_ONLY.txt').exists():
        shutil.copytree(source, OFFICIAL_GAME, dirs_exist_ok=True, ignore=lambda d, names: [n for n in names if n.endswith('.exe')])
        shutil.copyfile(REAL_MSS, OFFICIAL_GAME/'mss32.dll')
        (OFFICIAL_GAME/'PLAYTEST_ONLY.txt').write_text('scripts/play_headed.py --official: headed play only.' + chr(10))
    if not (OFFICIAL_GAME/'MSS').exists():  # Miles' decoders and 3D providers: without them the game is silent
        shutil.copytree(GAME/'MSS', OFFICIAL_GAME/'MSS')
    return OFFICIAL_GAME


def own_maps(profile, folders=None):
    """Copy the maps in the user's own Zero Hour data folder that the private profile lacks, so a downloaded map goes in
    one place for the official client and for these launchers. Only read there."""
    name = 'Command and Conquer Generals Zero Hour Data/Maps'
    folders = folders or [Path.home()/'OneDrive/Documents'/name, Path.home()/'Documents'/name]
    added = []
    for source in (p for folder in folders if folder.is_dir() for p in sorted(folder.iterdir())):
        target = profile/'Maps'/source.name
        if source.is_dir() and not target.exists() and (source/(source.name+'.map')).is_file():
            shutil.copytree(source, target)
            added.append(source.name)
    return added


def keep_replays(process, folder, kept=OFFICIAL_REPLAYS):
    """Copy each game's Last Replay to `kept` while the game runs (the next game overwrites it), under the time it began."""
    kept.mkdir(parents=True, exist_ok=True)
    names, sizes = {}, {p: p.stat().st_mtime_ns for p in folder.glob('00000000*.rep')}  # left by an earlier session
    while True:
        running = process.poll() is None
        for path in folder.glob('00000000*.rep'):
            try:
                stamp, data = path.stat().st_mtime_ns, path.read_bytes()
            except OSError:
                continue  # being written
            if sizes.get(path) == stamp or len(data) < 1024:
                continue
            sizes[path] = stamp
            game = hashlib.sha256(data[96:600]).hexdigest()  # past the fields filled in at the end: date, map, seed, players
            name = names.setdefault(game, datetime.now().strftime('AI %Y-%m-%d %H.%M.%S.rep'))
            (kept/name).write_bytes(data)
        if not running:
            return sorted(names.values())
        time.sleep(5)


def mod_runtime(base, mod):
    """replay-runtime/<base>-<mod>: a linked copy of `base` with a script AI mod on top (play_vs_hard_ai --mod's
    layout: DIR/INI/** over Data/INI, DIR/SkirmishScripts.scb as Data/Scripts/SkirmishScripts.scb). Headed play only."""
    from engine_runtime import clone_file
    mod = Path(mod).resolve()
    target = base.parent/f"{base.name}-{mod.parent.name.lower().replace(' ', '-')}-{mod.name}"
    marker = target/'MOD_RUNTIME.txt'
    if not marker.exists():
        shutil.copytree(base, target, copy_function=clone_file, dirs_exist_ok=True,
                        ignore=lambda d, names: [n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp', '.jsonl'))])
        files = [(mod/'SkirmishScripts.scb', target/'Data/Scripts/SkirmishScripts.scb')]
        files += [(p, target/'Data'/p.relative_to(mod)) for p in sorted((mod/'INI').rglob('*')) if p.is_file()]
        for source, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.unlink(missing_ok=True)  # a cloned file is a hard link to the shared original: never write through it
            shutil.copyfile(source, destination)
        marker.write_text(f'{base.name} with the script AI mod {mod} (scripts/play_headed.py --mod): headed play only.' + chr(10))
    return target


def staged_engine(build, game=GAME):
    digest = _digest(build)
    target = game/f'engine-headed-{digest[:16]}.exe'
    if not target.exists():
        # The replay keeps using this build even after the next local compilation.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=game, suffix='.tmp', delete=False) as temp:
            temporary = Path(temp.name)
        try:
            shutil.copyfile(build, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def army_apm(faction, given=None):
    """The APM input: the one given, else the army's (play_head_to_head.FACTION_APM)."""
    from play_head_to_head import game_apm
    return game_apm(faction, given, True)


def skirmish_worker(checkpoint, rating, device, apm, look_ms, pace_bias=0., longest_look_ms=None, delay_cap_ms=None,
                    steadiness=None, ini_crc=None):
    """The engine owns the process and sends one observation at a time, of one slot or (AI against AI) of both."""
    from evaluate_events import configure_timing
    from policy_checkpoints import actor_class, live_policy, load_policy

    def receive(line):
        if not line.startswith('GAI '):
            raise ValueError('Expected a GAI message from the engine')
        return json.loads(line[4:])

    request_id = 1

    def send(command, **payload):
        nonlocal request_id
        print(json.dumps(dict(request_id=request_id, command=command, **payload), allow_nan=False), flush=True)
        request_id += 1

    ready = receive(sys.stdin.readline())
    if ready['event'] != 'ready' or ready['protocol_version'] != 1:
        raise ValueError('Unsupported Neural AI handshake')
    policy, _, document = load_policy(checkpoint)
    policy.rating_input = (checkpoint.parent/'RATING_INPUT').is_file()
    deployment = document['metadata']['deployment']
    if ini_crc is not None:  # another release's rules, declared by the launcher (--official)
        deployment = {**deployment, 'engine_ini_crc': ini_crc}
    check_live_rules(ready, deployment)
    if ready['observation_policy']['version'] != OBSERVATION_VERSION or policy.config['placement_mode'] != 'fast':
        raise ValueError('Neural AI requires the current observation contract and fast build placement')
    live = live_policy(policy, device=device)
    live.constant_pace, live.pace_bias = False, pace_bias
    seed = int.from_bytes(os.urandom(4), 'little')  # another game each time, as in a lobby

    def player_actor(number, own, enemy):
        actor = actor_class(policy)(live, seed+number)
        configure_timing(actor, army_apm(own, apm), look_ms, longest_look_ms, delay_cap_ms, steadiness)
        actor.configure_clock(ready['ticks_per_second'])
        actor.configure_ratings(rating, rating)
        actor.configure_enemy(enemy)
        return actor

    send('start')
    actors = {}
    # The first two minutes of what the model saw, one file per game (the newest 5 kept),
    # so an odd opening can be compared against headless games afterwards.
    traces = Path(os.environ[PROFILE_ENV])/'neural-ai-traces'
    traces.mkdir(exist_ok=True)
    for old in sorted(traces.glob('*.jsonl'))[:-4]:
        old.unlink(missing_ok=True)
    trace = open(traces/(datetime.now().strftime('%Y%m%d-%H%M%S')+'.jsonl'), 'w', encoding='utf-8')
    trace.write(json.dumps(dict(ready=ready))+'\n')
    for line in sys.stdin:
        state = receive(line)
        if state['event'] == 'error':
            raise RuntimeError(state['message'])
        if state['terminated'] or state['truncated']:
            return
        if not actors:
            terrain, armies = state['map'], state['setup']['resolved_factions']
            # Both sides ours: each is told the other's army. A person's or script AI's random pick stays unknown.
            enemies = [armies[1] if len(state['controlled_players']) == 2 else state['setup']['opponent_faction'], armies[0]]
            actors = {p: player_actor(i, armies[i], enemies[i]) for i, p in enumerate(state['controlled_players'])}
            placement = placement_options(list(actors.values()))
            for p, actor in actors.items():
                live.warm_up(actor, state['observations'][str(p)], terrain, state['frame'])
        actions = {}
        for p, actor in actors.items():
            actor.feedback([f for f in state['action_feedback'] if f['player'] == p])
            actions[str(p)] = actor.act(state['observations'][str(p)], terrain, state['frame'])
        ticks = step_ticks(list(actors.values()), state['frame'], 6, ready['ticks_per_second'])
        send('step', ticks=ticks, actions=actions, **placement)
        if state['frame'] <= 7200:
            trace.write(json.dumps(dict(state=state, actions=actions))+'\n')
            trace.flush()


def decision_console():
    """A console window that follows the model's per-look decisions (event_policy.decision_line)."""
    log = CACHE/'headed-play'/'decisions.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('', encoding='utf-8')
    os.environ[DECISION_LOG_ENV] = str(log)
    script = ("$host.UI.RawUI.WindowTitle = 'Model decisions'; "
              f"Get-Content -LiteralPath '{log}' -Wait -Encoding UTF8")
    console = subprocess.Popen(['powershell.exe', '-NoProfile', '-NoExit', '-Command', script],
                               creationflags=subprocess.CREATE_NEW_CONSOLE)
    disable_power_throttling(int(console._handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--watch', action='store_true', help='Observe the model against Hard AI')
    modes.add_argument('--skirmish', action='store_true', help='Open the game with Neural AI available in Skirmish: '
                       'against you, or in two slots with yourself as observer')
    modes.add_argument('--replay', type=Path, metavar='SESSION', help='Open a recorded session with its game data')
    modes.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--build', type=Path, help='Locally built engine executable (default: the playtest build)')
    parser.add_argument('--training-engine', action='store_true',
                        help='Play on the training build in the shared runtime (retail camera, no sound)')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--map', type=Path, default=DEFAULT_MAP)
    parser.add_argument('--faction', default='FactionChina', help='Human or Hard AI faction. Use an engine name or random.')
    parser.add_argument('--model-faction', default='FactionChina', help='Model faction in a direct match')
    parser.add_argument('--rating', type=float, default=2000, help='Both sides\' rating input (as in the head to heads)')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--max-frames', type=int, default=3600000)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu', help='Inference device: cpu, or cuda for the ROCm/CUDA build')
    parser.add_argument('--apm', type=float, help="The model's APM input (default: its army's, play_head_to_head.FACTION_APM)")
    parser.add_argument('--pace-bias', type=float, default=.15,
                        help='Order rate x exp(bias) in every state (evaluate_events --pace-bias)')
    parser.add_argument('--look-ms', type=float, default=200., help='Game time from an order to the next look')
    parser.add_argument('--longest-look-ms', type=float, default=1000., help='That interval doubles with each look that waits, up to this')
    parser.add_argument('--delay-cap-ms', type=float, default=3000., help='Action delay, asleep at most this long '
                        '(evaluate_events --delay-cap-ms); 0: looks that act or wait, at the look intervals')
    parser.add_argument('--delay-steadiness', type=float, help='The same mean delays, less random the higher '
                        '(evaluate_events --delay-steadiness)')
    parser.add_argument('--windowed', action='store_true', help='--skirmish: run in a window (default fullscreen)')
    parser.add_argument('--mod', type=Path, help="--skirmish: a script AI mod folder (INI/ + SkirmishScripts.scb), e.g. "
                                                  "'advanced AI/community-patch-port': the skirmish AI is the mod's")
    parser.add_argument('--official', action='store_true', help="--skirmish: on Generals Online's current official release "
                        '(its rules and balance), so that the recordings, kept in replay-watch/official, play in its client')
    parser.add_argument('--ini-crc', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--trajectory', action='store_true', help='Save the full observation and action log')
    parser.add_argument('--decisions', action='store_true',
                        help='Open a console that prints each look: game time, P(act), no-op or the order, '
                             'and the five likeliest orders as sampled (current pipeline)')
    args = parser.parse_args()
    if args.decisions and not (args.worker or args.replay):
        decision_console()
    if args.device != 'cpu':
        configure_gpu_cache()
    if args.worker:
        skirmish_worker(args.checkpoint.resolve(), args.rating, args.device, args.apm, args.look_ms, args.pace_bias,
                        args.longest_look_ms, args.delay_cap_ms, args.delay_steadiness, args.ini_crc)
        return
    if args.replay:
        session = args.replay.resolve()
        summary = json.loads((session/'summary.json').read_text(encoding='utf-8'))
        name = f"engine-headed-{summary['engine_sha256'][:16]}.exe"
        engine = next((g/name for g in (PLAYTEST_GAME, GAME) if (g/name).is_file()), GAME/name)
        if not engine.is_file() or _digest(engine) != summary['engine_sha256']:
            parser.error(f'The replay needs its recording engine at {engine}')
        profile = session/'profile'
        shutil.copy2(session/'episode.rep', profile/'Replays/episode.rep')
    else:
        if args.official and (not args.skirmish or args.mod or args.training_engine):
            parser.error('--official is for --skirmish, without --mod or --training-engine')
        args.build = args.build or (OFFICIAL_BUILD if args.official else BUILD if args.training_engine else PLAYTEST_BUILD)
        if not args.build.is_file() or not args.checkpoint.is_file():
            parser.error(f'Expected a local engine at {args.build} and a checkpoint at {args.checkpoint}')
        if args.mod and not args.skirmish:
            parser.error('--mod applies to --skirmish')
        runtime = official_runtime() if args.official else GAME if args.training_engine else playtest_runtime()
        engine = staged_engine(args.build.resolve(), mod_runtime(runtime, args.mod) if args.mod else runtime)
        if args.skirmish:
            profile = isolation_profile(PROFILE, CACHE/('headed-play/official-profile' if args.official else 'headed-play/skirmish-profile'))
            for name in own_maps(profile):
                print(f'Map added: {name}')
            rules = []
            if args.official:
                import genonline_conversion as go
                go.write_settings(OFFICIAL_RELEASE, profile)
                rules = ['--ini-crc', str(int(go.RELEASES[OFFICIAL_RELEASE]['ini_crc'], 16))]
            os.environ['GENERALS_NEURAL_ACTOR'] = subprocess.list2cmdline([
                sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                '--checkpoint', str(args.checkpoint.resolve()), '--rating', str(args.rating), '--device', args.device,
                '--look-ms', str(args.look_ms), '--longest-look-ms', str(args.longest_look_ms),
                '--delay-cap-ms', str(args.delay_cap_ms), *([] if args.delay_steadiness is None else ['--delay-steadiness', str(args.delay_steadiness)]), '--pace-bias', str(args.pace_bias),
                *([] if args.apm is None else ['--apm', str(args.apm)]), *rules])
        else:
            if not args.map.is_file() or not 1 <= args.max_frames <= 3600000:
                parser.error('A map file and a frame limit in 1..3600000 are required')
            output = args.output or CACHE/'headed-play'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            match = make_parser().parse_args([
                '--headed', '--keep-window', '--record-replay', '--exe', str(engine), '--map', str(args.map.resolve()),
                '--checkpoint', str(args.checkpoint.resolve()), '--output', str(output.resolve()), '--seed', str(args.seed),
                '--max-frames', str(args.max_frames), '--rating', str(args.rating), '--opponent-rating', str(args.rating),
                '--faction', args.model_faction, '--bot-faction', args.faction,
                '--opponent-kind', 'hard_ai' if args.watch else 'human'])
            match.device, match.look_ms, match.pace_bias = args.device, args.look_ms, args.pace_bias
            match.apm, match.longest_look_ms = army_apm(args.model_faction, args.apm), args.longest_look_ms
            match.delay_cap_ms, match.delay_steadiness = args.delay_cap_ms, args.delay_steadiness
            match.rating_input = (args.checkpoint.resolve().parent/'RATING_INPUT').is_file()
            try:
                evaluate(match, profile_source=PROFILE, write_trajectory=args.trajectory)
            except EngineClosed:
                # The window can also close before an initial state is available.
                print(f'Game closed. Session files are in {output.resolve()}', flush=True)
            return
    command = [str(engine), *(['-win'] if args.windowed else []), '-quickstart', '-noshellmap',
               *ground_distance.engine_arguments()]
    if not args.replay:  # the skirmish menu
        kept = OFFICIAL_REPLAYS if args.official else SKIRMISH_REPLAYS
        process = subprocess.Popen(command, cwd=engine.parent, env={**os.environ, PROFILE_ENV: str(profile)})
        for name in keep_replays(process, profile/'Replays', kept):
            print(f'Replay kept: {kept/name}')
        return
    subprocess.run(command, cwd=engine.parent, env={**os.environ, PROFILE_ENV: str(profile)}, check=True)


if __name__ == '__main__':
    main()
