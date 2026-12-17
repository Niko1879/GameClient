"""Launch a windowed game with the locally trained Zero Hour policy.

By default on the playtest engine (preset win32-vcpkg-playtest: GeneralsOnline's widescreen camera, refuses -headless)
in its own runtime, replay-runtime/playtest, which has the real Miles mss32.dll (the shared runtime's is a silent
stub). Playtesting only: exports and simulations never use either. --training-engine plays on the training build.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile
from evaluate_events import evaluate, make_parser
from event_policy import DECISION_LOG_ENV, LOOK_TICKS, science_buyer
from event_schedule import step_ticks
from generals_env import EngineClosed, placement_options
from generals_policy import OBSERVATION_VERSION
from prepared_io import _digest
from replay_bootstrap import check_live_rules

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.cache'
GAME = ROOT/'replay-runtime/game'
PROFILE = ROOT/'replay-runtime/gameplay-profile'
CHECKPOINT = CACHE/'cloud-runs/v11-1500/best.npz'
BUILD = ROOT/'build/win32-vcpkg/GeneralsMD/Release/GeneralsOnlineZH.exe'
PLAYTEST_BUILD = ROOT/'build/win32-vcpkg-playtest/GeneralsMD/Release/GeneralsOnlineZH.exe'
PLAYTEST_GAME = ROOT/'replay-runtime/playtest'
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


def skirmish_worker(checkpoint, rating, device, apm, look_ms, pace_bias=0.):
    """The engine owns the process and sends one observation at a time."""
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
    check_live_rules(ready, deployment)
    if ready['observation_policy']['version'] != OBSERVATION_VERSION or policy.config['placement_mode'] != 'fast':
        raise ValueError('Neural AI requires the current observation contract and fast build placement')
    live = live_policy(policy, device=device)
    live.constant_pace, live.pace_bias = False, pace_bias
    actor = actor_class(policy)(live)
    configure_timing(actor, apm, look_ms)
    actor.configure_clock(ready['ticks_per_second'])
    actor.configure_ratings(rating, rating)
    placement = placement_options([actor])
    send('start')
    terrain = None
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
        player, = state['controlled_players']
        if terrain is None:
            terrain = state['map']
            # The lobby's China general for this slot (China, Tank or Nuke General).
            actor.science = science_buyer(state['observations'][str(player)]['player']['faction'])
            actor.configure_enemy(state['setup']['opponent_faction'])
            actor.policy.warm_up(actor, state['observations'][str(player)], terrain, state['frame'])
        actor.feedback(state['action_feedback'])
        actions = actor.act(state['observations'][str(player)], terrain, state['frame'])
        ticks = step_ticks([actor], state['frame'], 6, ready['ticks_per_second'])
        send('step', ticks=ticks, actions={str(player): actions}, **placement)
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
    modes.add_argument('--skirmish', action='store_true', help='Open the game with Neural AI available in Skirmish')
    modes.add_argument('--replay', type=Path, metavar='SESSION', help='Open a recorded session with its game data')
    modes.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--build', type=Path, help='Locally built engine executable (default: the playtest build)')
    parser.add_argument('--training-engine', action='store_true',
                        help='Play on the training build in the shared runtime (retail camera, no sound)')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--map', type=Path, default=DEFAULT_MAP)
    parser.add_argument('--faction', default='FactionChina', help='Human or Hard AI faction. Use an engine name or random.')
    parser.add_argument('--model-faction', default='FactionChina', help='Model faction in a direct match')
    parser.add_argument('--rating', type=float, default=1900)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--max-frames', type=int, default=3600000)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu', help='Inference device: cpu, or cuda for the ROCm/CUDA build')
    parser.add_argument('--apm', type=float, help='Playing pace (evaluate_events --apm)')
    parser.add_argument('--pace-bias', type=float, default=0.,
                        help='Order rate x exp(bias) in every state (evaluate_events --pace-bias)')
    parser.add_argument('--look-ms', type=float, default=1000*LOOK_TICKS/60, help='Game time between the model\'s looks')
    parser.add_argument('--windowed', action='store_true', help='--skirmish: run in a window (default fullscreen)')
    parser.add_argument('--mod', type=Path, help="--skirmish: a script AI mod folder (INI/ + SkirmishScripts.scb), e.g. "
                                                  "'advanced AI/community-patch-port': the skirmish AI is the mod's")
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
        skirmish_worker(args.checkpoint.resolve(), args.rating, args.device, args.apm, args.look_ms, args.pace_bias)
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
        args.build = args.build or (BUILD if args.training_engine else PLAYTEST_BUILD)
        if not args.build.is_file() or not args.checkpoint.is_file():
            parser.error(f'Expected a local engine at {args.build} and a checkpoint at {args.checkpoint}')
        if args.mod and not args.skirmish:
            parser.error('--mod applies to --skirmish')
        runtime = GAME if args.training_engine else playtest_runtime()
        engine = staged_engine(args.build.resolve(), mod_runtime(runtime, args.mod) if args.mod else runtime)
        if args.skirmish:
            profile = isolation_profile(PROFILE, CACHE/'headed-play/skirmish-profile')
            os.environ['GENERALS_NEURAL_ACTOR'] = subprocess.list2cmdline([
                sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                '--checkpoint', str(args.checkpoint.resolve()), '--rating', str(args.rating), '--device', args.device,
                '--look-ms', str(args.look_ms), '--pace-bias', str(args.pace_bias),
                *([] if args.apm is None else ['--apm', str(args.apm)])])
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
            match.device, match.apm, match.look_ms, match.pace_bias = args.device, args.apm, args.look_ms, args.pace_bias
            match.rating_input = (args.checkpoint.resolve().parent/'RATING_INPUT').is_file()
            try:
                evaluate(match, profile_source=PROFILE, write_trajectory=args.trajectory)
            except EngineClosed:
                # The window can also close before an initial state is available.
                print(f'Game closed. Session files are in {output.resolve()}', flush=True)
            return
    subprocess.run([str(engine), *(['-win'] if args.windowed else []), '-quickstart', '-noshellmap'],
                   cwd=engine.parent, env={**os.environ, PROFILE_ENV: str(profile)}, check=True)


if __name__ == '__main__':
    main()
