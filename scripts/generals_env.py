"""Two-player Generals environment with headless and windowed engines."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


class EnvironmentError(RuntimeError):
    pass


class EngineClosed(EnvironmentError):
    """The game process exited successfully while the client was waiting."""


class GeneralsEnv:
    """One engine process per environment. Policies maintain separate memory per player.

    reset() and step() return a joint state; each policy is handed only
    state['observations'][str(player)]. A headed engine continues to simulate
    while a policy decides and validates the resulting action at execution time.

    observation_format (headless only): 'json', 'binary' (the engine's GOBS1 stream, binary_replay
    LiveObservationStream: no JSON tree per look, 7 Dec 2026) or 'both' (each binary observation is checked equal to
    the JSON one, then used: the parity check).
    observe='controlled' (binary only): states hold only the controlled players' observations, each a
    binary_replay.LiveObservation built on first use (a vs-AI game decodes neither the AI's nor the steps the policy
    skips; 9 Dec 2026), and the engine (reset's observe) does not capture the others at all. No trajectory file
    then (run_episode refuses).
    """
    def __init__(self, executable, *, timeout=60, log_path=None, headed=False, observation_format='json',
                 observe='all'):
        if observation_format not in ('json', 'binary', 'both') or (headed and observation_format != 'json'):
            raise ValueError('observation_format: json, binary or both; headed play takes json')
        if observe not in ('all', 'controlled') or (observe == 'controlled' and observation_format != 'binary'):
            raise ValueError("observe: all, or controlled with observation_format binary")
        self.observation_format = observation_format
        self.observe = observe
        self.stream = None
        self.executable = Path(executable).resolve()
        self.timeout = timeout
        self.players = []
        self.controlled_players = []
        self.done = True
        self.headed = headed
        self.request_id = 0
        # One request at a time: with concurrent sides (run_episode), both actors may ask placement queries.
        self.request_lock = threading.Lock()
        self.responses = queue.Queue()
        self.log = Path(log_path).open('w', encoding='utf-8') if log_path else None
        # Each map's ground-distance table, computed once and cached (ground_distance.py; older engines skip the flag).
        from ground_distance import engine_arguments
        self.process = subprocess.Popen(
            [str(self.executable), '-win' if headed else '-headless', '-selfPlay', '-noshellmap', *engine_arguments()],
            cwd=self.executable.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # bytes: a binary state's observations follow its line raw
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            if os.name == 'nt':
                # Repository helper, not standard library: imported only where it applies.
                from engine_runtime import disable_power_throttling
                disable_power_throttling(int(self.process._handle))
            self.metadata = self._response(0)
            if self.metadata.get('event') != 'ready' or self.metadata.get('protocol_version') != 1:
                raise EnvironmentError('Unsupported environment handshake')
            if headed and self.metadata.get('headed') is not True:
                raise EnvironmentError('Executable does not support headed self-play')
        except BaseException:
            self.close(force=True)
            raise

    def _read(self):
        try:
            stdout = self.process.stdout
            for line in stdout:
                if line.startswith(b'GAI '):
                    try:
                        response = json.loads(line[4:])
                        size = response.get('observation_stream_size')
                        if size is not None:
                            response['observation_stream'] = stdout.read(size)
                            if len(response['observation_stream']) != size:
                                raise ValueError('Engine output ended inside a binary observation')
                        self.responses.put(response)
                    except ValueError as error:
                        self.responses.put(error)
                elif self.log:
                    self.log.write(line.decode('utf-8', 'replace').replace('\r\n', '\n'))
                    self.log.flush()
        finally:
            try:
                status = self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                status = self.process.poll()
            self.responses.put(EngineClosed('Game window closed') if status == 0 else
                               EnvironmentError(f'Engine output closed (exit code {status})'))

    def _response(self, request_id, *, wait_while_paused=False):
        try:
            response = self.responses.get(timeout=None if wait_while_paused else self.timeout)
        except queue.Empty:
            self.close(force=True)
            raise EnvironmentError(f'Engine response timed out after {self.timeout}s') from None
        if isinstance(response, EngineClosed):
            raise response
        if isinstance(response, BaseException):
            raise EnvironmentError(str(response))
        if response.get('request_id') != request_id:
            raise EnvironmentError('Out-of-order engine response')
        if response.get('event') == 'error':
            raise EnvironmentError(response.get('message', 'Engine request failed'))
        return response

    def _request(self, command, **payload):
        with self.request_lock:
            self.request_id += 1
            request = {'request_id': self.request_id, 'command': command, **payload}
            try:
                self.process.stdin.write((json.dumps(request, allow_nan=False) + '\n').encode())
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                if self.process.poll() == 0:
                    raise EngineClosed('Game window closed') from None
                raise EnvironmentError('Engine process is unavailable') from None
            return self._response(self.request_id, wait_while_paused=self.headed and command == 'step')

    def reset(self, map_path, *, seed=1, max_frames=36000, starting_cash=10000,
              opponent_kind='policy', opponent_faction='random', learning_side=0, record_replay=False,
              policy_factions=None, export=None, critic_export=None, critic_interval_ms=None):
        """record_replay writes the episode as the private profile's Last Replay (00000000.rep).

        export (binary observations, record_replay): the engine writes the replay export of this game live, to this
        trajectory file (TrainingExporterBeginLive), finished before the final state (.failed if left early).
        critic_export: the same for the critic's export (every player's observations, every critic_interval_ms:
        default 10 s; critic_export.py).

        policy_factions: each slot's China general (vanilla/Tank/Nuke native name) for policy games;
        None plays vanilla China on both slots."""
        map_path = Path(map_path).resolve()
        if not map_path.is_file():
            raise ValueError(f'Map does not exist: {map_path}')
        opponents = ('human', 'hard_ai') if self.headed else ('policy', 'hard_ai')
        if opponent_kind not in opponents or learning_side not in (0, 1):
            raise ValueError('Invalid opponent kind or learning side')
        result = self._request('reset', map=str(map_path), seed=seed,
                               max_frames=max_frames, starting_cash=starting_cash,
                               opponent_kind=opponent_kind, opponent_faction=opponent_faction,
                               learning_side=learning_side, record_replay=record_replay,
                               **({'policy_factions': list(policy_factions)} if policy_factions else {}),
                               **({'observation_format': self.observation_format}
                                  if self.observation_format != 'json' else {}),
                               **({'observe': 'controlled'} if self.observe == 'controlled' else {}),
                               **({'export': str(export)} if export else {}),
                               **({'critic_export': str(critic_export)} if critic_export else {}),
                               **({'critic_interval_ms': int(critic_interval_ms)}
                                  if critic_export and critic_interval_ms else {}))
        if self.observation_format != 'json':
            from binary_replay import LiveObservationStream
            self.stream = LiveObservationStream()
        self.players = result['players']
        self.controlled_players = result['controlled_players']
        self._decode(result)
        self.done = result['terminated'] or result['truncated']
        return result

    def step(self, actions=None, *, ticks=6, placement=None, end_episode=False, spawn=None, reveal=None):
        """Advance; placement carries the policy's construction execution settings. end_episode: the episode ends
        as a truncation at this step's last tick (a stop rule; replay and live exports finish as at the limit).
        spawn, reveal (a test map, no replay): units that appear at once, and players who see everything (SelfPlay.cpp
        spawnUnits); the state's 'spawned' holds the new ids."""
        if self.done:
            raise EnvironmentError('Episode finished; reset first')
        if not isinstance(ticks, int) or not 1 <= ticks <= 600:
            raise ValueError('ticks must be 1..600')
        actions = {str(p): batch for p, batch in (actions or {}).items()}
        if not set(actions).issubset(map(str, self.controlled_players)):
            raise ValueError('Unknown controlled player')
        result = self._request('step', actions=actions, ticks=ticks, **(placement or {}),
                               **({'end_episode': True} if end_episode else {}),
                               **({'spawn': spawn} if spawn else {}), **({'reveal': reveal} if reveal else {}))
        self._decode(result)
        self.done = result['terminated'] or result['truncated']
        return result

    def _decode(self, state):
        """Binary formats: the state's observations from its bytes of the episode's stream."""
        if self.observation_format == 'json':
            return
        if 'observation_stream' not in state:
            raise EnvironmentError('The engine sent no binary observations (an engine without them?)')
        declared = state.pop('observation_stream_players')
        del state['observation_stream_size']
        wanted = set(self.controlled_players) if self.observe == 'controlled' else None
        decoded = self.stream.read(state.pop('observation_stream'), wanted)
        if sorted(decoded) != sorted(p for p in declared if wanted is None or p in wanted):
            raise EnvironmentError('Binary observations differ from their declared players')
        decoded = {str(p): o for p, o in decoded.items()}
        if self.observation_format == 'both':
            for player, observation in decoded.items():
                difference = first_difference(state['observations'][player], observation)
                if difference:
                    raise EnvironmentError(f"Binary observation of player {player} at frame {state['frame']} "
                                           f"differs from JSON at {difference}")
            self.compared = getattr(self, 'compared', 0)+len(decoded)
        state['observations'] = decoded

    def placement(self, player, builder, template, angle_index, bins):
        if self.done or player not in self.controlled_players:
            raise EnvironmentError('Placement query requires a live controlled player')
        return self._request('placement', player=player, builder=builder, template=template,
                             angle_index=angle_index, bins=bins)['placement']

    def close(self, force=False):
        if getattr(self, 'process', None) is None:
            return
        try:
            if self.process.poll() is None:
                if force:
                    self.process.kill()
                else:
                    try:
                        self._request('close')
                    except (EnvironmentError, OSError):
                        self.process.kill()
                self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    stream.close()
            self.reader.join(timeout=2)
            if self.log:
                self.log.close()
                self.log = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def first_difference(a, b, path='observation'):
    """The first path where two decoded observations differ (values and types: True is not 1), else None. Key order
    is not compared: the JSON writer orders some objects differently from the direct capture (whose order the
    training rows have)."""
    if type(a) is not type(b):
        return f'{path}: {type(a).__name__} {a!r:.80} vs {type(b).__name__} {b!r:.80}'
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return f'{path}: keys {sorted(set(a) ^ set(b))}'
        return next((d for k in a if (d := first_difference(a[k], b[k], f'{path}.{k}'))), None)
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path}: length {len(a)} vs {len(b)}'
        return next((d for i, (x, y) in enumerate(zip(a, b)) if (d := first_difference(x, y, f'{path}[{i}]'))), None)
    return None if a == b else f'{path}: {a!r:.80} vs {b!r:.80}'


def placement_options(policies):
    """Fast mode snaps each construction order to the nearest legal site in a bounded disc.

    Native placement settings apply to the whole step, so every actor in one
    session must share them.
    """
    settings = {(actor.policy.config['build_snap_radius'], actor.policy.config['build_snap_step']) for actor in policies}
    if len(settings) != 1:
        raise ValueError('Policies require different placement execution; evaluate in separate episodes')
    radius, step = settings.pop()
    return dict(build_snap_radius=radius, build_snap_step=step) if radius else {}


MOST_TICKS = 600  # GeneralsEnv.step's limit


def coast_ticks(policies, frame):
    """Straight to the next actor's deadline: nobody reads an observation before it (3,536 engine steps became 665 in
    five minutes of play, 31 Dec 2026; replay exports byte for byte the same)."""
    return max(1, min(MOST_TICKS, *[actor.next_deadline_native-frame for actor in policies]))


def run_episode(env, policies, map_path, *, seed=1, max_frames=36000, ticks=6, trajectory=None,
                opponent_kind='policy', opponent_faction='random', learning_side=0, record_replay=False,
                policy_factions=None, on_transition=None, concurrent_sides=False, export=None, critic_export=None,
                stop=None, veto=None, critic_interval_ms=None):
    """Each policy implements reset(), act(observation, map_features, frame) and feedback().

    concurrent_sides: the controlled players act in parallel threads (each actor's state, rng and connection are its
    own; engine requests take turns). For policies on an inference server: one side encodes while the other waits on
    the network, instead of every look paying both round trips in turn (6 Dec 2026: a cloud GPU ~60 ms away).

    Reward is terminal win/loss only; timeout is truncation with zero reward. on_transition(observations,
    next_observations, next_frame, feedback, actions) sees every step, also without a trajectory file.
    stop(state, map_features): checked after each transition; a reason string ends the episode with one more 1-tick step, no actions
    (the engine's end_episode: a truncation); summary['ended'] keeps the reason.
    veto(actions) -> actions: drops orders before they reach the engine (a curriculum's rules); counts in
    summary['vetoed'].
    """
    from event_schedule import step_ticks
    from generals_policy import OBSERVATION_VERSION
    if env.metadata['observation_policy']['version'] != OBSERVATION_VERSION:
        raise EnvironmentError('Runtime observation version differs from the policy')
    placement = placement_options(policies)
    if getattr(env, 'headed', False) and any(p.policy.config['placement_mode'] == 'full_mask' for p in policies):
        raise ValueError('Headed play requires fast build placement')
    state = env.reset(map_path, seed=seed, max_frames=max_frames, opponent_kind=opponent_kind,
                      opponent_faction=opponent_faction, learning_side=learning_side,
                      record_replay=record_replay, policy_factions=policy_factions, export=export,
                      critic_export=critic_export, critic_interval_ms=critic_interval_ms)
    map_features = state['map']
    if len(policies) != len(env.controlled_players):
        raise ValueError('Expected one policy per controlled player')
    setup = state.get('setup', {})
    for slot, (player, policy) in enumerate(zip(env.controlled_players, policies)):
        policy.reset()
        policy.configure_clock(env.metadata['ticks_per_second'])
        # A policy opponent plays its slot's China general (vanilla unless policy_factions);
        # a Hard AI's named faction is its lobby side.
        policy.configure_enemy((policy_factions[1-slot] if policy_factions else 'FactionChina')
                               if opponent_kind == 'policy' else opponent_faction)
        if policy.policy.config['placement_mode'] == 'full_mask':
            policy.placement_query = lambda builder, template, angle, bins, player=player: env.placement(
                player, builder, template, angle, bins)
    if trajectory and getattr(env, 'observe', 'all') != 'all':
        raise ValueError("A trajectory file needs every observation (GeneralsEnv observe='all')")
    stream = Path(trajectory).open('w', encoding='utf-8') if trajectory else None
    sides = None
    def write(record):
        if stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    try:
        write({'record': 'header', 'source': 'self_play', 'engine': env.metadata, 'map': map_features,
               'map_path': str(Path(map_path).resolve()), 'seed': seed, 'players': env.players,
               'execution_settings': placement, 'controlled_players': env.controlled_players,
               'setup': state.get('setup', {})})
        steps = 0
        decision_ms = []
        closed = False
        episode_start = perf_counter()
        if getattr(env, 'headed', False):
            # The engine holds the game until the first step: compile GPU kernels now.
            for p, policy in zip(env.controlled_players, policies):
                warm_up = getattr(getattr(policy, 'policy', None), 'warm_up', None)
                if warm_up is not None:
                    warm_up(policy, state['observations'][str(p)], map_features, state['frame'])
        sides = ThreadPoolExecutor(len(policies)) if concurrent_sides and len(policies) > 1 else None
        ended, vetoed = None, 0
        # Steps shorter than the actors need are for a trajectory file, a window, or rules checked as the game runs.
        coasts = not (stream or (stop and not getattr(stop, 'coasts', False)) or veto or getattr(env, 'headed', False)) and all(
            hasattr(policy, 'next_deadline_native') for policy in policies)
        while not env.done:
            actions = {}
            if ended:
                pass  # The closing step: no decisions.
            elif sides:
                acting = {p: sides.submit(policy.act, state['observations'][str(p)], map_features, state['frame'])
                          for p, policy in zip(env.controlled_players, policies)}
                actions = {p: future.result() for p, future in acting.items()}
            else:
                for p, policy in zip(env.controlled_players, policies):
                    before = policy.counters['decisions']
                    start = perf_counter()
                    actions[p] = policy.act(state['observations'][str(p)], map_features, state['frame'])
                    if getattr(env, 'headed', False) and policy.counters['decisions'] != before:
                        decision_ms.append((perf_counter()-start)*1000)
            if veto and actions:
                kept = veto(actions)
                vetoed += sum(len(v or ()) for v in actions.values())-sum(len(v or ()) for v in kept.values())
                actions = kept
            advance = (1 if ended else coast_ticks(policies, state['frame']) if coasts else
                       step_ticks(policies, state['frame'], ticks, env.metadata['ticks_per_second']))
            try:
                successor = env.step(actions, ticks=advance, placement=placement, end_episode=bool(ended))
            except EngineClosed:
                if not getattr(env, 'headed', False):
                    raise
                closed = True
                break
            for p, policy in zip(env.controlled_players, policies):
                policy.feedback([f for f in successor['action_feedback'] if f['player'] == p])
            if on_transition:
                on_transition(state['observations'], successor['observations'], successor['frame'],
                              successor['action_feedback'], actions)
            write({'record': 'transition', 'frame': state['frame'], 'next_frame': successor['frame'],
                   'observations': state['observations'], 'actions': actions,
                   'next_observations': successor['observations'], 'rewards': successor['rewards'],
                   'terminated': successor['terminated'], 'truncated': successor['truncated'],
                   'action_feedback': successor['action_feedback'],
                   **({'action_frame': successor['action_frame']} if 'action_frame' in successor else {})})
            state = successor
            steps += 1
            if stop and not env.done and not ended:
                ended = stop(state, map_features)
        summary = {k: state[k] for k in ('frame', 'rewards', 'terminated', 'truncated')}
        if ended and not state['terminated']:
            summary['ended'] = ended
        if veto:
            summary['vetoed'] = vetoed
        summary.update(steps=steps, setup=setup, execution_settings=placement, controlled_players=env.controlled_players,
                       event_scheduling={str(p): dict(policy.counters)
                                         for p, policy in zip(env.controlled_players, policies)})
        if getattr(env, 'headed', False):
            summary['gameplay_wall_seconds'] = perf_counter()-episode_start
        if closed:
            summary.update(window_closed=True, truncated=True)
        if decision_ms:
            values = sorted(decision_ms)
            summary['decision_ms'] = {'count': len(values), 'first': decision_ms[0],
                'median': values[len(values)//2], 'p95': values[math.ceil(len(values)*.95)-1],
                'max': values[-1]}
        write({'record': 'footer', 'completed': not closed, **summary})
        return summary
    finally:
        if sides:
            sides.shutdown()
        if stream:
            stream.close()
