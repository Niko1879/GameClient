"""An older checkpoint playing on its own code, in a process of its own.

This checkout supports only the current contract, so an old champion cannot be loaded beside a new model. A match keeps this
checkout's engine and game loop (evaluate_events --opponent-code DIR); the old side's looks go over a pipe to a child process
that imports DIR, the scripts folder of the checkout its checkpoint was trained or last played with, and its orders come back.
DIR needs policy_checkpoints and event_policy as they are since 6 Dec 2026. One folder serves v16 and every RL update of it:

  mkdir -p replay-runtime/players/78449ead5/replay-runtime
  git archive 78449ead5 scripts | tar -x -C replay-runtime/players/78449ead5
  cp replay-runtime/science-orders.json replay-runtime/players/78449ead5/replay-runtime/   # its scripted science buyer

The engine is the current one, whose observation the old code reads as it is, but for one rule undone in scouted(): neutral
buildings used to be known only once seen.
"""
from __future__ import annotations

import argparse
from collections import Counter
import inspect
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import traceback
from types import SimpleNamespace

HEADER = struct.Struct('<Q')


def send(stream, value):
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(HEADER.pack(len(data)) + data)
    stream.flush()


def receive(stream):
    header = stream.read(HEADER.size)
    if len(header) < HEADER.size:
        raise EOFError('The other process closed the pipe')
    size, = HEADER.unpack(header)
    data = stream.read(size)
    if len(data) < size:
        raise EOFError('The other process closed the pipe')
    return pickle.loads(data)


class ForeignActor:
    """The game loop's side: an actor (generals_env.run_episode) whose decisions are made by the child."""

    def __init__(self, scripts, checkpoint, *, seed, faction, deterministic=False, rating_input=False, constant_pace=False,
                 pace_bias=0., device='cpu', server=None, scouted_neutrals=True):
        scripts = Path(scripts).resolve()
        if not (scripts/'event_policy.py').is_file():
            raise ValueError('Not a scripts folder: '+str(scripts))
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--scripts', str(scripts),
                   '--checkpoint', str(Path(checkpoint).resolve()), '--seed', str(seed), '--faction', faction,
                   '--pace-bias', str(pace_bias), '--device', device]
        command += ['--deterministic']*deterministic + ['--rating-input']*rating_input + ['--constant-pace']*constant_pace
        command += ['--inference-server', server] if server else []
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=scripts.parent)
        if os.name == 'nt':
            from engine_runtime import disable_power_throttling
            disable_power_throttling(int(self.process._handle))
        self.scouted_neutrals, self.terrain, self.counters = scouted_neutrals, None, Counter()
        self.next_deadline_native, self.skipped = 0, 0
        self.policy = SimpleNamespace(config=self._answer())

    def _answer(self):
        kind, value = receive(self.process.stdout)
        if kind == 'error':
            raise RuntimeError('The older player failed:\n'+value)
        return value

    def _call(self, name, *values):
        send(self.process.stdin, (name, values))
        result, self.counters, self.next_deadline_native = self._answer()
        self.counters.update(skipped_inferences=self.skipped)  # Looks before the deadline end here.
        return result

    def reset(self):
        self.terrain, self.seen, self.skipped = None, set(), 0
        self._call('reset')

    def configure_clock(self, rate):
        self._call('configure_clock', rate)

    def configure_enemy(self, faction):
        self._call('configure_enemy', faction)

    def configure_ratings(self, own, opponent):
        self._call('configure_ratings', own, opponent)

    def configure_apm(self, apm):
        self._call('configure_apm', apm)

    def configure_look(self, milliseconds):
        self._call('configure_look', milliseconds)

    def act(self, observation, terrain, frame):
        observation = getattr(observation, 'values_', lambda: observation)()  # A lazy binary observation.
        if self.scouted_neutrals:
            observation = scouted(observation, self.seen)
        if frame < self.next_deadline_native:
            self.skipped += 1
            self.counters['skipped_inferences'] += 1
            return []
        first, self.terrain = terrain is not self.terrain, terrain
        return self._call('act', observation, terrain if first else None, frame)

    def feedback(self, feedback):
        if feedback:
            self._call('feedback', feedback)

    def close(self):
        self.process.stdin.close()  # The child leaves at the end of its input.
        self.process.wait(30)
        self.process.stdout.close()


def scouted(observation, seen):
    """The observation without neutral objects never yet in clear view; `seen` (ids) carries over a game.

    Engines from 21 Dec 2026 list every supply, tech and civilian building from the first look, as the game draws them in the
    fog; before, one was listed from its first sight on."""
    known = observation['known_nonowned_entities']
    seen.update(e['id'] for e in known if e['visible'])
    kept = [e for e in known if e['visible'] or e['owner'] >= 2 or e['id'] in seen]
    return observation if len(kept) == len(known) else {**observation, 'known_nonowned_entities': kept}


def play(args, requests, answers):
    """The child: one actor of the older checkout, driven by the parent's calls until its input ends."""
    sys.path[0] = str(args.scripts)  # Python put this file's folder there; every import below is the older checkout's.
    from policy_checkpoints import actor_class, live_policy, load_policy
    if args.inference_server:
        from inference_server import remote_policy
        host, port = args.inference_server.rsplit(':', 1)
        policy = remote_policy((host, int(port)), args.checkpoint)
    else:
        policy, _, _ = load_policy(args.checkpoint, optimizer=False)
    policy.rating_input = args.rating_input
    if not args.inference_server:
        policy = live_policy(policy, device=args.device)
    policy.constant_pace, policy.pace_bias = args.constant_pace, args.pace_bias
    actor, options = actor_class(policy), {}
    if 'science' in inspect.signature(actor.__init__).parameters:  # Until 22 Dec 2026 a script bought the sciences.
        from event_policy import science_buyer
        options['science'] = science_buyer(args.faction)
    actor = actor(policy, args.seed, deterministic=args.deterministic, **options)
    send(answers, ('ready', policy.config))
    terrain = None
    while True:
        try:
            name, values = receive(requests)
        except EOFError:
            return
        if name == 'act':
            observation, new_terrain, frame = values
            terrain = terrain if new_terrain is None else new_terrain
            values = observation, terrain, frame
        result = getattr(actor, name)(*values)
        send(answers, ('done', (result, Counter(actor.counters), actor.next_deadline_native)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scripts', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--faction', required=True)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--rating-input', action='store_true')
    parser.add_argument('--constant-pace', action='store_true')
    parser.add_argument('--pace-bias', type=float, default=0.)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--inference-server')
    args = parser.parse_args()
    # The pipe is the only thing on the real standard output: whatever the older code prints goes to the error stream.
    requests, answers = sys.stdin.buffer, os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        play(args, requests, answers)
    except Exception:
        send(answers, ('error', traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
