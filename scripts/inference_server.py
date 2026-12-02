"""Batched inference for head-to-head games (28 Nov): one process holds each checkpoint once and runs the network's
body (encoder and core: ~90% of a look's inference) for every waiting look of every game in one batch; then each
look's heads and sampling, as in-process play does. Game processes only encode (NumPy, no torch import).

  python -B scripts/inference_server.py --checkpoint a.npz --checkpoint b.npz --device cuda --ready ready.json

The ready file gets the port once the models are loaded; the key comes from GENERALS_INFERENCE_KEY (hex). A game
process uses remote_policy(address, checkpoint) in place of loading the checkpoint (evaluate_events
--inference-server). Batching is natural: while the server works, the other games' looks queue up, and the next
pass takes them all. The rng is the actor's own (its state travels both ways), so a game plays as it would
in-process, up to float rounding of the padded batch.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client, Listener, wait
from multiprocessing.reduction import ForkingPickler
import os
from pathlib import Path
import queue
import threading
import traceback

import numpy as np

KEY_ENV = 'GENERALS_INFERENCE_KEY'
STATS_SECONDS = 30


def entity_count(encoded):
    return len(encoded['ids'])


class Batched:
    """A TorchLivePolicy (new or _old) whose network body runs for many looks at once."""

    def __init__(self, live):
        self.live, self.old = live, type(live).__module__ == 'torch_live_policy_old'
        self.memories, self.next_token = {}, 1

    def bodies(self, encoded, memories):
        """Per look, what the policy's _trunk would return for it alone."""
        import torch
        from nn_numpy import Tensor
        live, rows = self.live, len(encoded)
        model = live.model
        counts = [entity_count(e) for e in encoded]
        if self.old:
            core, entities, spatial = model.events(encoded)
            size, values = live.config['hidden'], model.values(core)
            return [(core[i, :size], entities[i, :counts[i]], spatial[i:i+1], values[i], core[i, size:])
                    for i in range(rows)]
        out = model.encode_batch(encoded)
        states = [live.initial_state() if m is None else m for m in memories]
        state = [tuple(torch.cat([s[layer][k] for s in states]) for k in range(2)) for layer in range(len(states[0]))]
        core, state = model.core(out['core_input'][:, None], torch.zeros((rows, 1), dtype=torch.bool, device=model.device),
                                 state)
        core, values = core[:, 0], model.values(core[:, 0])
        bodies = []
        for i, n in enumerate(counts):
            bodies.append({'core': core[i:i+1], 'value': Tensor(float(values[i])),
                           'state': [tuple(part[i:i+1] for part in layer) for layer in state],
                           'keys': out['keys'][i:i+1, :n], 'features': out['features'][i:i+1, :n],
                           'map': out['map'][i:i+1], 'pixels': out['pixels'][i:i+1, :n], 'real': out['real'][i:i+1, :n]})
        return bodies

    def decide(self, body, encoded, memory, rng_state, deterministic, options, constant_pace, pace_bias):
        """decide() for one look with its precomputed body; (result with a memory token, rng state after)."""
        live = self.live
        rng = np.random.Generator(getattr(np.random, rng_state['bit_generator'])())
        rng.bit_generator.state = rng_state
        live._trunk = lambda *args, **kwargs: body
        live.constant_pace, live.pace_bias = constant_pace, pace_bias
        try:
            actions, trace, memory, value, logp, entropy = live.decide(encoded, memory, rng=rng, deterministic=deterministic,
                                                                       **options)
        finally:
            del live._trunk
        token, self.next_token = self.next_token, self.next_token+1
        self.memories[token] = memory
        from nn_numpy import Tensor
        # The actors read float(x.data): an nn_numpy Tensor each (the _old policy's value is a bare torch tensor).
        value, logp, entropy = (Tensor(np.asarray(plain(x.data if isinstance(x, Tensor) else x), dtype=float))
                                for x in (value, logp, entropy))
        return plain((actions, trace, token, value, logp, entropy)), rng.bit_generator.state


def plain(value):
    """value with every torch tensor turned into NumPy, also inside nn_numpy Tensors (the _old policy's sampling
    wraps torch data in them), so a torch-free client can unpickle it."""
    from nn_numpy import Tensor
    if type(value).__module__.startswith('torch'):
        return value.detach().cpu().numpy()
    if isinstance(value, Tensor):
        return Tensor(plain(value.data))
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(plain(v) for v in value)
    return value


def serve(args):
    import torch
    from engine_runtime import disable_power_throttling
    from policy_checkpoints import live_policy, load_policy
    disable_power_throttling()
    models = {}
    for path in args.checkpoint:
        reference, _, _ = load_policy(path, optimizer=False)
        live = live_policy(reference, device=args.device)
        models[str(Path(path).resolve())] = Batched(live)
        del reference
    key = bytes.fromhex(os.environ[KEY_ENV])
    listener = Listener(('127.0.0.1', args.port), authkey=key)
    arrivals = queue.Queue()

    def accept():
        while True:
            arrivals.put(listener.accept())
    threading.Thread(target=accept, daemon=True).start()
    Path(args.ready).write_text(json.dumps({'port': listener.address[1], 'pid': os.getpid()}), encoding='utf-8')
    connections, served, passes = [], 0, 0
    # Where the server's time goes, logged every STATS_SECONDS: receive (unpickle), body pass, heads, idle.
    import time
    seconds, received_bytes, last = {'receive': 0., 'bodies': 0., 'heads': 0., 'idle': 0.}, 0, time.perf_counter()
    with torch.inference_mode():
        while True:
            while not arrivals.empty():
                connections.append(arrivals.get())
            if not connections:
                connections.append(arrivals.get())
            pending = []
            mark = time.perf_counter()
            ready = wait(connections, timeout=0.05)
            seconds['idle'] += time.perf_counter()-mark
            mark = time.perf_counter()
            for connection in ready:
                try:
                    raw = connection.recv_bytes()
                    received_bytes += len(raw)
                    pending.append((connection, ForkingPickler.loads(raw)))
                except (EOFError, OSError):
                    connections.remove(connection)
            seconds['receive'] += time.perf_counter()-mark
            if time.perf_counter()-last > STATS_SECONDS:
                print(json.dumps({'looks': served, 'passes': passes, 'mean_batch': round(served/max(1, passes), 2),
                                  'mean_kib_per_message': round(received_bytes/1024/max(1, served), 1),
                                  **{k: round(v, 1) for k, v in seconds.items()}}), flush=True)
                served = passes = received_bytes = 0
                seconds = dict.fromkeys(seconds, 0.)
                last = time.perf_counter()
            looks = {}
            for connection, message in pending:
                if message[0] == 'hello':
                    batched = models.get(str(Path(message[1]).resolve()))
                    if batched is None:
                        reply(connection, error=f'Not served here: {message[1]}')
                        continue
                    # The _old policy has no snapshot rate (its actor never reads one).
                    reply(connection, value={'config': batched.live.config, 'old': batched.old,
                                             'snapshot_rate': getattr(batched.live, 'snapshot_rate', None)})
                elif message[0] == 'decide':
                    looks.setdefault(str(Path(message[1]).resolve()), []).append((connection, message))
            for name, group in looks.items():
                batched = models[name]
                mark = time.perf_counter()
                try:
                    memories = [batched.memories.pop(m[3], None) if m[3] else None for _, m in group]
                    bodies = batched.bodies([m[2] for _, m in group], memories)
                except Exception:
                    for connection, _ in group:  # One bad look must not end every game's server.
                        reply(connection, error=traceback.format_exc())
                    continue
                seconds['bodies'] += time.perf_counter()-mark
                mark = time.perf_counter()
                for (connection, m), body, memory in zip(group, bodies, memories):
                    _, _, encoded, _, rng_state, deterministic, options, constant_pace, pace_bias = m
                    try:
                        reply(connection, value=batched.decide(body, encoded, memory, rng_state, deterministic, options,
                                                               constant_pace, pace_bias))
                    except Exception:
                        reply(connection, error=traceback.format_exc())
                seconds['heads'] += time.perf_counter()-mark
                served, passes = served+len(group), passes+1


def reply(connection, *, value=None, error=None):
    """(ok, value or the server's traceback); a game whose connection broke is dropped by the next wait()."""
    try:
        connection.send((error is None, value if error is None else error))
    except (OSError, EOFError):
        pass


def answer(connection):
    ok, value = connection.recv()
    if not ok:
        raise RuntimeError('Inference server failed:\n'+value)
    return value


def remote_policy(address, checkpoint):
    """A NeuralPolicy stand-in (no weights, no torch) whose decide runs on the inference server at address."""
    connection = Client(address, authkey=bytes.fromhex(os.environ[KEY_ENV]))
    connection.send(('hello', str(Path(checkpoint).resolve())))
    info = answer(connection)
    if info['old']:
        from generals_policy_old import NeuralPolicy
    else:
        from generals_policy import NeuralPolicy

    class RemotePolicy(NeuralPolicy):
        old_policy = info['old']

        def __init__(self):
            super().__init__(info['config'], parameters=False)
            if info['snapshot_rate'] is not None:
                self.snapshot_rate = info['snapshot_rate']
            self.constant_pace, self.pace_bias, self.checkpoint = False, 0., str(Path(checkpoint).resolve())

        def decide(self, encoded, memory=None, *, rng=None, deterministic=False, **options):
            connection.send(('decide', self.checkpoint, encoded, memory, rng.bit_generator.state, deterministic,
                             options, self.constant_pace, self.pace_bias))
            result, state = answer(connection)
            rng.bit_generator.state = state
            return result
    return RemotePolicy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--device', default='cpu', help='cpu, or cuda (the ROCm/CUDA GPU; needs that torch build)')
    parser.add_argument('--port', type=int, default=0, help='0: any free port (written to --ready)')
    parser.add_argument('--ready', required=True, help='Written with the port once the models are loaded')
    serve(parser.parse_args())


if __name__ == '__main__':
    main()
