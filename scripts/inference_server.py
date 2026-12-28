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
import zlib

import numpy as np

KEY_ENV = 'GENERALS_INFERENCE_KEY'
STATS_SECONDS = 30


def checkpoint_id(path):
    """A checkpoint's sha256: how games name the model they want, so a server on another machine (its own paths)
    serves the same file."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def entity_count(encoded):
    return len(encoded['ids'])


class UnitPointer:
    """The unit head's loop (TorchPolicyV3's unit_keys, unit_query, unit_step, unit_logits, unit_add) for one look on the
    CPU. An order picks its units one at a time, each pick waiting for the last: on the GPU that was two calls and a
    transfer per unit, for a 32-wide LSTM and pointer that NumPy finishes sooner (28 Dec 2026)."""

    def __init__(self, model):
        from torch_policy_v3 import SELECTED_UNIT_DIVISOR
        names = ('query_w', 'query_b', 'lstm_input_w', 'lstm_hidden_w', 'lstm_b', 'score_q_w', 'score_k_w', 'score_b',
                 'end_key', 'action_embedding', 'ar_w', 'ar_b')
        self.weights = {name: self.array(model.weights['unit_'+name].detach()) for name in names}
        self.divisor = SELECTED_UNIT_DIVISOR

    @staticmethod
    def array(tensor):
        """In the model's own precision (single for a half-precision model, which NumPy has no fast arithmetic for)."""
        return (tensor.float() if tensor.element_size() < 4 else tensor).cpu().numpy()

    def begin(self, context, keys, action):
        p = self.weights
        zeros = np.zeros(len(p['query_b']), dtype=p['query_b'].dtype)
        return {'context': context, 'keys': keys, 'state': (zeros, zeros), 'action': p['action_embedding'][action],
                'projected': np.concatenate([keys, p['end_key'].reshape(1, -1)]) @ p['score_k_w']+p['score_b']}

    def scores(self, unit):
        import torch
        p, (h, c) = self.weights, unit['state']
        query = np.maximum(unit['context'], 0) @ p['query_w']+p['query_b']
        i, f, g, o = np.split(query @ p['lstm_input_w']+h @ p['lstm_hidden_w']+p['lstm_b'], 4)
        sigmoid = lambda x: 1/(1+np.exp(-x))
        c = sigmoid(f)*c+sigmoid(i)*np.tanh(g)
        h = sigmoid(o)*np.tanh(c)
        logits = np.tanh(unit['projected']+h @ p['score_q_w']) @ unit['action']
        return torch.from_numpy(logits), {**unit, 'state': (h, c)}

    def add(self, unit, index):
        p = self.weights
        return {**unit, 'context': unit['context']+(unit['keys'][index]/self.divisor) @ p['ar_w']+p['ar_b']}


class Batched:
    """A TorchLivePolicy whose network body runs for many looks at once."""

    def __init__(self, live):
        self.live = live
        self.memories, self.next_token = {}, 1
        self.units = UnitPointer(live.model)

    def bodies(self, encoded, memories):
        """Per look, what the policy's _trunk would return for it alone."""
        import torch
        live, rows = self.live, len(encoded)
        model = live.model
        counts = [entity_count(e) for e in encoded]
        out = model.encode_batch(encoded)
        states = [live.initial_state() if m is None else m for m in memories]
        state = [tuple(torch.cat([s[layer][k] for s in states]) for k in range(2)) for layer in range(len(states[0]))]
        core, state = model.core(out['core_input'][:, None], torch.zeros((rows, 1), dtype=torch.bool, device=model.device),
                                 state)
        core = core[:, 0]
        bodies = []
        for i, (n, first) in enumerate(zip(counts, live.first_heads(core))):
            bodies.append({'core': core[i:i+1], **first,
                           'state': [tuple(part[i:i+1] for part in layer) for layer in state],
                           'keys': out['keys'][i:i+1, :n], 'features': out['features'][i:i+1, :n],
                           'map': out['map'][i:i+1], 'pixels': out['pixels'][i:i+1, :n], 'real': out['real'][i:i+1, :n]})
        return bodies

    def decide(self, looks):
        """decide() for many looks with their precomputed bodies, in lockstep: every round, each head call the looks
        are waiting on runs once for all of them (head_batch). looks: (body, encoded, memory, rng_state, deterministic,
        options, constant_pace, pace_bias) each. Per look: (True, (result with a memory token, rng state after)) or
        (False, traceback)."""
        live, runs = self.live, []
        for body, encoded, memory, rng_state, deterministic, options, constant_pace, pace_bias in looks:
            rng = np.random.Generator(getattr(np.random, rng_state['bit_generator'])())
            rng.bit_generator.state = rng_state
            # decide_steps reads these before its first yield, so each look sees its own.
            live._trunk = lambda *args, body=body, **kwargs: body
            live.constant_pace, live.pace_bias = constant_pace, pace_bias
            run = {'rng': rng}
            try:
                run['steps'] = live.decide_steps(encoded, memory, rng=rng, deterministic=deterministic, **options)
                self._advance(run, None)
            finally:
                del live._trunk
            runs.append(run)
        while True:
            waiting = {}
            for run in runs:
                # Picking units one by one: small steps, here and now (UnitPointer), not a GPU round trip each.
                while 'request' in run and run['request'][0] in ('_unit_scores', '_unit_add'):
                    name, call = run.pop('request')
                    try:
                        answer = self.units.scores(call[1]) if name == '_unit_scores' else self.units.add(*call[1:])
                    except Exception:
                        run['error'] = traceback.format_exc()
                    else:
                        self._advance(run, answer)
                if 'request' in run:
                    waiting.setdefault(run['request'][0], []).append(run)
            if not waiting:
                break
            for name, group in waiting.items():
                calls = [run.pop('request')[1] for run in group]
                try:
                    replies = self.head_batch(name, calls)
                except Exception:  # Find the bad look: one at a time, so the rest still get their answers.
                    replies = []
                    for call in calls:
                        try:
                            replies.append((True, self.head_batch(name, [call])[0]))
                        except Exception:
                            replies.append((False, traceback.format_exc()))
                else:
                    replies = [(True, answer) for answer in replies]
                for run, (ok, answer) in zip(group, replies):
                    if ok:
                        self._advance(run, answer)
                    else:
                        run['error'] = answer
        from nn_numpy import Tensor
        results = []
        for run in runs:
            if 'error' in run:
                results.append((False, run['error']))
                continue
            actions, trace, memory, value, logp, entropy = run['result']
            token, self.next_token = self.next_token, self.next_token+1
            self.memories[token] = memory
            # The actors read float(x.data): an nn_numpy Tensor each.
            value, logp, entropy = (Tensor(np.asarray(plain(x.data), dtype=float)) for x in (value, logp, entropy))
            results.append((True, (plain((actions, trace, token, value, logp, entropy)), run['rng'].bit_generator.state)))
        return results

    @staticmethod
    def _advance(run, answer):
        """Send a look's decide_steps its last call's answer: next it waits on a call ('request'), or it is done."""
        try:
            run['request'] = run['steps'].send(answer)
        except StopIteration as done:
            run['result'] = done.value
        except Exception:
            run['error'] = traceback.format_exc()

    def head_batch(self, name, calls):
        """TorchLivePolicy's head call `name` for every look in calls (its arguments each), as one batch: the answers
        are what live.<name>(*call) returns for each, up to float rounding. Entity rows are padded to the longest
        look; each look reads back only its own."""
        import torch
        live, model = self.live, self.live.model
        trunks = [call[0] for call in calls]
        cores = torch.cat([t['core'] for t in trunks])
        counts = [t['keys'].shape[1] for t in trunks]
        longest = max(counts)

        def padded(rows):
            """(looks, longest, width): each look's (1, count, width) rows, zeros after."""
            out = rows[0].new_zeros((len(rows), longest, rows[0].shape[-1]))
            for i, (row, n) in enumerate(zip(rows, counts)):
                out[i, :n] = row[0]
            return out

        def actions(index=1):
            return model.indices([call[index] for call in calls])
        if name == '_unit_begin':
            # What UnitPointer needs of each look, in one transfer.
            context = model.unit_context(cores, actions())
            flat = self.units.array(torch.cat([context.reshape(-1)]+[t['keys'][0].reshape(-1) for t in trunks]))
            width, size = context.shape[1], trunks[0]['keys'].shape[-1]
            keys = np.split(flat[len(calls)*width:].reshape(-1, size), np.cumsum(counts)[:-1])
            return [self.units.begin(flat[i*width:(i+1)*width], keys[i], call[1]) for i, call in enumerate(calls)]
        if name == '_selection_summary':
            chosen = [call[1] or [0] for call in calls]
            width = max(len(c) for c in chosen)
            summary = model.selection_summary(padded([t['features'] for t in trunks]), model.indices(list(range(len(calls)))),
                                              model.indices([c+[0]*(width-len(c)) for c in chosen]),
                                              model.indices([len(call[1]) for call in calls]))
            return [summary[i:i+1] for i in range(len(calls))]
        summaries = lambda: torch.cat([call[2] for call in calls])
        if name == '_slot_logits':
            logits = model.slot_logits(cores, actions(), summaries()).cpu()
            return [logits[i] for i in range(len(calls))]
        if name == '_target_logits':
            logits = model.target_logits(cores, actions(), summaries(), padded([t['keys'] for t in trunks])).cpu()
            return [logits[i, :n] for i, n in enumerate(counts)]
        if name == '_angle_logits':  # construction bearings (TODO #7) as the call's third argument, when the config has them
            bearings = (model.array(np.stack([np.asarray(call[2], dtype=np.float32) for call in calls]))
                        if live.config.get('angle_bearings') else None)
            logits = model.angle_logits(cores, actions(), bearings).cpu()
            return [logits[i] for i in range(len(calls))]
        if name == '_angle_logits_many':  # placement search: each call's K candidate sites, in one batch
            sizes = [len(call[2]) for call in calls]
            repeat = model.indices(sizes)
            logits = model.angle_logits(torch.repeat_interleave(cores, repeat, dim=0),
                                        torch.repeat_interleave(actions(), repeat, dim=0),
                                        model.array(np.concatenate([np.asarray(call[2], dtype=np.float32) for call in calls]))).cpu()
            return list(torch.split(logits, sizes))
        if name == '_location' and live.config.get('network') != 'movement':
            builds = [i for i, call in enumerate(calls) if call[3] is not None]
            build = (model.indices(builds), model.array(np.stack([calls[i][3] for i in builds]))) if builds else None
            logits = model.location(torch.cat([t['map'] for t in trunks]), cores, actions(), summaries(), build).cpu()
            return [logits[i] for i in range(len(calls))]
        return [getattr(live, name)(*call) for call in calls]  # the movement network's location: one at a time


def plain(value):
    """value with every torch tensor turned into NumPy, also inside nn_numpy Tensors, so a torch-free client can
    unpickle it."""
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
        models[checkpoint_id(path)] = Batched(live)
        del reference
    key = bytes.fromhex(os.environ[KEY_ENV])
    listener = Listener(('127.0.0.1', args.port), authkey=key)
    arrivals = queue.Queue()

    def accept():
        while True:
            arrivals.put(listener.accept())
    threading.Thread(target=accept, daemon=True).start()
    Path(args.ready).write_text(json.dumps({'port': listener.address[1], 'pid': os.getpid()}), encoding='utf-8')
    connections, served, passes, statics = [], 0, 0, {}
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
                    message = ForkingPickler.loads(zlib.decompress(raw))
                except (EOFError, OSError):
                    connections.remove(connection)
                    statics.pop(connection, None)
                    continue
                if message[0] == 'decide':  # remote_policy sends a game's terrain with its first look only
                    encoded = message[2]
                    if 'map_static' in encoded:
                        statics[connection] = encoded['map_static']
                    else:
                        encoded['map_static'] = statics[connection]
                pending.append((connection, message))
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
                    batched = models.get(message[1])
                    if batched is None:
                        reply(connection, error=f'Not served here: {message[1]}')
                        continue
                    reply(connection, value={'config': batched.live.config, 'snapshot_rate': batched.live.snapshot_rate})
                elif message[0] == 'decide':
                    looks.setdefault(message[1], []).append((connection, message))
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
                try:
                    answers = batched.decide([(body, m[2], memory, *m[4:]) for (_, m), body, memory
                                              in zip(group, bodies, memories)])
                except Exception:
                    answers = [(False, traceback.format_exc())]*len(group)
                for (connection, _), (ok, value) in zip(group, answers):
                    reply(connection, **({'value': value} if ok else {'error': value}))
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


def send(connection, message):
    """A game's message to the server, compressed: a look pickles to ~90-160 KB and zlib level 1 takes it ~10x
    smaller in ~0.1 ms (6 Dec), which matters to a server across a network (a cloud GPU through an SSH tunnel)."""
    connection.send_bytes(zlib.compress(ForkingPickler.dumps(message), 1))


def remote_policy(address, checkpoint):
    """A NeuralPolicy stand-in (no weights, no torch) whose decide runs on the inference server at address."""
    connection = Client(address, authkey=bytes.fromhex(os.environ[KEY_ENV]))
    model = checkpoint_id(checkpoint)
    send(connection, ('hello', model))
    info = answer(connection)
    from generals_policy import NeuralPolicy

    class RemotePolicy(NeuralPolicy):
        mask_cache_rows = 2  # One look at a time.

        def __init__(self):
            super().__init__(info['config'], parameters=False)
            self.snapshot_rate = info['snapshot_rate']
            self.constant_pace, self.pace_bias, self.checkpoint = False, 0., model
            self.map_static = None

        def decide(self, encoded, memory=None, *, rng=None, deterministic=False, **options):
            # The terrain (~0.9 MB, the same array all game) goes with the first look only; the server keeps it.
            sent = encoded if encoded['map_static'] is not self.map_static else {
                k: v for k, v in encoded.items() if k != 'map_static'}
            self.map_static = encoded['map_static']
            # The action mask is CPU work: done here, in parallel across the games, not in the server's loop.
            options = dict(options, live_mask=self.live_mask(encoded))
            send(connection, ('decide', self.checkpoint, sent, memory, rng.bit_generator.state, deterministic,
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
