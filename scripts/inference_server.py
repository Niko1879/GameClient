"""Batched inference for many games at once: one process holds each checkpoint and runs the network for every waiting look
of every game in one batch. A batch of 32 looks takes the GPU about twice as long as one look alone, so the server does
nothing else: each game's own process prepares its looks and draws its orders (remote_policy; NumPy, no torch import).

  python -B scripts/inference_server.py --checkpoint a.npz --checkpoint b.npz --device cuda --ready ready.json

The ready file gets the port once the models are loaded; the key comes from GENERALS_INFERENCE_KEY (hex). A game
process uses remote_policy(address, checkpoint) in place of loading the checkpoint (evaluate_events
--inference-server). A look is one message for the network's body, then one more if its order needs a target or a place.
Batching is natural: while the server works, the other games' looks queue up, and the next pass takes them all. The
draws use the actor's own rng, so a game plays as it would in-process, up to float rounding.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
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
# The most graphics memory one server takes: two of them and the desktop on a 12 GB card. PyTorch keeps every block it has used,
# and looks vary in size: without a limit two servers filled the card and spilled into RAM (31 Dec 2026).
# In use at once: 1.6 at 24 games. Each process takes about 0.9 more outside PyTorch's count.
MEMORY_GIB = 3.5


def checkpoint_id(path):
    """A checkpoint's sha256: how games name the model they want, so a server on another machine (its own paths)
    serves the same file."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


class UnitPointer:
    """The unit head's loop (TorchPolicyV3's unit_keys, unit_query, unit_step, unit_logits, unit_add) for one look, in NumPy
    in the game's own process. An order picks its units one at a time, each pick waiting for the last: on the GPU that was
    two calls and a transfer per unit, for a 32-wide LSTM and pointer that NumPy finishes sooner (28 Dec 2026)."""
    NAMES = ('query_w', 'query_b', 'lstm_input_w', 'lstm_hidden_w', 'lstm_b', 'score_q_w', 'score_k_w', 'score_b',
             'end_key', 'action_embedding', 'ar_w', 'ar_b', 'in_w', 'in_b')

    def __init__(self, weights, divisor):
        self.weights, self.divisor = weights, divisor

    def begin(self, core, keys, action):
        p = self.weights
        # TorchPolicyV3.unit_context
        context = np.concatenate([core, p['action_embedding'][action]])
        if 'head_w' in p:
            context = np.maximum(context @ p['head_w']+p['head_b'], 0)
        context = context @ p['in_w']+p['in_b']
        zeros = np.zeros(len(p['query_b']), dtype=p['query_b'].dtype)
        return {'context': context, 'keys': keys, 'state': (zeros, zeros), 'action': p['action_embedding'][action],
                'projected': np.concatenate([keys, p['end_key'].reshape(1, -1)]) @ p['score_k_w']+p['score_b']}

    def scores(self, unit):
        p, (h, c) = self.weights, unit['state']
        query = np.maximum(unit['context'], 0) @ p['query_w']+p['query_b']
        i, f, g, o = np.split(query @ p['lstm_input_w']+h @ p['lstm_hidden_w']+p['lstm_b'], 4)
        sigmoid = lambda x: 1/(1+np.exp(-x))
        c = sigmoid(f)*c+sigmoid(i)*np.tanh(g)
        h = sigmoid(o)*np.tanh(c)
        return np.tanh(unit['projected']+h @ p['score_q_w']) @ unit['action'], {**unit, 'state': (h, c)}

    def add(self, unit, index):
        p = self.weights
        return {**unit, 'context': unit['context']+(unit['keys'][index]/self.divisor) @ p['ar_w']+p['ar_b']}


def array(tensor):
    """A tensor in NumPy, in the model's own precision (single for a half-precision model)."""
    return (tensor.float() if tensor.is_floating_point() and tensor.element_size() < 4 else tensor).cpu().numpy()


class Judge:
    """The RL critic beside the models: per pair of views, for the first player, [the chance to win, the time-discounted
    result's share at each of critic.DECAYS] (surrender.py)."""

    def __init__(self, path, init, device):
        from critic import load_critic
        self.model, self.reference, metadata = load_critic(path, device=device, init=init)
        if metadata['settings'].get('tallies'):
            raise SystemExit('This critic needs the earnings, which a live game does not report: judge with one trained without --tallies')

    def chances(self, pairs):
        import torch
        from training_preparation import merge_values
        rows = [{name: value for name, value in row.items() if name != 'who'} for pair in pairs for row in pair]
        values = merge_values(rows)
        values['map_statics'] = np.concatenate([row['map_statics'][0] for row in rows]), rows[0]['map_statics'][1]
        values['map_static_index'] = np.arange(len(rows)), rows[0]['map_static_index'][1]
        cores = self.model.cores(dict(values, who=np.concatenate([row['who'] for pair in pairs for row in pair])))
        ours, theirs = cores[::2], cores[1::2]
        ab, ba = torch.cat([ours, theirs], dim=1), torch.cat([theirs, ours], dim=1)
        logits = torch.cat([head(ab)-head(ba) for head in (self.model.head, self.model.timed_head)], dim=1)
        return torch.sigmoid(logits.float()).cpu().tolist()


class Batched:
    """A TorchLivePolicy whose network runs for many looks at once: bodies, then the heads their orders need."""

    def __init__(self, live, half=False):
        from torch_inference import InferenceBody
        self.live, self.body = live, InferenceBody(live.model, half)

    def hello(self):
        """What a game's process needs to prepare looks and draw orders itself."""
        from torch_policy_v3 import SELECTED_UNIT_DIVISOR
        weights = self.live.model.weights
        delay = ('delay_action_embedding', 'delay_w', 'delay_b')
        unit = UnitPointer.NAMES+(('head_w', 'head_b') if self.live.config.get('head_hidden') else ())
        return {'config': self.live.config, 'snapshot_rate': self.live.snapshot_rate, 'unit_divisor': SELECTED_UNIT_DIVISOR,
                'unit': {name: array(weights['unit_'+name].detach()) for name in unit},
                'delay': {name: array(weights[name].detach()) for name in delay} if self.live.config.get('delay_bins') else None}

    def bodies(self, rows, statics, memories=None):
        """Per look (its encode_values alone, and its game's terrain planes on the device): what its heads read, which stays
        here, and what its game's process needs to choose an order."""
        import torch
        from torch_inference import packing
        from training_preparation import merge_values
        live, model, values = self.live, self.live.model, merge_values(rows)
        staged = model.stager.stage({**values, **packing(values)})
        staged['map_statics'], staged['map_static_index'] = torch.stack(statics), torch.arange(len(rows), device=model.device)
        core, features, keys, spatial = self.body(staged)
        states = [None]*len(rows)
        if live.config.get('memory'):  # Each game's process holds its memory: what it was after its last order comes with the look.
            size = live.config['memory']
            held = np.stack([np.zeros((2, size), np.float32) if m is None else m for m in memories or states])
            held = torch.as_tensor(held, device=core.device, dtype=core.dtype)
            core, ((h, c),) = model.remember(core[:, None], None, [(held[:, 0], held[:, 1])])
            core, states = core[:, 0], array(torch.stack([h, c], dim=1))
        counts = [row['numeric'][0].shape[1] for row in rows]
        trunks = [{'core': core[i:i+1], 'keys': keys[i:i+1, :n], 'features': features[i:i+1, :n], 'map': spatial[i:i+1]} for i, n in enumerate(counts)]
        firsts = [{'value': float(first['value'].data), 'pace': first['pace'], 'action_logits': array(first['action_logits']),
                   'delay': None if first['delay'] is None else array(first['delay']), 'core': one, 'keys': own, 'state': state}
                  for first, one, own, state in zip(self.live.first_heads(core), array(core), self.split(keys, counts), states)]
        return trunks, firsts

    @staticmethod
    def split(rows, counts):
        """Each look's own rows of a padded batch, in one transfer."""
        return [row[:n].copy() for row, n in zip(array(rows), counts)]

    def heads(self, name, calls):
        """Head `name` for every (trunk, action, selected units, extra) in calls, as one batch: in NumPy, what
        TorchLivePolicy's call returns for each alone, up to float rounding. Entity rows are padded to the longest look;
        each look reads back only its own."""
        import torch
        live, model = self.live, self.live.model
        trunks, looks = [call[0] for call in calls], range(len(calls))
        cores, actions = torch.cat([t['core'] for t in trunks]), model.indices([call[1] for call in calls])
        counts = [t['keys'].shape[1] for t in trunks]

        def padded(rows):
            """(looks, longest, width): each look's (1, count, width) rows, zeros after."""
            out = rows[0].new_zeros((len(rows), max(counts), rows[0].shape[-1]))
            for i, (row, n) in enumerate(zip(rows, counts)):
                out[i, :n] = row[0]
            return out

        def summaries():
            chosen = [call[2] or [0] for call in calls]
            width = max(len(c) for c in chosen)
            return model.selection_summary(padded([t['features'] for t in trunks]), model.indices(list(looks)),
                                           model.indices([c+[0]*(width-len(c)) for c in chosen]),
                                           model.indices([len(call[2]) for call in calls]))
        if name == '_slot_logits':
            return list(array(model.slot_logits(cores, actions, summaries())))
        if name == '_target_logits':
            logits = array(model.target_logits(cores, actions, summaries(), padded([t['keys'] for t in trunks])))
            return [logits[i, :n] for i, n in enumerate(counts)]
        if name == '_angle_logits':  # construction bearings (TODO #7) as the call's extra, when the config has them
            bearings = (model.array(np.stack([np.asarray(call[3], dtype=np.float32) for call in calls]))
                        if live.config.get('angle_bearings') else None)
            return list(array(model.angle_logits(cores, actions, bearings)))
        if name == '_angle_logits_many':  # placement search: each call's K candidate sites, in one batch
            sizes = [len(call[3]) for call in calls]
            repeat = model.indices(sizes)
            logits = array(model.angle_logits(torch.repeat_interleave(cores, repeat, dim=0),
                                              torch.repeat_interleave(actions, repeat, dim=0),
                                              model.array(np.concatenate([np.asarray(call[3], dtype=np.float32) for call in calls]))))
            return np.split(logits, np.cumsum(sizes)[:-1])
        if name == '_location':
            builds = [i for i in looks if calls[i][3] is not None]
            build = (model.indices(builds), model.array(np.stack([calls[i][3] for i in builds]))) if builds else None
            return list(array(model.location(torch.cat([t['map'] for t in trunks]), cores, actions, summaries(), build)))
        raise ValueError(f'No head {name}')


def serve(args):
    import torch
    from engine_runtime import disable_power_throttling
    from policy_checkpoints import live_policy, load_policy
    disable_power_throttling()
    on_gpu = str(args.device).startswith('cuda')
    if on_gpu and args.memory_gib:  # at the limit PyTorch frees its spare blocks and tries again
        total = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.memory_gib*2**30/total), torch.empty(0, device=args.device).device)
    models = {}
    for path in args.checkpoint:
        reference, _, _ = load_policy(path, optimizer=False)
        live = live_policy(reference, device=args.device)
        models[checkpoint_id(path)] = Batched(live, getattr(args, 'half', False))
        del reference
    judges = {checkpoint_id(args.critic): Judge(args.critic, args.critic_init, args.device)} if getattr(args, 'critic', None) else {}
    key = bytes.fromhex(os.environ[KEY_ENV])
    listener = Listener(('127.0.0.1', args.port), authkey=key)
    arrivals = queue.Queue()

    def accept():
        while True:
            arrivals.put(listener.accept())
    threading.Thread(target=accept, daemon=True).start()
    Path(args.ready).write_text(json.dumps({'port': listener.address[1], 'pid': os.getpid()}), encoding='utf-8')
    # Per game connection: its terrain planes (sent with its first look), its latest look's trunk, both on the device.
    connections, served, passes, statics, trunks = [], 0, 0, {}, {}
    # Where the server's time goes, logged every STATS_SECONDS: receive (unpickle), body pass, heads, replies, idle.
    import time
    seconds, received_bytes, last = dict.fromkeys(('receive', 'bodies', 'heads', 'replies', 'idle', 'judge'), 0.), 0, time.perf_counter()

    @contextmanager
    def timed(name):
        mark = time.perf_counter()
        yield
        seconds[name] += time.perf_counter()-mark

    def run(group, call):
        """call(messages) for a batch, its answers sent; if it fails, one at a time, so one bad look ends only its game."""
        try:
            answers = [(True, value) for value in call(group)]
        except Exception:
            answers = [(False, traceback.format_exc())]
            if len(group) > 1:
                print(json.dumps({'event': 'batch_failed', 'looks': len(group), 'error': answers[0][1][-300:]}), flush=True)
                for item in group:
                    run([item], call)
                return
        with timed('replies'):
            for (connection, _), (ok, value) in zip(group, answers):
                reply(connection, **({'value': value} if ok else {'error': value}))

    def look(batched, group):
        for connection, message in group:
            if message[3] is not None:
                statics[connection] = batched.live.model.array(message[3])
        found, firsts = batched.bodies([m[2] for _, m in group], [statics[c] for c, _ in group], [m[4] for _, m in group])
        trunks.update((connection, trunk) for (connection, _), trunk in zip(group, found))
        return firsts

    with torch.inference_mode():
        while True:
            while not arrivals.empty():
                connections.append(arrivals.get())
            if not connections:
                connections.append(arrivals.get())
            looks, heads, judged = {}, {}, {}
            with timed('idle'):
                ready = wait(connections, timeout=0.05)
            with timed('receive'):
                for connection in ready:
                    try:
                        raw = connection.recv_bytes()
                    except (EOFError, OSError):
                        connections.remove(connection)
                        statics.pop(connection, None), trunks.pop(connection, None)
                        continue
                    received_bytes += len(raw)
                    message = ForkingPickler.loads(zlib.decompress(raw))
                    if message[1] in judges:
                        if message[0] == 'judge':
                            judged.setdefault(message[1], []).append((connection, message))
                        else:
                            reply(connection, value={'config': judges[message[1]].reference.config})
                    elif message[1] not in models:
                        reply(connection, error=f'Not served here: {message[1]}')
                    elif message[0] == 'hello':
                        reply(connection, value=models[message[1]].hello())
                    elif message[0] == 'look':
                        looks.setdefault(message[1], []).append((connection, message))
                    else:
                        heads.setdefault((message[1], message[2]), []).append((connection, message))
            for (model, name), group in heads.items():  # first: they finish orders whose games are waiting
                with timed('heads'):
                    run(group, lambda items: models[model].heads(name, [(trunks[c], *m[3:]) for c, m in items]))
            for model, group in looks.items():
                with timed('bodies'):
                    run(group, lambda items: look(models[model], items))
                served, passes = served+len(group), passes+1
            for critic, group in judged.items():
                with timed('judge'):
                    run(group, lambda items: judges[critic].chances([m[2] for _, m in items]))
            if time.perf_counter()-last > STATS_SECONDS:
                print(json.dumps({'looks': served, 'passes': passes, 'mean_batch': round(served/max(1, passes), 2),
                                  'mean_kib_per_look': round(received_bytes/1024/max(1, served), 1),
                                  **{k: round(v, 1) for k, v in seconds.items()},
                                  **({'gpu_peak_gib': round(torch.cuda.max_memory_allocated()/2**30, 2),
                                      'gpu_held_gib': round(torch.cuda.memory_reserved()/2**30, 2)} if on_gpu else {})}), flush=True)  # replies: inside bodies and heads
                served = passes = received_bytes = 0
                seconds, last = dict.fromkeys(seconds, 0.), time.perf_counter()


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


def remote_critic(address, critic):
    """(its policy's config, ask(pair of staged rows) -> Judge.chances of it) for a critic, named by its sha256."""
    connection = Client(address, authkey=bytes.fromhex(os.environ[KEY_ENV]))

    def ask(kind, *message):
        send(connection, (kind, critic, *message))
        return answer(connection)
    return ask('hello')['config'], lambda pair: ask('judge', pair)


def remote_policy(address, checkpoint, production=None, groups=None):
    """A NeuralPolicy stand-in (no torch, none of the network but the unit pointer) whose network runs on the inference
    server at address. The rest of a look is done here, in parallel across the games: its preparation (encode_values),
    legality masks, draws, unit picks and placement.

    production: another remote policy, which decides all but unit control (production.py; groups: only these of its GROUPS): those orders
    are as likely as it has them, and it fills in their builder, place and so on. Unit control, and when to order, is this one's."""
    connection = Client(address, authkey=bytes.fromhex(os.environ[KEY_ENV]))
    model = checkpoint_id(checkpoint)

    def ask(kind, *message):
        send(connection, (kind, model, *message))
        return answer(connection)
    info = ask('hello')
    from generals_policy import SCATTER_SCALE, NeuralPolicy
    from nn_numpy import Tensor
    from training_preparation import PreparationSpec, encode_values, static_planes
    if production is not None:
        from production import GROUPS, comparable, mix_orders, production_groups
        if production.config.get('memory') or not comparable(production.config, info['config']):
            raise ValueError('The production model must be one without a memory, with the same orders and inputs')

    class RemotePolicy(NeuralPolicy):
        mask_cache_rows = 2  # One look at a time.

        def __init__(self):
            super().__init__(info['config'], parameters=False)
            self.snapshot_rate = info['snapshot_rate']
            self.constant_pace, self.pace_bias, self.checkpoint = False, 0., model
            self.units = UnitPointer(info['unit'], info['unit_divisor'])
            # As TorchLivePolicy: the actor applies the checkpoint's rating switch when it prepares the row.
            self.spec = PreparationSpec({**self.config, 'rating_input': True}, None, reference=self)
            self.terrain = None
            if production is not None:
                self.produces = production_groups(self, groups or tuple(GROUPS)) > 0

        def _trunk(self, encoded, memory=None):
            if production is not None:  # Both bodies at once.
                production.send_look(encoded)
            self.send_look(encoded, memory)
            if production is not None:
                production.take_look()
            return self.take_look()

        def send_look(self, encoded, memory=None):
            values, _ = encode_values(self.spec, [encoded])
            # The terrain (~0.2 MB, the same all game) goes with the first look only; the server keeps it.
            key, _ = static_planes(self.spec, encoded, self.config['map_side']*SCATTER_SCALE)
            (planes, _), _ = values.pop('map_statics'), values.pop('map_static_index')
            send(connection, ('look', model, values, None if key == self.terrain else planes[0], memory))
            self.terrain = key

        def take_look(self):
            first = answer(connection)
            self.latest = {**first, 'value': Tensor(first['value'])}
            return self.latest

        def _sampling_logits(self, logits):
            return logits if isinstance(logits, Tensor) else Tensor(logits)

        def _action_logits(self, trunk):
            return trunk['action_logits']

        def _order_logits(self, trunk, mask):
            logits = super()._order_logits(trunk, mask)
            if production is None:
                return logits
            legal = mask.copy()
            legal[self.action_index[(0, -1)]] = False  # When to order is the pace's.
            return mix_orders(production._order_logits(production.latest, mask).data, logits.data, legal, self.produces) if legal.any() else logits

        def _head(self, name, call):
            if production is not None:
                if name == '_unit_begin':  # An order's first head: its others follow the same model.
                    self.produced = self.produces[call[1]]
                if self.produced:
                    return getattr(production, name)(production.latest, *call[1:])
            return super()._head(name, call)

        def _pace(self, trunk):
            return None if trunk['pace'] is None else 0. if self.constant_pace else trunk['pace']+self.pace_bias

        def _delay_odds(self, hidden, action):
            p = info['delay']
            logits = np.maximum(hidden+p['delay_action_embedding'][action], 0) @ p['delay_w']+p['delay_b']
            odds = np.exp(logits-logits.max())
            return (odds/odds.sum()).tolist()

        def _unit_begin(self, trunk, action):
            return self.units.begin(trunk['core'], trunk['keys'], action)

        def _unit_scores(self, trunk, unit):
            return self.units.scores(unit)

        def _unit_add(self, trunk, unit, index):
            return self.units.add(unit, index)

        def _selection_summary(self, trunk, selected):
            return list(selected)  # The server sums them up in the head that reads them.

        def _slot_logits(self, trunk, action, selected):
            return ask('head', '_slot_logits', action, selected, None)

        def _target_logits(self, trunk, action, selected):
            return ask('head', '_target_logits', action, selected, None)

        def _angle_logits(self, trunk, action, bearings=None):
            return ask('head', '_angle_logits', action, None, bearings)

        def _angle_logits_many(self, trunk, action, bearings):
            return ask('head', '_angle_logits_many', action, None, bearings)

        def _location(self, trunk, action, selected, build_features=None):
            return Tensor(ask('head', '_location', action, selected, build_features))

        def decide_steps(self, *args, **kwargs):
            """As TorchLivePolicy.decide_steps: the look's pace in the trace, and after an order the delay head's odds."""
            result = yield from super().decide_steps(*args, **kwargs)
            return self.annotated(result)

        def annotated(self, result):
            trunk, trace = self.latest, result[1]
            pace = self._pace(trunk)
            if pace is not None:
                trace['pace'] = pace
            if trunk['delay'] is not None and result[0]:
                trace['delay_odds'] = self._delay_odds(trunk['delay'], self.action_choice(trace))
                trace['delay_scale'] = math.exp(0. if self.constant_pace else trunk['pace'])
            return result
    return RemotePolicy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--critic', help='An RL critic (critic_train.py) to judge self-play games with (surrender.py)')
    parser.add_argument('--critic-init', help='The policy checkpoint that critic was copied from')
    parser.add_argument('--device', default='cpu', help='cpu, or cuda (the ROCm/CUDA GPU; needs that torch build)')
    parser.add_argument('--half', action='store_true', help='The transformer and core in half precision')
    parser.add_argument('--memory-gib', type=float, default=MEMORY_GIB, help='Most graphics memory to take (0: no limit)')
    parser.add_argument('--port', type=int, default=0, help='0: any free port (written to --ready)')
    parser.add_argument('--ready', required=True, help='Written with the port once the models are loaded')
    serve(parser.parse_args())


if __name__ == '__main__':
    main()
