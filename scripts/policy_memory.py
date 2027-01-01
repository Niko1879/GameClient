"""A memory for the memory-free policy (user, 1 Jan 2027): a small LSTM after the core (network_alphastar.remember). It reads the
core's output at every order and adds what it remembers to what the heads read.

Trained first on whole recorded games to tell what one player cannot see, the enemy's army now and a minute on, with the policy
frozen; then given to the policy with a zero output, so it plays as before, and RL learns what to do with it.

policy_memory.py rows POLICY OUT GAMES RUN...    the frozen policy's core at every order of self-play games, and the truth; a RUN
    may also be a dataset.json of human games, its shards beside it: our own games alone teach only what we build
policy_memory.py train ROWS OUT.npz              the memory's weights, judged on games it has not seen
policy_memory.py add POLICY MEMORY.npz OUT.npz   the policy with that memory, playing as before

ROWS holds GAME~PLAYER.npz: core (orders, W) half precision, frame, truth (orders, 4): dollars of the enemy's vehicles, infantry and
aircraft then, and of all three a minute later (nan past the end)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

PREFIX = 'memory_'
SIZE = 488  # The LSTM's width: 2.4M weights with its input (1 Jan 2027: even with a transformer of 2.8M, both ahead of no memory).
MINUTE = 3600  # Frames.
TARGETS = ('vehicles', 'infantry', 'aircraft', 'in a minute')
AIRCRAFT = re.compile('Jet|Helix|Comanche|Aircraft')
BINS, TOP = 32, math.log1p(80)  # The odds are over 32 steps of log(1 + $1000s), up to $80k.
LENGTH, BATCH, EPOCHS, LR = 2048, 16, 12, 3e-4


def with_memory(policy, weights, seed=0):
    """The policy with a memory: `weights` {name: array} from its own training (without memory_out_w, which starts at zero)."""
    from generals_policy import NeuralPolicy
    if policy.config.get('memory'):
        raise ValueError('The policy has a memory already')
    added = NeuralPolicy({**policy.config, 'memory': int(weights['memory_h_w'].shape[0])}, seed)
    for name, parameter in policy.parameters.items():
        added.parameters[name].data[...] = parameter.data
    new = {name for name in added.parameters if name not in policy.parameters}
    if new != {*weights, PREFIX+'out_w'} or PREFIX+'out_w' in weights:
        raise ValueError(f'The model differs by {sorted(new)}, the memory holds {sorted(weights)}')
    for name, value in weights.items():
        if added.parameters[name].data.shape != value.shape:
            raise ValueError(f'{name}: {value.shape}, the policy takes {added.parameters[name].data.shape}')
        added.parameters[name].data[...] = value
    added.snapshot_rate = policy.snapshot_rate
    return added


def add(policy_path, memory_path, out):
    from generals_policy import NeuralPolicy
    policy, _, metadata = NeuralPolicy.load(policy_path, optimizer=False)
    with np.load(memory_path) as arrays:
        weights = {name: arrays[name] for name in arrays.files if name.startswith(PREFIX)}
    with_memory(policy, weights).save(out, None, metadata)


def army_prices(types):
    """(3, types): what one unit of each type adds to its owner's vehicles, infantry and aircraft, in dollars."""
    from critic_tallies import group, price
    table = np.zeros((3, len(types)), np.float32)
    for index, name in enumerate(types):
        if group(name) == 'army':
            table[2 if AIRCRAFT.search(name) else 1 if 'Infantry' in name else 0, index] = price(name)
    return table


def truths(frames, other_frames, other_army):
    """Per frame, the enemy's army at its last order before, and the whole of it a minute later."""
    at = lambda when: np.maximum(np.searchsorted(other_frames, when, side='right')-1, 0)
    later = np.where(frames+MINUTE <= other_frames[-1], other_army[at(frames+MINUTE)].sum(1), np.nan)
    return np.column_stack([other_army[at(frames)], later]).astype(np.float32)


_worker = {}


def _start(policy_path):
    from engine_runtime import disable_power_throttling
    from generals_policy import NeuralPolicy
    from policy_checkpoints import read_document
    disable_power_throttling()
    config = read_document(policy_path)['config']
    _worker.update(config=config, reference=NeuralPolicy(config, parameters=False), prices=army_prices(config['types']))


def _game(job):
    """(name, [(player, frames, truth, staged inputs)]) of one game with both players' orders."""
    from event_dataset import EventDataset, descriptor_of
    from training_preparation import PreparationSpec, encode_values
    name, folder, document = job
    dataset = EventDataset.of_document(Path(folder)/'dataset.json', document)
    spec = PreparationSpec(_worker['config'], dataset.key, reference=_worker['reference'])
    players = []
    for episode in dataset.entries[0]['episodes']:
        rows = [row for chunk in range(len(episode['rows']))
                for row in dataset.read((0, episode['shared'], descriptor_of(episode, chunk)), raw=True)]
        encoded = [row['encoded'] for row in rows]
        army = np.stack([_worker['prices'][:, row['types'][:len(row['own'])][row['own']]].sum(1) for row in encoded])
        values = [encode_values(spec, encoded[i:i+128])[0] for i in range(0, len(rows), 128)]
        players.append((episode['player'], np.asarray([row['frame'] for row in rows]), army, values))
    if len(players) != 2:
        raise ValueError(f'{name}: {len(players)} players')
    return name, [(player, frames, truths(frames, other[1], other[2]), values)
                  for (player, frames, _, values), other in zip(players, players[::-1])]


def collect(policy_path, out, games, runs, workers=8, device='cuda'):
    """rows: `games` self-play games drawn from the runs, skipping those already in `out`."""
    import torch
    from generals_policy import NeuralPolicy
    from rl_generation import entries_of
    from torch_policy_v3 import torch_policy
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policy, _, _ = NeuralPolicy.load(policy_path, optimizer=False)
    header = {'schema': 1, 'kind': 'generals_event_dataset', 'complete': True, 'config': policy.config}
    human = [run for run in runs if str(run).endswith('.json')]
    runs = [run for run in runs if run not in human]
    names = [(run, result['game']['name']) for run in runs for result in json.loads((Path(run)/'results.json').read_text())
             if not result['game'].get('opponent')]
    random.Random(7).shuffle(names)
    wanted = {}
    for run, name in sorted(names[:games]):
        if len(list(out.glob(f'{Path(run).name}~{name}~*.npz'))) < 2:
            wanted.setdefault(run, set()).add(name)
    jobs = [(f"{Path(run).name}~{result['game']['name']}", str(Path(run).resolve()/'shards'), {**header, 'entries': [entry]})
            for run, chosen in wanted.items() for result, entry, _ in entries_of(run, policy.encoder.identity, chosen)]
    for path in human:
        entries = [entry for entry in json.loads(Path(path).read_text(encoding='utf-8'))['entries'] if len(entry['episodes']) == 2]
        for entry in random.Random(7).sample(entries, min(games, len(entries))):
            name = f"human~{Path(entry['path']).stem}"
            if len(list(out.glob(f'{name}~*.npz'))) < 2:
                jobs.append((name, str(Path(path).resolve().parent), {**header, 'entries': [entry]}))
    model = torch_policy(policy, device=device, dtype=torch.float32).eval()
    done, orders, started, waiting, todo = 0, 0, time.time(), [], iter(jobs)
    print(len(jobs), 'games', flush=True)
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(policy_path,)) as pool, torch.inference_mode(), \
            torch.autocast(device, torch.bfloat16, enabled=device != 'cpu'):
        while True:
            while len(waiting) < 2*workers and (job := next(todo, None)):
                waiting.append(pool.submit(_game, job))
            if not waiting:
                break
            name, players = waiting.pop(0).result()
            for player, frames, truth, parts in players:
                core = np.concatenate([model.rows_core(model.encode_inputs(model.stager.stage(values))['core_input'])
                                       .float().cpu().numpy().astype(np.float16) for values in parts])
                if len(core) != len(frames) or not np.isfinite(core).all():
                    raise ValueError(f'{name}: player {player}')
                part = out/f'{name}~{player}.part'
                with open(part, 'wb') as stream:
                    np.savez(stream, core=core, frame=frames, truth=truth)
                os.replace(part, out/f'{name}~{player}.npz')
                orders += len(core)
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(done, 'games', orders, 'orders', round(time.time()-started), 's', flush=True)


def estimator(core, size=SIZE):
    """The module trained: the memory as network_alphastar.remember computes it, and a head, used here only, that gives odds."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from network_alphastar import MEMORY_INPUT

    class Estimator(nn.Module):
        def __init__(self):
            super().__init__()
            self.input, self.drop = nn.Linear(core, MEMORY_INPUT), nn.Dropout(.1)
            self.lstm = nn.LSTM(MEMORY_INPUT, size, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(MEMORY_INPUT+size), nn.Linear(MEMORY_INPUT+size, MEMORY_INPUT), nn.GELU(),
                                      nn.Dropout(.1), nn.Linear(MEMORY_INPUT, len(TARGETS)*BINS))

        def forward(self, cores):
            x = self.input(self.drop(cores))
            x = F.layer_norm(x, x.shape[-1:], eps=1e-5)
            remembered, _ = self.lstm(x)
            return self.head(torch.cat([x, remembered], -1)).unflatten(-1, (len(TARGETS), BINS))

        def weights(self):
            """As the policy holds them: torch's LSTM equations with its two biases as one."""
            lstm = self.lstm
            return {name: value.detach().float().cpu().numpy() for name, value in {
                'memory_in_w': self.input.weight.T, 'memory_in_b': self.input.bias, 'memory_x_w': lstm.weight_ih_l0.T,
                'memory_h_w': lstm.weight_hh_l0.T, 'memory_gate_b': lstm.bias_ih_l0+lstm.bias_hh_l0}.items()}
    return Estimator()


def train(rows, out, device='cuda', epochs=EPOCHS, seed=0):
    """Games are split by name: 15% for the report, 10% pick the epoch."""
    import torch
    from torch.nn import functional as F
    sets = dict(train=[], validation=[], test=[])
    for path in sorted(Path(rows).glob('*.npz')):
        draw = int(hashlib.sha256(path.stem.rsplit('~', 1)[0].encode()).hexdigest(), 16) % 100
        with np.load(path) as arrays:
            sets['test' if draw < 15 else 'validation' if draw < 25 else 'train'].append(
                {'human': path.stem.startswith('human~'), **{name: arrays[name][:LENGTH] for name in ('core', 'truth')}})
    print({name: len(views) for name, views in sets.items()}, dict(size=SIZE, lr=LR, batch=BATCH, epochs=epochs, length=LENGTH,
          bins=BINS, dropout=.1, weight_decay=.01, seed=seed), flush=True)
    torch.manual_seed(seed)
    net = estimator(sets['train'][0]['core'].shape[1]).to(device)
    middles = ((torch.arange(BINS)+.5)/BINS*TOP).to(device)

    def losses(views):
        longest = max(len(view['core']) for view in views)
        cores = torch.zeros(len(views), longest, views[0]['core'].shape[1])
        truth = torch.full((len(views), longest, len(TARGETS)), float('nan'))
        for index, view in enumerate(views):
            cores[index, :len(view['core'])] = torch.from_numpy(view['core'].astype(np.float32))
            truth[index, :len(view['truth'])] = torch.from_numpy(view['truth'])
        cores, truth = cores.to(device), truth.to(device)
        bins = (torch.log1p(truth.nan_to_num()/1000)/TOP*BINS).long().clamp(0, BINS-1)
        odds, use = net(cores).float(), ~truth.isnan()
        return F.cross_entropy(odds.flatten(0, 2), bins.flatten(), reduction='none').view(truth.shape), use, odds

    def scores(views):
        """Per view its loss per target; and over all orders the guessed and the true army."""
        net.eval()
        found, guessed = [], []
        with torch.inference_mode():
            for view in views:
                loss, use, odds = losses([view])
                found.append(((loss*use).sum(1)/use.sum(1).clamp_min(1))[0].cpu().numpy())
                guessed.append((1000*torch.expm1((odds.softmax(-1)*middles).sum(-1)))[0, :, :3].sum(-1).cpu().numpy())
        net.train()
        return np.stack(found), np.concatenate(guessed), np.concatenate([view['truth'][:, :3].sum(1) for view in views])
    optimizer, draw = torch.optim.AdamW(net.parameters(), LR, weight_decay=.01), np.random.default_rng(seed)
    steps, best, started = epochs*math.ceil(len(sets['train'])/BATCH), (math.inf, None), time.time()
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1, (i+1)/50)*.5*(1+math.cos(math.pi*i/steps)))
    for epoch in range(epochs):
        order, total = draw.permutation(len(sets['train'])), 0.
        for start in range(0, len(order), BATCH):
            loss, use, _ = losses([sets['train'][i] for i in order[start:start+BATCH]])
            loss = loss[use].mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
        validation = float(scores(sets['validation'])[0].mean())
        print(f"epoch {epoch+1}: train {total/math.ceil(len(order)/BATCH):.4f} validation {validation:.4f} {time.time()-started:.0f}s", flush=True)
        if validation < best[0]:
            best = validation, {name: value.detach().clone() for name, value in net.state_dict().items()}
    net.load_state_dict(best[1])
    report = {}
    for kind, views in (('self-play', [view for view in sets['test'] if not view['human']]),
                        ('human', [view for view in sets['test'] if view['human']])):
        if views:
            found, guessed, true = scores(views)
            report[kind] = dict(views=len(views), loss=float(found.mean()), **dict(zip(TARGETS, found.mean(0).round(4).tolist())),
                                correlation=float(np.corrcoef(guessed, true)[0, 1]), typical_miss=float(np.median(abs(guessed-true))))
            print('unseen', kind, 'games:', json.dumps(report[kind]), flush=True)
    with open(out, 'wb') as stream:
        np.savez(stream, **net.weights())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    rows = commands.add_parser('rows')
    rows.add_argument('policy')
    rows.add_argument('out')
    rows.add_argument('games', type=int)
    rows.add_argument('runs', nargs='+')
    rows.add_argument('--workers', type=int, default=8)
    fit = commands.add_parser('train')
    fit.add_argument('rows')
    fit.add_argument('out')
    for command in (rows, fit):
        command.add_argument('--device', default='cuda')
    join = commands.add_parser('add')
    join.add_argument('policy')
    join.add_argument('memory', help='npz of the memory_* weights')
    join.add_argument('out')
    args = parser.parse_args()
    if args.command == 'rows':
        os.environ.setdefault('GENERALS_RATING_INPUT', '1')  # As the RL runs' policies play.
        collect(args.policy, args.out, args.games, args.runs, args.workers, args.device)
    elif args.command == 'train':
        from engine_runtime import disable_power_throttling
        disable_power_throttling()
        train(args.rows, args.out, args.device)
    else:
        add(args.policy, args.memory, args.out)


if __name__ == '__main__':
    main()
