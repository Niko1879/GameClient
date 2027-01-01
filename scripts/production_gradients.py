#!/usr/bin/env python3
"""How hard the production term (train_events.RowWeights: production_weight) pulls beside the PPO term, on real rows of an RL update: gradient sizes
at weight 1, its size by group for each model given, and the time it adds. Changes no model. On a rented machine, beside train.sh:
    .venv/bin/python -B code/production_gradients.py data/dataset.json data/weights.json CURRENT.npz ORIGINAL.npz --models u1.npz u2.npz"""
import argparse, collections, json, random, time

import numpy as np
import torch

from event_dataset import EventDataset, descriptor_of
from generals_policy import NeuralPolicy
from production import GROUPS, comparable
from torch_training_inputs import production_kl
from train_events import EventLearner, RowWeights
from training_preparation import prepare_update


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset')
    parser.add_argument('weights')
    parser.add_argument('current')
    parser.add_argument('original')
    parser.add_argument('--models', nargs='*', default=[], help='Further models to measure from the original')
    parser.add_argument('--games', type=int, default=150)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--rows', type=int, default=4096, help='Of a batch')
    parser.add_argument('--piece', type=int, default=256, help='Rows in memory at once')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    weights = RowWeights(args.weights)
    weights.kl_weight = weights.rate_weight = 0.
    learner = EventLearner(NeuralPolicy.load(args.current, optimizer=False)[0], device=args.device, precision='bf16' if args.device == 'cuda' else 'fp32')
    learner.set_lr(0.)
    learner.row_weights = weights
    learner.old_model = learner.frozen(args.current)  # Ratio 1, as at an update's start.
    learner.set_production_reference(args.original)
    original = learner.production_model
    with open(args.dataset) as file:
        data = EventDataset.of_document(args.dataset, {**json.load(file), 'config': learner.reference.config})
    learner.model.legality_key = data.key
    draw = random.Random(1)
    games = [i for i, entry in enumerate(data.entries) if entry['split'] == 'train' and entry['match_key'] in weights.games]
    rows, want = [], args.batches*args.rows
    for i in draw.sample(games, min(args.games, len(games))):
        for episode in data.entries[i]['episodes']:
            found = [row for c in range(len(episode['rows'])) for row in data.read((i, episode['shared'], descriptor_of(episode, c)), raw=True)]
            rows += draw.sample(found, min(len(found), want//args.games+1))
    draw.shuffle(rows)
    rows = rows[:want]
    pieces = [[prepare_update(learner.model, [{**row, 'lane': i, 'step': 0} for i, row in enumerate(rows[s:s+args.piece])], learner.pair_budget)
               for s in range(b, b+args.rows, args.piece) if rows[s:s+args.piece]] for b in range(0, len(rows), args.rows)]
    print(len(rows), 'rows', flush=True)

    def gradient(batch, ppo, weight):
        weights.production_weight = weight
        learner.production_model = original if weight else None
        call, total, sums = RowWeights.__call__, {}, collections.Counter()
        if not ppo:
            RowWeights.__call__ = lambda self, rows: np.zeros(len(rows), np.float32)
        try:
            for piece in batch:
                found = learner.run(dict(piece), train=True)
                sums.update({name: value for name, value in found.items() if name.startswith('production')})
                clipped = max(1., found['gradient_norm']/5)
                for name, value in learner.model.weights.items():
                    if value.grad is not None and not name.startswith('delay_'):
                        total[name] = total.get(name, 0.)+value.grad.float().flatten()*clipped/len(batch)
        finally:
            RowWeights.__call__ = call
        return {name: value.cpu() for name, value in total.items()}, sums

    runs = {name: [gradient(batch, *settings)[0] for batch in pieces] for name, settings in (('PPO', (True, 0.)), ('production', (False, 1.)))}
    for part, pick in (('all', lambda name: True), ('order head', lambda name: name.startswith('action_'))):
        dot = lambda a, b: sum(float(a[name] @ b[name]) for name in a if name in b and pick(name))
        size = {name: float(np.mean([dot(g, g) for g in found])**.5) for name, found in runs.items()}
        steady = {name: float(max(np.mean([dot(a, b) for i, a in enumerate(found) for j, b in enumerate(found) if i != j]), 0)**.5)
                  for name, found in runs.items()}  # What the batches share: the rest is noise.
        print(part, 'of a batch', size, 'shared by all batches', steady, flush=True)
    for path in (args.current, *args.models):
        model, sums, rest = learner.frozen(path, comparable), collections.Counter(), 0
        with torch.no_grad():
            for piece in (piece for batch in pieces for piece in batch):
                for part in piece['microbatches']:
                    staged, plan = learner.model.stager.stage(part['values']), learner.model.stager.stage(part['plan']['values'])
                    selection = tuple(plan[name] for name in ('command_rows', 'selected_indices', 'selected_lengths'))
                    index = plan['order_rows']
                    mask = (plan['decision_mask'] & (learner.model.action_kinds != 0)[None])[index]
                    q, p = (one.action_logits(one.rows_core(learner._encode_frozen(one, staged, selection)['core_input']))[index]
                            for one in (original, model))
                    sums.update(dict(zip(('control', *GROUPS), production_kl(q, p, mask, learner.production_groups, len(GROUPS)).sum(dim=0).tolist())))
                    rest += len(index)
        print(path, 'KL a row from the original', round(sum(sums.values())/rest, 5), {name: round(value/rest, 5) for name, value in sums.items()}, flush=True)
    seconds = {}
    for weight in (0., 1.)*3:
        start = time.perf_counter()
        gradient(pieces[0], True, weight)
        seconds.setdefault(weight, []).append(time.perf_counter()-start)
    print('seconds a batch without and with the term', {weight: round(min(found), 2) for weight, found in seconds.items()})


if __name__ == '__main__':
    main()
