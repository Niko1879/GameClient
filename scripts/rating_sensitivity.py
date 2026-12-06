"""How much does the rating input change what a memory-free event-policy checkpoint does? Offline, no games.

Question it answers (6 Dec 2026): before spending head-to-head games tuning the play-time rating input, does
moving it change the policy at all, and in what way? Each validation decision is scored under several
(own, opponent) rating inputs, both rated (not estimated):
  sweep 'own':      own in GRID, opponent fixed at REFERENCE
  sweep 'opponent': opponent in GRID, own fixed at REFERENCE
  sweep 'mirror':   own = opponent in GRID (play_head_to_head --rating-view mirror, play_vs_hard_ai's default)
  'truth':          the row's real inputs, as in training
Against the reference setting (REFERENCE, REFERENCE), per setting:
  - KL(reference || setting) of the flat order softmax (the paced network's decision head, orders only);
  - top-1 order agreement with the reference;
  - the pace head's log-multiplier on the own order rate (orders/s change = exp of the difference);
  - the teacher-forced loss of the human's actual decision (all heads, train_events.loss_terms), overall and by
    the acting player's real rating band (does the matching input predict each band best?);
  - probability mass per order kind (what shifts: e.g. build vs attack).
Argument heads (unit, target, cell, ...) are covered only through the teacher-forced loss.

usage: .venv-torch-rocm/Scripts/python.exe -I -B scripts/rating_sensitivity.py
           --bundle .cache/cloud-bundles/v16-1500 --checkpoint .cache/cloud-runs/v16-1500/run/best.npz
           --matches 40 --device cuda --output .cache/rating-sensitivity/v16.json
"""
import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))

GRID = (1500, 1700, 1900, 2100, 2300, 2500, 2650)  # 2650 ~ the 97th percentile of the v16 set's player ratings
REFERENCE = 2100


def settings():
    """{name: (own, opponent) or None for the row's real inputs}; the reference first."""
    out = {'ref': (REFERENCE, REFERENCE), 'truth': None}
    for r in GRID:
        out[f'own{r}'] = (r, REFERENCE)
        out[f'opp{r}'] = (REFERENCE, r)
        out[f'mirror{r}'] = (r, r)
    return {k: v for k, v in out.items() if k == 'ref' or v != (REFERENCE, REFERENCE)}


def band(rating):
    if rating is None:
        return 'unrated'
    return '<1700' if rating < 1700 else '1700-2000' if rating < 2000 else '2000-2300' if rating < 2300 else '2300+'


def evaluate(args):
    import numpy as np
    import torch
    from engine_runtime import disable_power_throttling
    from event_dataset import EventDataset
    from generals_policy import KINDS, NeuralPolicy, rating_inputs
    from head_loss_breakdown import select_matches
    from torch_training_inputs import cap_logits, teacher_heads
    from train_events import EventLearner, loss_terms
    from training_preparation import prepare_update

    disable_power_throttling()
    torch.set_num_threads(args.threads)
    if not (Path(args.checkpoint).parent/'RATING_INPUT').exists():
        raise SystemExit('The checkpoint has no RATING_INPUT marker: it was trained without the rating input')
    os.environ['GENERALS_RATING_INPUT'] = '1'
    bundle = Path(args.bundle)
    dataset = EventDataset(bundle/args.dataset)
    shards = Path(json.loads((bundle/'bundle.json').read_text())['shard_source'])
    dataset.shard_path = lambda entry: shards/entry['path']
    chosen = select_matches(dataset, 'validation', args.matches)
    references = [r for r in dataset.chunks('validation') if r[0] in chosen]
    policy, _, _ = NeuralPolicy.load(args.checkpoint)
    if tuple(policy.kinds) != tuple(KINDS):
        raise SystemExit('KINDS differ from the checkpoint')
    model = EventLearner(policy, device=args.device, threads=args.threads).model
    action_kind = np.array([k for k, _ in policy.actions])
    grid = settings()

    # Per setting: lists of per-row values (kept whole for percentiles).
    kl, agree, pace, loss = (defaultdict(list) for _ in range(4))
    loss_band = defaultdict(lambda: defaultdict(list))
    kind_mass = defaultdict(lambda: np.zeros(len(KINDS)))

    def score(rows):
        """{setting: (order log-probs (n, A), pace (n,), loss per row (n,))}, all on the CPU."""
        model.legality_key = rows[0]['encoded']['_training_legality']['key']
        out = {}
        for name, pair in grid.items():
            if pair is None:
                variant = rows
            else:
                inputs = rating_inputs(*pair)
                variant = [{**row, 'encoded': {**row['encoded'],
                                               'ratings': inputs.astype(np.asarray(row['encoded']['ratings']).dtype)}}
                           for row in rows]
            logps, paces, losses = [], [], []
            prepared = prepare_update(model, variant, 8_000_000)
            with torch.no_grad():
                for part in prepared['microbatches']:
                    plan, n = part['plan'], len(part['rows'])
                    staged = model.stager.stage(part['values'])
                    plan['staged'] = model.stager.stage(plan['values'])
                    selection = tuple(plan['staged'][k] for k in ('command_rows', 'selected_indices', 'selected_lengths'))
                    enc = model.encode_inputs(staged, selection)
                    core, _ = model.core(enc['core_input'][:, None].to(model.dtype),
                                         torch.ones((n, 1), dtype=torch.bool, device=model.device), model.initial_state(n))
                    core = core[:, 0]
                    output = teacher_heads(model, core, {'keys': enc['keys'], 'summary': enc['summary'], 'map': enc['map'],
                                                         'pixels': staged['scatter_pixels'], 'real': staged['real']},
                                           plan, loss_only=True)
                    mask = plan['staged']['decision_mask'] & (model.action_kinds != 0)[None]
                    logp = cap_logits(model.action_logits(core), mask).masked_fill(~mask, -torch.inf).log_softmax(dim=1)
                    logps.append(logp.float().cpu().numpy())
                    paces.append(model.pace(core).float().reshape(n, -1)[:, 0].cpu().numpy())
                    heads = {k: v.float().cpu().numpy() for k, v in output['by_head'].items()}
                    counts = {k: np.asarray(c).reshape(-1) for k, c in output['head_counts'].items()}
                    for i, row in enumerate(part['rows']):
                        terms = loss_terms(model.config, row['target'], {k: float(v[i]) for k, v in heads.items()},
                                           {k: int(c[i]) for k, c in counts.items()})
                        losses.append(sum(terms.values()))
            # microbatches() orders rows by size, stably; flush() pre-sorted them, so the order is unchanged.
            order = [(r['match_key'], r['frame']) for part in prepared['microbatches'] for r in part['rows']]
            if order != [(r.get('match_key'), r.get('frame')) for r in variant]:
                raise RuntimeError('prepare_update reordered the rows')
            index = slice(None)
            out[name] = (np.concatenate(logps)[index], np.concatenate(paces)[index], np.asarray(losses)[index])
        return out

    def flush(rows):
        rows = sorted(rows, key=lambda row: max(len(row['encoded']['numeric']), len(row['encoded'].get('effect_numeric', ()))))
        out = score(rows)
        ref_logp, ref_pace, _ = out['ref']
        ref_p = np.exp(ref_logp)
        ref_best = ref_logp.argmax(axis=1)
        bands = [band(row['rating']) for row in rows]
        for name, (logp, pace_, losses) in out.items():
            with np.errstate(invalid='ignore'):
                terms = np.where(ref_p > 0, ref_p*(ref_logp-logp), 0.)
            kl[name].extend(terms.sum(axis=1).tolist())
            agree[name].extend((logp.argmax(axis=1) == ref_best).tolist())
            pace[name].extend((pace_-ref_pace).tolist())
            loss[name].extend(losses.tolist())
            for b, value in zip(bands, losses):
                loss_band[name][b].append(float(value))
            p = np.exp(logp)
            for k in range(len(KINDS)):
                kind_mass[name][k] += p[:, action_kind == k].sum()
        return len(rows)

    started, total, pending = time.time(), 0, []
    for reference in references:
        pending.extend(dataset.read(reference))
        while len(pending) >= args.batch:
            total += flush(pending[:args.batch]); pending = pending[args.batch:]
            print('%d rows %.1f rows/s' % (total, total/(time.time()-started)), flush=True)
            if args.max_rows and total >= args.max_rows:
                pending = []
                break
        if args.max_rows and total >= args.max_rows:
            break
    if pending:
        total += flush(pending)

    summary = {'checkpoint': args.checkpoint, 'matches': len(chosen), 'rows': total, 'reference': REFERENCE,
               'grid': GRID, 'settings': {}}
    for name, pair in grid.items():
        values = np.asarray(kl[name])
        summary['settings'][name] = {
            'inputs': pair, 'kl_mean': float(values.mean()),
            'kl_p50': float(np.percentile(values, 50)), 'kl_p90': float(np.percentile(values, 90)),
            'kl_p99': float(np.percentile(values, 99)), 'top1_agreement': float(np.mean(agree[name])),
            'pace_log_shift': float(np.mean(pace[name])), 'loss': float(np.mean(loss[name])),
            'loss_by_band': {b: [len(v), float(np.mean(v))] for b, v in sorted(loss_band[name].items())},
            'kind_mass': {KINDS[k]: float(v/total) for k, v in enumerate(kind_mass[name]) if v/total >= 1e-3}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print('done: %d rows in %.0fs -> %s' % (total, time.time()-started, out))
    report(summary)


def report(summary):
    s = summary['settings']
    print('\n%d rows, %d matches; reference own=opponent=%d' % (summary['rows'], summary['matches'], summary['reference']))
    bands = sorted({b for v in s.values() for b in v['loss_by_band']})
    print('%-11s %8s %8s %8s %7s %9s %7s  %s' % ('setting', 'KL mean', 'KL p90', 'KL p99', 'top1=', 'orders/s', 'loss',
                                                '  '.join('%9s' % b for b in bands)))
    for name, v in s.items():
        print('%-11s %8.4f %8.4f %8.4f %6.1f%% %+8.1f%% %7.4f  %s' % (
            name, v['kl_mean'], v['kl_p90'], v['kl_p99'], 100*v['top1_agreement'], 100*(math.exp(v['pace_log_shift'])-1),
            v['loss'], '  '.join('%9.4f' % v['loss_by_band'][b][1] if b in v['loss_by_band'] else '%9s' % '' for b in bands)))
    print('\norder-kind mass (share of order probability), reference vs the own-sweep ends and mirror ends:')
    ends = ['ref', f'own{summary["grid"][0]}', f'own{summary["grid"][-1]}', f'mirror{summary["grid"][0]}',
            f'mirror{summary["grid"][-1]}']
    kinds = sorted(s['ref']['kind_mass'], key=lambda k: -s['ref']['kind_mass'][k])
    print('%-18s ' % 'kind' + ' '.join('%11s' % e for e in ends))
    for k in kinds:
        print('%-18s ' % k + ' '.join('%11.4f' % s[e]['kind_mass'].get(k, 0.) for e in ends))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', default='.cache/cloud-bundles/v16-1500')
    parser.add_argument('--dataset', default='data/dataset.json')
    parser.add_argument('--checkpoint', default='.cache/cloud-runs/v16-1500/run/best.npz')
    parser.add_argument('--matches', type=int, default=40)
    parser.add_argument('--max-rows', type=int, default=0, help='Stop after about this many rows (0: all)')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--output', default='.cache/rating-sensitivity/v16.json')
    parser.add_argument('--report', help='Print the report of an existing summary and exit')
    args = parser.parse_args()
    if args.report:
        report(json.loads(Path(args.report).read_text(encoding='utf-8')))
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
