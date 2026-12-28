"""Critic window sweep (19 Dec 2026, user): a fresh critic (the current best policy's encoder and core, a new head; no
earlier critic as the start) trained first on the current best's games only, then one ancestor generation further back
at a time, until the held-out score stops improving. Every critic, and the one in use, is scored on a test collection
no window holds (the policy being trained now): per game-time band the log loss, calibration (mean predicted vs actual,
ECE), AUC, and jitter (mean |change in P(win)| between consecutive 2 s snapshots).

Runs on the learner:  .venv/bin/python -B code/critic_window_sweep.py --init ckpt/u74/weights.npz \
    --generations c74+c79 c73 c72 c71 c70 c69 c68 --test c80 --test-doc updates/u81/critic.json \
    --baseline critic/u80.npz --baseline-init ckpt/u0/weights.npz
Results: critic/sweep/results.jsonl (one line per critic), the critics in critic/sweep/<name>/critic.npz."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

BANDS = ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 16), (16, 99))
FPS = 60


def auc(scores, labels):
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores)+1)
    pos = labels == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else None


def metrics(predictions, games):
    """Per band and overall, from {index: (frames, last, p)}; every game weighs the same within a band."""
    out, overall = {}, []
    for lo, hi in BANDS:
        losses, means, wins, first, jitter, ps, ys = [], [], [], [], [], [], []
        for i, g in enumerate(games):
            if i not in predictions:
                continue
            frames, _, p = predictions[i]
            order = np.argsort(frames)
            minutes = np.asarray(frames)[order]/FPS/60
            p = np.clip(np.asarray(p)[order], 1e-6, 1-1e-6)
            mask = (minutes >= lo) & (minutes < hi)
            if not mask.any():
                continue
            y, q = g['won'], p[mask]
            losses.append(float(-(y*np.log(q)+(1-y)*np.log(1-q)).mean()))
            means.append(float(q.mean()))
            wins.append(y)
            first.append(float(q[0]))
            if len(q) > 1:
                jitter.append(float(np.abs(np.diff(q)).mean()))
            ps.extend(q.tolist())
            ys.extend([y]*len(q))
        if len(losses) < 20:
            continue
        ps, ys = np.asarray(ps), np.asarray(ys)
        bins = np.minimum((ps*10).astype(int), 9)
        ece = sum(abs(ps[bins == b].mean()-ys[bins == b].mean())*(bins == b).mean() for b in range(10) if (bins == b).any())
        out[f'{lo}-{hi}'] = dict(games=len(losses), log_loss=round(float(np.mean(losses)), 4),
                                 mean_p=round(float(np.mean(means)), 3), actual=round(float(np.mean(wins)), 3),
                                 ece=round(float(ece), 3), auc=round(auc(first, wins), 3) if auc(first, wins) else None,
                                 jitter=round(float(np.mean(jitter)), 4) if jitter else None)
        overall.append((len(losses), float(np.mean(losses))))
    # Overall: the bands' log losses, each weighted by its games (a long game counts in more bands).
    total = sum(n for n, _ in overall)
    return out, round(sum(n*l for n, l in overall)/total, 4) if total else None


def score(path, init, games, home, workers, interval_frames):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import critic as cr
    from critic_compare import learned_predictions
    model, reference, _ = cr.load_critic(str(path), device='cuda', init=str(init))
    predictions = learned_predictions(model, reference.config, games, workers, interval_frames=interval_frames)
    del model
    return metrics(predictions, games)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', default=str(Path.home()/'rl'))
    parser.add_argument('--init', required=True, help='policy checkpoint the fresh critics copy (the current best)')
    parser.add_argument('--generations', nargs='+', required=True, help='newest first; + joins collections of one policy')
    parser.add_argument('--test', required=True, help='the test collection (no window holds it)')
    parser.add_argument('--test-doc', required=True, help="an update's critic.json listing the test games' minutes")
    parser.add_argument('--test-extra', help='JSON [{file, us, won, minutes, general}]: test games not labelled yet '
                                             '(played after the last build), their files in critic/games')
    parser.add_argument('--baseline', help='the critic in use, scored the same way')
    parser.add_argument('--baseline-init')
    parser.add_argument('--passes', type=float, default=6)
    parser.add_argument('--trunk-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--interval-ms', type=int, default=2000)
    parser.add_argument('--all', action='store_true', help='train every window, not only until it stops improving')
    args = parser.parse_args()
    home = Path(args.home)
    out = home/'critic'/'sweep'
    out.mkdir(parents=True, exist_ok=True)
    results = out/'results.jsonl'
    interval_frames = args.interval_ms*FPS//1000

    labels = [json.loads(line) for line in (home/'critic'/'labels.jsonl').read_text().splitlines() if line.strip()]
    by_collection = {}
    for r in labels:
        by_collection.setdefault(r['replay_sha256'].split('~')[0], {})[r['match_key']] = r
    minutes = {g['match_key']: g for g in json.loads((home/args.test_doc).read_text())['games']}
    games = []
    for key, r in by_collection.get(args.test, {}).items():
        path = home/'critic'/'games'/f"{r['replay_sha256']}.jsonl.gz"
        if key in minutes and path.exists():
            games.append(dict(path=str(path), us=r['ours'], won=int(r['won'][str(r['ours'])]),
                              minutes=float(minutes[key]['minutes']), general=minutes[key].get('general')))
    if args.test_extra:
        for g in json.loads(Path(args.test_extra).read_text()):
            path = home/'critic'/'games'/g['file']
            if path.exists():
                games.append(dict(path=str(path), us=g['us'], won=g['won'], minutes=g['minutes'], general=g['general']))
    print(json.dumps(dict(test=args.test, games=len(games), wins=sum(g['won'] for g in games))), flush=True)

    def record(name, window, metric):
        bands, overall = metric
        line = dict(name=name, window=window, overall_log_loss=overall, bands=bands)
        with open(results, 'a') as f:
            f.write(json.dumps(line)+'\n')
        print(json.dumps(line), flush=True)
        return overall

    if args.baseline:
        record('baseline', args.baseline, score(home/args.baseline, home/args.baseline_init, games, home,
                                                args.workers, interval_frames))
    best, window = None, []
    for step, generation in enumerate(args.generations):
        window = window+generation.split('+')
        rows = [r for c in window for r in by_collection.get(c, {}).values()
                if (home/'critic'/'games'/f"{r['replay_sha256']}.jsonl.gz").exists()]
        run = out/f'w{step}-{"_".join(window)}'
        run.mkdir(parents=True, exist_ok=True)
        (run/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        command = [sys.executable, '-B', str(Path(__file__).resolve().parent/'critic_train.py'),
                   '--init', str(home/args.init), '--output', str(run), '--games', str(home/'critic'/'games'),
                   '--labels', str(run/'labels.jsonl'), '--device', 'cuda', '--passes', str(args.passes),
                   '--trunk-lr', str(args.trunk_lr), '--head-lr', str(args.head_lr), '--warmup', str(args.warmup),
                   '--validation-share', '0.1', '--probe-games', '100', '--validations', '3',
                   '--workers', str(args.workers), '--seed', str(step+1)]
        print(json.dumps(dict(training=run.name, games=len(rows))), flush=True)
        with open(run/'train.log', 'w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        overall = record(run.name, dict(collections=window, games=len(rows)),
                         score(run/'critic.npz', home/args.init, games, home, args.workers, interval_frames))
        for heavy in run.glob('*.pt'):
            heavy.unlink()
        if best is not None and overall >= best and not args.all:
            print(json.dumps(dict(stopped=f'{run.name} did not improve on {best}')), flush=True)
            break
        best = overall if best is None else min(best, overall)


if __name__ == '__main__':
    main()
