"""The hand-crafted critic (results.md "Handcrafted value metrics vs outcome", 2 Dec 2026; moved from the RL pilot).

A logistic regression on value_metrics' METRICS differences (me - opponent), one per game-minute band
(value_metrics.BINS). It is the RL baseline (each row's advantage is the game's reward minus 2p-1 at the latest
10 s snapshot) and play_vs_hard_ai's judge of time-limit games.

  python -B scripts/rl_critic.py fit-human OUT.json   # the 1,958 GO 1500+ games' stats (.cache/value-metrics)

The human fit sees Hard AI's bonus money only through cash and what it buys (not moneyEarned); a refit on games
against the AI is the fix once there are enough of them.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
HUMAN_CRITIC = ROOT/'.cache/rl-ai/critic-human.json'


def fit(data):
    """Rows of value_metrics.game_rows (with 'won') -> the per-band model."""
    import value_metrics as vm
    minute = np.array([r['minute'] for r in data]); y = np.array([r['won'] for r in data])
    x = np.array([[r[m] for m in vm.METRICS] for r in data], dtype=float)
    bands = []
    for lo, hi in vm.BINS:
        band = (minute >= lo) & (minute < hi)
        mu, sd = x[band].mean(0), x[band].std(0)+1e-9
        w = vm._fit((x[band]-mu)/sd, y[band])
        loss, auc = vm._score((x[band]-mu)/sd, y[band], w)
        bands.append(dict(lo=lo, hi=hi, mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), rows=int(band.sum()),
                          train_log_loss=round(loss, 3), train_auc=round(auc, 3)))
    return dict(metrics=list(vm.METRICS), bands=bands)


def fit_human(out):
    import value_metrics as vm
    from harvest_china_replays import parse_replay
    work = ROOT/'.cache/value-metrics'
    winners = json.loads((work/'winners.json').read_text())
    sources = json.loads((work/'sources.json').read_text())
    data = []
    for path in sorted((work/'stats').glob('*.json.gz')):
        key = path.name[:-len('.json.gz')].replace('_', ':', 1)
        if key not in winners or key not in sources:
            continue
        names = {p['slot']: p['name'] for p in parse_replay(Path(sources[key]).read_bytes())['players']}
        data.extend(vm.game_rows(json.load(gzip.open(path)), winners[key], names))
    model = fit(data)
    Path(out).write_text(json.dumps(model, indent=1))
    print(json.dumps([{k: b[k] for k in ('lo', 'hi', 'rows', 'train_log_loss', 'train_auc')} for b in model['bands']]))


def probability(model, minute, features):
    band = next(b for b in model['bands'] if b['lo'] <= minute < b['hi'] or b is model['bands'][-1])
    z = (np.asarray(features, dtype=float)-band['mu'])/band['sd']
    logit = float(np.dot(z, band['w'][:-1])+band['w'][-1])
    return 1/(1+np.exp(-np.clip(logit, -30, 30)))


def series(stats, ours, model):
    """Our win probability at every stats snapshot: [[frame, p], ...]. ours: our stats index (engine player - 1).
    value_metrics.game_rows gives each snapshot as a pair of rows, (a vs b) then (b vs a), a < b."""
    import value_metrics as vm
    names = {p['index']: p.get('displayName') for p in stats['players']}
    rows = vm.game_rows(stats, -1, names)
    a, b = sorted(names)
    if ours not in (a, b):
        raise ValueError(f'stats index {ours} not among {names}')
    return [[round(row['minute']*3600), round(probability(model, row['minute'], [row[m] for m in model['metrics']]), 4)]
            for k, row in enumerate(rows) if (a, b)[k % 2] == ours]


if __name__ == '__main__':
    if sys.argv[1] == 'fit-human':
        fit_human(sys.argv[2])
    else:
        raise SystemExit(__doc__)
