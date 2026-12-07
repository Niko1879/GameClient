"""The hand-crafted critic (results.md "Handcrafted value metrics vs outcome", 2 Dec 2026; moved from the RL pilot).

A logistic regression per game-minute band (value_metrics.BINS) on value_metrics' differences (me - opponent) and
each side's builder state (value_metrics.BUILDER_FEATURES: "dozer hunted", user 7 Dec 2026: after the meta early
command-centre sell, losing every builder locks a player out of building for good). It is the RL baseline and
advantage source (rl_vs_ai.py) and play_vs_hard_ai's judge of time-limit games.

  python -B scripts/rl_critic.py fit OUT.json [--ai-only] [--ai RUN_DIR ...]

fit: the 1,958 GO 1500+ human games' stats (.cache/value-metrics/stats, regenerated 7 Dec with builder counts) plus
every decided game of the given play_vs_hard_ai runs (their stats/ and results.json; time limits have no true label
and are left out). Games against the AI are where lockouts happen: humans rarely get dozer hunted early. Prints each
band's fit and the mean win probability around our lockouts in the AI games (it should collapse).

--ai-only (7 Dec, after u1 collapsed): fit on the AI games alone. A human-fit critic reads the cheating AI's
normal early lead (it spends ~2x by minute 2) as our mistake: its value fell 0.55 -> 0.29 in minutes 1-2 of nearly
every game, GAE blamed the opener (mean advantage -0.48 at minute 1, 91% negative), and u1 unlearned its economy
(1 win in 142). The RL critic must know what is normal against this opponent.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
HUMAN_CRITIC = ROOT/'.cache/rl-ai/critic-human.json'
CRITIC = ROOT/'.cache/rl-ai/critic.json'


def features():
    import value_metrics as vm
    # can_build counted builders and centres from build/kill events: it missed sells, so it is replaced by the
    # counted builder features.
    return [m for m in vm.METRICS if m != 'can_build']+list(vm.BUILDER_FEATURES)


L2_GRID = (1e-3, 1e1, 1e2, 1e3, 1e4, 1e5)


def fit_rows(data, names):
    """Rows of value_metrics.game_rows (with 'won' and 'game') -> the per-band model. Each band's L2 penalty is
    chosen by 5-fold cross-validation over whole games (7 Dec: on ~250 AI games the later bands are separable, and
    an unpenalised fit gave p of 0 or 1 with weights up to 24)."""
    import hashlib
    import value_metrics as vm
    minute = np.array([r['minute'] for r in data]); y = np.array([r['won'] for r in data])
    x = np.array([[r[m] for m in names] for r in data], dtype=float)
    fold = np.array([int(hashlib.sha256(str(r['game']).encode()).hexdigest(), 16) % 5 for r in data])
    bands = []
    for lo, hi in vm.BINS:
        band = (minute >= lo) & (minute < hi)
        mu, sd = x[band].mean(0), x[band].std(0)+1e-9
        z = (x-mu)/sd
        held = {}
        for l2 in L2_GRID:
            total = 0.
            for k in range(5):
                tr, te = band & (fold != k), band & (fold == k)
                total += vm._score(z[te], y[te], vm._fit(z[tr], y[tr], l2=l2))[0]*te.sum()
            held[l2] = total/band.sum()
        l2 = min(held, key=held.get)
        w = vm._fit(z[band], y[band], l2=l2)
        loss, auc = vm._score(z[band], y[band], w)
        bands.append(dict(lo=lo, hi=hi, mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), rows=int(band.sum()), l2=l2,
                          held_out_log_loss=round(held[l2], 3), train_log_loss=round(loss, 3), train_auc=round(auc, 3)))
    return dict(metrics=list(names), bands=bands)


def human_rows():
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
        data.extend(dict(r, game=key) for r in vm.game_rows(json.load(gzip.open(path)), winners[key], names))
    return data


def ai_games(run):
    """(stats, our stats index, won) for every decided game of a play_vs_hard_ai run with stats."""
    out = []
    for r in json.loads((Path(run)/'results.json').read_text()):
        stats_path = Path(run)/'stats'/f"{r['game']['name']}.json.gz"
        if r['outcome'] not in ('win', 'loss') or not stats_path.exists():
            continue
        stats = json.load(gzip.open(stats_path))
        ours = next(p['index'] for p in stats['players'] if str(p.get('displayName', '')).startswith('Agent'))
        out.append((stats, ours, r['outcome'] == 'win'))
    return out


def ai_rows(games):
    import value_metrics as vm
    data = []
    for g, (stats, ours, won) in enumerate(games):
        names = {p['index']: p.get('displayName') for p in stats['players']}
        other = next(i for i in names if i != ours)
        data.extend(dict(r, game=f'ai{g}') for r in vm.game_rows(stats, ours if won else other, names))
    return data


def fit(out, runs, ai_only=False):
    names = features()
    human = [] if ai_only else human_rows()
    missing = sum(names[-1] not in r for r in human)
    if missing:
        raise SystemExit(f'{missing} human rows lack builder features: regenerate .cache/value-metrics/stats')
    games = [g for run in runs for g in ai_games(run)]
    model = fit_rows(human+ai_rows(games), names)
    model['fit'] = dict(human_rows=len(human), ai_games=len(games), runs=[str(r) for r in runs])
    Path(out).write_text(json.dumps(model, indent=1))
    for b in model['bands']:
        print(json.dumps({k: b[k] for k in ('lo', 'hi', 'rows', 'l2', 'held_out_log_loss', 'train_log_loss', 'train_auc')}),
              {m: round(w, 2) for m, w in zip(names, b['w'])})
    lockout_check(games, model)


def lockout_check(games, model):
    """Our win probability (AI games) in the minute before and after each stage of a dozer hunt: down to the last
    builder with no command centre or stash, then locked out (neither). It should step down, then collapse."""
    stages = {'last_builder': lambda b, s: b == 1 and s == 0, 'locked_out': lambda b, s: b == 0 and s == 0}
    report = {}
    for stage, test in stages.items():
        before, after, games_at, won = [], [], 0, 0
        for stats, ours, outcome in games:
            mine = {p['index']: p for p in stats['timeSeries']['players']}[ours]
            iv = stats['game']['snapshotInterval']
            at = next((k*iv for k in range(len(mine['builders']))
                       if k*iv > 600 and test(mine['builders'][k], mine['builderSources'][k])), None)
            if at is None:
                continue
            s = series(stats, ours, model)
            games_at += 1
            won += outcome
            before += [p for f, p in s if at-3600 <= f < at]
            after += [p for f, p in s if at <= f < at+3600]
        if games_at:
            report[stage] = dict(games=games_at, won=won, mean_p_minute_before=round(float(np.mean(before)), 3),
                                 mean_p_minute_after=round(float(np.mean(after)), 3))
    print(json.dumps(report))


def advantage_profile(games, gae_lambda):
    """{minute: (snapshots, mean advantage, share negative)} for an update's RowWeights games document. A critic
    biased against our normal play shows as a minute whose mean is far from 0 (u1: -0.48 at minute 1)."""
    from train_events import RowWeights
    table = RowWeights.__new__(RowWeights)
    table.gae_lambda = gae_lambda
    by = {}
    for sides in games.values():
        for side in sides.values():
            frames, a = table.advantages(float(side['reward']), side['frames'], side['values'])
            for f, adv in zip(frames, a[1:]):
                by.setdefault(int(f//3600), []).append(adv)
    return {m: (len(v), round(float(np.mean(v)), 3), round(float(np.mean(np.array(v) < 0)), 2)) for m, v in sorted(by.items())}


def probability(model, minute, values):
    band = next(b for b in model['bands'] if b['lo'] <= minute < b['hi'] or b is model['bands'][-1])
    z = (np.asarray(values, dtype=float)-band['mu'])/band['sd']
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
    missing = [m for m in model['metrics'] if rows and m not in rows[0]]
    if missing:
        raise ValueError(f'stats lack {missing}: played back on an engine without builder counts?')
    return [[round(row['minute']*3600), round(probability(model, row['minute'], [row[m] for m in model['metrics']]), 4)]
            for k, row in enumerate(rows) if (a, b)[k % 2] == ours]


if __name__ == '__main__':
    if sys.argv[1:2] == ['fit']:
        args = sys.argv[3:]
        fit(sys.argv[2], args[args.index('--ai')+1:] if '--ai' in args else [], ai_only='--ai-only' in args)
    else:
        raise SystemExit(__doc__)
