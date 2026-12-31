"""The learned critic (critic.py) against the hand-crafted one (rl_critic.py) on games neither was fitted on (8 Dec 2026).

Sets:
- human: Generals Online games in the learned critic's validation split that have value-metrics stats; the hand-crafted
  human critic is refitted without them (rl_critic.fit_rows on the other stats games).
- ai: our games against Advanced AI from --ai-test collections (critic_export.py ai), never seen by the learned critic;
  the hand-crafted AI critic is refitted on --ai-fit collections only (as rl_critic.py fit --ai-only).
Both critics give P(we win) at the learned critic's 10 s snapshots (the hand-crafted at its latest row at or before).

Reported per set and band (all, before_end = over a minute before the last snapshot, the minute bands): log loss
(probabilities clipped to [1e-4, 1-1e-4]: the hand-crafted fit can say exactly 0 or 1), Brier, accuracy, AUC; a
game-level bootstrap 95% interval of the log-loss difference (learned - hand-crafted); calibration (10 bins); jitter
(mean |change| between consecutive snapshots). Also the learned critic's 0-2 minute loss on validation games lasting
over 10 minutes against all (early quits and the start position vs a leak).

    python -B scripts/critic_compare.py --critic .cache/critic-runs/full-v1/critic.npz \\
        --ai-test .cache/rl-ai/ai1/c5 ... --ai-fit .cache/rl-ai/ai1/c0 ... [--workers 6]

Output: --output folder: report.json and rows.jsonl (every scored snapshot, for charts).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import critic as cr  # noqa: E402
import critic_tallies

EXPORT, AI_EXPORT = ROOT/'.cache/critic-export', ROOT/'.cache/critic-export-ai'
STATS = ROOT/'.cache/value-metrics/stats'
CHUNK = 48  # snapshots per encoding job (a pipe message per job; WinError 1450 on 8 Dec came from large ones)
EPS = 1e-4
BANDS = ('all', 'before_end', '0-2', '2-5', '5-10', '10-15', '15+')


def export_minutes():
    minutes = {}
    for line in open(EXPORT/'done.jsonl', encoding='utf-8'):
        row = json.loads(line)
        if row['status'] == 'exported':
            minutes[row['replay_sha256']] = row['minutes']
    return minutes


def human_games():
    minutes = export_minutes()
    labels = {}
    for line in open(EXPORT/'labels.jsonl', encoding='utf-8'):
        row = json.loads(line)
        if sorted(row['won'].values()) == [0, 1]:
            labels[row['match_key']] = row
    games = []
    for path in sorted(STATS.glob('*.json.gz')):
        key = path.name[:-len('.json.gz')].replace('_', ':', 1)
        row = labels.get(key)
        if row is None or cr.split_of(key) != 'validation':
            continue
        game = EXPORT/'games'/f"{row['replay_sha256']}.jsonl.gz"
        if game.exists() and row['replay_sha256'] in minutes:
            us = min(int(i) for i in row['won'])
            games.append(dict(set='human', key=key, path=str(game), stats=str(path), us=us, won=row['won'][str(us)],
                              minutes=minutes[row['replay_sha256']], players=[int(i) for i in row['won']]))
    return games


def ai_games(exclude_runs=()):
    """The exported AI games outside `exclude_runs` (the collections a critic was fitted or fine-tuned on)."""
    exclude = {str(Path(run).resolve()) for run in exclude_runs}
    games = []
    for line in open(AI_EXPORT/'done.jsonl', encoding='utf-8'):
        row = json.loads(line)
        stats = Path(row.get('run', ''))/'stats'/f"{row.get('game')}.json.gz"
        if row['status'] == 'exported' and stats.exists() and row.get('run') not in exclude:
            games.append(dict(set='ai', key=row['match_key'], path=str(AI_EXPORT/'games'/f"{row['replay_sha256']}.jsonl.gz"),
                              stats=str(stats), us=row['our_player'], won=int(row['outcome'] == 'win'),
                              minutes=row['minutes'], players=[int(i) for i in row['snapshots']]))
    return games


def long_check_games():
    """Every labelled validation game, with its length (done.jsonl minutes)."""
    minutes = export_minutes()
    games = []
    for line in open(EXPORT/'labels.jsonl', encoding='utf-8'):
        row = json.loads(line)
        if sorted(row['won'].values()) != [0, 1] or cr.split_of(row['match_key']) != 'validation' \
                or row['replay_sha256'] not in minutes:
            continue
        us = min(int(i) for i in row['won'])
        games.append(dict(set='early', key=row['match_key'], path=str(EXPORT/'games'/f"{row['replay_sha256']}.jsonl.gz"),
                          us=us, won=row['won'][str(us)], minutes=minutes[row['replay_sha256']]))
    return games


def _encode(arguments):
    """(game index, frames, last paired frame, staged ours, staged theirs) for one game's snapshots in [lo, hi)."""
    from critic_train import worker_state
    config, index, path, us, lo, hi, who, tallied = arguments
    state = worker_state(config)
    last = []
    def choose(paired):
        last.append(paired[-1] if paired else 0)
        return [f for f in paired if lo <= f < hi]
    terrain, homes, snapshots = cr.read_game(path, choose)
    frames = sorted(snapshots)
    if not frames:
        return index, [], last[0], None, None
    tallies = critic_tallies.read(path) if tallied else None
    pairs = [cr.encode_pair(state['encoder'], terrain, homes, f, snapshots[f], us, who, tallies) for f in frames]
    return (index, frames, last[0], cr.stage_rows(state['reference'], [p[0] for p in pairs]),
            cr.stage_rows(state['reference'], [p[1] for p in pairs]))


def learned_predictions(model, config, games, workers, limit_frames=None, interval_frames=600, timed=False):
    """{game index: (frames, last frame, P(we win) per frame)}; jobs of CHUNK snapshots, a few in flight.
    interval_frames: the snapshots' spacing (600 = 10 s; the RL critic's finer live snapshots are closer). timed: per
    frame [P(we win), the time-discounted result's share at each of critic.DECAYS] instead (critic.timed_target)."""
    import torch
    span = CHUNK*interval_frames
    jobs = []
    for i, g in enumerate(games):
        end = limit_frames or int(g['minutes']*3600)+600
        jobs += [(config, i, g['path'], g['us'], lo, min(lo+span, limit_frames or lo+span), g.get('who'), g.get('tallies', False))
                 for lo in range(0, end, span)]
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        window = 2*workers
        pending = [pool.submit(_encode, job) for job in jobs[:window]]
        for n in range(len(jobs)):
            index, frames, last, ours, theirs = pending.pop(0).result()
            if n+window < len(jobs):
                pending.append(pool.submit(_encode, jobs[n+window]))
            if frames:
                with torch.no_grad():
                    p = torch.sigmoid((model.outlooks if timed else model)(ours, theirs).float()).cpu().numpy()
                entry = results.setdefault(index, ([], last, []))
                entry[0].extend(frames)
                entry[2].extend(p.tolist())
            if (n+1) % 200 == 0:
                print(f'  encoded {n+1}/{len(jobs)} chunks', flush=True)
    return results


def hand_predictions(model, stats, game):
    """[(frame, P(we win))] from the stats file. Its player indices are the players in engine order, renumbered from 1
    (engine 4 and 5 can be stats 1 and 2), so ours is matched by order, not by engine index - 1."""
    import rl_critic
    ours = sorted(p['index'] for p in stats['players'])[sorted(game['players']).index(game['us'])]
    return rl_critic.series(stats, ours, model)


def first_faction(path, player):
    """Our faction from the export's first snapshot of that player (read until found)."""
    import re
    pattern = re.compile(r'"record":"sample","frame":\d+,"player_index":%d,' % player)
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if pattern.search(line[:120]):
                return re.search(r'"faction":"([^"]+)"', line).group(1)
    return None


def at_or_before(series, frame):
    lo, hi, best = 0, len(series)-1, None
    while lo <= hi:
        mid = (lo+hi)//2
        if series[mid][0] <= frame:
            best, lo = series[mid][1], mid+1
        else:
            hi = mid-1
    return best


def auc(p, y):
    p, y = np.asarray(p), np.asarray(y)
    pos, neg = y > .5, y <= .5
    if not pos.any() or not neg.any():
        return None
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends-counts+1+ends)/2)[inverse]  # average rank over ties
    return float((ranks[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum()))


def log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    y = np.asarray(y, dtype=float)
    return -(y*np.log(p)+(1-y)*np.log(1-p))


def metrics(p, y):
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    a = auc(p, y)
    return dict(n=len(p), log_loss=round(float(log_loss(p, y).mean()), 4), brier=round(float(((p-y)**2).mean()), 4),
                accuracy=round(float(((p > .5) == (y > .5)).mean()), 4), auc=None if a is None else round(a, 4))


def in_band(row, band):
    return band == 'all' or (band == 'before_end' and row['to_end'] > 3600) or cr.minute_band(row['frame']) == band


def bootstrap_difference(rows, a, b, band, draws=2000, seed=0):
    """95% interval of mean log loss (a - b) over games resampled with replacement."""
    by_game = {}
    for r in rows:
        if in_band(r, band):
            d = by_game.setdefault(r['key'], [0., 0])
            d[0] += float(log_loss([r[a]], [r['won']])[0]-log_loss([r[b]], [r['won']])[0])
            d[1] += 1
    sums = np.array([v[0] for v in by_game.values()]); counts = np.array([v[1] for v in by_game.values()])
    if not len(sums):
        return None
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(1)/counts[picks].sum(1)
    return dict(mean=round(float(sums.sum()/counts.sum()), 4), low=round(float(np.percentile(means, 2.5)), 4),
                high=round(float(np.percentile(means, 97.5)), 4), games=len(sums))


def calibration(rows, column):
    p = np.array([r[column] for r in rows]); y = np.array([r['won'] for r in rows])
    table = []
    for lo in np.arange(0, 1, .1):
        sel = (p >= lo) & (p < lo+.1+(1e-9 if lo >= .9 else 0))
        if sel.any():
            table.append(dict(bin=f'{lo:.1f}-{lo+.1:.1f}', n=int(sel.sum()), mean_p=round(float(p[sel].mean()), 3),
                              won=round(float(y[sel].mean()), 3)))
    return table


def jitter(rows, column):
    by_game = {}
    for r in rows:
        by_game.setdefault(r['key'], []).append((r['frame'], r[column]))
    steps = [abs(b[1]-a[1]) for s in by_game.values() for a, b in zip(sorted(s), sorted(s)[1:])]
    return round(float(np.mean(steps)), 4) if steps else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--critic', default=str(ROOT/'.cache/critic-runs/full-v1/critic.npz'))
    parser.add_argument('--init', default=str(ROOT/'.cache/rl-ai/ai1/ckpt/u4/weights.npz'),
                        help='the policy the critic was copied from (its trunk shapes and config)')
    parser.add_argument('--ai-fit', nargs='+', default=[], help='collections the hand-crafted AI critic is fitted on')
    parser.add_argument('--output', default=str(ROOT/'.cache/critic-compare'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--no-early-check', action='store_true')
    args = parser.parse_args()
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    import rl_critic
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    human, ai = human_games(), ai_games(args.ai_fit)
    print(f'{len(human)} human games, {len(ai)} AI games', flush=True)
    names = rl_critic.features()
    held = {g['key'] for g in human}
    human_rows = [r for r in rl_critic.human_rows() if r['game'] not in held]
    hand = {'human': rl_critic.fit_rows(human_rows, names)}
    fit_games = [g for run in args.ai_fit for g in rl_critic.ai_games(run)]
    hand['ai'] = rl_critic.fit_rows(rl_critic.ai_rows(fit_games), names)
    shipped = {'human': json.loads(rl_critic.HUMAN_CRITIC.read_text()), 'ai': json.loads(rl_critic.CRITIC.read_text())}
    print(f'hand-crafted refits: human on {len({r["game"] for r in human_rows})} games, ai on {len(fit_games)} games '
          f'({time.time()-started:.0f} s)', flush=True)

    games = human+ai
    hand_series, mismatched = [], []  # first: a stats mismatch fails in seconds, not after the learned critic's pass
    for g in games:
        stats = json.load(gzip.open(g['stats']))
        names_by_index = {p['index']: p.get('displayName') for p in stats['players']}
        ours = sorted(names_by_index)[sorted(g['players']).index(g['us'])]
        if g['set'] == 'ai' and not str(names_by_index[ours]).startswith('Agent'):
            raise ValueError(f"{g['key']}: our stats player is not an Agent: {names_by_index}")
        faction = next(p['faction'] for p in stats['players'] if p['index'] == ours)
        if faction != first_faction(g['path'], g['us']):
            mismatched.append(g['key'])
        hand_series.append({name: hand_predictions(m[g['set']], stats, g) for name, m in (('hand', hand), ('hand_shipped', shipped))})
    print(f'hand-crafted series done ({time.time()-started:.0f} s); faction mismatches {len(mismatched)}', flush=True)
    if len(mismatched) > len(games)//50:
        raise SystemExit(f'stats players do not match the exports: {mismatched[:5]}')

    model, reference, metadata = cr.load_critic(args.critic, device=args.device, init=args.init)
    config = reference.config
    learned = learned_predictions(model, config, games, args.workers)
    rows = []
    for i, g in enumerate(games):
        if i not in learned:
            continue
        frames, last, p = learned[i]
        series = hand_series[i]
        for frame, q in sorted(zip(frames, p)):
            h, s = at_or_before(series['hand'], frame), at_or_before(series['hand_shipped'], frame)
            if h is None or s is None:
                continue
            rows.append(dict(set=g['set'], key=g['key'], frame=frame, to_end=last-frame, won=g['won'],
                             learned=round(q, 5), hand=h, hand_shipped=s))
    with open(out/'rows.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r)+'\n')

    report = dict(critic=args.critic, critic_metadata={k: metadata.get(k) for k in ('steps', 'init')},
                  hand_fit=dict(human_games=len({r['game'] for r in human_rows}), ai_games=len(fit_games),
                                ai_runs=args.ai_fit),
                  note='hand = refitted without the test games; hand_shipped = the files RL used (the shipped human fit '
                       'saw these human games: in-sample there)', sets={})
    for name in ('human', 'ai'):
        subset = [r for r in rows if r['set'] == name]
        if not subset:
            continue
        section = dict(games=len({r['key'] for r in subset}), snapshots=len(subset),
                       wins=round(float(np.mean([r['won'] for r in subset])), 3), bands={}, difference={})
        for band in BANDS:
            chosen = [r for r in subset if in_band(r, band)]
            if chosen:
                y = [r['won'] for r in chosen]
                section['bands'][band] = {c: metrics([r[c] for r in chosen], y) for c in ('learned', 'hand', 'hand_shipped')}
            section['difference'][band] = bootstrap_difference(subset, 'learned', 'hand', band)
        section['calibration'] = {c: calibration(subset, c) for c in ('learned', 'hand')}
        section['jitter'] = {c: jitter(subset, c) for c in ('learned', 'hand', 'hand_shipped')}
        report['sets'][name] = section

    if not args.no_early_check:
        early = long_check_games()
        print(f'early check: {len(early)} validation games', flush=True)
        predictions = learned_predictions(model, config, early, args.workers, limit_frames=7200)
        losses = {'all': [], 'over_10_min': [], 'under_5_min': []}
        for i, g in enumerate(early):
            if i in predictions:
                loss = log_loss(predictions[i][2], [g['won']]*len(predictions[i][2])).tolist()
                losses['all'] += loss
                if g['minutes'] > 10:
                    losses['over_10_min'] += loss
                if g['minutes'] < 5:
                    losses['under_5_min'] += loss
        report['early_0_2_min'] = {k: dict(snapshots=len(v), log_loss=round(float(np.mean(v)), 4) if v else None)
                                   for k, v in losses.items()}
    report['seconds'] = round(time.time()-started)
    (out/'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
