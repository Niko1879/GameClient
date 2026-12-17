"""Should a retrained critic replace the current one? (14 Dec 2026, the sliding-window critic retrain in
rl_critic_learned.py.) Both critics score the same held-out decided games, ones neither trained on. Per game and per
minute band the outcome log loss; the paired bootstrap of the difference (candidate minus current), per band and per
general (the whole game's mean over its bands).

Adopt when no band and no general is clearly worse (95% interval above 0): a retrain that matches the current critic
replaces it, for its more recent games (17 Dec, user: no updates on a stale critic; u60-u66 kept u59's critic though
no retrain was worse). 'better' is reported, not required. Bands and generals with too few games are not judged.
"""
import numpy as np

BANDS = ((0, 2), (2, 5), (5, 10), (10, 15), (15, 99))
MIN_BAND_GAMES, MIN_GENERAL_GAMES = 50, 30
FPS = 60


def losses(frames, p, won):
    """{band: mean log loss of this game's snapshots in it} for the bands the game reaches."""
    order = np.argsort(frames)
    minutes, p = np.asarray(frames)[order]/FPS/60, np.clip(np.asarray(p)[order], 1e-6, 1-1e-6)
    out = {}
    for band in BANDS:
        mask = (minutes >= band[0]) & (minutes < band[1])
        if mask.any():
            out[band] = float(-(won*np.log(p[mask])+(1-won)*np.log(1-p[mask])).mean())
    return out


def interval(diff, rng, samples=2000):
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(samples)]
    return dict(games=len(diff), log_loss=round(float(diff.mean()), 4),
                ci95=[round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)])


def judge(current, candidate, games, seed=0):
    """current/candidate: [{band: loss}] per game (losses()); games: [{general, won}]. The verdict and its numbers."""
    rng = np.random.default_rng(seed)
    report = dict(games=len(games), wins=int(sum(g['won'] for g in games)), bands={}, generals={})
    for band in BANDS:
        ids = [i for i in range(len(games)) if band in current[i] and band in candidate[i]]
        if ids:
            report['bands'][f'{band[0]}-{band[1]}'] = interval(
                np.array([candidate[i][band]-current[i][band] for i in ids]), rng)
    whole = lambda per_game, i: np.mean([per_game[i][b] for b in BANDS if b in per_game[i] and b in current[i]])
    for general in sorted({g['general'] for g in games}):
        ids = [i for i, g in enumerate(games) if g['general'] == general and current[i]]
        report['generals'][general] = interval(np.array([whole(candidate, i)-whole(current, i) for i in ids]), rng)
    worse = [name for name, d in report['bands'].items() if d['games'] >= MIN_BAND_GAMES and d['ci95'][0] > 0]
    worse += [name for name, d in report['generals'].items() if d['games'] >= MIN_GENERAL_GAMES and d['ci95'][0] > 0]
    better = [name for name, d in report['bands'].items() if d['games'] >= MIN_BAND_GAMES and d['ci95'][1] < 0]
    report.update(worse=worse, better=better, adopt=not worse)
    return report


def compare(current_path, candidate_path, games, init, workers, interval_frames, device='cuda'):
    """games: [{path, us, minutes, won, general}]: score both critics, judge() them."""
    import critic as cr
    from critic_compare import learned_predictions
    scored = []
    for path in (current_path, candidate_path):
        model, reference, _ = cr.load_critic(path, device=device, init=init)
        predictions = learned_predictions(model, reference.config, games, workers, interval_frames=interval_frames)
        scored.append([losses(*predictions[i][::2], games[i]['won']) if i in predictions else {}
                       for i in range(len(games))])
        del model
    return judge(*scored, games)
