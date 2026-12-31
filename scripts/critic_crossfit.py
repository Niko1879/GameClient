"""A critic for a generation's own games without ever scoring a game it trained on (28 Dec 2026, RL generation 0):
the games are split into folds by match, one critic is trained per fold on the other folds' decided games, and each
scores only the games it never saw.

Both kinds of game go in together, both armies visible to the critic (each side's own snapshot, critic.py):
- against the script AI: our side only (the label's 'ours');
- self-play, and games against an older checkpoint ('past'): either side, drawn at random per snapshot (no 'ours';
  critic_train.pairs_of_game).
Time limits have no result: never trained on or judged, but scored (their return is the critic's last value).

    python -B scripts/critic_crossfit.py prepare OUT RUN [RUN ...] [--folds 3] [--also OLDER_RUN ...]     RUN: play_vs_hard_ai output folders named KIND-GENERATION
    python -B scripts/critic_train.py --init POLICY --games OUT/games --labels OUT/fold0.jsonl --output OUT/critic0 ...
    python -B scripts/critic_crossfit.py score OUT --fold 0 --init POLICY [--device cuda]   once per fold trained
    python -B scripts/critic_crossfit.py report OUT

OUT/games.json: every game (key, fold, kind, both armies, us, them, won or null, minutes). OUT/values{fold}.npz: per game its
frames, P(we win) and the time-discounted result's share at each rate (critic.DECAYS, timed_target). OUT/report.json: calibration per minute band, by kind of game, by our army and by theirs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
FPS = 60


def fold_of(key, folds):
    """A game's fold: fixed by its key, so a rerun with more games moves none."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % folds


def games_of(run):
    """[game] of a play_vs_hard_ai run whose critic snapshots are on disk."""
    from play_vs_hard_ai import our_player
    run, games = Path(run), []
    for result in json.loads((run/'results.json').read_text(encoding='utf-8')):
        game = result['game']
        source = run/'critic'/f"{game['name']}.jsonl.gz"
        summary = run/'games'/game['name']/'summary.json'
        if result['outcome'] not in ('win', 'loss', 'time limit') or not source.exists() or not summary.exists():
            continue
        summary = json.loads(summary.read_text(encoding='utf-8'))
        us = our_player(game, summary)
        them, = (int(player) for player in summary['rewards'] if int(player) != us)
        won = {'win': 1, 'loss': 0}.get(result['outcome'])
        games.append(dict(key=f"{run.name}~{game['name']}", source=str(source.resolve()), us=us, them=them, won=won,
                          kind='past' if game.get('opponent') else 'self' if game.get('self_play') else 'ai', own=game['own'], enemy=game['faction'],
                          minutes=float(result['minutes'])))
    return games


def players_of(game, newest):
    """{str(player): critic.WHO code} of a game from a run named KIND-GENERATION: the newest model 1, the one before 2, older 3, the script AI 4.
    A past game's opponent is the generation before the run's, or generation N in a run named oldN-GENERATION."""
    kind, generation = game['key'].split('~', 1)[0].rsplit('-', 1)
    age = newest-int(generation)
    model = lambda age: 1+min(age, 2)
    rival = newest-int(kind[3:]) if kind.startswith('old') else age+1
    return {str(game['us']): model(age), str(game['them']): {'ai': 4, 'self': model(age), 'past': model(rival)}[game['kind']]}


def label(game):
    """critic_train's label row of a decided game."""
    row = dict(match_key=game['key'], replay_sha256=game['key'], who=game['who'],
               won={str(game['us']): game['won'], str(game['them']): 1-game['won']})
    return row if game['kind'] in ('self', 'past') else dict(row, ours=game['us'])


def prepare(out, runs, folds, also=()):
    """runs: the generation's, split into folds and scored. also: runs of the generation before, trained on by every fold and never scored."""
    out = Path(out)
    (out/'games').mkdir(parents=True, exist_ok=True)
    games = [game for run in runs for game in games_of(run)]
    older = [game for run in also for game in games_of(run) if game['won'] is not None]
    if len({game['key'] for game in games+older}) != len(games)+len(older):
        raise SystemExit('Two runs of the same name: their games would be mixed up')
    newest = max(int(Path(run).name.rsplit('-', 1)[1]) for run in runs)
    for game in games+older:
        target = out/'games'/f"{game['key']}.jsonl.gz"
        if not target.exists():
            os.link(game['source'], target)
        game.update(fold=fold_of(game['key'], folds), path=str(target.resolve()), who=players_of(game, newest))
    for fold in range(folds):
        rows = [label(game) for game in games if game['won'] is not None and game['fold'] != fold]
        rows += [label(game) for game in older]
        (out/f'fold{fold}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    (out/'games.json').write_text(json.dumps(dict(folds=folds, games=games), indent=1), encoding='utf-8')
    return games


def by_group(values, games):
    """{group: {games, won, first_minutes (mean P over minutes 0-3), log_loss}} over decided games, a game one vote."""
    groups = defaultdict(list)
    for i, game in enumerate(games):
        if game['won'] is None or i not in values:
            continue
        frames, _, p = values[i]
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
        early = p[np.asarray(frames) < 3*60*FPS]
        entry = (game['won'], float(early.mean()) if len(early) else float('nan'),
                 float(-np.log(p if game['won'] else 1-p).mean()))
        for name in ('kind '+game['kind'], f"{game['kind']}: as {game['own']}", f"{game['kind']}: against {game['enemy']}"):
            groups[name].append(entry)
    return {name: dict(games=len(rows), won=round(float(np.mean([r[0] for r in rows])), 3),
                       first_minutes=round(float(np.nanmean([r[1] for r in rows])), 3),
                       log_loss=round(float(np.mean([r[2] for r in rows])), 4)) for name, rows in sorted(groups.items())}


def score(out, init, fold, device, workers, interval_ms, limit=None):
    """Score fold's held-out games with its critic: OUT/values{fold}.npz."""
    import critic as cr
    from critic_compare import learned_predictions
    out = Path(out)
    games = json.loads((out/'games.json').read_text(encoding='utf-8'))['games']
    held = [dict(game, path=str(out/'games'/f"{game['key']}.jsonl.gz")) for game in games if game['fold'] == fold][:limit]
    trained = {json.loads(line)['match_key'] for line in (out/f'fold{fold}.jsonl').read_text(encoding='utf-8').splitlines()}
    if trained & {game['key'] for game in held}:
        raise SystemExit(f'fold {fold}: a held-out game was trained on')
    model, reference, metadata = cr.load_critic(out/f'critic{fold}'/'critic.npz', device=device, init=init)
    held = [dict(game, tallies=metadata['settings'].get('tallies', False)) for game in held]
    predictions = learned_predictions(model, reference.config, held, workers, interval_frames=interval_ms*FPS//1000,
                                      timed=True)
    arrays = {}
    for i, (frames, last, both) in predictions.items():
        both, key = np.asarray(both), held[i]['key']
        arrays.update({f'frames:{key}': np.asarray(frames), f'last:{key}': np.asarray(last),
                       f'p:{key}': both[:, 0], f'timed:{key}': both[:, 1:]})
    np.savez(out/f'values{fold}.npz', **arrays)
    return len(predictions)


def report(out):
    """OUT/report.json over the folds scored so far."""
    from critic_window_sweep import metrics
    out = Path(out)
    games, values, folds = json.loads((out/'games.json').read_text(encoding='utf-8'))['games'], {}, []
    place = {game['key']: i for i, game in enumerate(games)}
    for path in sorted(out.glob('values[0-9]*.npz')):
        folds.append(int(path.stem[6:]))
        with np.load(path) as arrays:
            for name in arrays.files:
                if name.startswith('p:'):
                    key = name[2:]
                    if games[place[key]]['fold'] != folds[-1]:
                        raise SystemExit(f'{path.name}: {key} is of another fold')
                    values[place[key]] = (arrays['frames:'+key].tolist(), int(arrays['last:'+key]), arrays[name].tolist())
    decided = [i for i in sorted(values) if games[i]['won'] is not None]
    bands, overall = metrics({n: values[i] for n, i in enumerate(decided)}, [games[i] for i in decided])
    result = dict(folds=folds, games=len(games), scored=len(values), decided=len(decided), overall_log_loss=overall,
                  bands=bands, groups=by_group(values, games))
    (out/'report.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    first = actions.add_parser('prepare')
    first.add_argument('out')
    first.add_argument('runs', nargs='+')
    first.add_argument('--folds', type=int, default=3)
    first.add_argument('--also', nargs='*', default=[], help='older runs, trained on by every fold, never scored')
    second = actions.add_parser('score')
    second.add_argument('out')
    second.add_argument('--fold', type=int, required=True)
    second.add_argument('--init', required=True)
    second.add_argument('--device', default='cuda')
    second.add_argument('--workers', type=int, default=8)
    second.add_argument('--interval-ms', type=int, default=2000)
    second.add_argument('--limit', type=int, help='score the first N games only (trials)')
    third = actions.add_parser('report')
    third.add_argument('out')
    args = parser.parse_args()
    if args.action == 'prepare':
        games = prepare(args.out, args.runs, args.folds, args.also)
        print(json.dumps(dict(games=len(games), decided=sum(g['won'] is not None for g in games),
                              folds=[sum(g['fold'] == f for g in games) for f in range(args.folds)])))
    elif args.action == 'score':
        count = score(args.out, args.init, args.fold, args.device, args.workers, args.interval_ms, args.limit)
        print(f'fold {args.fold}: {count} games scored')
    else:
        print(json.dumps(report(args.out), indent=1))


if __name__ == '__main__':
    main()
