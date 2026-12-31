"""An RL generation's finished games as training entries (28 Dec 2026; all twelve armies, against the script AI and in
self-play). rl_vs_ai.build_update did this for vanilla China against the AI only.

entries_of(run, identity) gives a play_vs_hard_ai run's games as dataset entries (event_dataset), as the policy played them:
- faction_identities: both armies ('own' and 'faction' of the game);
- apm_input: each controlled player's own army input (play_head_to_head.game_apm), by player;
- ratings: the inputs the run was played with;
- drawn_waits: every wait the policy drew, by player (delays.json), the delay head's actions.
Self-play games hold both sides' rows. Games against an older checkpoint (play_vs_hard_ai --opponent) train on our side
only: the policy being updated did not choose the other side's actions.

pack OUT RUN... --critic FOLDER (29 Dec) makes an update of them, with the scores of critics that never saw the game
(critic_crossfit): OUT/dataset.json, OUT/weights.json (train_events.RowWeights: every controlled player's advantages),
OUT/shards.txt (run/shards/file of every game: what the learner's machine needs) and OUT/pack.json (what went in).

The time decay (critic.DECAYS, picked by --decay, per game minute): a win counts e^(-decay x minutes to it), a loss the
same, so a won game is worth more the sooner it ends. credit() is GAE over the critic's snapshots under that discount.
A game at the time limit has no result: its last score stands. Against the AI the critic can be a little off at some
minutes for our kind of play, which would push whatever was done then: each half minute's mean over the games is
subtracted; against an older checkpoint too, which it cannot tell from ours. In self-play both sides' scores add up to one, so that mean is 0 by itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TICKS_A_MINUTE = 3600


def army_apm(faction, meta):
    """The APM input that army was played with (the run's meta.json)."""
    from play_head_to_head import game_apm
    return float(game_apm(faction, None if meta.get('faction_apm') else meta['apm'], bool(meta.get('faction_apm'))))


def entries_of(run, identity, names=None):
    """[(result, entry, manifest path)] of the run's exported games (names: only these), in name order."""
    from play_vs_hard_ai import our_player
    run = Path(run)
    load = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
    meta, out = load(run/'meta.json'), []
    for result in sorted(load(run/'results.json'), key=lambda r: r['game']['name']):
        game = result['game']
        if names is not None and game['name'] not in names:
            continue
        folder = run/'games'/game['name']
        summary, post = load(folder/'summary.json'), load(folder/'post.json')
        us = our_player(game, summary)
        them = int(post['ai_player'])
        armies = {us: game['own'], them: game['faction']}
        manifest = run/'shards'/Path(post['manifest']).name  # relative: a run folder may move
        entry, = load(manifest)['entries']
        if entry['match_key'] != post['match_key']:
            raise ValueError(f"{game['name']}: its manifest is of {entry['match_key']}")
        waits, controlled = load(folder/'delays.json'), summary['controlled_players']
        if set(waits) != {str(player) for player in controlled}:
            raise ValueError(f"{game['name']}: waits of players {sorted(waits)}, controlled {controlled}")
        if game.get('opponent'):
            waits = {str(us): waits[str(us)]}
        ratings = {us: meta['rating'], them: meta['opponent_rating']}
        out.append((result, dict(
            entry, split='train', drawn_waits=waits, **({'excluded_players': [str(them)]} if game.get('opponent') else {}),
            apm_input={str(player): army_apm(armies[player], meta) for player in controlled},
            ratings={str(player): {'rating': rating, 'estimated': False} for player, rating in ratings.items()},
            faction_identities=[list(identity.player_identity(armies[player])) for player in (us, them)]), manifest))
    return out


def credit(shares, frames, last, won, decay, gae_lambda):
    """The advantage from each snapshot on. shares: the critic's time-discounted share at each; won: 1, 0 or None."""
    values = 2*np.asarray(shares, dtype=np.float64)-1
    minutes = np.append(frames, max(last, frames[-1]))/TICKS_A_MINUTE
    keep = np.exp(-decay*np.diff(minutes))
    if won is None:
        keep[-1] = 1.
    after = np.append(values[1:], values[-1] if won is None else 2*won-1)
    moved, advantages, running = keep*after-values, np.zeros(len(values)), 0.
    for k in range(len(values)-1, -1, -1):
        running = moved[k]+keep[k]*gae_lambda*running
        advantages[k] = running
    return advantages


def pack(out, runs, critic, decay, gae_lambda, settings, held_out=.02):
    """OUT's files (module docstring); held_out: the share of games kept as validation, a measure of drift only."""
    from critic import DECAYS
    from critic_crossfit import fold_of
    from event_dataset import EventDataset
    from generals_policy import NeuralPolicy
    from policy_checkpoints import read_document
    out, critic = Path(out), Path(critic)
    out.mkdir(parents=True, exist_ok=True)
    games = {game['key']: game for game in json.loads((critic/'games.json').read_text(encoding='utf-8'))['games']}
    column, scored = DECAYS.index(decay), {}
    for path in sorted(critic.glob('values[0-9]*.npz')):
        with np.load(path) as arrays:
            for name in arrays.files:
                if name.startswith('timed:'):
                    key = name[6:]
                    game, frames = games[key], arrays['frames:'+key]
                    if game['fold'] != int(path.stem[6:]) or not (np.diff(frames) > 0).all():
                        raise ValueError(f'{path.name}: {key}')
                    scored[key] = (frames, credit(arrays[name][:, column], frames, int(arrays['last:'+key]), game['won'],
                                                  decay, gae_lambda))
    half = lambda frames: frames//(TICKS_A_MINUTE//2)
    means = {}
    for kind in ('ai', 'past'):  # one-sided: only our side's credit is used
        ours = [scored[key] for key in scored if games[key]['kind'] == kind]
        if ours:
            halves = np.concatenate([half(frames) for frames, _ in ours])
            count = np.bincount(halves)
            mean = np.bincount(halves, weights=np.concatenate([a for _, a in ours]))/np.maximum(count, 1)
            mean[count < 1000] = 0.  # the last minutes: too few games to tell a slip of the critic from luck
            means[kind] = mean
    config = read_document(settings['policy'])['config']
    identity = NeuralPolicy(config, parameters=False).encoder.identity
    entries, sides, files, kept = [], {}, [], []
    for run in map(Path, runs):
        names = {key.split('~', 1)[1] for key in scored if key.split('~', 1)[0] == run.name}
        for result, entry, _ in entries_of(run, identity, names):
            key = f"{run.name}~{result['game']['name']}"
            game, (frames, advantages) = games[key], scored[key]
            if entry['match_key'] in sides:
                raise ValueError(f"{key}: match {entry['match_key']} is there twice")
            if game['kind'] in means:
                advantages = advantages-means[game['kind']][half(frames)]
            sign = {game['us']: 1, game['them']: -1}
            if not {int(player) for player in entry['drawn_waits']} <= set(sign):
                raise ValueError(f'{key}: its players are not the critic\'s')
            sides[entry['match_key']] = {player: dict(
                reward=float(sign[int(player)]*(0 if game['won'] is None else 2*game['won']-1)), frames=frames.tolist(),
                advantages=np.round(sign[int(player)]*advantages, 5).tolist()) for player in entry['drawn_waits']}
            split = 'validation' if fold_of('held:'+key, 10000) < held_out*10000 else 'train'
            entries.append(dict(entry, split=split))
            files.append(f"{run.name}/shards/{entry['path']}")
            kept.append(dict(game, split=split))
    header = {k: v for k, v in json.loads(Path(settings['header']).read_text(encoding='utf-8')).items()
              if k not in ('entries', 'order_cleaning', 'order_cleaning_counts')}
    (out/'dataset.json').write_text(json.dumps({**header, 'config': config, 'entries': entries}), encoding='utf-8')
    EventDataset(out/'dataset.json')  # Opens it as training will: here, not on a rented machine (31 Dec 2026: 669 games had another feature key).
    trained = {entry['match_key'] for entry in entries if entry['split'] == 'train'}
    (out/'weights.json').write_text(json.dumps({**settings['weights'], 'games': {
        key: side for key, side in sides.items() if key in trained}}), encoding='utf-8')
    (out/'shards.txt').write_text('\n'.join(files)+'\n', encoding='utf-8', newline='\n')
    count = lambda **want: sum(all(game[k] == v for k, v in want.items()) for game in kept)
    report = dict(games=len(kept), train=count(split='train'), validation=count(split='validation'), against_ai=count(kind='ai'),
                  self_play=count(kind='self'), against_past=count(kind='past'), time_limits=count(won=None), decay=decay, gae_lambda=gae_lambda,
                  minute_means={kind: [round(float(m), 4) for m in mean] for kind, mean in means.items()}, weights=settings['weights'])
    (out/'pack.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('pack',))
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--critic', required=True, help='critic_crossfit folder: games.json, values*.npz')
    parser.add_argument('--policy', required=True, help='the checkpoint that played the games')
    parser.add_argument('--header', required=True, help='a training manifest, for the fields beside its games')
    parser.add_argument('--weights', required=True, help="JSON: RowWeights' settings, everything but the games")
    parser.add_argument('--decay', type=float, required=True)
    parser.add_argument('--gae-lambda', type=float, default=.95)
    args = parser.parse_args()
    print(json.dumps(pack(args.out, args.runs, args.critic, args.decay, args.gae_lambda, dict(
        policy=args.policy, header=args.header, weights=json.loads(args.weights))), indent=1))


if __name__ == '__main__':
    main()
