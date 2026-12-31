"""Train the win/loss critic (critic.py) on the both-POV export (critic_export.py) and its labels (critic_labels.py).

Guarding against memorising games (user, 7 Dec 2026): each pass over the games draws only --snapshots random
snapshots per game (both players' views at one moment); validation holds out whole matches (critic.split_of); a fixed
probe of training games is scored exactly like validation, so train and validation loss can be compared per game-time
band (a gap that opens at 0-2 minutes, where the board says little, is memorisation); dropout in the head, weight
decay, and a low learning rate for the copied trunk. A fixed step budget with a cosine schedule (no early stopping).

    python -B scripts/critic_train.py --init POLICY.npz --output RUN [--games DIR --labels FILE] [--device cuda]

RUN/report.json: settings and history (validation and probe loss/accuracy/Brier per minute band, and 'before_end':
over a minute before the game's last snapshot); RUN/latest.pt: resumable state (rerun the same command); RUN/critic.npz:
the final weights (trunk p_*, heads h_* and t_*, metadata); RUN/critic-best.npz: the scoring with the lowest before-end
validation loss (kept, not an early stop).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import critic as cr  # noqa: E402
import critic_tallies

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT/'.cache/critic-export'
BANDS = ('0-2', '2-5', '5-10', '10-15', '15+')


def load_games(games_dir, labels_path, tallies=False):
    """[(match_key, path, won {player_index: label}, ours, who, tallies)] for labelled games present on disk, sorted by key. ours:
    the label's 'ours' (RL games: our policy's player) or None (human replays: either side)."""
    games = []
    with open(labels_path, encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            path = Path(games_dir)/(row['replay_sha256']+'.jsonl.gz')
            if path.exists():
                games.append((row['match_key'], str(path), {int(k): float(v) for k, v in row['won'].items()},
                              row.get('ours'), row.get('who'), tallies))
    return sorted(games)


def fixed_frames(key, count):
    """A deterministic spread of `count` frames for scoring (validation, probe): evenly spaced over the game."""
    def choose(frames):
        if len(frames) <= count:
            return frames
        return [frames[round(i*(len(frames)-1)/(count-1))] for i in range(count)] if count > 1 else frames[:1]
    return choose


def pairs_of_game(state, game, frames_choice, rng):
    """Encoded (ours, theirs, target, frame, key, frames to the last snapshot) per chosen snapshot. 'us': the game's
    ours when labelled (19 Dec: RL games vs the scripted AI are asymmetric and the critic is only asked about our
    policy; a random side taught it the AI's chances on half the rows, so early on, when the sides look alike, it
    hedged to ~50% against our ~64%), else drawn at random per snapshot (human replays: symmetric)."""
    key, path, won, ours_player, who, tallied = game
    tallies = critic_tallies.read(path) if tallied else None
    last = []
    def choose(frames):
        last.append(frames[-1] if frames else 0)
        return frames_choice(frames)
    terrain, homes, snapshots = cr.read_game(path, choose)
    result = []
    for frame in sorted(snapshots):
        views = snapshots[frame]
        if set(views) != set(won):
            continue
        us = int(ours_player) if ours_player is not None else rng.choice(sorted(views))
        ours, theirs = cr.encode_pair(state['encoder'], terrain, homes, frame, views, us, who, tallies)
        result.append((ours, theirs, won[us], frame, key, last[0]-frame))
    return result


def stage_batch(state, items):
    ours = cr.stage_rows(state['reference'], [item[0] for item in items])
    theirs = cr.stage_rows(state['reference'], [item[1] for item in items])
    return dict(ours=ours, theirs=theirs, targets=np.asarray([item[2] for item in items], dtype=np.float32),
                frames=np.asarray([item[3] for item in items]), keys=[item[4] for item in items],
                to_end=np.asarray([item[5] for item in items]))


_WORKER = {}


def _unchanged(batch):
    """The DataLoader's collate: staged numpy values as they are (the stager wants arrays)."""
    return batch


def worker_state(config):
    """Per-process encoder and mask policy (no weights), built once."""
    if not _WORKER:
        from engine_runtime import disable_power_throttling
        disable_power_throttling()  # Not inherited: each loader process opts out of EcoQoS itself.
        from generals_policy import NeuralPolicy
        _WORKER['reference'] = NeuralPolicy(config, parameters=False)
        _WORKER['encoder'] = cr.any_faction_encoder(cr.critic_config(config))
    return _WORKER


class TrainStream(torch.utils.data.IterableDataset):
    """Endless shuffled passes over the training games: each pass draws random frames per game, `snapshots` for a game
    of average length and in proportion to its length otherwise, mixes pairs from many games in a shuffle buffer and
    yields staged batches. Pass p of worker w uses seed (seed, p, w).

    In proportion to length (19 Dec 2026): a fixed count per game let short games fill the early minutes. Losses are
    short (ai7 c79: median 6.7 minutes against 12.7 for wins), so the early snapshots of a 64.5% policy won ~50% and
    every critic was ~15-20 points pessimistic in the first minutes. With the count in proportion to length every
    minute of play weighs the same and the early win rate is the true one."""

    def __init__(self, config, games, *, snapshots, batch, seed, buffer_games=64):
        super().__init__()
        self.config, self.games, self.snapshots, self.batch, self.seed = config, games, snapshots, batch, seed
        self.buffer_games = buffer_games

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        state = worker_state(self.config)
        passes = 0
        while True:
            rng = random.Random(f'{self.seed}:{passes}:{worker}')
            order = list(range(worker, len(self.games), workers))
            rng.shuffle(order)
            buffer, lengths = [], [0, 0]

            def choose(frames):
                # The running mean length (this worker's games so far) sets the rate; the count is rounded at random.
                lengths[0] += len(frames)
                lengths[1] += 1
                k = self.snapshots*len(frames)/(lengths[0]/lengths[1])
                k = int(k)+(rng.random() < k-int(k))
                return rng.sample(frames, min(k, len(frames)))
            for count, index in enumerate(order, 1):
                try:
                    buffer += pairs_of_game(state, self.games[index], choose, rng)
                except Exception as error:  # A damaged game must not end a night's run; it is reported and skipped.
                    print(f'skip {self.games[index][0]}: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
                if count % self.buffer_games == 0 or count == len(order):
                    rng.shuffle(buffer)
                    while len(buffer) >= self.batch or (count == len(order) and buffer):
                        items, buffer = buffer[:self.batch], buffer[self.batch:]
                        yield stage_batch(state, items)
            passes += 1


class FixedSet:
    """Scored games (validation or the training probe): fixed frames per game, re-encoded at each scoring by a process
    pool (staged pairs are too large to keep: ~36k pairs)."""

    def __init__(self, config, games, *, snapshots, batch, pool):
        per = max(1, batch//snapshots)
        self.chunks = [(config, games[i:i+per], snapshots) for i in range(0, len(games), per)]
        self.pool, self.games = pool, len(games)

    @property
    def batches(self):
        # A few chunks in flight, not all: on 8 Dec (step ~4.5k) queuing every chunk at once failed a pipe write with
        # WinError 1450 (out of system resources) and killed the run. A chunk that still fails is encoded here.
        window = 2*self.pool._max_workers
        pending = [self.pool.submit(_fixed_batch, chunk) for chunk in self.chunks[:window]]
        for index, chunk in enumerate(self.chunks):
            future = pending.pop(0)
            if index+window < len(self.chunks):
                pending.append(self.pool.submit(_fixed_batch, self.chunks[index+window]))
            try:
                batch = future.result()
            except (OSError, BrokenProcessPool) as error:
                print(f'scoring chunk {index} failed in the pool ({error}); encoding it here', file=sys.stderr, flush=True)
                batch = _fixed_batch(chunk)
            if batch:
                yield batch


def _fixed_batch(arguments):
    config, games, snapshots = arguments
    state = worker_state(config)
    items = []
    for game in games:
        items += pairs_of_game(state, game, fixed_frames(game[0], snapshots), random.Random(game[0]))
    return stage_batch(state, items) if items else None


def score(model, fixed, device, autocast):
    """{'all': metrics, band: metrics} with mean BCE (nats), accuracy (decided targets) and Brier score."""
    model.eval()
    sums = {}
    with torch.no_grad():
        for batch in fixed.batches:
            with autocast():
                both = model.outlooks(batch['ours'], batch['theirs']).float()
            logits = both[:, 0]
            targets = torch.as_tensor(batch['targets'], device=device)
            timed = torch.as_tensor(cr.timed_target(batch['targets'], batch['to_end']), device=device)
            loss, timed_loss = cr.bce(logits, targets).cpu().numpy(), cr.bce(both[:, 1:], timed).mean(dim=1).cpu().numpy()
            p = torch.sigmoid(logits).cpu().numpy()
            t = batch['targets']
            for i, frame in enumerate(batch['frames']):
                # 'before_end': over a minute before the game's last snapshot (the end itself is easy to call:
                # a surrender or quit is under way).
                for band in ('all', cr.minute_band(frame))+(('before_end',) if batch['to_end'][i] > 3600 else ()):
                    s = sums.setdefault(band, np.zeros(5))
                    s += (loss[i], (p[i] > .5) == (t[i] > .5), (p[i]-t[i])**2, 1, timed_loss[i])
    model.train()
    return {band: dict(loss=round(s[0]/s[3], 4), accuracy=round(s[1]/s[3], 4), brier=round(s[2]/s[3], 4), n=int(s[3]),
                       timed_loss=round(s[4]/s[3], 4))
            for band, s in sums.items()}


def save_weights(model, path, document):
    arrays = {'p_'+name: p.detach().float().cpu().numpy() for name, p in model.trunk.weights.items()}
    for prefix, head in (('h_', model.head), ('t_', model.timed_head), ('w_', model.who), ('y_', model.tallies)):
        arrays.update({prefix+name: p.detach().float().cpu().numpy() for name, p in head.state_dict().items()})
    arrays['metadata'] = np.asarray(json.dumps(document))
    temporary = path.with_suffix('.part.npz')
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--init', required=True, help='policy checkpoint (weights.npz) whose encoder and core are copied')
    parser.add_argument('--output', required=True)
    parser.add_argument('--from', dest='start', help="fine-tune: a trained critic's weights (critic.npz) to start from")
    parser.add_argument('--games', default=str(EXPORT/'games'))
    parser.add_argument('--labels', default=str(EXPORT/'labels.jsonl'))
    parser.add_argument('--tallies', action='store_true', help="also give it each side's army, losses and earnings in dollars "
                        '(critic_tallies.py must have run over --games)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--passes', type=float, default=3,
                        help='passes over the training games (the step budget); the 7 Dec pilot memorised early-game '
                             'labels after ~5 views per game on 1.1k games, so few passes (watch the probe gap)')
    parser.add_argument('--snapshots', type=int, default=8, help='random snapshots per game per pass')
    parser.add_argument('--batch', type=int, default=64, help='snapshot pairs per batch (2 trunk rows each)')
    parser.add_argument('--accumulate', type=int, default=1,
                        help='pieces a batch is worked through in, one update after the last (less memory; 4 on 12 GB)')
    parser.add_argument('--trunk-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--validation-share', type=float, default=0.05)
    parser.add_argument('--score-snapshots', type=int, default=8, help='fixed frames per validation/probe game')
    parser.add_argument('--probe-games', type=int, default=2000, help='training games scored like validation')
    parser.add_argument('--validations', type=int, default=12, help='scorings over the run')
    parser.add_argument('--workers', type=int, default=8, help='data-loader processes')
    parser.add_argument('--checkpoint-minutes', type=float, default=20)
    parser.add_argument('--limit', type=int, help='use only the first N labelled games (tests)')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args(argv)

    from contextlib import nullcontext
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    autocast = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if args.precision == 'bf16' and device.type == 'cuda' \
        else nullcontext
    model, reference, widened = cr.build_critic(args.init, device=device)
    if args.start:  # Same architecture (built from --init above); only the weights come from the trained critic.
        model.load_state_dict(cr.load_critic(args.start, init=args.init)[0].to(device).state_dict())
    from policy_checkpoints import read_document
    config = read_document(args.init)['config']

    games = load_games(args.games, args.labels, args.tallies)[:args.limit]
    train = [g for g in games if cr.split_of(g[0], args.validation_share) == 'train']
    validation = [g for g in games if cr.split_of(g[0], args.validation_share) == 'validation']
    probe = random.Random(args.seed).sample(train, min(args.probe_games, len(train)))
    steps = math.ceil(args.passes*len(train)*args.snapshots/args.batch)
    settings = {k: v for k, v in vars(args).items()}
    settings.update(train_games=len(train), validation_games=len(validation), probe_games=len(probe), steps=steps,
                    head=dict(hidden=cr.HEAD_HIDDEN, dropout=cr.HEAD_DROPOUT, antisymmetric=True),
                    inputs='both players own views, unrated, unknown APM', loss='mean of BCE on the win label and on the time-discounted result', decays=cr.DECAYS,
                    sciences=len(widened['sciences']), commands=len(widened['commands']))
    print(json.dumps(settings, indent=1), flush=True)

    trunk_params = list(model.trunk.parameters())
    optimizer = torch.optim.AdamW([dict(params=trunk_params, lr=args.trunk_lr),
                                   dict(params=[*model.head.parameters(), *model.timed_head.parameters(), *model.who.parameters(),
                                                *model.tallies.parameters()], lr=args.head_lr)],
                                  weight_decay=args.weight_decay)
    peaks = [args.trunk_lr, args.head_lr]
    def set_lr(step):
        scale = min(1., (step+1)/args.warmup) if step < args.warmup else \
            .5*(1+math.cos(math.pi*min(1., (step-args.warmup)/max(1, steps-args.warmup))))
        for group, peak in zip(optimizer.param_groups, peaks):
            group['lr'] = peak*scale

    report = dict(settings=settings, history=[])
    step, resumes = 0, 0
    latest = out/'latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, resumes, report = state['step'], state['resumes']+1, state['report']
        print(f'resumed at step {step} (resume {resumes})', flush=True)

    started = time.time()
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(max_workers=max(1, args.workers))
    fixed_validation = FixedSet(config, validation, snapshots=args.score_snapshots, batch=args.batch//args.accumulate, pool=pool)
    fixed_probe = FixedSet(config, probe, snapshots=args.score_snapshots, batch=args.batch//args.accumulate, pool=pool)

    if args.batch % args.accumulate:
        parser.error('--batch must divide into --accumulate pieces')
    stream = TrainStream(config, train, snapshots=args.snapshots, batch=args.batch//args.accumulate, seed=f'{args.seed}:{resumes}',
                         buffer_games=max(8, 512//args.snapshots))  # The same memory whatever the snapshots a game.
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=args.workers, collate_fn=_unchanged,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    every = max(1, steps//args.validations)
    last_save, running, t = time.time(), np.zeros(2), time.time()

    def checkpoint():
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, resumes=resumes,
                        report=report), out/'latest.part.pt')
        os.replace(out/'latest.part.pt', latest)
        (out/'report.json').write_text(json.dumps(report, indent=1))

    def evaluate():
        entry = dict(step=step, hours=round((time.time()-started)/3600, 3), train_loss=round(running[0]/max(running[1], 1), 4),
                     validation=score(model, fixed_validation, device, autocast),
                     probe=score(model, fixed_probe, device, autocast))
        report['history'].append(entry)
        v, p = entry['validation'], entry['probe']
        # Kept, not stopped on: the weights with the best validation loss over a minute before the end.
        judged = v.get('before_end', v.get('all', {})).get('loss', math.inf)  # {} with no validation games
        if step and judged < report.get('best', {}).get('loss', math.inf):
            report['best'] = dict(step=step, loss=judged)
            save_weights(model, out/'critic-best.npz', dict(kind='critic', init=str(args.init), widened_config=widened,
                                                            settings=settings, steps=step, scored=entry))
        print(f"step {step}/{steps}: train {entry['train_loss']}  validation {v.get('all', {}).get('loss')} acc {v.get('all', {}).get('accuracy')}  "
              f"probe {p.get('all', {}).get('loss')}  before end (val/probe) {v.get('before_end', {}).get('loss')}/"
              f"{p.get('before_end', {}).get('loss')} acc {v.get('before_end', {}).get('accuracy')} | by band (val/probe): "
              + ' '.join(f"{b} {v[b]['loss']}/{p[b]['loss']}" for b in BANDS if b in v and b in p), flush=True)

    if step == 0:
        evaluate()
    model.train()
    piece, pieces_loss = 0, 0.
    for batch in loader:
        if step >= steps:
            break
        targets = torch.as_tensor(batch['targets'], device=device)
        with autocast():
            both = model.outlooks(batch['ours'], batch['theirs']).float()
        timed = torch.as_tensor(cr.timed_target(batch['targets'], batch['to_end']), device=device)
        # Summed over the pieces and divided by the whole batch: the same update as one piece of --batch.
        win_loss = cr.bce(both[:, 0], targets).sum()/args.batch
        ((win_loss+cr.bce(both[:, 1:], timed).mean(dim=1).sum()/args.batch)/2).backward()
        piece, pieces_loss = piece+1, pieces_loss+win_loss.item()
        if piece < args.accumulate:
            continue
        set_lr(step)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running += (pieces_loss, 1)
        piece, pieces_loss = 0, 0.
        step += 1
        if step % 50 == 0:
            print(f'step {step}: loss {running[0]/running[1]:.4f}  {(time.time()-t)/50:.2f} s/step', flush=True)
            t = time.time()
        if step % every == 0 or step == steps:
            evaluate()
            running[:] = 0
            checkpoint()
            last_save = time.time()
        elif time.time()-last_save > 60*args.checkpoint_minutes:
            checkpoint()
            last_save = time.time()
    document = dict(kind='critic', init=str(args.init), widened_config=widened, settings=settings, steps=step,
                    final=report['history'][-1] if report['history'] else None)
    save_weights(model, out/'critic.npz', document)
    checkpoint()
    pool.shutdown()
    (out/'DONE').touch()
    print('done', flush=True)


if __name__ == '__main__':
    main()
