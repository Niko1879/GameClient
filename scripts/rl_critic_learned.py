"""The learned critic in RL against the AI (8 Dec 2026), on the rented GPU: rl_learner.py runs it before an update
whose folder has critic.json (rl_vs_ai.py config critic='learned'); it writes the update's advantages.json.

HOME/critic holds start.npz (the starting critic: ft-ai-v1, the full-v1 critic fine-tuned on 924 games against
Advanced AI), games/KEY.jsonl.gz (both players' 10 s snapshots, critic_export.ai_snapshots), labels.jsonl (decided
games: match_key, replay_sha256 = the file's stem, won, update), uJ.npz + uJ.json (the critic that scored update uJ
and how it was made) and runs/uJ (its fine-tune).

For update uJ:
1. Fine-tune u(J-1)'s critic (start.npz for the first) on the decided games of updates u(J-window) .. u(J-1); fewer
   than min_games: keep it as is. Never on uJ's own games: a critic trained on a game knows its result, its values
   would follow the outcome from the first minute and the per-step credit would vanish. So it lags one update.
2. Score every 10 s snapshot of uJ's games for our player: advantages.json {match_key: {our player: reward, frames,
   values}} (reward: the result, or 2p-1 with p the last value at a time limit), as rl_vs_ai wrote from the hand
   critic before.
3. Add uJ's decided games to labels.jsonl (the next update's critic learns from them).
4. critic-summary.json: the fine-tune, the minute profile (rl_critic.advantage_profile); a minute whose mean advantage
   is beyond max_minute_advantage fails the update (the u1 guard).

  .venv/bin/python -B code/rl_critic_learned.py UPDATE [--home DIR]     (cwd ~/rl/code)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def fine_tune(home, j, doc):
    """HOME/critic/uJ.npz (made once; a restart reuses it) and what went into it."""
    critic = home/'critic'
    target, info_path = critic/f'u{j}.npz', critic/f'u{j}.json'
    if target.exists() and info_path.exists():
        return json.loads(info_path.read_text())
    previous = critic/f'u{j-1}.npz'
    previous = previous if previous.exists() else critic/'start.npz'
    recent = [r for r in read_lines(critic/'labels.jsonl') if j-doc['window'] <= r['update'] < j]
    info = dict(start=previous.name, games=len(recent), wins=sum(r['won'][str(r['ours'])] for r in recent))
    if doc['min_games'] is None or len(recent) < doc['min_games']:  # None: the critic stays frozen
        shutil.copy2(previous, critic/f'u{j}.part.npz')
        info['fine_tuned'] = False
    else:
        run = critic/'runs'/f'u{j}'
        shutil.rmtree(run, ignore_errors=True)
        run.mkdir(parents=True)
        (run/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in recent))
        settings = doc['train']
        command = [sys.executable, '-B', str(Path(__file__).resolve().parent/'critic_train.py'),
                   '--init', str(home/doc['init']), '--from', str(previous), '--output', str(run),
                   '--games', str(critic/'games'), '--labels', str(run/'labels.jsonl'), '--device', 'cuda',
                   '--passes', str(settings['passes']), '--trunk-lr', str(settings['trunk_lr']),
                   '--head-lr', str(settings['head_lr']), '--warmup', str(settings['warmup']),
                   '--validation-share', str(settings['validation_share']), '--probe-games', '100',
                   '--validations', '2', '--workers', str(doc['workers']), '--seed', str(j)]
        with (run/'train.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parent)
        shutil.copy2(run/'critic.npz', critic/f'u{j}.part.npz')
        history = json.loads((run/'report.json').read_text())['history']
        pick = lambda entry: {k: entry['validation'].get(k, {}).get('loss') for k in ('all', 'before_end', '0-2', '2-5')}
        info.update(fine_tuned=True, steps=history[-1]['step'], validation_before=pick(history[0]),
                    validation_after=pick(history[-1]))
    os.replace(critic/f'u{j}.part.npz', target)
    info_path.write_text(json.dumps(info))
    # ~300 MB a critic: keep the last two and the start; a fine-tune keeps only its log and report.
    for old in critic.glob('u*.npz'):
        if old.stem[1:].isdigit() and int(old.stem[1:]) < j-1:
            old.unlink()
    for heavy in (critic/'runs'/f'u{j}').glob('*'):
        if heavy.suffix in ('.npz', '.pt'):
            heavy.unlink()
    return info


def retrain(home, j):
    """The sliding-window critic (critic.json 'retrain', 14 Dec 2026) for uJ: a fresh critic from the fixed base on the
    decided games of the latest updates before u(J-1) (about window_games, never the excluded ones), judged against
    u(J-1)'s critic on u(J-1)'s decided games (neither trained on them) by critic_gate; adopted only if it passes, else
    u(J-1)'s critic carries on. Lags two updates: u(J-1)'s games are the gate's, and join the window next time.
    Everything it reads exists once u(J-1)'s critic stage is done, so rl_learner starts it (--prepare) when u(J-1)'s
    training ends: it runs on the GPU while uJ's games are collected (~30 min; inline it would add that to each update)."""
    import critic_gate
    critic = home/'critic'
    previous_doc = json.loads((home/'updates'/f'u{j-1}'/'critic.json').read_text())
    spec = previous_doc['retrain']
    target, info_path = critic/f'u{j}.npz', critic/f'u{j}.json'
    if info_path.exists() and (target.exists() or json.loads(info_path.read_text()).get('rejected')):
        return json.loads(info_path.read_text())
    previous = critic/f'u{j-1}.npz'
    previous = previous if previous.exists() else critic/'start.npz'
    exclude = set(spec['exclude'])
    # A retry (uJ.held.json, written by reject()): the rejected attempt's build games are the gate's, and the games
    # it held out (u(J-1)'s) join the window: more games, judged on games neither critic trained on.
    held_path = critic/f'u{j}.held.json'
    held_source = json.loads(held_path.read_text()) if held_path.exists() else previous_doc['games']
    held_meta = {g['match_key']: g for g in held_source
                 if g['reward'] is not None and g.get('money_scale', 1.0) == 1.0}  # the critic is a full-money one
    stored = lambda r: (critic/'games'/f"{r['replay_sha256']}.jsonl.gz").exists()
    labels = [r for r in read_lines(critic/'labels.jsonl') if r['update'] <= j and r['match_key'] not in exclude and stored(r)]
    held = [r for r in labels if r['match_key'] in held_meta]
    window, updates = [], sorted({r['update'] for r in labels if r['match_key'] not in held_meta}, reverse=True)
    for u in updates:
        if len(window) >= spec['window_games']:
            break
        window += [r for r in labels if r['update'] == u and r['match_key'] not in held_meta]
    won = lambda r: r['won'][str(r['ours'])]
    fingerprint = window_fingerprint(window)
    if previous.name != 'start.npz' and fingerprint == critic_window(home, j-1):
        # 17 Dec: after a retry the rebuilt update's games are all held out, so the next retrain had the very window
        # the current critic was trained on (u72: a seed's noise, rejected). No newer games: the current critic is as
        # fresh as it gets; it goes on, no retrain, no gate.
        info = dict(start=previous.name, mode='carried', base=spec.get('base'), games=len(window), window=fingerprint,
                    held=len(held), fine_tuned=False, adopted=False, note='same window as the current critic')
        shutil.copy2(previous, critic/f'u{j}.part.npz')
        os.replace(critic/f'u{j}.part.npz', target)
        info_path.write_text(json.dumps(info))
        return info
    info = dict(start=previous.name, mode='retrain', base=spec.get('base'), init=spec.get('init'), games=len(window), window=fingerprint,
                wins=sum(won(r) for r in window), updates=[min(r['update'] for r in window), max(r['update'] for r in window)] if window else None,
                held=len(held), retry=held_path.exists(), fine_tuned=False, adopted=False)
    if len(held) < spec['min_held'] or len(window) < spec['min_games']:
        info['skipped'] = 'too few games'
    else:
        run = critic/'runs'/f'u{j}'
        shutil.rmtree(run, ignore_errors=True)
        run.mkdir(parents=True)
        (run/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in window))
        settings = spec['train']
        command = [sys.executable, '-B', str(Path(__file__).resolve().parent/'critic_train.py'),
                   # 19 Dec (user): base None = a fresh critic: the current best's encoder and core (spec 'init',
                   # rl_vs_ai.critic_retrain) and a new head, no earlier critic as the start.
                   '--init', str(home/(spec.get('init') or previous_doc['init'])),
                   *(['--from', str(home/spec['base'])] if spec.get('base') else []), '--output', str(run),
                   '--games', str(critic/'games'), '--labels', str(run/'labels.jsonl'), '--device', 'cuda',
                   '--passes', str(settings['passes']), '--trunk-lr', str(settings['trunk_lr']),
                   '--head-lr', str(settings['head_lr']), '--warmup', str(settings['warmup']),
                   '--validation-share', str(settings['validation_share']), '--probe-games', '100',
                   '--validations', '3', '--workers', str(settings['workers']), '--seed', str(j)]
        run_group(command, run/'train.log')
        games = [dict(path=str(critic/'games'/f"{r['replay_sha256']}.jsonl.gz"), us=r['ours'], won=won(r),
                      minutes=held_meta[r['match_key']]['minutes'], general=held_meta[r['match_key']]['general'])
                 for r in held]
        gate = critic_gate.compare(previous, run/'critic.npz', games, home/previous_doc['init'],
                                   spec.get('gate_workers', 12), previous_doc.get('critic_interval_ms', 10000)*60//1000)
        (run/'gate.json').write_text(json.dumps(gate, indent=1))
        info.update(fine_tuned=True, adopted=gate['adopt'], worse=gate['worse'], better=gate['better'],
                    bands={k: d['log_loss'] for k, d in gate['bands'].items()})
        if gate['adopt']:
            shutil.copy2(run/'critic.npz', critic/f'u{j}.part.npz')
        else:  # 17 Dec (user): no update trains on a stale critic; uJ waits for more games (reject())
            info['rejected'] = True
    if not info['adopted'] and not info.get('rejected'):  # too few games: the run's start, the previous critic goes on
        shutil.copy2(previous, critic/f'u{j}.part.npz')
    if not info.get('rejected'):
        os.replace(critic/f'u{j}.part.npz', target)
    info_path.write_text(json.dumps(info))
    for old in critic.glob('u*.npz'):  # as fine_tune: the last two and the start
        if old.stem[1:].isdigit() and int(old.stem[1:]) < j-1:
            old.unlink()
    for heavy in (critic/'runs'/f'u{j}').glob('*'):
        if heavy.suffix in ('.npz', '.pt'):
            heavy.unlink()
    if len(window) >= spec['window_games']:  # the window only slides forward: its older games are never read again
        oldest = info['updates'][0]  # (15 Dec: 102 GB of them filled the learner; u37 stopped at the disk floor)
        for r in read_lines(critic/'labels.jsonl'):
            if r['update'] < oldest:
                (critic/'games'/f"{r['replay_sha256']}.jsonl.gz").unlink(missing_ok=True)
    labelled = {r['replay_sha256'] for r in read_lines(critic/'labels.jsonl')}
    for path in (critic/'games').glob('c*~*.jsonl.gz'):  # undecided and eased games are never labelled, nor read once
        name = path.name[:-len('.jsonl.gz')]               # scored; uJ can take games back to c(J-3) (15 Dec: 48 GB)
        if name not in labelled and int(name.split('~')[0][1:]) < j-4:
            path.unlink(missing_ok=True)
    return info


def run_group(command, log_path):
    """Run critic_train in its own process group; whatever happens, kill the group after: its forkserver data workers
    outlive a failed parent and held the learner's RAM (15 Dec: two failed retrains left ~60 workers, 61/62 GB, the
    host stopped answering)."""
    import signal
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parent,
                                   start_new_session=True)
        try:
            code = process.wait()
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
    if code:
        raise subprocess.CalledProcessError(code, command)


def window_fingerprint(window):
    import hashlib
    return hashlib.sha256('\n'.join(sorted(r['match_key'] for r in window)).encode()).hexdigest()[:16]


def critic_window(home, j):
    """The fingerprint of the games uJ's critic was trained on, or None: from its info ('window'; a carried critic
    keeps its source's), else (critics before 17 Dec) from its retrain's window file if that retrain was adopted."""
    info_path = home/'critic'/f'u{j}.json'
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    if info.get('window'):
        return info['window']
    labels = home/'critic'/'runs'/f'u{j}'/'labels.jsonl'
    return window_fingerprint(read_lines(labels)) if info.get('adopted') and labels.exists() else None


def label(home, j, games):
    """Add games' decided full-money outcomes to labels.jsonl as update j (later retrains learn from them); the newly
    labelled games. Eased games (money curriculum) never label: the critic stays a full-money one (recalibrate())."""
    labels_path = home/'critic'/'labels.jsonl'
    labelled = {r['match_key'] for r in read_lines(labels_path)} if labels_path.exists() else set()
    fresh = [g for g in games if g['reward'] is not None and g['match_key'] not in labelled and g.get('money_scale', 1.0) == 1.0]
    with labels_path.open('a') as stream:
        for g in fresh:
            won = int(g['reward'] > 0)
            stream.write(json.dumps(dict(match_key=g['match_key'], replay_sha256=g['file'][:-len('.jsonl.gz')],
                                         ours=g['ours'], won={str(g['ours']): won, str(g['ai']): 1-won},
                                         update=j))+'\n')
    return fresh


def reject(home, j, doc, info, u):
    """uJ's retrain lost the gate (17 Dec, user: never train an update on a stale critic; retry with more games).
    uJ's build games are labelled and become the retry's gate set (uJ.held.json); the retry starts now, on the GPU while
    the loop collects more games, and the rebuilt uJ (these games and the new ones) waits for it. Exit 3: rl_learner
    marks uJ CRITIC_REJECTED, no training."""
    critic = home/'critic'
    fresh = label(home, j, doc['games'])
    (critic/f'u{j}.held.json').write_text(json.dumps(fresh))
    (critic/f'u{j}.json').rename(critic/f'u{j}.rejected-{int(time.time())}.json')
    (u/'critic-summary.json').write_text(json.dumps(dict(critic=info, rejected=True, retry_held=len(fresh))))
    with (critic/f'u{j}.prepare.log').open('a') as log:
        subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), f'u{j}', '--prepare'], cwd=Path(__file__).resolve().parent,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(rejected=info, retry_held=len(fresh))), flush=True)
    raise SystemExit(3)


def retraining(home, j):
    """Is uJ's critic the sliding-window retrain? u(J-1)'s critic.json carries the settings (from_update on)."""
    previous = home/'updates'/f'u{j-1}'/'critic.json'
    spec = json.loads(previous.read_text()).get('retrain') if previous.exists() else None
    return bool(spec) and j >= spec['from_update']


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return pid > 0
    except OSError:
        return False


def recalibrate(doc, scored, min_games=15):
    """The money curriculum's eased games (money_scale < 1): the critic, trained on full-money games and blind to the
    scale, under-rates them by a level that depends on the general and the scale. Per (general, scale) group with
    >= min_games decided games, one shift d of the critic's log-odds (each game weighted once) makes its mean match
    the group's outcomes; every game of the group (time limits too) gets it. The shape within a game, the per-step
    credit, is kept. Full-money games are left as scored. {group: [games, wins, d]}."""
    import math
    groups = {}
    for g in doc['games']:
        if g.get('money_scale', 1.0) < 1.0:
            groups.setdefault(f"{g['general']}@{g['money_scale']}", []).append(g)
    logit = lambda p: math.log(min(max(p, 1e-4), 1-1e-4)/(1-min(max(p, 1e-4), 1-1e-4)))
    out = {}
    for name, games in sorted(groups.items()):
        decided = [g for g in games if g['reward'] is not None]
        if len(decided) < min_games:
            continue
        points = [(logit(p), float(g['reward'] > 0), 1/len(scored[g['match_key']][2]))
                  for g in decided for p in scored[g['match_key']][2]]
        d = 0.0
        for _ in range(50):  # Newton on the weighted log-likelihood of the outcome
            s = [1/(1+math.exp(-(l+d))) for l, _, _ in points]
            grad = sum(w*(y-q) for (_, y, w), q in zip(points, s))
            hess = sum(w*q*(1-q) for (_, _, w), q in zip(points, s))
            step = grad/max(hess, 1e-9)
            d = max(-6.0, min(6.0, d+step))
            if abs(step) < 1e-6:
                break
        for g in games:
            ours, frames, values = scored[g['match_key']]
            scored[g['match_key']] = (ours, frames, [round(1/(1+math.exp(-(logit(p)+d))), 5) for p in values])
        out[name] = [len(decided), sum(g['reward'] > 0 for g in decided), round(d, 3)]
    return out


def score(home, j, doc):
    """{match_key: (our player, frames, P(we win) per frame)} for the update's games, from uJ's critic."""
    import critic as cr
    from critic_compare import learned_predictions
    model, reference, _ = cr.load_critic(home/'critic'/f'u{j}.npz', device='cuda', init=home/doc['init'])
    games = [dict(path=str(home/'critic'/'games'/g['file']), us=g['ours'], minutes=g['minutes']) for g in doc['games']]
    predictions = learned_predictions(model, reference.config, games, doc['workers'],
                                      interval_frames=doc.get('critic_interval_ms', 10000)*60//1000)
    out = {}
    for i, g in enumerate(doc['games']):
        if i not in predictions:
            raise SystemExit(f"{g['match_key']}: no critic snapshots for player {g['ours']}")
        frames, _, p = predictions[i]
        order = sorted(range(len(frames)), key=frames.__getitem__)
        out[g['match_key']] = (g['ours'], [frames[k] for k in order], [round(float(p[k]), 5) for k in order])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('update')
    parser.add_argument('--home', default=str(Path.home()/'rl'))
    parser.add_argument('--prepare', action='store_true', help="only make UPDATE's retrained critic (rl_learner)")
    args = parser.parse_args(argv)
    if args.prepare:
        home, j = Path(args.home), int(args.update[1:])
        if retraining(home, j):
            lock = home/'critic'/f'u{j}.preparing'
            lock.write_text(str(os.getpid()))
            try:
                print(json.dumps(retrain(home, j)), flush=True)
            finally:
                lock.unlink(missing_ok=True)
        return
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    import rl_critic
    home = Path(args.home)
    u = home/'updates'/args.update
    j = int(args.update[1:])
    doc = json.loads((u/'critic.json').read_text())
    games_dir = home/'critic'/'games'
    games_dir.mkdir(parents=True, exist_ok=True)
    for g in doc['games']:  # the upload's snapshot files join the run's store (later fine-tunes read them there)
        source = u/'critic'/g['file']
        if source.exists():
            os.replace(source, games_dir/g['file'])
    if retraining(home, j):
        lock = home/'critic'/f'u{j}.preparing'
        while lock.exists() and pid_alive(int(lock.read_text() or 0)):  # its --prepare run is still going
            time.sleep(30)
        info = retrain(home, j)  # made by --prepare, or (it failed or never ran) here
        if info.get('rejected'):
            reject(home, j, doc, info, u)
    else:
        info = fine_tune(home, j, doc)
    scored = score(home, j, doc)
    offsets = recalibrate(doc, scored)
    advantages = {}
    for g in doc['games']:
        ours, frames, values = scored[g['match_key']]
        reward = g['reward'] if g['reward'] is not None else 2*values[-1]-1
        advantages[g['match_key']] = {str(ours): dict(reward=float(reward), frames=frames, values=values,
                                                      shaping=g.get('shaping', []))}
    label(home, j, doc['games'])
    profile = rl_critic.advantage_profile(advantages, doc['gae_lambda'])
    minutes = {m: mean for m, (n, mean, _) in profile.items() if m < 10}
    start = [v[0] for _, _, v in scored.values()]
    limits = [scored[g['match_key']][2][-1] for g in doc['games'] if g['reward'] is None]
    decided_wins = sum(g['reward'] is not None and g['reward'] > 0 for g in doc['games'])
    summary = dict(critic=info, money_offsets=offsets, minute_advantage=minutes, mean_start_value=round(sum(start)/len(start), 3),
                   games=len(scored), time_limits=len(limits), time_limit_wins=sum(p >= 0.5 for p in limits),
                   win_rate=round((decided_wins+sum(p >= 0.5 for p in limits))/max(1, len(scored)), 3))
    (u/'critic-summary.json').write_text(json.dumps(summary))
    (u/'advantages.json').write_text(json.dumps(advantages))
    print(json.dumps(summary), flush=True)
    biased = {m: mean for m, (n, mean, _) in profile.items() if m < 10 and n >= 200
              and abs(mean) > doc['max_minute_advantage']}
    if biased:
        raise SystemExit(f'{args.update}: learned critic biased against our play at minutes {biased} (mean advantage)')


if __name__ == '__main__':
    main()
