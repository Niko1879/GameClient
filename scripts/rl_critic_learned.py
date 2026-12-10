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


def score(home, j, doc):
    """{match_key: (our player, frames, P(we win) per frame)} for the update's games, from uJ's critic."""
    import critic as cr
    from critic_compare import learned_predictions
    model, reference, _ = cr.load_critic(home/'critic'/f'u{j}.npz', device='cuda', init=home/doc['init'])
    games = [dict(path=str(home/'critic'/'games'/g['file']), us=g['ours'], minutes=g['minutes']) for g in doc['games']]
    predictions = learned_predictions(model, reference.config, games, doc['workers'])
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
    args = parser.parse_args(argv)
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
    info = fine_tune(home, j, doc)
    scored = score(home, j, doc)
    advantages = {}
    for g in doc['games']:
        ours, frames, values = scored[g['match_key']]
        reward = g['reward'] if g['reward'] is not None else 2*values[-1]-1
        advantages[g['match_key']] = {str(ours): dict(reward=float(reward), frames=frames, values=values)}
    labels_path = home/'critic'/'labels.jsonl'
    labelled = {r['match_key'] for r in read_lines(labels_path)}
    with labels_path.open('a') as stream:
        for g in doc['games']:
            if g['reward'] is not None and g['match_key'] not in labelled:
                won = int(g['reward'] > 0)
                stream.write(json.dumps(dict(match_key=g['match_key'], replay_sha256=g['file'][:-len('.jsonl.gz')],
                                             ours=g['ours'], won={str(g['ours']): won, str(g['ai']): 1-won},
                                             update=j))+'\n')
    profile = rl_critic.advantage_profile(advantages, doc['gae_lambda'])
    minutes = {m: mean for m, (n, mean, _) in profile.items() if m < 10}
    start = [v[0] for _, _, v in scored.values()]
    limits = [scored[g['match_key']][2][-1] for g in doc['games'] if g['reward'] is None]
    decided_wins = sum(g['reward'] is not None and g['reward'] > 0 for g in doc['games'])
    summary = dict(critic=info, minute_advantage=minutes, mean_start_value=round(sum(start)/len(start), 3),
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
