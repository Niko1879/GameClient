"""Train an update's production critic: a sweep's chosen window (critic_window_sweep.py) plus the newest collection
(the policy being trained), and score it on a held-out third of that collection against the window-only critic and
the critic in use (19 Dec 2026: the sweep tests on the newest collection, so it cannot train on it; this run does).

The newest collection's labels come from the update's critic document (updates/uJ/critic.json 'games', reward
+1/-1, None = time limit: skipped) and its snapshots from updates/uJ/critic/ (hard-linked into critic/games). The
held-out third: sha1(match_key) % 3 == 0 (the same games every run).

    .venv/bin/python -B code/critic_final.py --update u81 --newest c80 --window c74 c79 c73 c72 c71 \\
        --init ckpt/u74/weights.npz --compare critic/sweep/w3-c74_c79_c73_c72_c71/critic.npz \\
        --baseline critic/u80.npz --baseline-init ckpt/u0/weights.npz

Output: critic/final-uJ/ (critic.npz, train.log, results.jsonl).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critic_window_sweep import FPS, score  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', default=str(Path.home()/'rl'))
    parser.add_argument('--update', required=True, help='uJ: its critic.json and critic/ hold the newest games')
    parser.add_argument('--newest', required=True, help='the newest collection (cX): trained on, a third held out')
    parser.add_argument('--window', nargs='+', required=True, help='the sweep\'s chosen collections')
    parser.add_argument('--init', required=True, help='policy checkpoint for the fresh critic (the current best)')
    parser.add_argument('--extra', help='JSON [{match_key, file, ours, ai, reward, minutes, general}]: more games of '
                                       'the newest collection (played after the build; files in critic/games), '
                                       'trained on only: the held-out third stays the same')
    parser.add_argument('--name', default='', help='output suffix: critic/final-uJ{name}')
    parser.add_argument('--compare', help='the window-only critic from the sweep (same init)')
    parser.add_argument('--baseline', help='the critic in use')
    parser.add_argument('--baseline-init')
    parser.add_argument('--passes', type=int, default=6)
    parser.add_argument('--trunk-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--interval-ms', type=int, default=2000)
    args = parser.parse_args()
    home = Path(args.home)
    games_dir = home/'critic'/'games'
    out = home/'critic'/f'final-{args.update}{args.name}'
    out.mkdir(parents=True, exist_ok=True)

    doc = json.loads((home/'updates'/args.update/'critic.json').read_text())
    newest_train, test = [], []
    for g in doc['games']:
        if not g['file'].startswith(args.newest+'~') or g.get('reward') is None:
            continue
        target, source = games_dir/g['file'], home/'updates'/args.update/'critic'/g['file']
        if not target.exists():
            if not source.exists():
                continue
            os.link(source, target)
        won = int(g['reward'] > 0)
        if int(hashlib.sha1(g['match_key'].encode()).hexdigest(), 16) % 3 == 0:
            test.append(dict(path=str(target), us=g['ours'], won=won, minutes=float(g['minutes']),
                             general=g.get('general')))
        else:
            newest_train.append(dict(match_key=g['match_key'], replay_sha256=g['file'][:-len('.jsonl.gz')],
                                     ours=g['ours'], won={str(g['ours']): won, str(g['ai']): 1-won}))
    for g in json.loads(Path(args.extra).read_text()) if args.extra else []:
        if g.get('reward') is not None and (games_dir/g['file']).exists():
            won = int(g['reward'] > 0)
            newest_train.append(dict(match_key=g['match_key'], replay_sha256=g['file'][:-len('.jsonl.gz')],
                                     ours=g['ours'], won={str(g['ours']): won, str(g['ai']): 1-won}))
    labels = [json.loads(line) for line in (home/'critic'/'labels.jsonl').read_text().splitlines() if line.strip()]
    held = {g['path'] for g in test}
    rows = [r for r in labels if r['replay_sha256'].split('~')[0] in args.window
            and (games_dir/f"{r['replay_sha256']}.jsonl.gz").exists()]
    rows += newest_train
    assert not held & {str(games_dir/f"{r['replay_sha256']}.jsonl.gz") for r in rows}, 'test games in training'
    (out/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps(dict(train=len(rows), newest_train=len(newest_train), test=len(test),
                          test_wins=sum(g['won'] for g in test))), flush=True)

    interval_frames = args.interval_ms*FPS//1000
    results = out/'results.jsonl'

    def record(name, path, init):
        bands, overall = score(path, init, test, home, args.workers, interval_frames)
        line = dict(name=name, critic=str(path), overall_log_loss=overall, bands=bands)
        with open(results, 'a') as f:
            f.write(json.dumps(line)+'\n')
        print(json.dumps(line), flush=True)

    command = [sys.executable, '-B', str(Path(__file__).resolve().parent/'critic_train.py'),
               '--init', str(home/args.init), '--output', str(out), '--games', str(games_dir),
               '--labels', str(out/'labels.jsonl'), '--device', 'cuda', '--passes', str(args.passes),
               '--trunk-lr', str(args.trunk_lr), '--head-lr', str(args.head_lr), '--warmup', str(args.warmup),
               '--validation-share', '0.1', '--probe-games', '100', '--validations', '3',
               '--workers', str(args.workers), '--seed', '1']
    with open(out/'train.log', 'w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    for heavy in out.glob('*.pt'):
        heavy.unlink()
    record('final', out/'critic.npz', home/args.init)
    if args.compare:
        record('window-only', home/args.compare, home/args.init)
    if args.baseline:
        record('baseline', home/args.baseline, home/args.baseline_init)


if __name__ == '__main__':
    main()
