"""RL ablation (7 Dec 2026): is the AWR update learning signal or noise?

Every update trained on u4's own games regressed to ~1/3 (ai1 u5/u6, ai2 u1/u2, ai3 u1, whatever the human mix or
LR), while the two that improved (ai1 u3, u4) trained on mostly-lost games. Two questions, each arm one update from a
fixed checkpoint on an existing update's exact inputs (games, critic values: rl.json, advantages.json, shards),
changing only what is tested, then 100 games against Advanced AI (the same training games for every arm: paired):

  replicate-a/b  ai1 u3 again (base ai1 u2, its c1+c2 data and settings), another seed: was the jump to 45% luck?
  uniform        from ai1 u4 on its 140 games (ai3 u1's inputs), every game row weight 1: does any step hurt?
  outcome        the same, rows weighted by the game's result alone (no critic)
  critic         the same, critic AWR (ai2's human mix 0.5: ai3 u1 had 3)
  base-u4/u2     the untrained checkpoints on the same games (references)

Each arm is a folder .cache/rl-ai/abl/ARM shaped like an rl_vs_ai run, with its own update index J (base ckpt/u(J-1)
on the GPU), so the arms never share a remote folder; arms play in pairs on the two server port sets (J even / odd).

  python -B scripts/rl_ablation.py ARM [ARM]   # train (or reuse) and play; rerun to continue
  python -B scripts/rl_ablation.py status
"""
import json
import os
import shutil
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import rl_vs_ai as rv  # noqa: E402

ABL = rv.BASE/'abl'
U4_INPUTS, U3_INPUTS = rv.BASE/'ai3/updates/u1', rv.BASE/'ai1/updates/u3'
U4, U2 = rv.BASE/'ai1/ckpt/u4/weights.npz', rv.BASE/'ai1/ckpt/u2/weights.npz'
FROM_U4 = dict(human_per_game=0.5)  # ai2's mix, as the critic arm's reference (ai2 u1: 33%)
ARMS = {
    'replicate-a': dict(j=22, base=U2, inputs=U3_INPUTS, settings={}),
    'replicate-b': dict(j=42, base=U2, inputs=U3_INPUTS, settings={}),
    'uniform': dict(j=33, base=U4, inputs=U4_INPUTS, settings=dict(FROM_U4, weighting='uniform')),
    'outcome': dict(j=53, base=U4, inputs=U4_INPUTS, settings=dict(FROM_U4, weighting='outcome')),
    'critic': dict(j=62, base=U4, inputs=U4_INPUTS, settings=dict(FROM_U4, weighting='awr')),
    # Untrained references on the same 100 games (their earlier rates came from other games).
    'base-u4': dict(j=73, base=U4, inputs=None, settings={}),
    'base-u2': dict(j=82, base=U2, inputs=None, settings={}),
}
GAMES, START = 100, 500_000  # training games 500,000.. (no collection uses this range)
PARALLEL = 9  # per arm: two arms at once


def prepare(name):
    """The arm's run folder, update inputs and base; trained and fetched once (reruns reuse it)."""
    arm = ARMS[name]
    run, j = ABL/name, arm['j']
    if (run/'ckpt'/f'u{j}'/'weights.npz').exists():
        return run
    if arm['inputs'] is None:  # a reference: the base itself plays
        (run/'ckpt'/f'u{j}').mkdir(parents=True, exist_ok=True)
        shutil.copy2(rv.BASE/'ai3/instance.json', run/'instance.json')
        os.link(arm['base'], run/'ckpt'/f'u{j}'/'weights.npz')
        (run/'ckpt'/f'u{j}'/'RATING_INPUT').touch()
        rv.ssh(run, f'mkdir -p ~/rl/ckpt/u{j} && touch ~/rl/ckpt/u{j}/RATING_INPUT')
        rv.scp(run, run/'ckpt'/f'u{j}'/'weights.npz', f'REMOTE:rl/ckpt/u{j}/weights.npz')
        if rv.ssh(run, f'sha256sum ~/rl/ckpt/u{j}/weights.npz').split()[0] != rv.digest(arm['base']):
            raise SystemExit(f'{name}: checkpoint differs on the GPU')
        return run
    (run/'ckpt'/f'u{j-1}').mkdir(parents=True, exist_ok=True)
    shutil.copy2(rv.BASE/'ai3/instance.json', run/'instance.json')
    base = run/'ckpt'/f'u{j-1}'/'weights.npz'
    if not base.exists():
        os.link(arm['base'], base)
    (run/'ckpt'/f'u{j-1}'/'RATING_INPUT').touch()
    u = run/'updates'/f'u{j}'
    u.mkdir(parents=True, exist_ok=True)
    for f in ('rl.json', 'advantages.json', 'shards.txt'):
        shutil.copy2(arm['inputs']/f, u/f)
    settings = rv.load(arm['inputs']/'settings.json')
    settings.update(arm['settings'], init=f'ckpt/u{j-1}/weights.npz', seed=j)
    rv.save(u/'settings.json', settings)
    rv.log(run, event='prepared', arm=name, base=str(arm['base']), inputs=str(arm['inputs']), settings=settings)
    # The base on the GPU, checked by hash.
    rv.ssh(run, f'mkdir -p ~/rl/ckpt/u{j-1} && touch ~/rl/ckpt/u{j-1}/RATING_INPUT')
    if rv.ssh(run, f'sha256sum ~/rl/ckpt/u{j-1}/weights.npz 2>/dev/null || true').split()[:1] != [rv.digest(base)]:
        rv.scp(run, base, f'REMOTE:rl/ckpt/u{j-1}/weights.npz')
    if rv.ssh(run, f'sha256sum ~/rl/ckpt/u{j-1}/weights.npz').split()[0] != rv.digest(base):
        raise SystemExit(f'{name}: base differs on the GPU')
    rv.upload_update(run, j)
    rv.train(run, j)
    result = rv.fetch(run, j)
    rv.log(run, event='updated', arm=name, **result)
    print(json.dumps(dict(arm=name, **result)), flush=True)
    return run


def play(names, key):
    """Both arms' games at once, each on its own server port set; returns when both have finished."""
    config = dict(rv.load(rv.BASE/'ai3/config.json'), servers=2)
    js = [ARMS[n]['j'] for n in names]
    if len({j % 2 for j in js}) != len(js):
        raise SystemExit('arms played together need different port sets (J even and odd)')
    runs = [ABL/n for n in names]
    tunnel = rv.Tunnel(runs[0], config)
    collectors = []
    try:
        for run, j in zip(runs, js):
            if (run/'eval'/'DONE').exists():
                continue
            rv.start_servers(run, config, dict(key=key), j)
        tunnel.ensure()
        for name, run, j in zip(names, runs, js):
            if (run/'eval'/'DONE').exists():
                continue
            if not (run/'parallel.txt').exists():
                from play_vs_hard_ai import set_parallel
                set_parallel(run/'parallel.txt', PARALLEL)
            command = [rv.PY, '-B', str(ROOT/'scripts/play_vs_hard_ai.py'), '--checkpoint',
                       str(run/'ckpt'/f'u{j}'/'weights.npz'), '--rating-input', '--output', str(run/'eval'),
                       '--training', str(START), '--limit', str(GAMES), '--mod', str(ROOT/config['mod']),
                       '--parallel-file', str(run/'parallel.txt'), '--workers', str(config['post_workers']),
                       '--minutes', str(config['minutes']), '--apm', str(config['apm']),
                       '--pace-bias', str(config['pace_bias']), '--look-ms', str(config['look_ms']),
                       '--rating', str(config['rating']), '--opponent-rating', str(config['opponent_rating']),
                       *[a for p in rv.server_ports(config, j) for a in ('--inference-address', f'127.0.0.1:{p}')]]
            with open(run/'eval.log', 'a') as out:
                process = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, GENERALS_INFERENCE_KEY=key),
                                           stdout=out, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            from engine_runtime import disable_power_throttling
            disable_power_throttling(int(process._handle))
            collectors.append((name, run, process))
            rv.log(run, event='collect', arm=name, pid=process.pid)
        while any(p.poll() is None for _, _, p in collectors):
            tunnel.ensure()
            time.sleep(30)
        for name, run, process in collectors:
            if not (run/'eval'/'DONE').exists():
                raise SystemExit(f'{name}: collector exited {process.returncode} before finishing; see {run/"eval.log"}')
    finally:
        tunnel.close()
        for run, j in zip(runs, js):
            ports = rv.server_ports(config, j)
            rv.ssh(run, '\n'.join(f"pkill -f -- '--port {p} ' || true" for p in ports), check=False)


def status():
    for name in ARMS:
        run = ABL/name
        result = rv.load(run/'updates'/f"u{ARMS[name]['j']}"/'result.json')
        games = rv.load(run/'eval'/'results.json', [])
        wins = sum(g['verdict'] == 'win' for g in games)
        print(f'{name:12s} nll {result["validation_nll"] if result else "-":>7} games {len(games):3d} '
              f'wins {wins:3d} rate {wins/len(games) if games else 0:.3f}')


def main():
    if sys.argv[1:] == ['status']:
        return status()
    names = sys.argv[1:]
    if not 1 <= len(names) <= 2 or any(n not in ARMS for n in names):
        raise SystemExit(__doc__)
    ABL.mkdir(parents=True, exist_ok=True)
    keyfile = ABL/'key.txt'
    if not keyfile.exists():
        keyfile.write_text(secrets.token_hex(16))
    rv.push_code(rv.BASE/'ai3')  # the GPU's code: train_events' outcome and uniform weightings
    for name in names:
        prepare(name)
    play(names, keyfile.read_text().strip())
    status()


if __name__ == '__main__':
    main()
