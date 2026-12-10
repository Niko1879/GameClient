"""RL against the skirmish AI (round 1: Advanced AI, user 6 Dec 2026): games here, inference and learner on one
rented GPU.

A run lives in .cache/rl-ai/RUN: config.json (every setting), state.json, log.jsonl, parallel.txt (the live game
count: `python -B scripts/play_vs_hard_ai.py parallel .cache/rl-ai/RUN/parallel.txt N`), ckpt/uJ/weights.npz,
collections cJ (play_vs_hard_ai --training output: games, shards, stats, results.json), updates/uJ.

Collection cJ plays checkpoint uJ (u0 = the supervised model) on the rented GPU's inference servers, through one SSH
tunnel (servers for uJ on port set J % 2, so the next checkpoint's servers start while the last games of the one
before finish). After collect_minutes and at least min_games exported games, update u(J+1) is built from every
exported game not used yet (games of cJ and the late finishers of c(J-1)): each of our rows weighs its advantage, the
GAE advantage over the critic's 10 s snapshots (gae_lambda; the game's reward +1 win, -1 loss, a time limit 2p-1
with p the critic's last value, closes the series; train_events.RowWeights, every head), plus human anchor rows at
human_weight. The critic (rl_critic.py, .cache/rl-ai/critic.json) sees each side's builders and command centre, so
being dozer hunted shows as a value collapse where it happens. With critic 'learned' (8 Dec) the values come from the
learned critic instead (rl_critic_learned.py on the GPU, before the learner: fine-tuned on the previous updates' games,
never the update's own; the collector keeps both players' 10 s snapshots, --critic-snapshots). Our rows are the
games' own engines' live exports (--live-export: no export playback); the hand critic still
labels time limits for results.json and its minute profile is kept in summary.json for comparison. The learner (rl_learner.py) trains it there while cJ keeps playing; then cJ drains and c(J+1) starts on
the new weights. Each collection's results.json is that checkpoint's win rate against the AI (same settings as the
benchmark, fresh seeds).

  python -B scripts/rl_vs_ai.py init RUN [--checkpoint X.npz]   # config.json (edit before setup), ckpt/u0
  python -B scripts/rl_vs_ai.py instance RUN HOST PORT        # the rented GPU's SSH address
  python -B scripts/rl_vs_ai.py setup RUN                     # code, venv, human anchor shards, u0 on the GPU
  python -B scripts/rl_vs_ai.py push-code RUN                 # scripts/ again (stop the loop first)
  python -B scripts/rl_vs_ai.py run RUN                       # the loop; restartable; RUN/STOP_LOOP ends it
  python -B scripts/rl_vs_ai.py status RUN                    # win rate per checkpoint, update results
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
BASE = ROOT/'.cache/rl-ai'
PY = str(ROOT/'.venv-torch-rocm/Scripts/python.exe')
KEY = str(Path('~/.ssh/vast_ai').expanduser())
RCLONE = ROOT/'rclone-v1.76.0-windows-amd64/rclone.exe'
V16 = ROOT/'.cache/cloud-runs/v16-1500/run/best.npz'
V16_REMOTE = 'r2:training-data/runs/v16-1500/run/best.npz'
HUMAN_PARTS = ('shards-000.tar.zst', 'shards-001.tar.zst')  # every shard human.json names (2,201 + 2,248)
BASE_PORT = 7201
GAMES_PER_COLLECTION = 100_000  # training game index range per collection (play_vs_hard_ai.training_games)
CONFIG = dict(
    # Play (the v16 benchmark's settings).
    mod='advanced AI/community-patch-port', minutes=25, apm=50, pace_bias=0.85, look_ms=500, rating=2500,
    opponent_rating=2500,
    # Collection.
    collect_minutes=60, min_games=60, servers=2,
    # Post-game jobs at once, at least (the collector also runs one per 3 games at once): the training-row export and
    # the critic snapshot export (learned; 'hand' plays back stats instead), ~40 s a game.
    post_workers=3,
    # Reward: a time limit scores 2p-1 with p the critic's last value ('critic'), or 0 ('zero').
    time_limit_reward='critic',
    # Advantages: GAE over the critic's 10 s snapshots (train_events.RowWeights); 0.9 blames ~1-2 min before a value
    # drop (a lost last dozer), 1.0 is result minus value spread over the whole game.
    gae_lambda=0.9,
    # Row weights (train_events.RowWeights): 'awr' = min(exp(A/awr_beta), awr_max), all positive (7 Dec: signed
    # 'pg' weights barely moved the policy at LR 3e-5 and drifted NLL +11% at 6e-5).
    weighting='awr', awr_beta=0.25, awr_max=3.0,
    # The critic is refitted at every update on our games against this AI (+ critic_games), alone: a human-fit
    # critic read the AI's normal early lead as our mistake and u1 unlearned its economy (7 Dec; rl_critic.py).
    critic_games=['.cache/vs-ai/v16-advanced-ai'],
    # ...of which the critic sees only the last critic_window collections (critic_games first, then this run's in
    # order): a critic fitted on an older, weaker policy's games lags an improving one (ai1 u5/u6: advantages
    # leaned +0.04-0.08, then the win rate fell 46% -> 33%).
    critic_window=3,
    # 'learned': values from the learned critic (rl_critic_learned.py; critic_window counts updates there), starting
    # from critic_start and fine-tuned before every update on the decided games of the last critic_window updates
    # (none: below critic_min_games; None = never, the start critic frozen); 'hand': the stats critic (rl_critic.py).
    critic='learned', critic_start='.cache/critic-runs/ft-ai-v1/critic.npz', critic_min_games=30, critic_workers=3,
    critic_train=dict(passes=2, trunk_lr=1e-5, head_lr=1e-4, warmup=10, validation_share=0.15),
    # No update is trained when its mean advantage in any of the first 10 minutes (>= 200 snapshots) is beyond this.
    max_minute_advantage=0.15,
    # Overnight guards (the loop stops, draining the collection): human validation NLL above nll_baseline (u0's,
    # measured) by more than max_nll_rise, or a collection of >= 60 games winning less than stop_win_rate.
    nll_baseline=8.438, max_nll_rise=0.05, stop_win_rate=0.15,
    # Learner: constant-LR epochs over each update's games, fresh AdamW (train_events defaults: weight decay 0.1,
    # clip 5), bf16, all head weights 1; human rows per game and their weight are the anchor.
    # The pilot (4 Dec: 2e-5, 1 epoch, ~110 steps over 5 updates) left the policy and validation NLL unmoved.
    lr=1e-4, epochs=2, human_per_game=0.5, human_weight=1.0, lanes=96, unroll=64, reader_processes=8,
    max_gpu_mib=16000,
    # KL(current || u0) on our game rows, weight per row beside its AWR-weighted loss (train_events.RowWeights): a
    # trust region around the start on the states RL meets, which the human anchor never sees (ai4 collapsed, 10 Dec).
    kl_weight=0.0)


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name+'.part')
    part.write_text(json.dumps(value, indent=1), encoding='utf-8')
    os.replace(part, path)


def log(run, **event):
    line = json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), **event})
    with (run/'log.jsonl').open('a', encoding='utf-8') as f:
        f.write(line+'\n')
    print(line, flush=True)


def digest(path):
    import cycle_runtime
    return cycle_runtime.digest(path)


# --- the rented GPU -----------------------------------------------------------------------------------------------

def ssh_base(run):
    instance = load(run/'instance.json')
    if not instance:
        raise SystemExit(f'No instance: rl_vs_ai.py instance {run.name} HOST PORT')
    return instance['host'], str(instance['port'])


def ssh_args(run):
    host, port = ssh_base(run)
    return ['ssh', '-i', KEY, '-p', port, '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30',
            '-o', 'StrictHostKeyChecking=accept-new', f'root@{host}']


def ssh(run, script, check=True, stdin=None):
    """Run a bash script there; stdout as text (stderr, where vast's login banner goes, only in errors)."""
    result = subprocess.run(ssh_args(run)+['bash -s'], input=(stdin or script).encode(), capture_output=True)
    out = result.stdout.decode(errors='replace')
    if check and result.returncode:
        raise RuntimeError(f'ssh failed ({result.returncode}): {(out+result.stderr.decode(errors="replace"))[-2000:]}')
    return out


def scp(run, source, destination):
    host, port = ssh_base(run)
    remote = lambda path: str(path).replace('REMOTE:', f'root@{host}:')  # either side may be the GPU's
    subprocess.run(['scp', '-q', '-i', KEY, '-P', port, '-o', 'StrictHostKeyChecking=accept-new',
                    *[remote(s) for s in (source if isinstance(source, list) else [source])],
                    remote(destination)], check=True)


def push_code(run):
    archive = run/'code.tar'
    with tarfile.open(archive, 'w') as tar:
        for path in sorted((ROOT/'scripts').glob('*.py')):
            tar.add(path, 'code/'+path.name)
        # event_policy.SCIENCE_ORDERS resolves next to code/: the scripted science buyer every EventActor loads.
        tar.add(ROOT/'replay-runtime/science-orders.json', 'replay-runtime/science-orders.json')
    scp(run, archive, 'REMOTE:/root/rl-code.tar')
    archive.unlink()
    ssh(run, 'set -e; mkdir -p ~/rl && cd ~/rl && rm -rf code && tar -xf ~/rl-code.tar && rm ~/rl-code.tar')


def setup(run):
    """Code, a Python 3.14 venv with the workstation learner's torch/numpy, the human anchor shards and u0."""
    from cloud_bundle import NUMPY, PYTHON, TORCH
    from cloud_storage import RCLONE_VERSION, remote_section
    push_code(run)
    scp(run, BASE/'human.json', 'REMOTE:/root/rl/human.json')
    print(ssh(run, f"""set -euo pipefail
cd ~/rl
# torch.compile's Triton builds its launcher with a C compiler (runtime images have none)
command -v gcc >/dev/null || {{ apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev; }} >/dev/null
command -v uv >/dev/null || python3 -m pip install -q uv 2>/dev/null || pip install -q uv
export PATH=$HOME/.local/bin:$PATH
if [ ! -x .venv/bin/python ]; then
  uv venv --python {PYTHON} .venv
  uv pip install -q --python .venv "numpy=={NUMPY}" "torch=={TORCH}" psutil --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
nproc; free -g | head -2; df -h ~ | tail -1
"""))
    url = f'https://downloads.rclone.org/{RCLONE_VERSION}/rclone-{RCLONE_VERSION}-linux-amd64.zip'
    install = (f'set -euo pipefail; mkdir -p ~/.rclone && chmod 700 ~/.rclone; cd ~/.rclone; '
               f'if [ ! -x rclone ]; then curl -fsSLO {url} && curl -fsSL https://downloads.rclone.org/{RCLONE_VERSION}/SHA256SUMS -o SUMS; '
               f'grep " rclone-{RCLONE_VERSION}-linux-amd64.zip$" SUMS | sha256sum -c -; '
               f'python3 -m zipfile -e rclone-{RCLONE_VERSION}-linux-amd64.zip x; '
               f'mv x/*/rclone rclone && chmod 700 rclone && rm -rf x SUMS *.zip; fi; '
               f'command -v zstd >/dev/null || {{ apt-get install -y -qq zstd || {{ apt-get update -qq && apt-get install -y -qq zstd; }}; }} >/dev/null; '
               f'umask 077; cat > rclone.conf')
    result = subprocess.run(ssh_args(run)+[install], input=remote_section(RCLONE, 'r2').encode())
    if result.returncode:
        raise SystemExit('rclone install failed')
    rc = '"$HOME/.rclone/rclone" --config "$HOME/.rclone/rclone.conf"'
    fetch = ' && '.join(f'{rc} cat r2:training-data/v16-1500/{part} | zstd -dc | tar --no-same-owner -xf - -C ~/rl/human'
                        for part in HUMAN_PARTS)
    try:
        print(ssh(run, f"""set -euo pipefail
mkdir -p ~/rl/human ~/rl/ckpt/u0
[ -f ~/rl/human/.done ] || {{ {fetch} && touch ~/rl/human/.done; }}
ls ~/rl/human | wc -l
[ -f ~/rl/ckpt/u0/weights.npz ] || {rc} copyto {V16_REMOTE} ~/rl/ckpt/u0/weights.npz
touch ~/rl/ckpt/u0/RATING_INPUT
sha256sum ~/rl/ckpt/u0/weights.npz
"""))
    finally:
        ssh(run, 'rm -f ~/.rclone/rclone.conf', check=False)
    remote = ssh(run, 'sha256sum ~/rl/ckpt/u0/weights.npz').split()[0]
    if remote != digest(run/'ckpt/u0/weights.npz'):  # a run from another start (init --checkpoint): send it
        scp(run, run/'ckpt/u0/weights.npz', 'REMOTE:rl/ckpt/u0/weights.npz')
        remote = ssh(run, 'sha256sum ~/rl/ckpt/u0/weights.npz').split()[0]
    if remote != digest(run/'ckpt/u0/weights.npz'):
        raise SystemExit('u0 on the GPU differs from the local u0')
    config = load(run/'config.json')
    if config.get('critic') == 'learned':  # the learned critic's start (its architecture is u0's)
        ssh(run, 'mkdir -p ~/rl/critic/games')
        scp(run, ROOT/config['critic_start'], 'REMOTE:/root/rl/critic/start.npz')
        if ssh(run, 'sha256sum ~/rl/critic/start.npz').split()[0] != digest(ROOT/config['critic_start']):
            raise SystemExit('the critic start on the GPU differs from the local one')
    missing = ssh(run, """cd ~/rl && .venv/bin/python - <<'EOF'
import json, os
print(sum(not os.path.exists('human/'+e['path']) for e in json.load(open('human.json'))['entries']))
EOF""").strip()
    if missing != '0':
        raise SystemExit(f'{missing} human anchor shards missing on the GPU')
    log(run, event='setup_done')


def server_ports(config, j):
    if config['servers'] > MAX_SERVERS:
        raise SystemExit(f'servers: at most {MAX_SERVERS} (Tunnel forwards that many per set)')
    return [BASE_PORT+10*(j % 2)+i for i in range(config['servers'])]


def start_servers(run, config, state, j):
    """Inference servers for uJ on port set J % 2 (one CPU thread each: OMP/BLAS threads 1, as play_head_to_head)."""
    ports = server_ports(config, j)
    starts = '\n'.join(
        f'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GENERALS_INFERENCE_KEY={state["key"]} '
        f'nohup .venv/bin/python -B code/inference_server.py --device cuda --checkpoint ckpt/u{j}/weights.npz '
        f'--port {p} --ready servers/ready-{p}.json > servers/server-{p}.log 2>&1 &' for p in ports)
    kills = '\n'.join(f"pkill -f -- '--port {p} ' || true" for p in ports)
    print(ssh(run, f"""cd ~/rl; mkdir -p servers
{kills}
sleep 1; rm -f {' '.join(f'servers/ready-{p}.json' for p in ports)}
{starts}
for i in $(seq 1 150); do n=$(ls {' '.join(f'servers/ready-{p}.json' for p in ports)} 2>/dev/null | wc -l); [ $n -ge {len(ports)} ] && break; sleep 2; done
ls {' '.join(f'servers/ready-{p}.json' for p in ports)}"""))
    log(run, event='servers', checkpoint=f'u{j}', ports=ports)


MAX_SERVERS = 4  # ports forwarded per set, so config 'servers' can change between updates without a restart


class Tunnel:
    """SSH forwards for both port sets, MAX_SERVERS each. A port nothing listens on here gets a new forward; a working
    forward is never restarted (a game has no reconnect: a dropped tunnel ends every game on it), so a restarted loop
    adopts the forwards of the one before and only adds what is missing."""
    def __init__(self, run, config):
        self.run, self.processes = run, []
        self.ports = [BASE_PORT+10*s+i for s in (0, 1) for i in range(MAX_SERVERS)]

    @staticmethod
    def listening(port):
        import socket
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
            except OSError:
                return True
        return False

    def ensure(self):
        self.processes = [p for p in self.processes if p.poll() is None]
        missing = [p for p in self.ports if not self.listening(p)]
        if not missing:
            return
        forwards = [arg for p in missing for arg in ('-L', f'{p}:127.0.0.1:{p}')]
        args = ssh_args(self.run)
        process = subprocess.Popen(args[:-1]+['-o', 'ExitOnForwardFailure=yes', '-N', *forwards, args[-1]],
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        self.processes.append(process)
        log(self.run, event='tunnel', pid=process.pid, ports=missing)
        time.sleep(5)

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()


# --- collections ---------------------------------------------------------------------------------------------------

def alive(pid):
    if not pid:
        return False
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
    return str(pid) in out


def start_collector(run, config, state, j):
    from engine_runtime import disable_power_throttling
    folder = run/f'c{j}'
    command = [PY, '-B', str(ROOT/'scripts/play_vs_hard_ai.py'), '--checkpoint', str(run/f'ckpt/u{j}/weights.npz'),
               '--rating-input', '--output', str(folder), '--training', str(j*GAMES_PER_COLLECTION), '--export',
               # The game's engine writes its export as it plays (9 Dec 2026: checked equal to the playback export).
               '--live-export',
               '--mod', str(ROOT/config['mod']), '--parallel-file', str(run/'parallel.txt'),
               '--workers', str(config['post_workers']), '--minutes', str(config['minutes']),
               '--apm', str(config['apm']), '--pace-bias', str(config['pace_bias']), '--look-ms', str(config['look_ms']),
               '--rating', str(config['rating']), '--opponent-rating', str(config['opponent_rating']),
               *[arg for p in server_ports(config, j) for arg in ('--inference-address', f'127.0.0.1:{p}')],
               *(['--critic-snapshots'] if config.get('critic') == 'learned' else [])]
    env = dict(os.environ, GENERALS_INFERENCE_KEY=state['key'])
    with open(run/f'c{j}.log', 'a') as out:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    disable_power_throttling(int(process._handle))
    log(run, event='collect', collection=f'c{j}', checkpoint=f'u{j}', pid=process.pid,
        games_at_once=(run/'parallel.txt').read_text().strip())
    return process.pid


def tally(folder):
    results = load(folder/'results.json', [])
    count = {}
    for r in results:
        count[r['verdict']] = count.get(r['verdict'], 0)+1
    return dict(games=len(results), **count)


def collections(run):
    """The collection folders cJ in order (not their cJ.log files)."""
    return sorted((p for p in run.glob('c[0-9]*') if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))


def exported_games(run, used):
    """Every exported game not used by an update yet: (collection folder, game folder, post)."""
    out = []
    for collection in collections(run):
        if not collection.is_dir():
            continue
        for folder in sorted((collection/'games').glob('*')) if (collection/'games').exists() else []:
            post = load(folder/'post.json')
            if post and 'match_key' in post and post['match_key'] not in used:
                out.append((collection, folder, post))
    return out


def build_update(run, config, j):
    """updates/uJ: rl.json (dataset entries), advantages.json, settings.json, shards.txt, summary.json."""
    import gzip
    import rl_critic
    from generals_policy import NeuralPolicy
    used = set(load(run/'used.json', []))
    learned = config.get('critic') == 'learned'
    if not learned:
        # Refit the hand critic on the last critic_window collections (values for this update's games come from it).
        sources = [ROOT/g for g in config['critic_games']] + [c for c in collections(run) if (c/'results.json').exists()]
        rl_critic.fit(rl_critic.CRITIC, sources[-config['critic_window']:], ai_only=True)
        critic = load(rl_critic.CRITIC)
    games = exported_games(run, used)
    identity = NeuralPolicy(load(BASE/'human.json')['config'], parameters=False).encoder.identity
    china = list(identity.player_identity('FactionChina'))
    entries, advantages, shards, rows, critic_games, critic_files = [], {}, [], [], [], []
    for collection, folder, post in games:
        summary = load(folder/'summary.json')
        game = load(folder/'game.json')
        ours = summary['controlled_players'][0]
        manifest = collection/'shards'/Path(post['manifest']).name  # relative: a run folder may move
        entry = load(manifest)['entries'][0]
        shards.append(str(manifest.parent/entry['path']))
        rated = lambda r: {'rating': r, 'estimated': False}
        entries.append(dict(entry, split='train', apm_input=float(config['apm']),
                            ratings={str(ours): rated(config['rating']), str(post['ai_player']): rated(config['opponent_rating'])},
                            faction_identities=[china, list(identity.player_identity(game['faction']))]))
        reward = 0.0 if summary['truncated'] else float(summary['rewards'][str(ours)])
        if not learned:
            stats = json.load(gzip.open(collection/'stats'/f'{folder.name}.json.gz'))
            values = rl_critic.series(stats, ours-1, critic)
            if summary['truncated'] and config['time_limit_reward'] == 'critic':
                reward = float(2*values[-1][1]-1)
            advantages[post['match_key']] = {str(ours): dict(reward=reward, frames=[f for f, _ in values],
                                                              values=[p for _, p in values])}
        else:
            if 'critic_snapshots' not in post:
                raise SystemExit(f'{collection.name}/{folder.name}: no critic snapshots (collector without --critic-snapshots)')
            name = f'{collection.name}~{folder.name}.jsonl.gz'
            critic_files.append((collection/'critic'/post['critic_snapshots'], name))
            critic_games.append(dict(match_key=post['match_key'], file=name, ours=ours, ai=post['ai_player'],
                                     minutes=post['critic_minutes'],
                                     reward=None if summary['truncated'] else reward))
        rows.append(dict(game=f'{collection.name}/{folder.name}', match_key=post['match_key'],
                         faction=game['faction'][7:], reward=round(float(reward), 3),
                         truncated=summary['truncated'], minutes=round(summary['frame']/3600, 2), rows=post['rows']))
    out = run/'updates'/f'u{j}'
    out.mkdir(parents=True, exist_ok=True)
    save(out/'rl.json', entries)
    if not learned:
        save(out/'advantages.json', advantages)
    else:  # advantages.json is written on the GPU by rl_critic_learned.py
        save(out/'critic.json', dict(games=critic_games, init='ckpt/u0/weights.npz', window=config['critic_window'],
                                     min_games=config['critic_min_games'], workers=config['critic_workers'],
                                     train=config['critic_train'], gae_lambda=config['gae_lambda'],
                                     max_minute_advantage=config['max_minute_advantage']))
        (out/'critic-files.txt').write_text('\n'.join(f'{path}\t{name}' for path, name in critic_files))
    save(out/'settings.json', dict(init=f'ckpt/u{j-1}/weights.npz', seed=j,
                                   **{k: config[k] for k in ('lr', 'epochs', 'human_per_game', 'human_weight', 'lanes',
                                                             'unroll', 'reader_processes', 'max_gpu_mib',
                                                             'gae_lambda', 'weighting', 'awr_beta', 'awr_max',
                                                             'kl_weight')}))
    (out/'shards.txt').write_text('\n'.join(shards))
    wins = sum(r['reward'] > 0 for r in rows)
    summary = dict(update=f'u{j}', games=len(rows), wins=wins, win_rate=round(wins/max(1, len(rows)), 3),
                   time_limits=sum(r['truncated'] for r in rows), rows=sum(r['rows'] for r in rows),
                   mean_minutes=round(sum(r['minutes'] for r in rows)/max(1, len(rows)), 2),
                   collections=sorted({r['game'].split('/')[0] for r in rows}))
    # Win lengths (user, 8 Dec: does it learn only to rush?): our wins by game length, and the win rate per band.
    bands = ((0, 9), (9, 16), (16, 99))
    summary['wins_by_minutes'] = {f'{lo}-{hi}': [sum(r['reward'] > 0 for r in rows if lo <= r['minutes'] < hi),
                                                 sum(lo <= r['minutes'] < hi for r in rows)] for lo, hi in bands}
    if learned:  # wins count decided games; the learned critic's time-limit verdicts come in critic-summary.json
        save(out/'summary.json', dict(summary, games_list=rows))
    else:
        profile = rl_critic.advantage_profile(advantages, config['gae_lambda'])
        summary['minute_advantage'] = {m: mean for m, (n, mean, _) in profile.items() if m < 10}
        save(out/'summary.json', dict(summary, critic_sha256=digest(rl_critic.CRITIC), games_list=rows))
        biased = {m: mean for m, (n, mean, _) in profile.items() if m < 10 and n >= 200
                  and abs(mean) > config['max_minute_advantage']}
        if biased:  # learned: the same guard runs on the GPU with the learned critic's values
            raise SystemExit(f'u{j}: critic biased against our play at minutes {biased} (mean advantage); not trained')
    save(run/'used.json', sorted(used | {r['match_key'] for r in rows}))
    return summary


def upload_update(run, j):
    u = run/'updates'/f'u{j}'
    archive = run/f'up-u{j}.tar'
    with tarfile.open(archive, 'w') as tar:
        for name in ('rl.json', 'advantages.json', 'settings.json', 'critic.json'):
            if (u/name).exists():
                tar.add(u/name, name)
        if (u/'critic-files.txt').exists():
            for line in (u/'critic-files.txt').read_text().splitlines():
                path, name = line.split('\t')
                tar.add(path, 'critic/'+name)
        for line in (u/'shards.txt').read_text().splitlines():
            tar.add(line, 'shards/'+Path(line).name)
    scp(run, archive, f'REMOTE:/root/rl/up-u{j}.tar')
    ssh(run, f'set -e; rm -rf ~/rl/updates/u{j}; mkdir -p ~/rl/updates/u{j}; '
             f'tar -xf ~/rl/up-u{j}.tar -C ~/rl/updates/u{j}; rm ~/rl/up-u{j}.tar')
    archive.unlink()


def train(run, j):
    """Start the learner there (unless running or done) and wait for DONE; FAILED raises."""
    status = ssh(run, f"""cd ~/rl/updates/u{j}; if [ -f DONE ]; then echo DONE; elif [ -f FAILED ]; then echo FAILED;
elif pgrep -f 'rl_learner.py u{j}$' >/dev/null; then echo RUNNING; else echo NONE; fi""").strip()
    if status == 'NONE':
        ssh(run, f'cd ~/rl && nohup .venv/bin/python -B code/rl_learner.py u{j} > updates/u{j}.out 2>&1 &')
        log(run, event='train', update=f'u{j}')
    while status not in ('DONE', 'FAILED'):
        time.sleep(60)
        status = ssh(run, f'cd ~/rl/updates/u{j}; [ -f DONE ] && echo DONE || {{ [ -f FAILED ] && echo FAILED || echo WAIT; }}',
                     check=False).strip().splitlines()[-1:] or ['WAIT']
        status = status[0]
    if status == 'FAILED':
        raise SystemExit(ssh(run, f'tail -30 ~/rl/updates/u{j}/FAILED; tail -20 ~/rl/updates/u{j}/critic.log; '
                                  f'tail -20 ~/rl/updates/u{j}/train.log', check=False))


def fetch(run, j):
    target = run/'ckpt'/f'u{j}'
    target.mkdir(parents=True, exist_ok=True)
    scp(run, f'REMOTE:/root/rl/ckpt/u{j}/weights.npz', str(target/'weights.part'))
    os.replace(target/'weights.part', target/'weights.npz')
    (target/'RATING_INPUT').touch()
    scp(run, f'REMOTE:/root/rl/updates/u{j}/result.json', str(run/'updates'/f'u{j}'/'result.json'))
    if (run/'updates'/f'u{j}'/'critic.json').exists():
        scp(run, f'REMOTE:/root/rl/updates/u{j}/critic-summary.json', str(run/'updates'/f'u{j}'/'critic-summary.json'))
    remote = ssh(run, f'sha256sum ~/rl/ckpt/u{j}/weights.npz').split()[0]
    if remote != digest(target/'weights.npz'):
        raise SystemExit(f'u{j} fetched with a different hash')
    return load(run/'updates'/f'u{j}'/'result.json')


def loop(run):
    """state: j (the collection playing uJ) and phase: serve -> collect -> train -> next."""
    config = load(run/'config.json')
    state = load(run/'state.json') or dict(j=0, phase='serve', key=secrets.token_hex(16))
    if state['phase'] == 'drifted':
        raise SystemExit(f"u{state['j']+1} drifted (log.jsonl): decide, then set state.json's phase back to 'serve'")
    tunnel = Tunnel(run, config)
    try:
        while True:
            j = state['j']
            if state['phase'] == 'serve':
                # uJ's port set last served u(J-2), whose collection must have finished.
                old = run/f'c{j-2}'
                while j >= 2 and old.exists() and not (old/'DONE').exists():
                    log(run, event='waiting', on=old.name)
                    time.sleep(60)
                start_servers(run, config, state, j)
                state.update(phase='collect', started=time.time(), pid=None)
                save(run/'state.json', state)
            if state['phase'] == 'collect':
                tunnel.ensure()
                if not (run/f'c{j}'/'DONE').exists() and not alive(state.get('pid')):
                    state['pid'] = start_collector(run, config, state, j)
                    save(run/'state.json', state)
                while True:
                    tunnel.ensure()
                    ready = len(exported_games(run, set(load(run/'used.json', []))))
                    if time.time()-state['started'] >= config['collect_minutes']*60 and ready >= config['min_games']:
                        break
                    if not alive(state['pid']) and not (run/f'c{j}'/'DONE').exists():
                        log(run, event='collector_died', collection=f'c{j}')
                        state['pid'] = start_collector(run, config, state, j)
                        save(run/'state.json', state)
                    time.sleep(60)
                config = load(run/'config.json')  # learner settings may change between updates
                playing = tally(run/f'c{j}')
                played = playing.get('win', 0)+playing.get('loss', 0)
                if j >= 1 and played >= 60 and playing.get('win', 0)/played < config['stop_win_rate']:
                    (run/f'c{j}'/'DRAIN').touch()
                    log(run, event='stopped', note=f'u{j} collapsed: {playing}; c{j} drains')
                    return
                summary = build_update(run, config, j+1)
                log(run, event='built', **summary, playing=tally(run/f'c{j}'))
                upload_update(run, j+1)
                state['phase'] = 'train'
                save(run/'state.json', state)
            if state['phase'] == 'train':
                started = time.time()
                train(run, j+1)
                result = fetch(run, j+1)
                log(run, event='updated', seconds=round(time.time()-started), **result)
                critic_summary = load(run/'updates'/f'u{j+1}'/'critic-summary.json')
                if critic_summary:
                    log(run, event='critic', update=f'u{j+1}', **critic_summary)
                if result['validation_nll'] > config['nll_baseline']*(1+config['max_nll_rise']):
                    (run/f'c{j}'/'DRAIN').touch()
                    state = dict(state, phase='drifted')
                    save(run/'state.json', state)
                    log(run, event='stopped', note=f"u{j+1} drifted: validation NLL {result['validation_nll']}; "
                                                    f"not served; c{j} drains")
                    return
                (run/f'c{j}'/'DRAIN').touch()
                log(run, event='drain', collection=f'c{j}', result=tally(run/f'c{j}'))
                state = dict(state, j=j+1, phase='serve')
                save(run/'state.json', state)
                if (run/'STOP_LOOP').exists():
                    log(run, event='stopped', note='c{} drains; next run resumes at serve u{}'.format(j, j+1))
                    return
    finally:
        tunnel.close()


def status(run):
    for collection in collections(run):
        if collection.is_dir():
            print(collection.name, json.dumps(tally(collection)), 'DONE' if (collection/'DONE').exists() else '')
    for update in sorted((run/'updates').glob('u*'), key=lambda p: int(p.name[1:])) if (run/'updates').exists() else []:
        summary, result = load(update/'summary.json', {}), load(update/'result.json', {})
        print(update.name, json.dumps({k: summary.get(k) for k in ('games', 'win_rate', 'time_limits', 'rows')}),
              json.dumps({k: result.get(k) for k in ('optimizer_updates', 'validation_nll', 'train_seconds')}))


def init(run, checkpoint):
    if (run/'config.json').exists():
        raise SystemExit(f'{run} exists')
    run.mkdir(parents=True)
    save(run/'config.json', CONFIG)
    target = run/'ckpt/u0'
    target.mkdir(parents=True)
    os.link(checkpoint, target/'weights.npz')  # same volume: no copy; never written
    (target/'RATING_INPUT').touch()
    from play_vs_hard_ai import set_parallel
    set_parallel(run/'parallel.txt', 8)
    print(f'{run}: edit config.json before setup; parallel.txt = 8')


def main():
    command, name, *rest = sys.argv[1:]
    run = BASE/name
    if command == 'init':
        return init(run, Path(rest[rest.index('--checkpoint')+1]) if '--checkpoint' in rest else V16)
    if command == 'instance':
        return save(run/'instance.json', dict(host=rest[0], port=int(rest[1])))
    {'setup': setup, 'push-code': push_code, 'run': loop, 'status': status}[command](run)


if __name__ == '__main__':
    main()
