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
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
BASE = ROOT/'.cache/rl-ai'
PY = str(ROOT/'.venv-torch-rocm/Scripts/python.exe')
KEY = str(Path('~/.ssh/vast_ai').expanduser())
RCLONE = ROOT/'rclone-v1.76.0-windows-amd64/rclone.exe'
V16 = ROOT/'.cache/cloud-runs/v16-1500/run/best.npz'
# The learner's fixed inputs on IDrive (20 Dec: kept with the rented learner's state, rl_rent.STATE; the old v16-1500
# bundle and runs/ were deleted): u0 and the human shards human.json names (2,201 + 2,248).
V16_REMOTE = 'r2:training-data/rl-ai7/learner/ckpt/u0/weights.npz'
HUMAN_REMOTE = 'r2:training-data/rl-ai7/learner/human'
CRITIC_START_REMOTE = 'r2:training-data/rl-ai7/learner/critic/start.npz'
BASE_PORT = 7201
GAMES_PER_COLLECTION = 100_000  # training game index range per collection (play_vs_hard_ai.training_games)
CONFIG = dict(
    # Play (the v16 benchmark's settings).
    mod='advanced AI/community-patch-port', minutes=25, apm=50, pace_bias=0.85, look_ms=500, rating=2500,
    opponent_rating=2500,
    # Collection.
    collect_minutes=60, min_games=60, servers=2, gpus=1,  # inference server i on GPU i % gpus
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
    # 'ppo' (11 Dec, from ai7): PPO's clipped surrogate against the checkpoint that played the games (ratio clip
    # ppo_clip, dual clip ppo_dual x A for A < 0), advantages normalised per update; ai6's AWR never moved the hunt
    # rate, since it can only down-weight a bad action, never push it away.
    weighting='awr', awr_beta=0.25, awr_max=3.0, ppo_clip=0.2, ppo_dual=3.0,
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
    # Sliding-window critic (user, 14 Dec; rl_critic_learned.retrain, replaces the fine-tune when set): every update,
    # a fresh critic from base (a learner path under ~/rl) on the latest ~window_games decided games before the
    # previous update's, gated (critic_gate) against the current critic on the previous update's decided games.
    # exclude_collections: games never trained on (ai7: c27-c29, the drifted policy). v3's recipe: 3 passes,
    # 1e-5/1e-4, warmup 30, validation 0.1. from_update: the first update scored by a retrained critic (made in the
    # background after the update before it; the gate needs that update's games to carry 'general'). None: off.
    critic_retrain=None,
    # The AI money curriculum (user, 14 Dec): the Advanced AI's scripted money gifts (its cheat bonus and build
    # funding) times a per-general scale (engine: GENERALS_AI_MONEY_SCALE, only gifts scaled), starting at start
    # {general: scale} (default 1), +step when our win rate against that general at its scale passes threshold over
    # >= min_games decided games of a collection, up to 1. full_money_share of the games play at full money: the
    # benchmark (tally, the stop guards). State: RUN/money.json. None: off.
    money_curriculum=None,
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
    kl_weight=0.0,
    # The KL anchor: the run's start, or a later checkpoint that clearly beats it (15 Dec, user: u0 -> u34, the best
    # pre-curriculum policy; u0 held the policy at a fixed distance from a far weaker player).
    kl_reference='ckpt/u0/weights.npz',
    # Dozer curriculum (11 Dec, from ai5): a game locked out (no dozer, no CC) before end_on_hunt minutes ends there as
    # a loss ('hunted'), except every full_game_every-th game, which plays to the end (the honest win rate). Shaping:
    # dozer_shaping (win-probability units) when our live dozers cross 2 <-> 1 (potential w x [dozers >= 2]: losing
    # the first dozer costs it, rebuilding earns it back; capped at 2, so extra dozers earn nothing). 0: off.
    # Rules in every curriculum game (orders dropped before the engine, so they never reach the training rows):
    # at most max_dozers dozers alive or on order at once (0: no cap), no Command Center build before no_cc_before
    # minutes (human China players rebuild one at 4-8 min; none before 2).
    # stop_on_cc_kept: stop the loop when over 10% of a curriculum collection keeps its Command Center (off: the
    # policy may learn to keep it against this AI).
    end_on_hunt=0.0, full_game_every=4, dozer_shaping=0.0, max_dozers=0, no_cc_before=0.0, stop_on_cc_kept=True,
    # Matchup weighting (12 Dec, AlphaStar's prioritised fictitious self-play 'hard' weighting): 'pfsp' draws each
    # collection's AI generals with weight max((1-p)^pfsp_power, pfsp_floor), p = our score against that general
    # (win 1, time limit 0.5, loss/hunted 0) over the last pfsp_window collections (0.5 under 10 games). None: the
    # balanced cycle. The benchmark is then 'balanced_win' (the mean of the per-general win rates), not the raw rate.
    matchup_weighting=None, pfsp_power=2.0, pfsp_floor=0.05, pfsp_window=3,
    # The learned critic's snapshot interval (live critic export, 11 Dec): finer values per decision; gae_lambda is
    # per snapshot, so rescale it with the interval (0.9 at 10 s ~ 0.98 at 2 s for the same horizon).
    critic_interval_ms=10000,
    # Collections (from c0) whose games also play back each replay and check the live export equals it.
    check_collections=0)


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
    # Upload cap (config upload_kbit, Kbit/s, reread per transfer; 0 = none): 19 Dec, a slow home uplink was
    # saturated for hours by each ~13 GB update, which made the user's own connection unusable.
    limit = int(json.loads((run/'config.json').read_text(encoding='utf-8')).get('upload_kbit', 0) or 0)
    uploading = str(destination).startswith('REMOTE:')
    command = ['scp', '-q', '-i', KEY, '-P', port, '-o', 'StrictHostKeyChecking=accept-new',
               *(['-l', str(limit)] if limit and uploading else []),
               *[remote(s) for s in (source if isinstance(source, list) else [source])], remote(destination)]
    for attempt in range(5):  # a dropped connection (exit 255, 11 Dec) is retried, not the loop's end
        if subprocess.run(command).returncode == 0:
            return
        time.sleep(30*(attempt+1))
    subprocess.run(command, check=True)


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
    fetch = f'{rc} copy {HUMAN_REMOTE} ~/rl/human --transfers 32 --checkers 32'
    try:
        print(ssh(run, f"""set -euo pipefail
mkdir -p ~/rl/human ~/rl/ckpt/u0
[ -f ~/rl/human/.done ] || {{ {fetch} && touch ~/rl/human/.done; }}
ls ~/rl/human | wc -l
[ -f ~/rl/ckpt/u0/weights.npz ] || {rc} copyto {V16_REMOTE} ~/rl/ckpt/u0/weights.npz
touch ~/rl/ckpt/u0/RATING_INPUT
mkdir -p ~/rl/critic/games; [ -f ~/rl/critic/start.npz ] || {rc} copyto {CRITIC_START_REMOTE} ~/rl/critic/start.npz || true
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
        if ssh(run, 'sha256sum ~/rl/critic/start.npz 2>/dev/null', check=False).split()[:1] != [digest(ROOT/config['critic_start'])]:
            scp(run, ROOT/config['critic_start'], 'REMOTE:/root/rl/critic/start.npz')  # not on IDrive (or another)
        if ssh(run, 'sha256sum ~/rl/critic/start.npz').split()[0] != digest(ROOT/config['critic_start']):
            raise SystemExit('the critic start on the GPU differs from the local one')
    missing = ssh(run, """cd ~/rl && .venv/bin/python - <<'EOF'
import json, os
print(sum(not os.path.exists('human/'+e['path']) for e in json.load(open('human.json'))['entries']))
EOF""").strip()
    if missing != '0':
        raise SystemExit(f'{missing} human anchor shards missing on the GPU')
    log(run, event='setup_done')


# config inference 'local' (19 Dec: a slow home uplink made the cloud servers line-bound, ~18 Mbit/s of looks, and the
# rented GPU is only affordable per update): uJ's servers run on this PC's GPU (the ROCm venv) on their own ports
# (LOCAL_PORT sets, clear of the tunnel's forwards); the rented GPU only trains. 'local_servers' per set.
LOCAL_PORT = 7301


def local_inference(config):
    return config.get('inference') == 'local'


def server_ports(config, j):
    if local_inference(config):
        return [LOCAL_PORT+10*(j % 2)+i for i in range(config.get('local_servers', 1))]
    if config['servers'] > MAX_SERVERS:
        raise SystemExit(f'servers: at most {MAX_SERVERS} (Tunnel forwards that many per set)')
    return [BASE_PORT+10*(j % 2)+i for i in range(config['servers'])]


def servers_up(run, config, j):
    """Whether every inference server of uJ's port set runs (a resumed loop or a full learner disk can leave none:
    13 Dec, every game failed for 2 h)."""
    ports = server_ports(config, j)
    if local_inference(config):
        return all(Tunnel.listening(p) for p in ports)
    out = ssh(run, '; '.join(f"pgrep -f -- '--port {p} ' >/dev/null && echo up || echo down" for p in ports), check=False)
    return out.split().count('up') == len(ports)


def start_local_servers(run, config, state, j):
    """uJ's servers on this PC (local_inference): the set's earlier servers (pids in servers-local.json) stopped first."""
    from engine_runtime import disable_power_throttling
    ports = server_ports(config, j)
    folder = run/'servers'
    folder.mkdir(exist_ok=True)
    pids = load(run/'servers-local.json', {})
    for p in ports:
        if pids.get(str(p)) and alive(pids[str(p)]):
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(pids[str(p)])], capture_output=True)
        (folder/f'ready-{p}.json').unlink(missing_ok=True)
    env = dict(os.environ, GENERALS_INFERENCE_KEY=state['key'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    for p in ports:
        with open(folder/f'server-{p}.log', 'a') as out:
            process = subprocess.Popen([PY, '-B', str(ROOT/'scripts/inference_server.py'), '--device', 'cuda',
                                        '--checkpoint', str(run/f'ckpt/u{j}/weights.npz'), '--port', str(p),
                                        '--ready', str(folder/f'ready-{p}.json')], cwd=ROOT/'scripts', env=env,
                                       stdout=out, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        disable_power_throttling(int(process._handle))
        pids[str(p)] = process.pid
    save(run/'servers-local.json', pids)
    for _ in range(150):
        if all((folder/f'ready-{p}.json').exists() for p in ports):
            break
        time.sleep(2)
    else:
        raise SystemExit(f'local inference servers for u{j} not ready: {folder}')
    log(run, event='servers', checkpoint=f'u{j}', ports=ports, where='local')


def stop_drained_servers(run, config, j):
    """Local inference: the previous checkpoint's servers (the other port set) once c(J-1) has drained. Left running,
    a stale u82 server held GPU memory and stalled every game on the GPU (20 Dec)."""
    if not local_inference(config) or not (run/f'c{j-1}'/'DONE').exists():
        return
    pids = load(run/'servers-local.json', {})
    current = {str(p) for p in server_ports(config, j)}
    stale = {p: pid for p, pid in pids.items() if p not in current}
    for p, pid in stale.items():
        if alive(pid):
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)
            log(run, event='server_stopped', port=int(p), reason=f'c{j-1} drained')
    if stale:
        save(run/'servers-local.json', {p: pid for p, pid in pids.items() if p in current})


def start_servers(run, config, state, j):
    """Inference servers for uJ on port set J % 2 (one CPU thread each: OMP/BLAS threads 1, as play_head_to_head);
    server i on GPU i % config 'gpus'."""
    if local_inference(config):
        return start_local_servers(run, config, state, j)
    ports = server_ports(config, j)
    starts = '\n'.join(
        f'CUDA_VISIBLE_DEVICES={i % config.get("gpus", 1)} '
        f'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GENERALS_INFERENCE_KEY={state["key"]} '
        f'nohup .venv/bin/python -B code/inference_server.py --device cuda --checkpoint ckpt/u{j}/weights.npz '
        f'--port {p} --ready servers/ready-{p}.json > servers/server-{p}.log 2>&1 &' for i, p in enumerate(ports))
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
        if local_inference(load(self.run/'config.json')):  # no cloud servers (a forward left from before stays up)
            return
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
               # ...and each of the first check_collections collections checks it again (a new engine build).
               *(['--check-live-export'] if j < config.get('check_collections', 0) else []),
               '--mod', str(ROOT/config['mod']), '--parallel-file', str(run/'parallel.txt'),
               '--workers', str(config['post_workers']), '--minutes', str(config['minutes']),
               '--apm', str(config['apm']), '--pace-bias', str(config['pace_bias']), '--look-ms', str(config['look_ms']),
               '--rating', str(config['rating']), '--opponent-rating', str(config['opponent_rating']),
               *(['--end-on-hunt', str(config['end_on_hunt']), '--full-game-every', str(config['full_game_every'])]
                 if config.get('end_on_hunt') else []),
               *(['--max-dozers', str(config['max_dozers'])] if config.get('max_dozers') else []),
               *(['--no-cc-before', str(config['no_cc_before'])] if config.get('no_cc_before') else []),
               *[arg for p in server_ports(config, j) for arg in ('--inference-address', f'127.0.0.1:{p}')],
               *(['--critic-snapshots', '--critic-interval-ms', str(config.get('critic_interval_ms', 10000))]
                 if config.get('critic') == 'learned' else [])]
    if config.get('matchup_weighting') == 'pfsp':
        weights_file = folder/'faction-weights.json'
        if not weights_file.exists():  # a restarted collector keeps its collection's draw
            folder.mkdir(parents=True, exist_ok=True)
            save(weights_file, matchup_weights(run, config, j))
            log(run, event='matchup_weights', collection=f'c{j}', weights=load(weights_file))
        command += ['--faction-weights', str(weights_file)]
    money = config.get('money_curriculum')
    if money:
        scales_file = folder/'money-scales.json'
        if not scales_file.exists():  # a restarted collector keeps its collection's scales
            folder.mkdir(parents=True, exist_ok=True)
            save(scales_file, money_scales(run, config)['scales'])
            log(run, event='money_scales', collection=f'c{j}', scales=load(scales_file))
        command += ['--money-scales', str(scales_file), '--full-money-share', str(money.get('full_money_share', 0.1))]
    if config.get('ranked_maps'):  # 15 Dec, user: the whole ranked 1v1 pool (play_vs_hard_ai RANKED_MAPS)
        command += ['--ranked-maps']
    env = dict(os.environ, GENERALS_INFERENCE_KEY=state['key'])
    with open(run/f'c{j}.log', 'a') as out:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    disable_power_throttling(int(process._handle))
    (folder/'collector.pid').write_text(str(process.pid))  # the serve phase stops it if its drain hangs
    log(run, event='collect', collection=f'c{j}', checkpoint=f'u{j}', pid=process.pid,
        games_at_once=(run/'parallel.txt').read_text().strip())
    return process.pid


def critic_retrain(run, config, j):
    """critic.json's 'retrain' (rl_critic_learned.retrain: uJ's carries u(J+1)'s settings), or None: the settings and
    the excluded match keys."""
    spec = config.get('critic_retrain')
    if not spec:
        return None
    exclude = sorted(load(folder/'post.json')['match_key'] for name in spec.get('exclude_collections', [])
                     for folder in (run/name/'games').glob('*') if (folder/'post.json').exists())
    # base None (19 Dec, user): fresh critics start from the current best, the KL anchor, unless 'init' is given.
    fresh = {'init': config['kl_reference']} if spec.get('base') is None and 'init' not in spec else {}
    return dict({k: v for k, v in spec.items() if k != 'exclude_collections'}, exclude=exclude, **fresh)


def drain_timeout(run, config, folder):
    """A drain past drain_minutes (default 45: the 25-minute game limit plus its export) has hung: stop the collector's
    process tree and mark the collection DONE. 14 Dec: c30's collector stopped logging 10 minutes into its drain
    (games lost their inference servers) and never finished; the loop waited on it."""
    drain, pid_file = folder/'DRAIN', folder/'collector.pid'
    if not drain.exists() or time.time()-drain.stat().st_mtime < config.get('drain_minutes', 45)*60:
        return
    pid = int(pid_file.read_text()) if pid_file.exists() else None
    if pid and alive(pid):
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
    if not pid:
        return  # unknown process: keep waiting rather than mark a running collection DONE
    (folder/'DONE').touch()
    log(run, event='drain_timeout', collection=folder.name, pid=pid)


def money_scales(run, config):
    """RUN/money.json {scales: {faction: scale}, stepped: [collections judged]}, made from the config's start."""
    from play_vs_hard_ai import FACTIONS
    state = load(run/'money.json')
    if not state:
        start = config['money_curriculum'].get('start', {})
        state = dict(scales={f: float(start.get(f[7:], start.get(f, 1.0))) for f in FACTIONS}, stepped=[])
        save(run/'money.json', state)
    return state


def money_step(run, config, collection):
    """At each build: each general below full money whose games at its current scale (not the full-money benchmark
    draws), pooled over every curriculum collection, won more than threshold of >= min_games decided ones steps up by
    step (at most 1). A step changes the scale, so the games before it stop counting. Pooled, not per collection: a
    build can come minutes into a collection (15 Dec: u36 judged c35 11 minutes in, 2-11 games a general).
    collection: the one playing (logged only)."""
    spec = config['money_curriculum']
    state = money_scales(run, config)
    by = {}
    for folder in collections(run):
        if not (folder/'money-scales.json').exists():
            continue
        for r in load(folder/'results.json', []):
            f, scale = r['game']['faction'], r['game'].get('money_scale', 1.0)
            if scale == state['scales'][f] < 1 and r['verdict'] in ('win', 'loss', 'hunted'):
                entry = by.setdefault(f, [0, 0])
                entry[0] += r['verdict'] == 'win'
                entry[1] += 1
    steps = {}
    for f, (wins, n) in by.items():
        if n >= spec.get('min_games', 40) and wins/n > spec.get('threshold', 0.5):
            state['scales'][f] = min(1.0, round(state['scales'][f]+spec.get('step', 0.1), 2))
            steps[f[7:]] = [wins, n, state['scales'][f]]
    state['stepped'].append(collection.name)  # a record of the judgements only
    save(run/'money.json', state)
    log(run, event='money_step', collection=collection.name, steps=steps,
        eased={f[7:]: v for f, v in sorted(by.items())})


def matchup_weights(run, config, j):
    """{faction: weight} for collection cJ (config matchup_weighting 'pfsp')."""
    from play_vs_hard_ai import FACTIONS
    score, games = {}, {}
    for collection in [c for c in collections(run) if int(c.name[1:]) < j][-config['pfsp_window']:]:
        for r in load(collection/'results.json', []):
            f = r['game']['faction']
            games[f] = games.get(f, 0)+1
            score[f] = score.get(f, 0)+{'win': 1.0, 'time limit': 0.5}.get(r['verdict'], 0.0)
    p = {f: score[f]/games[f] if games.get(f, 0) >= 10 else 0.5 for f in FACTIONS}
    return {f: round(max((1-p[f])**config['pfsp_power'], config['pfsp_floor']), 4) for f in FACTIONS}


def balanced(results):
    """(the mean of the per-general win rates over decided games (win, loss, hunted), {general: [wins, decided]})."""
    by = {}
    for r in results:
        if r['verdict'] in ('win', 'loss', 'hunted'):
            entry = by.setdefault(r['game']['faction'][7:], [0, 0])
            entry[0] += r['verdict'] == 'win'
            entry[1] += 1
    rate = round(sum(w/n for w, n in by.values())/len(by), 3) if by else None
    return rate, dict(sorted(by.items()))


def tally(folder):
    # The money curriculum's eased games are left out: the benchmark is the full-money games.
    results = [r for r in load(folder/'results.json', []) if r['game'].get('money_scale', 1.0) == 1.0]
    count = {}
    for r in results:
        count[r['verdict']] = count.get(r['verdict'], 0)+1
    full = {}
    if any(r.get('hunt_rule') for r in results):  # the dozer curriculum: its full games are the honest win rate
        for r in results:
            if not r.get('hunt_rule'):
                full[r['verdict']] = full.get(r['verdict'], 0)+1
    rate, by = balanced(results)
    return dict(games=len(results), **count, **({'full': full} if full else {}), balanced_win=rate, by_general=by,
                habits=habits(results))


def habits(results):
    """The dozer curriculum's watch list (user, 11 Dec): games keeping the CC past minute 1, rebuilding one before
    minute 10, and the most dozers alive at once."""
    sides = [next(iter(r['side_stats'].values())) for r in results if r.get('side_stats')]
    most = {}
    for s in sides:
        most[str(min(s['max_dozers'], 3))] = most.get(str(min(s['max_dozers'], 3)), 0)+1
    return dict(cc_kept=sum((s.get('no_cc_from_min') or 99) > 1 for s in sides),
                cc_rebuilt_early=sum((s.get('cc_rebuilt_from_min') or 99) < 10 for s in sides),
                max_dozers=dict(sorted(most.items())), **dozer_survival(results))


def dozer_survival(results):
    """Leading indicators (user, 11 Dec: RL should find dozer safety before the win rate shows it): the share of
    games with a dozer lost by minute 5 / 10 and with 2+ dozers alive at minute 5 / 10. A hunted game counts as 0
    dozers from its end on; any other game that ended before the minute is left out."""
    out = {}
    for minute in (5, 10):
        frame, lost, two, n = minute*3600, 0, 0, 0
        for r in results:
            s = next(iter((r.get('side_stats') or {}).values()), None)
            if not s or not s.get('dozer_timeline'):
                continue
            if r['minutes'] < minute and r['outcome'] != 'hunted':
                continue
            timeline = [(f, alive) for f, alive in s['dozer_timeline'] if f <= frame]
            alive = 0 if r['minutes'] < minute else (timeline[-1][1] if timeline else 0)
            n += 1
            lost += any(b < a for (_, a), (_, b) in zip(timeline, timeline[1:])) or alive == 0
            two += alive >= 2
        out[f'dozer_lost_by_{minute}'] = round(lost/n, 3) if n else None
        out[f'two_dozers_at_{minute}'] = round(two/n, 3) if n else None
    return out


def collections(run):
    """The collection folders cJ in order (not their cJ.log files)."""
    return sorted((p for p in run.glob('c[0-9]*') if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))


_FEATURE_KEY = []


def feature_key():
    """The legality key (event_store.feature_identity) of the code as it stands: an update's games must all carry it."""
    if not _FEATURE_KEY:
        import event_store
        from generals_policy import NeuralPolicy
        _FEATURE_KEY.append(event_store.feature_identity(NeuralPolicy(load(BASE/'human.json')['config'], parameters=False)))
    return _FEATURE_KEY[0]


def exported_games(run, used, mismatched=None):
    """Every exported game not used by an update yet: (collection folder, game folder, post). A game exported by other
    feature code (another legality key) is left out, into `mismatched` if given: one update mixing keys fails on the
    learner (14 Dec: u31, a side experiment's edit to NeuralPolicy._actor_mask mid-collection)."""
    out, key = [], feature_key()
    for collection in collections(run):
        if not collection.is_dir():
            continue
        for folder in sorted((collection/'games').glob('*')) if (collection/'games').exists() else []:
            post = load(folder/'post.json')
            if post and 'match_key' in post and post['match_key'] not in used:
                manifest = load(collection/'shards'/Path(post['manifest']).name)
                if manifest['entries'][0]['index']['legality_key'] != key:
                    if mismatched is not None:
                        mismatched.append(post['match_key'])
                    continue
                out.append((collection, folder, post))
    return out


def dozer_shaping(stats, weight):
    """[[frame, amount], ...] in value units (2p-1, as RowWeights' values): the potential weight x [dozers >= 2]
    changes where our live dozer count crosses 2 <-> 1 (game_stats dozer_timeline)."""
    events, before = [], None
    for frame, count in stats.get('dozer_timeline', []) if weight else ():
        now = count >= 2
        if before is not None and now != before:
            events.append([int(frame), round(2*weight*(1 if now else -1), 6)])
        before = now
    return events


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
    mismatched = []
    games = exported_games(run, used, mismatched)
    if mismatched:  # never trainable with this code: marked used so they stop counting as ready
        used |= set(mismatched)
        save(run/'used.json', sorted(used))
        log(run, event='excluded', reason='feature key differs from the current code', games=len(mismatched))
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
        hunted = summary.get('ended') == 'hunted'  # the dozer curriculum's early end: a loss
        truncated = summary['truncated'] and not hunted
        reward = -1.0 if hunted else 0.0 if truncated else float(summary['rewards'][str(ours)])
        shaping = dozer_shaping(summary['side_stats'][str(ours)], config.get('dozer_shaping', 0.0))
        if not learned:
            stats = json.load(gzip.open(collection/'stats'/f'{folder.name}.json.gz'))
            values = rl_critic.series(stats, ours-1, critic)
            if truncated and config['time_limit_reward'] == 'critic':
                reward = float(2*values[-1][1]-1)
            advantages[post['match_key']] = {str(ours): dict(reward=reward, frames=[f for f, _ in values],
                                                              values=[p for _, p in values], shaping=shaping)}
        else:
            if 'critic_snapshots' not in post:
                raise SystemExit(f'{collection.name}/{folder.name}: no critic snapshots (collector without --critic-snapshots)')
            name = f'{collection.name}~{folder.name}.jsonl.gz'
            critic_files.append((collection/'critic'/post['critic_snapshots'], name))
            critic_games.append(dict(match_key=post['match_key'], file=name, ours=ours, ai=post['ai_player'],
                                     minutes=post['critic_minutes'], general=game['faction'][7:],
                                     money_scale=game.get('money_scale', 1.0),
                                     reward=None if truncated else reward, shaping=shaping))
        rows.append(dict(game=f'{collection.name}/{folder.name}', match_key=post['match_key'],
                         faction=game['faction'][7:], reward=round(float(reward), 3),
                         truncated=truncated, hunted=hunted, shaping=round(sum(a for _, a in shaping), 3),
                         minutes=round(summary['frame']/3600, 2), rows=post['rows']))
    out = run/'updates'/f'u{j}'
    out.mkdir(parents=True, exist_ok=True)
    save(out/'rl.json', entries)
    if not learned:
        save(out/'advantages.json', advantages)
    else:  # advantages.json is written on the GPU by rl_critic_learned.py
        save(out/'critic.json', dict(games=critic_games, init='ckpt/u0/weights.npz', window=config['critic_window'],
                                     min_games=config['critic_min_games'], workers=config['critic_workers'],
                                     train=config['critic_train'], gae_lambda=config['gae_lambda'],
                                     max_minute_advantage=config['max_minute_advantage'],
                                     critic_interval_ms=config.get('critic_interval_ms', 10000),
                                     retrain=critic_retrain(run, config, j)))
        (out/'critic-files.txt').write_text('\n'.join(f'{path}\t{name}' for path, name in critic_files))
    save(out/'settings.json', dict(init=f'ckpt/u{j-1}/weights.npz', seed=j,
                                   **{k: config[k] for k in ('lr', 'epochs', 'human_per_game', 'human_weight', 'lanes',
                                                             'unroll', 'reader_processes', 'max_gpu_mib',
                                                             'gae_lambda', 'weighting', 'awr_beta', 'awr_max',
                                                             'kl_weight', 'kl_reference', 'ppo_clip', 'ppo_dual')}))
    (out/'shards.txt').write_text('\n'.join(shards))
    wins = sum(r['reward'] > 0 for r in rows)
    summary = dict(update=f'u{j}', games=len(rows), wins=wins, win_rate=round(wins/max(1, len(rows)), 3),
                   time_limits=sum(r['truncated'] for r in rows), hunted=sum(r['hunted'] for r in rows),
                   rows=sum(r['rows'] for r in rows),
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


def prune(folder):
    """A finished collection's disposables (~38 of ~45 GB per 300 games; C: filled on 11 Dec): its game profiles
    and runtime (copies of the game), post-job profiles a failed job left, and each game's raw live-export bins
    (already in critic/ and shards/, and reproducible from the kept replay). Keeps replays, summaries, critic
    snapshots, shards, results and logs. Only after the collector is DONE (no post job running)."""
    if not (folder/'DONE').exists() or (folder/'PRUNED').exists():
        return
    for path in [*folder.glob('profile-*'), folder/'runtime', folder/'post-profiles']:
        shutil.rmtree(path, ignore_errors=True)
    for path in folder.glob('games/*/episode.rep.*.bin'):
        path.unlink()
    (folder/'PRUNED').touch()


# --- streaming upload (19 Dec: a slow home uplink) ------------------------------------------------------------------
# Finished games' files (shard zip, critic snapshots) go to the learner's ~/rl/stage/ while the collection plays (config
# stream_upload), so at a build only the metadata and the last few games are left to send: the new policy serves
# ~45 min after the build instead of ~4.5 h (upload + training). upload_update hard-links staged files into the update
# and sends whatever the stage lacks, so a lost or partial stage only costs time.
STAGE_LOCK = threading.Lock()
STAGE_BATCH = 500*2**20  # bytes per staging transfer: the build waits for at most one batch


def update_file_names(collection, folder, post):
    """(local path, name inside the update folder) of a game's shard zip and critic snapshots."""
    manifest = collection/'shards'/Path(post.get('manifest', '')).name
    entries = (load(manifest) or {}).get('entries') if post.get('manifest') else None
    if not entries:  # a failed post (disk guard, 20 Dec) leaves no manifest: the game has no files to send
        return []
    shard = manifest.parent/entries[0]['path']
    files = [(shard, 'shards/'+shard.name)]
    if 'critic_snapshots' in post:
        files.append((collection/'critic'/post['critic_snapshots'], f'critic/{collection.name}~{folder.name}.jsonl.gz'))
    return files


def rent_learner(config):
    return config.get('learner') == 'rent'


def stage_once(run):
    """Send one batch of unstaged files of unused games to ~/rl/stage/ (rented learner: a tar on IDrive's stage/,
    listed in stage-tars.json). False when there was nothing to send."""
    staged = set(load(run/'staged.json', []))
    pending = []
    for collection, folder, post in exported_games(run, set(load(run/'used.json', []))):
        pending += [(path, name) for path, name in update_file_names(collection, folder, post)
                    if name not in staged and path.exists()]
    batch, size = [], 0
    for path, name in pending:
        if batch and size+path.stat().st_size > STAGE_BATCH:
            break
        batch.append((path, name))
        size += path.stat().st_size
    if not batch:
        return False
    archive = run/'stage-up.tar'
    with tarfile.open(archive, 'w') as tar:
        for path, name in batch:
            tar.add(path, name)
    config = load(run/'config.json')
    if rent_learner(config):
        import rl_rent
        name = f'batch-{int(time.time()*1000)}.tar'
        rl_rent.upload(run, archive, f'{rl_rent.STATE}/stage/{name}', int(config.get('upload_kbit', 0) or 0))
        tars = load(run/'stage-tars.json', {})
        tars[name] = [n for _, n in batch]
        save(run/'stage-tars.json', tars)
    else:
        scp(run, archive, 'REMOTE:/root/rl/stage-up.tar')
        ssh(run, 'set -e; mkdir -p ~/rl/stage; tar -xf ~/rl/stage-up.tar -C ~/rl/stage; rm ~/rl/stage-up.tar')
    archive.unlink()
    save(run/'staged.json', sorted(staged | {name for _, name in batch}))
    return True


def stream_uploads(run, stop):
    """Background thread: stage finished games while config stream_upload is on; never blocks the loop."""
    while not stop.wait(300):
        try:
            while load(run/'config.json', {}).get('stream_upload') and not stop.is_set():
                with STAGE_LOCK:
                    if not stage_once(run):
                        break
        except Exception as error:  # the build sends whatever is missing, so a failed batch only costs time
            log(run, event='stream_error', error=str(error)[-300:])


def upload_update(run, j):
    u = run/'updates'/f'u{j}'
    archive = run/f'up-u{j}.tar'
    with STAGE_LOCK:
        files = [tuple(line.split('\t')) for line in (u/'critic-files.txt').read_text().splitlines()] \
            if (u/'critic-files.txt').exists() else []
        files = [(path, 'critic/'+name) for path, name in files]
        files += [(line, 'shards/'+Path(line).name) for line in (u/'shards.txt').read_text().splitlines()]
        rent = rent_learner(load(run/'config.json'))
        if rent:  # staged = in a stage tar on IDrive (whole tars only: a failed batch upload is never listed)
            tars = load(run/'stage-tars.json', {})
            where = {n: t for t, names in tars.items() for n in names}
            linked = [name for path, name in files if name in where]
            save(u/'stage-tars.json', sorted({where[n] for n in linked}))
        else:
            listing = ssh(run, 'cd ~/rl/stage 2>/dev/null && find . -type f -printf "%P\t%s\n"', check=False)
            remote = dict(line.split('\t') for line in listing.splitlines() if '\t' in line)
            linked = [name for path, name in files if remote.get(name) == str(Path(path).stat().st_size)]
        with tarfile.open(archive, 'w') as tar:
            for name in ('rl.json', 'advantages.json', 'settings.json', 'critic.json'):
                if (u/name).exists():
                    tar.add(u/name, name)
            sent = set(linked)
            for path, name in files:
                if name not in sent:
                    tar.add(path, name)
            (u/'staged.txt').write_bytes(('\n'.join(linked)+'\n').encode())  # LF: read on the learner
            tar.add(u/'staged.txt', 'staged.txt')
        if rent:  # the rented learner pulls it with the stage tars (rl_rent.pull_state)
            import rl_rent
            config = load(run/'config.json')
            rl_rent.upload(run, archive, f'{rl_rent.STATE}/stage/u{j}-final.tar', int(config.get('upload_kbit', 0) or 0))
        else:
            scp(run, archive, f'REMOTE:/root/rl/up-u{j}.tar')
            ssh(run, f'set -e; rm -rf ~/rl/updates/u{j}; mkdir -p ~/rl/updates/u{j}/critic ~/rl/updates/u{j}/shards; '
                     f'tar -xf ~/rl/up-u{j}.tar -C ~/rl/updates/u{j}; rm ~/rl/up-u{j}.tar; cd ~/rl/updates/u{j}; '
                     f'while read -r n; do [ -n "$n" ] && ln -f ~/rl/stage/"$n" "$n"; done < staged.txt')
        archive.unlink()
    if linked:
        log(run, event='upload', update=f'u{j}', staged=len(linked), sent=len(files)-len(linked))


def clean_idrive_stage(run, j):
    """Rented learner, after uJ trained: stage tars on IDrive whose games every update has used, and uJ's final tar."""
    import rl_rent
    used = set(load(run/'used.json', []))
    keys, spent = {}, []
    for collection, folder, post in [(c, f, load(f/'post.json')) for c in collections(run) if (c/'games').exists()
                                     for f in (c/'games').glob('*')]:
        if post and 'match_key' in post:
            for path, name in update_file_names(collection, folder, post) if post['match_key'] in used else ():
                keys[name] = True
                spent.append(path)
    tars = load(run/'stage-tars.json', {})
    done = [t for t, names in tars.items() if all(keys.get(n) for n in names)]
    rl_rent.delete([f'{rl_rent.STATE}/stage/{t}' for t in done+[f'u{j}-final.tar']])
    save(run/'stage-tars.json', {t: names for t, names in tars.items() if t not in done})
    # Local copies of used games' shards and critic snapshots (~14 MB/game): the learner keeps its critic window on
    # IDrive (push_state ran before this) and shards are regenerable (user, 20 Dec). Replays and post.json stay.
    freed = 0
    for path in spent:
        if path.exists():
            freed += path.stat().st_size
            path.unlink()
    log(run, event='local_pruned', update=f'u{j}', files=len(spent), gib=round(freed/2**30, 1))


def clean_stage(run, j):
    """After uJ trained: its staged copies (hard links: the update keeps its own) and anything staged > 3 days ago."""
    ssh(run, f'cd ~/rl/stage 2>/dev/null || exit 0; [ -f ~/rl/updates/u{j}/staged.txt ] && '
             f'while read -r n; do [ -n "$n" ] && rm -f "$n"; done < ~/rl/updates/u{j}/staged.txt; '
             f'find ~/rl/stage -type f -mtime +3 -delete', check=False)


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
    stop_stream = threading.Event()
    threading.Thread(target=stream_uploads, args=(run, stop_stream), daemon=True).start()
    try:
        while True:
            j = state['j']
            if state['phase'] == 'serve':
                # uJ's port set last served u(J-2), whose collection must have finished.
                old = run/f'c{j-2}'
                while j >= 2 and old.exists() and not (old/'DONE').exists():
                    log(run, event='waiting', on=old.name)
                    drain_timeout(run, config, old)
                    time.sleep(60)
                start_servers(run, config, state, j)
                state.update(phase='collect', started=time.time(), pid=None)
                save(run/'state.json', state)
            if state['phase'] == 'collect':
                tunnel.ensure()
                if not (run/f'c{j}'/'DONE').exists() and not alive(state.get('pid')):
                    state['pid'] = start_collector(run, config, state, j)
                    save(run/'state.json', state)
                checks = 0
                while True:
                    tunnel.ensure()
                    if checks % 10 == 0 and not servers_up(run, config, j):
                        log(run, event='servers_down', checkpoint=f'u{j}')
                        start_servers(run, config, state, j)
                    if checks % 10 == 0:
                        stop_drained_servers(run, config, j)
                    checks += 1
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
                played = playing.get('win', 0)+playing.get('loss', 0)+playing.get('hunted', 0)  # hunted: lost
                if config.get('end_on_hunt') and config.get('stop_on_cc_kept', True) and playing['games'] >= 60 and playing['habits']['cc_kept'] > .1*playing['games']:
                    (run/f'c{j}'/'DRAIN').touch()
                    log(run, event='stopped', note=f'u{j} keeps its Command Center: {playing}; c{j} drains')
                    return
                # Weighted matchups skew the raw rate towards the hard generals: judge the balanced one.
                rate = playing['balanced_win'] if config.get('matchup_weighting') else playing.get('win', 0)/max(played, 1)
                if j >= 1 and played >= 60 and rate < config['stop_win_rate']:
                    (run/f'c{j}'/'DRAIN').touch()
                    log(run, event='stopped', note=f'u{j} collapsed: {playing}; c{j} drains')
                    return
                if config.get('money_curriculum'):
                    money_step(run, config, run/f'c{j}')
                summary = build_update(run, config, j+1)
                log(run, event='built', **summary, playing=tally(run/f'c{j}'))
                upload_update(run, j+1)
                state['phase'] = 'train'
                save(run/'state.json', state)
            if state['phase'] == 'train':
                started = time.time()
                config = load(run/'config.json')
                # Resumable: a crash after the fetch must not train the update again (20 Dec: a cleanup crash
                # retrained u83 four times on fresh rentals). fetch leaves result.json and the verified weights.
                update = run/'updates'/f'u{j+1}'
                fetched = (update/'result.json').exists() and (run/'ckpt'/f'u{j+1}'/'weights.npz').exists()
                if rent_learner(config):  # 20 Dec: a GPU only for the training (rl_rent)
                    import rl_rent
                if not fetched:
                    if rent_learner(config):
                        rl_rent.rent(run, config, log)
                        if ssh(run, f'[ -f ~/rl/.pulled-u{j+1} ] && echo yes || echo no', check=False).strip() != 'yes':
                            setup(run)
                            rl_rent.pull_state(run, config, j+1, load(update/'stage-tars.json', []), log)
                            ssh(run, f'touch ~/rl/.pulled-u{j+1}')
                    train(run, j+1)
                    fetch(run, j+1)
                result = load(update/'result.json')
                if rent_learner(config):
                    if not (update/'pushed').exists():
                        rl_rent.rent(run, config, log)  # the instance that trained it, if the crash came before this
                        rl_rent.push_state(run, j+1, log)
                        (update/'pushed').touch()
                    rl_rent.release(run, log)
                    try:  # housekeeping: never worth a retrain
                        clean_idrive_stage(run, j+1)
                    except Exception as error:
                        log(run, event='clean_failed', update=f'u{j+1}', error=repr(error)[-300:])
                else:
                    # The previous update's intermediates (~6 GB: shards, data links, epoch checkpoints) on the
                    # learner; its ckpt/, logs and result stay. The 150 GB learner disk filled at u22 (12 Dec).
                    ssh(run, f'cd ~/rl/updates && rm -rf u{j}/run u{j}/shards u{j}/data u{j}/weights.json', check=False)
                    clean_stage(run, j+1)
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
                for done in sorted(run.glob('c*/DONE')):
                    prune(done.parent)
                state = dict(state, j=j+1, phase='serve')
                save(run/'state.json', state)
                if (run/'STOP_LOOP').exists():
                    log(run, event='stopped', note='c{} drains; next run resumes at serve u{}'.format(j, j+1))
                    return
    finally:
        stop_stream.set()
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
