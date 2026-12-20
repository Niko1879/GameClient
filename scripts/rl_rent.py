"""Per-update rented learner for rl_vs_ai (config learner 'rent', 20 Dec 2026).

The user cannot afford a GPU rented around the clock (~$11/day), and the inference servers moved to this PC (config
inference 'local'). So a GPU is rented only to train: the loop builds uJ, its files are already on IDrive (streamed as
the games finished, rl_vs_ai.stage_once), and then:

    rent()        cheapest offer matching config rent.query; instance.json points ssh at it
    rl_vs_ai.setup()  code, venv, rclone, human shards and u0 (from the learner state on IDrive)
    pull_state()  the learner state from IDrive: critic store, labels, critics, checkpoints, u(J-1)'s metadata, and uJ
    rl_vs_ai.train() / fetch()  as before
    push_state()  the new critic, labels, checkpoint and metadata back; the critic store synced (games that left the
                  window are deleted there too)
    release()     destroy the instance

IDrive layout (STATE): critic/{games/,labels.jsonl,uJ.npz,uJ.json}, ckpt/uJ/, updates-meta/uJ.tar, human/, stage/.
HARD RULE (user, 19 Dec): IDrive stays under 1 TB; every upload from here checks the bucket first (idrive_room).
"""
import json
import subprocess
import time
from pathlib import Path

VASTAI = r'C:\Users\Nikol\AppData\Local\Python\pythoncore-3.14-64\Scripts\vastai.exe'
STATE = 'r2:training-data/rl-ai7/learner'
BUCKET = 'r2:training-data'
IDRIVE_LIMIT = 950e9  # bytes: margin under the user's 1 TB
ROOT = Path(r'C:\repos\GeneralsAI\GameClient')
RCLONE = str(ROOT/'rclone-v1.76.0-windows-amd64'/'rclone.exe')
REMOTE_RC = '"$HOME/.rclone/rclone" --config "$HOME/.rclone/rclone.conf"'


def vast(*args):
    out = subprocess.run([VASTAI, *args, '--raw'], capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f'vastai {args[:2]}: {(out.stdout+out.stderr)[-500:]}')


# --- IDrive budget -------------------------------------------------------------------------------------------------

_SIZE = {}


def idrive_room(run, adding):
    """Raise unless the bucket stays under IDRIVE_LIMIT with `adding` more bytes. The bucket's size is measured at most
    hourly (a full listing); uploads since then are added to it."""
    if not _SIZE or time.time()-_SIZE['at'] > 3600:
        out = subprocess.run([RCLONE, 'size', BUCKET, '--json'], capture_output=True, text=True, check=True)
        _SIZE.update(bytes=json.loads(out.stdout)['bytes'], at=time.time())
    if _SIZE['bytes']+adding > IDRIVE_LIMIT:
        raise SystemExit(f'IDrive would pass {IDRIVE_LIMIT/1e9:.0f} GB ({_SIZE["bytes"]/1e9:.0f} GB + '
                         f'{adding/1e9:.1f} GB): the 1 TB rule; free space there first')
    _SIZE['bytes'] += adding


def upload(run, local, remote, kbit=0):
    """rclone copyto a local file to IDrive, capped like scp (config upload_kbit), after the budget check."""
    local = Path(local)
    idrive_room(run, local.stat().st_size)
    command = [RCLONE, 'copyto', str(local), remote, '--retries', '5']
    if kbit:
        command += ['--bwlimit', f'{max(1, kbit//8)}k']
    subprocess.run(command, check=True, capture_output=True)


def delete(paths):
    for path in paths:
        subprocess.run([RCLONE, 'deletefile', path], capture_output=True)


# --- the instance --------------------------------------------------------------------------------------------------

def rented(run):
    path = run/'rented.json'
    return json.loads(path.read_text()) if path.exists() else None


def instance_status(iid):
    try:
        return vast('show', 'instance', str(iid))
    except RuntimeError:
        return {}


def rent(run, config, log):
    """A running instance (reused if rented.json names a live one), its ssh in instance.json."""
    import rl_vs_ai
    spec = config['rent']
    current = rented(run)
    if current and instance_status(current['id']).get('actual_status') == 'running':
        return current['id']
    offers = [o for o in vast('search', 'offers', spec['query'], '-o', 'dph_total', '--limit', '20')
              if o['dph_total'] <= spec['max_dph']]
    for offer in offers[:6]:
        try:
            made = vast('create', 'instance', str(offer['id']), '--image', spec['image'], '--disk', str(spec['disk']),
                        '--ssh', '--direct', '--label', f'{run.name}-learner', '--cancel-unavail')
        except RuntimeError as error:
            log(run, event='rent_failed', offer=offer['id'], error=str(error)[-200:])
            continue
        iid = made.get('new_contract')
        if not iid:
            continue
        (run/'rented.json').write_text(json.dumps(dict(id=iid, offer=offer['id'], dph=offer['dph_total'],
                                                       gpu=offer.get('gpu_name'), where=offer.get('geolocation'),
                                                       since=time.time())))
        deadline = time.time()+20*60
        while time.time() < deadline:
            info = instance_status(iid)
            status = info.get('actual_status')
            ports = (info.get('ports') or {}).get('22/tcp')
            if status == 'running' and ports and info.get('public_ipaddr'):
                rl_vs_ai.save(run/'instance.json', dict(host=info['public_ipaddr'], port=int(ports[0]['HostPort'])))
                for _ in range(30):  # sshd and the key come up a little after 'running'
                    if subprocess.run(rl_vs_ai.ssh_args(run)+['true'], capture_output=True).returncode == 0:
                        log(run, event='rented', id=iid, dph=offer['dph_total'], gpu=offer.get('gpu_name'),
                            where=offer.get('geolocation'))
                        return iid
                    time.sleep(10)
                break
            if status in ('exited', 'unknown', 'offline'):
                break
            time.sleep(15)
        log(run, event='rent_failed', offer=offer['id'], id=iid, status=instance_status(iid).get('actual_status'))
        release(run, log)
    raise SystemExit(f'no rentable offer for {spec["query"]} under ${spec["max_dph"]}/h')


def release(run, log):
    current = rented(run)
    if not current:
        return
    subprocess.run([VASTAI, 'destroy', 'instance', str(current['id']), '-y'], capture_output=True)
    for _ in range(20):
        if not instance_status(current['id']):
            break
        time.sleep(15)
    hours = (time.time()-current['since'])/3600
    log(run, event='released', id=current['id'], hours=round(hours, 2), cost=round(hours*current['dph'], 2))
    (run/'rented.json').unlink()


# --- learner state -------------------------------------------------------------------------------------------------

def remote_rclone(run):
    """rclone and the r2 remote on the instance (setup installs rclone and removes its config after)."""
    import rl_vs_ai
    from cloud_storage import remote_section
    subprocess.run(rl_vs_ai.ssh_args(run)+['umask 077; mkdir -p ~/.rclone; cat > ~/.rclone/rclone.conf'],
                   input=remote_section(RCLONE, 'r2').encode(), check=True, capture_output=True)


def pull_state(run, config, j, stage_tars, log):
    """What uJ's learner reads, from IDrive: the critic store and its files, u0/the KL anchor/u(J-1), u(J-1)'s update
    metadata (its critic.json: the retrain's spec and gate games), the stage tars holding uJ's files, uJ's own tar."""
    import rl_vs_ai
    remote_rclone(run)
    anchor = Path(config['kl_reference']).parent.name
    ckpts = sorted({'u0', anchor, f'u{j-1}'})
    tars = ' '.join(f'--include {t}' for t in stage_tars+[f'u{j}-final.tar'])
    script = f"""set -euo pipefail
cd ~/rl; rc() {{ {REMOTE_RC} "$@"; }}
mkdir -p critic/games stage stage-tars updates/u{j-1}
rc copy {STATE}/critic critic --transfers 32 --checkers 32
{' '.join(f'rc copy {STATE}/ckpt/{c} ckpt/{c};' for c in ckpts)}
# The critic's init/spec checkpoints (critic/uN.json 'init', 'retrain'): u74 stayed the critic init after the anchor
# moved to u82 (20 Dec), and the retrain failed without it.
for c in $(grep -ho 'ckpt/u[0-9]*' critic/u*.json | sort -u | cut -d/ -f2); do [ -d ckpt/$c ] || rc copy {STATE}/ckpt/$c ckpt/$c; done
rc copyto {STATE}/updates-meta/u{j-1}.tar /tmp/meta.tar && tar -xf /tmp/meta.tar -C updates/u{j-1} && rm /tmp/meta.tar
rc copy {STATE}/stage stage-tars {tars} --transfers 16
for t in stage-tars/*.tar; do [ "$(basename $t)" = u{j}-final.tar ] || tar -xf $t -C stage; done
rm -rf updates/u{j}; mkdir -p updates/u{j}/critic updates/u{j}/shards
tar -xf stage-tars/u{j}-final.tar -C updates/u{j}; cd updates/u{j}
while read -r n; do [ -n "$n" ] && ln -f ~/rl/stage/"$n" "$n"; done < staged.txt
cd ~/rl; rm -rf stage-tars
du -sh critic/games; ls ckpt; ls updates/u{j} | head
"""
    started = time.time()
    out = rl_vs_ai.ssh(run, script)
    log(run, event='pulled', update=f'u{j}', seconds=round(time.time()-started), detail=out.strip()[-300:])


def push_state(run, j, log):
    """uJ's results back to IDrive: the critic store (sync: games the retrain dropped from the window go there too),
    labels, uJ's critic, checkpoint and metadata. Older critics there: only the last two stay."""
    import rl_vs_ai
    remote_rclone(run)
    size = int(rl_vs_ai.ssh(run, f'cd ~/rl && du -sb critic/u{j}.npz ckpt/u{j} | awk "{{s+=\\$1}} END {{print s}}"')
               .strip() or 0)
    idrive_room(run, size+2e9)
    script = f"""set -euo pipefail
cd ~/rl; rc() {{ {REMOTE_RC} "$@"; }}
rc sync critic/games {STATE}/critic/games --transfers 16 --checkers 32
rc copy critic {STATE}/critic --max-depth 1 --include labels.jsonl --include u{j}.npz --include u{j}.json
rc delete {STATE}/critic --max-depth 1 --filter '- u{j}.npz' --filter '- u{j-1}.npz' --filter '+ u*.npz' --filter '- *'
rc copy ckpt/u{j} {STATE}/ckpt/u{j}
cd updates/u{j}; tar -cf /tmp/meta.tar critic.json settings.json $( [ -f critic-summary.json ] && echo critic-summary.json )
rc copyto /tmp/meta.tar {STATE}/updates-meta/u{j}.tar; rm /tmp/meta.tar
rm -f ~/.rclone/rclone.conf
"""
    started = time.time()
    rl_vs_ai.ssh(run, script)
    log(run, event='pushed', update=f'u{j}', seconds=round(time.time()-started))
