"""Stage a cloud bundle in object storage as a few zstd tar parts, then pull them onto the instance.

The home uplink is the slow leg either way; staging ahead means no GPU is billed while shards
trickle up, and a staged bundle serves any number of instances (user, 17 Nov 2026). The parts
live in the user's IDrive e2 bucket (rclone remote `r2`, type s3, provider IDrive): `pack`
writes them locally and the user uploads them with their own rclone.

Parts are tar compressed with zstd level 19 (`.tar.zst`): the shards' ZIP members are deflated one by one,
and zstd over whole shards still takes them to ~66% (5 Dec 2026, v16), so each pull downloads a third less.
The ground-distance tables are a part of their own (`ground-*.tar.zst`), reused by every bundle with the same tables.
`pack-shards` packs a list of shards before any bundle exists (shards.json records which part holds which
shard); a later `pack --bundle` into the same folder then reuses those parts and writes only bundle.tar.zst.

  python -B scripts/cloud_storage.py pack --bundle .cache/cloud-bundles/v11-1500 \
      --output .cache/cloud-bundles/v11-1500-parts
  python -B scripts/cloud_storage.py pack-shards --list names.txt --output .cache/cloud-bundles/v16-parts

  python -B scripts/cloud_storage.py pull --source r2:training-data \
      --host root@1.2.3.4 --port 40758 --identity ~/.ssh/vast_ai

`pull` installs rclone RCLONE_VERSION (the release the user verified) on the instance, copies only
that remote's section of the local rclone config there (never the rest of the file), streams each
part through tar into the bundle, deletes the config, and hashes every shard against
data/dataset.json on the instance (cloud_upload --verify does the same). It is resumable: a part is marked done once fully
extracted, so a rerun fetches only the rest.
"""
from __future__ import annotations

import argparse
from compression.zstd import CompressionParameter
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile

from cloud_upload import ground_tables, part_id, parts, shard_source
from engine_runtime import disable_power_throttling

RCLONE_VERSION = 'v1.76.0'
RCLONE = Path.home()/'Downloads/rclone-v1.76.0-windows-amd64/rclone-v1.76.0-windows-amd64/rclone.exe'
TRAINING_DATA = Path(__file__).resolve().parents[1]/'training-data'
ZSTD_LEVEL = 19  # 5 Dec 2026, 225 MiB of v16 shards: level 9 0.696 of size, 12 0.690, 19 0.659 (~18 MiB/s on 16 threads)
GROUND_LEVEL = 9  # 24 Dec 2026, ground-distance tables: level 3 0.171 of size, 9 0.112 (~50 MiB/s a thread), 19 0.076 (~1 MiB/s a thread)


def run(command, **kwargs):
    process = subprocess.Popen(command, **kwargs)
    disable_power_throttling(int(process._handle))
    if process.wait():
        raise SystemExit(f'Failed ({process.returncode}): {" ".join(map(str, command[:3]))}')


def tar(directory, names, output, workers, level=ZSTD_LEVEL):
    partial = output.with_name(output.name+'.partial')
    options = {CompressionParameter.compression_level: level, CompressionParameter.nb_workers: workers}
    with tarfile.open(partial, 'w:zst', options=options, format=tarfile.PAX_FORMAT) as stream:
        for name in names:
            stream.add(directory/name, arcname=name, recursive=False)
    partial.replace(output)  # Only whole parts get a final name, so an upload never takes half of one.


def group_shards(source, names, part_gib):
    groups, group, size = [], [], 0
    for name in sorted(names):
        group.append(name)
        size += (source/name).stat().st_size
        if size >= part_gib*2**30:
            groups.append(group); group, size = [], 0
    if group:
        groups.append(group)
    return {f'shards-{i:03}.tar.zst': names for i, names in enumerate(groups)}


def write_parts(source, layout, output, workers):
    for ordinal, (name, names) in enumerate(layout.items(), 1):
        if not (output/name).exists():  # Rerun to resume after an interruption.
            tar(source, names, output/name, workers)
        print(json.dumps({'part': name, 'done': ordinal, 'total': len(layout)}), flush=True)


def write_ground(bundle, output, workers):
    """The bundle's ground-distance tables as one part, named after its tables; ground.json lists them, so a rebuilt
    bundle with the same tables reuses the part, also once it is uploaded and deleted here. None without tables."""
    tables = ground_tables(bundle)
    if not tables:
        return None
    name, listing = f'ground-{part_id(tables)[:12]}.tar.zst', output/'ground.json'
    if not listing.exists() or json.loads(listing.read_text(encoding='utf-8')) != {'part': name, 'tables': tables}:
        tar(bundle, tables, output/name, workers, GROUND_LEVEL)
        listing.write_text(json.dumps({'part': name, 'tables': tables}), encoding='utf-8', newline='\n')
    return name


def pack_shards(args):
    """Shard parts only, from a list of file names in training-data/; shards.json maps part -> shards."""
    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    names = Path(args.list).read_text(encoding='utf-8').split()
    layout_path = output/'shards.json'
    if layout_path.exists():
        layout = json.loads(layout_path.read_text(encoding='utf-8'))
        if sorted(n for group in layout.values() for n in group) != sorted(names):
            raise SystemExit(f'{layout_path} was packed from a different list')
    else:
        missing = [name for name in names if not (source/name).is_file()]
        if missing:
            raise SystemExit(f'{len(missing)} shards missing from {source}, e.g. {missing[:3]}')
        layout = group_shards(source, names, args.part_gib)
        layout_path.write_text(json.dumps(layout), encoding='utf-8', newline='\n')
    write_parts(source, layout, output, args.workers)


def pack(args):
    bundle = Path(args.bundle).resolve()
    source = shard_source(bundle)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest, *_ = parts(bundle, 1)
    doc = json.loads((bundle/'data/dataset.json').read_text(encoding='utf-8'))
    wanted = {e['path'] for e in doc['entries'] if 'offloaded' not in e}
    # Shards the offloader already stored stay in its parts: listed by their full rclone path.
    stored = sorted({e['offloaded'] for e in doc['entries'] if 'offloaded' in e})
    layout_path = output/'shards.json'
    if layout_path.exists():
        # Parts from pack-shards, possibly already uploaded and deleted here: they must hold every shard the
        # bundle names, and only bundle.tar.zst is written.
        layout = json.loads(layout_path.read_text(encoding='utf-8'))
        missing = wanted-{n for group in layout.values() for n in group}
        if missing:
            raise SystemExit(f'{len(missing)} bundle shards are in no part of {output}, e.g. {sorted(missing)[:3]}')
    else:
        layout = group_shards(source, wanted, args.part_gib)
        layout_path.write_text(json.dumps(layout), encoding='utf-8', newline='\n')
        write_parts(source, layout, output, args.workers)
    if not (output/'bundle.tar.zst').exists():
        tar(bundle, manifest, output/'bundle.tar.zst', args.workers)
    ground = write_ground(bundle, output, args.workers)
    names = ['bundle.tar.zst', *([ground] if ground else []), *layout, *stored]
    (output/'parts.txt').write_text(''.join(name+'\n' for name in names), encoding='utf-8', newline='\n')


def remote_section(rclone, name):
    """Only the named remote's section of the local rclone config: other remotes' tokens stay here."""
    path = Path(subprocess.run([str(rclone), 'config', 'file'], capture_output=True, text=True,
                               check=True).stdout.strip().splitlines()[-1])
    section, keep = [], False
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('['):
            keep = line.strip() == f'[{name}]'
        if keep:
            section.append(line)
    if not section:
        raise SystemExit(f'No [{name}] remote in {path}')
    return '\n'.join(section)+'\n'


def pull(args):
    ssh = ['ssh', '-i', str(Path(args.identity).expanduser()), '-p', str(args.port), '-o', 'BatchMode=yes',
           '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30', args.host]
    remote_name, _, folder = args.source.partition(':')
    names = subprocess.run([str(args.rclone), 'lsf', '--files-only', args.source], capture_output=True, text=True,
                           check=True).stdout.split()
    tars = [name for name in names if name.endswith('.tar.zst')]
    expected = subprocess.run([str(args.rclone), 'cat', args.source.rstrip('/')+'/parts.txt'], capture_output=True,
                              text=True, check=True).stdout.split()
    stored = [name for name in expected if ':' in name]  # shard_offload.py's parts, in their own folder
    if sorted(tars) != sorted(set(expected)-set(stored)):
        raise SystemExit(f'{args.source} lacks parts: {sorted(set(expected)-set(stored)-set(tars))}')
    if any(name.partition(':')[0] != remote_name for name in stored):
        raise SystemExit('Every part must be on the remote '+remote_name)
    remote = shlex.quote(args.remote)
    url = f'https://downloads.rclone.org/{RCLONE_VERSION}/rclone-{RCLONE_VERSION}-linux-amd64.zip'
    install = (f'set -euo pipefail; mkdir -p .rclone && chmod 700 .rclone; '
               f'if [ ! -x .rclone/rclone ]; then cd .rclone; '
               f'curl -fsSLO {url} && curl -fsSL https://downloads.rclone.org/{RCLONE_VERSION}/SHA256SUMS -o SUMS; '
               f'grep " rclone-{RCLONE_VERSION}-linux-amd64.zip$" SUMS | sha256sum -c -; '
               f'python3 -m zipfile -e rclone-{RCLONE_VERSION}-linux-amd64.zip x; '
               f'mv x/*/rclone rclone && chmod 700 rclone && rm -rf x SUMS *.zip; cd ..; fi; '
               f'command -v zstd >/dev/null || {{ apt-get install -y -qq zstd || {{ apt-get update -qq && apt-get install -y -qq zstd; }}; }} >/dev/null; '
               f'umask 077; cat > .rclone/rclone.conf')
    result = subprocess.run(ssh+[install], input=remote_section(args.rclone, remote_name).encode())
    if result.returncode:
        raise SystemExit('Installing rclone on the instance failed')
    source = shlex.quote(args.source.rstrip('/'))
    def fetch(name):
        target = '.' if name == 'bundle.tar.zst' or name.startswith('ground-') else 'data'
        done = shlex.quote('.pull-done/'+name.rpartition('/')[2])
        origin = shlex.quote(name) if ':' in name else f'{source}/{shlex.quote(name)}'
        return (f'[ -e {done} ] || {{ "$HOME/.rclone/rclone" --config "$HOME/.rclone/rclone.conf" cat {origin} '
                f'| zstd -dc | tar --no-same-owner -xf - -C {target} && touch {done}; }}')
    rest = ' '.join(shlex.quote(fetch(name)) for name in sorted(tars)+stored if name != 'bundle.tar.zst')
    script = (f'set -euo pipefail; mkdir -p {remote}/data {remote}/.pull-done; cd {remote}; {fetch("bundle.tar.zst")}; '
              f'printf "%s\\0" {rest} | xargs -0 -P {args.streams} -I{{}} bash -o pipefail -c {{}}; '
              f'chmod +x *.sh; echo "parts done: $(ls .pull-done | wc -l)"')
    try:
        # Scripts go over stdin: as an ssh argument from Windows, command-line quoting broke them (5 Dec 2026).
        result = subprocess.run(ssh+['bash -s'], input=script.encode())
    finally:
        # The bucket key never stays on a rented machine, also when the pull fails.
        subprocess.run(ssh+['rm -f .rclone/rclone.conf'])
    if result.returncode:
        raise SystemExit('Pull failed; rerun to resume')
    # Hash the shards on the instance against its own manifest. Copying the ~0.5 GB manifest home first
    # took hours on a host with ~270 KB/s egress (20 Nov 2026) and checked against the same file anyway.
    check = ('import glob, json, subprocess, sys; d = json.load(open("data/dataset.json")); '
             'have, want = len(glob.glob("replay-runtime/ground-distance/*.gd")), json.load(open("bundle.json")).get("ground_tables", 0); '
             'have >= want or sys.exit(f"{have} of {want} ground-distance tables"); '
             'lines = "".join(e["archive_sha256"]+"  "+e["path"]+"\\n" for e in d["entries"]); '
             'sys.exit(subprocess.run(["sha256sum", "-c", "--quiet", "-"], input=lines.encode(), cwd="data").returncode '
             'or print(json.dumps({"verified": len(d["entries"])})))')
    if subprocess.run(ssh+[f'cd {remote} && python3 -'], input=check.encode()).returncode:
        raise SystemExit('Shard verification failed on the instance')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    packer = commands.add_parser('pack')
    packer.add_argument('--bundle', required=True)
    packer.add_argument('--output', required=True)
    packer.add_argument('--part-gib', type=float, default=4.0)
    packer.add_argument('--workers', type=int, default=os.cpu_count()//2, help='zstd threads')
    shard_packer = commands.add_parser('pack-shards')
    shard_packer.add_argument('--list', required=True, help='Shard file names, one per line')
    shard_packer.add_argument('--source', type=Path, default=TRAINING_DATA)
    shard_packer.add_argument('--output', required=True)
    shard_packer.add_argument('--part-gib', type=float, default=4.0)
    shard_packer.add_argument('--workers', type=int, default=os.cpu_count()//2, help='zstd threads')
    puller = commands.add_parser('pull')
    puller.add_argument('--source', required=True, help='rclone path of the parts, e.g. r2:training-data')
    puller.add_argument('--rclone', type=Path, default=RCLONE, help='The verified local rclone.exe')
    puller.add_argument('--host', required=True, help='user@address')
    puller.add_argument('--port', type=int, required=True)
    puller.add_argument('--identity', required=True)
    puller.add_argument('--remote', default='bundle', help='Directory on the instance, relative to the login directory')
    puller.add_argument('--streams', type=int, default=8)
    args = parser.parse_args()
    disable_power_throttling()
    {'pack': pack, 'pack-shards': pack_shards, 'pull': pull}[args.command](args)


if __name__ == '__main__':
    main()
