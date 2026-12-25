"""Convert Generals Online's GENR12 replays (its client rewritten and released from 6 Dec 2026) into training shards.

Every release changed the simulation, so each plays only on its own engine: the public client source at that tag
(github.com/community-outpost/genonline-client) with our exporter merged in (GameClient branch ai-genonline and its
ports to the older tags). Engines and their data packs live in replay-runtime/genonline-12/<tag>/. The retail and base
game data come from the main engine's pinned folder, the settings and logs of each worker from its own profile.

The site's games reach the catalogue through the main converter's scan, which parks these releases
(replay_conversion.PARKED_RELEASES); `inventory` queues them here. Stop the main converter first: both write the queue.

    python scripts/genonline_conversion.py inventory
    python scripts/genonline_conversion.py run --release 366BD4F4 --workers 12
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import export_players
import replay_conversion as rc
import retail_conversion as side_converter

RUNTIME = rc.ROOT/'replay-runtime/genonline-12'
COMMUNITY_PATCH = 'community_patch@1.0.1.gpk'
# Replay release (exe CRC) -> the client tag that recorded it, its INI CRC and our engine for it.
RELEASES = json.loads((RUNTIME/'releases.json').read_text(encoding='utf-8')) if (RUNTIME/'releases.json').exists() else {}


def engine_path(release):
    return RUNTIME/RELEASES[release]['tag']/'genonline_zerohour.exe'


def packs(release):
    """The data packs this release mounted, first listed wins."""
    folder = engine_path(release).parent/'data'
    return [folder/('genonline_zerohour@%s.gpk' % RELEASES[release]['tag'].lstrip('v')), folder/COMMUNITY_PATCH]


def write_settings(release, profile):
    """The client reads its game folders and data packs from its profile (its GENERALS_AI_USER_DATA/genonline)."""
    game = rc.ROOT/'replay-runtime/game'
    path = profile/'genonline/settings.client.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'schema_version': 1, 'send_crash_reports': False, 'data': {
        'game_folders': {'zerohour': str(game)+'\\', 'generals': str(game/'ZH_Generals')+'\\'},
        'include': [str(p) for p in packs(release)]}}), encoding='utf-8')


def stage(header, profile):
    write_settings(header['exe_crc'], profile)
    rc.stage_maps(header, profile)


def side(release):
    backend = dict(name='genonline-12', engine=engine_path(release), ticks_per_second=60, quiet_capture='scheduled',
                   native_ini_crc=RELEASES[release]['ini_crc'], logic=False, stage_maps=stage, releases=(release,))
    return dict(backend=backend, settings=side_converter.SETTINGS, work='genonline-workers/'+RELEASES[release]['tag'])


def contract(release):
    from event_store import feature_identity
    from generals_policy import NeuralPolicy
    from replay_training import file_sha256
    entry, engine = RELEASES[release], engine_path(release)
    if file_sha256(engine) != entry['engine_sha256']:
        raise ValueError('Generals Online engine changed: '+entry['tag'])
    rules = {p.relative_to(rc.ROOT).as_posix(): file_sha256(p) for p in packs(release)}
    if sorted(rules.values()) != sorted(entry['packs_sha256']):
        raise ValueError('Generals Online data packs changed: '+entry['tag'])
    catalog = side_converter.DEPLOYMENT_CATALOG
    if json.loads(catalog.read_text(encoding='utf-8')).get('engine_exe_sha256') != rc.ENGINE_SHA:
        raise ValueError('Deployment catalogue is not the pinned Generals Online engine')
    config = json.loads(rc.POLICY.read_text(encoding='utf-8'))
    identity = dict(backend='genonline-12', release=release, engine_sha256=entry['engine_sha256'],
                    engine_path=engine.relative_to(rc.ROOT).as_posix(),
                    feature_key=feature_identity(NeuralPolicy(config, parameters=False)),
                    policy_sha256=file_sha256(rc.POLICY), deployment_catalog_sha256=file_sha256(catalog),
                    rules=rules, storage='binary', interval_ms=100, quiet_capture='scheduled', ticks_per_second=60,
                    min_player_rating=export_players.MIN_RATING, min_player_estimate=export_players.MIN_ESTIMATE)
    identity['pipeline'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity['source_pins'] = {name: file_sha256(Path(__file__).with_name(name))
                               for name in rc.source_closure('genonline_conversion.py')}
    return identity


def inventory(db, release, identity):
    """Queue this release's collected games that have a qualifying player, with the main converter's splits."""
    from replay_bootstrap import partition
    from replay_catalog import open_failures
    roles = {}
    for key, split in db.execute('SELECT match_key,split FROM replay_assignment'):
        if split == 'test' or (split == 'validation' and roles.get(key) != 'test'):
            roles[key] = split
    for row in json.loads((rc.ROOT/'replays/test-reserve.json').read_text()).get('matches', []):
        roles[row['match_key']] = 'test'
    archive, failed = (rc.ROOT/'replays').resolve(), open_failures(db)
    converted = rc.converted_exports(db, identity)  # A new pin starts a new pipeline: its queue holds only what has no shard yet.
    known = {sha for (sha,) in db.execute('SELECT replay_sha256 FROM conversion_job WHERE pipeline=?', (identity['pipeline'],))}
    rows = [r for r in db.execute("SELECT match_key,raw_path,raw_sha256,listing_json FROM replay WHERE raw_status='downloaded' "
                                  "AND raw_sha256 IS NOT NULL AND raw_path LIKE ?", ('%'+release+'%',))
            if Path(r['raw_path']).parent.name == release and r['raw_sha256'] not in known]
    qualify = export_players.qualifying({r['match_key']: r['listing_json'] for r in rows})
    counts = {}
    for row in rows:
        key, sha = row['match_key'], row['raw_sha256']
        split = roles.get(key, partition(key))
        if split == 'test':
            status, message = 'heldout', 'Protected test recording'
        elif not qualify[key][1]:
            status, message = 'excluded', export_players.NONE_QUALIFY
        elif sha in converted:
            status, message = 'done', 'Existing shard: '+converted[sha]
        elif sha in failed:
            status, message = 'rejected', 'Known %s failure: %s' % failed[sha]
        else:
            status, message = 'pending', None
        counts[status] = counts.get(status, 0)+db.execute('''INSERT OR IGNORE INTO conversion_job
            (pipeline,replay_sha256,match_key,source_path,split,priority,status,stage,message,updated)
            VALUES(?,?,?,?,?,?,?,?,?,?)''', (identity['pipeline'], sha, key, str(rc.resolve_recording(row['raw_path'], archive)),
            split, 0, status, 'prepared' if status == 'done' else 'queued', message, time.time())).rowcount
    rc.settle_converted(db, identity['pipeline'], converted)
    db.commit()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('inventory', 'run'))
    parser.add_argument('--release', choices=sorted(RELEASES), help='Default: every release, newest first')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    from replay_converter import is_running
    if is_running():
        raise SystemExit('Stop the replay converter first: both write the conversion queue')
    db = rc.connect()
    try:  # Otherwise only the main converter's hourly scan takes new downloads into the catalogue.
        print('New or changed downloads:', rc.refresh_collection(db), flush=True)
    finally:
        db.close()
    for release in [args.release] if args.release else sorted(RELEASES, key=lambda r: RELEASES[r]['tag'], reverse=True):
        identity = contract(release)
        db = rc.connect()
        try:
            print(release, json.dumps(inventory(db, release, identity)), flush=True)
        finally:
            db.close()
        if args.command == 'run':
            print(release, 'finished', side_converter.run(identity, args.workers, args.limit, side(release)), flush=True)


if __name__ == '__main__':
    main()
