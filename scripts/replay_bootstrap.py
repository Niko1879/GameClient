"""Whole-match identity, native export proofs and historical data packages."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from harvest_china_replays import Client, atomic_write
from replay_revision_survey import classify
from replay_training import audit, file_sha256, require
from replay_storage import manifest_path, verify_storage

KIND = 'generals_bootstrap_dataset'


def save(path, value):
    atomic_write(Path(path), (json.dumps(value, indent=2, allow_nan=False)+'\n').encode('utf-8'))


def match_key(header, metadata=None, replay_path=None):
    metadata = metadata or {}
    number = metadata.get('match_id')
    if number is None and replay_path:
        found = re.fullmatch(r'match_(\d+)(?:_.*)?', Path(replay_path).stem)
        number = int(found[1]) if found else None
    if number is not None:
        return 'pgo:'+str(int(number))
    # Recording-local timestamps and player slot are deliberately absent.
    options = dict(x.split('=', 1) for x in header['game_options'].split(';') if '=' in x)
    identity = [header['exe_crc'], header['ini_crc'], header['map_crc'], options.get('SD'),
                options.get('SC'), header['players']]
    require(options.get('SD') is not None, 'No match ID or deterministic seed for whole-match splitting')
    return 'game:'+hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def partition(key, fraction=.2):
    require(0 < fraction < 1, 'Validation fraction must be between zero and one')
    bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')/2**64
    return 'validation' if bucket < fraction else 'train'


def verify_entry(entry, *, deep=True):
    trajectory = Path(entry['trajectory'])
    require(file_sha256(trajectory) == entry['sha256'], 'Dataset trajectory changed')
    manifest = json.loads(manifest_path(trajectory).read_text(encoding='utf-8'))
    require(manifest['trajectory_sha256'] == entry['sha256'], 'Dataset entry differs from export manifest')
    require(manifest['replay_sha256'] == entry['replay_sha256'], 'Dataset replay identity differs from manifest')
    source = Path(manifest['replay'])
    require(source.is_file() and file_sha256(source) == entry['replay_sha256'], 'Dataset source replay changed/missing')
    if manifest.get('live_capture'):
        # Written live by the engine that recorded the replay (replay_training.adopt_live): a LIVE_ENGINES build,
        # whose observations and exports equal the pinned engine's.
        from replay_conversion import ENGINE_SHA  # the pinned engine itself, or a build of it
        require(manifest['audit'].get('live_capture') is True and manifest['engine_sha256'] in {ENGINE_SHA, *LIVE_ENGINES},
                'Live export from an engine not qualified as a build of the pinned engine')
    else:
        native = manifest['native_validation']
        status = classify(native, manifest['replay_header'], manifest['replay_stream'], 0)
        require(status == 'passed' or (status == 'crc_diverged'
                                       and manifest['audit'].get('verified_through_frame') is not None),
                'Dataset lacks full native compatibility evidence')
        require(native['ticks_per_second'] == entry['ticks_per_second'], 'Dataset tick rate differs from native evidence')
    require(manifest['engine_sha256'] == entry['engine_sha256'], 'Dataset backend identity differs')
    require(manifest['command_reconciliation']['all_controlled_commands_captured'], 'Commands were lost during export')
    if deep:
        from replay_metadata import (AuditedReplayMetadata, implementation_identity,
            provenance_identity, find_receipt, make_receipt, cache_receipt)
        implementation = implementation_identity()
        provenance = provenance_identity(manifest)
        refreshed = None
        if find_receipt(entry['sha256'], manifest, implementation=implementation) is None:
            verify_storage(trajectory, manifest)
            metadata, captured = AuditedReplayMetadata(), Counter()
            summary = audit(trajectory, command_counter=captured, record_consumer=metadata)
            from audit_replay_commands import reconcile
            reconciliation = reconcile(source, trajectory, audit_summary=summary, captured_commands=captured)
            refreshed = make_receipt(entry['sha256'], manifest, summary, metadata.document(),
                reconciliation=reconciliation, implementation=implementation)
        require(file_sha256(trajectory) == entry['sha256'], 'Dataset trajectory changed during verification')
        require(file_sha256(source) == entry['replay_sha256'], 'Dataset source replay changed during verification')
        current = json.loads(manifest_path(trajectory).read_text(encoding='utf-8'))
        require(provenance_identity(current) == provenance, 'Dataset provenance changed during verification')
        require(implementation_identity() == implementation, 'Audit implementation changed during verification')
        if refreshed is not None:
            cache_receipt(refreshed)
    return manifest


def check_live_rules(metadata, deployment):
    """Check the gameplay rules of a local engine chosen for inference."""
    require(metadata['engine_ini_crc'] == deployment['engine_ini_crc'], 'Live INI differs from declared deployment')
    require(metadata['ticks_per_second'] == deployment['ticks_per_second'], 'Live rate differs from declared deployment')


# Live-play builds of a pinned engine: {build sha256: pinned engine sha256}. Each sends the pinned engine's
# observations (checked equal over whole games: play_vs_hard_ai --observation-format both) with the same game logic
# (its replays export on the pinned engine with every recorded CRC check passing).
LIVE_ENGINES = {
    # 7 Dec 2026, binary live observations (TrainingObservationBinary) + builder counts: 2 games vs Advanced AI,
    # 19,316 + 31,244 observations equal; both replays exported on the pinned engine, CRCs passing.
    '2775ee043bfe65fa36200a04c7b45b19b4813dd1da06959e387f6927b674731b':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 9 Dec 2026, + reset's observe 'controlled' (the AI's observation not captured): a 15-min game vs Advanced AI in
    # 'both' mode, 21,682 observations equal; a 10-min game identical to 2775ee04's (summary, replay body), its
    # replay exported (799 rows) and critic-played on the pinned engine. Engine CPU 19.0 -> 13.0 s.
    '3e39eea4b36d850685631f3391ebf35d9d7767ad24b2b40f431ea6929a6de9de':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 9 Dec 2026, + reset's export (TrainingExporterBeginLive): the replay export written live, with its own
    # observation memory. play_vs_hard_ai --check-live-export, 30 games vs Advanced AI (24 to 25 min, 20 decided,
    # China AIs exported too, 2 ending a frame before a cadence frame): every live export equal to the pinned
    # engine's playback export, record by record (29,949 rows); without export the engine is the one above.
    'a3fa3a3aef1793659cf679b10ba701b92e90b4921649c4a1cb2726582c920af7':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 10 Dec 2026, + live exports as contexts (the critic's export live too: reset's critic_export) and an
    # uncompressed live observation stream. --check-live-export --critic-snapshots, 6 + 24 games vs Advanced AI (20
    # decided): both live exports equal their playback exports (29,896 rows, 5,110 critic snapshots of the 24).
    # + raw observation bytes after each state line (no base64): this build, 3 `both` parity games (46,742 equal)
    # and 6 + 24 checked games, rows and critic equal to playback (29,874 rows, 5,106 snapshots).
    '2b675abda0d9dea9e63f0f148ea8e106058aafb047adbfeb9353657e2819a9ef':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 11 Dec 2026, + step's end_episode (the dozer curriculum's early end): 8 games vs Advanced AI, 3 ended 'hunted' at
    # 3.3-5.5 min, every live export (rows, critic) equal to its playback (--check-live-export).
    '0605622fcf0a80e16da22f331b02dcf0657da2c1da618445b55ab2510edb4312':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 11 Dec 2026, + step's end_episode (the RL dozer curriculum's early end: the frame limit moves to the step's end,
    # so the episode closes as a truncation). + reset's critic_interval_ms (the live critic export's snapshot interval). Evidence (11 Dec, RL
    # ai6 c0): 529 of 530 games' live exports (rows and 2 s critic snapshots, hunted early ends, vetoed orders) equal
    # their playback; the other differed only in the footer's observed_sighting_removals counter, every record equal
    # (likely a sighting retired on the playback's extra frame past a truncated end; its bins were pruned).
    'edfe194854161c4b208c195177699a8941cd8077a33c36de9e764c78e07c68e0':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
    # 30 Dec 2026, the RL engine (rl_engine.py): our AI on the official release v2026.12.5. Not the pinned engine's game
    # logic (its timings differ), but the same rules data, observations, actions and catalogue, so its games train the
    # same models.
    'a8b362e02cb00b8ad501087f3dde35479e459b5c1863e722224ab375214af6a9':
        '78ee58a0e14b6afbcaf23746fcca0c01d2bd6f8b292af4b9d138dad3c6dd6c07',
    # 14 Dec 2026, + the AI money curriculum (ScriptActions doGiveMoney: positive gifts times GENERALS_AI_MONEY_SCALE;
    # unset = exactly as before). Unscaled games, .cache/vs-ai/money-qual-a: 8 games vs Advanced AI (u33), every live
    # export (9,734 rows) and critic export equal to its playback on the pinned engine (--check-live-export).
    # A scaled game's replay reproduces only on this build with the same GENERALS_AI_MONEY_SCALE (game.json money_scale).
    '2bfe0807affbc8750781b6f96f6efcc773ccd216524e4758ab514a112f018314':
        '2a01799282a560d083acc6ac524e40fe2c9c2658d3cf3dae517c2a3d0e0e9105',
}


def check_live_provenance(metadata, executable_sha256, deployment):
    """Check the pinned engine (or a LIVE_ENGINES build of it) as well as its gameplay rules."""
    require(LIVE_ENGINES.get(executable_sha256, executable_sha256) == deployment['engine_sha256'],
            'Live executable differs from declared deployment')
    check_live_rules(metadata, deployment)


def data_pack(row, root, download=False):
    """The checksum-selected INI package that reproduces a historical game revision."""
    crc = row['header']['ini_crc']
    packs = sorted(root.glob(crc+'/*_'+crc+'.big'))
    if not packs and download:
        url = row['metadata'].get('advertised_data_pack_url', '')
        parsed = urlparse(url)
        require(parsed.scheme == 'https' and parsed.hostname == 'strata.gamereplays.org'
                and re.fullmatch(r'[A-Za-z0-9_]+_'+crc+r'\.big', Path(parsed.path).name),
                'No supported advertised data package for '+crc)
        blob = Client(3).request(url)
        require(blob[:4] in (b'BIGF', b'BIG4'), 'Historical data download is not a BIG archive')
        path = root/crc/Path(parsed.path).name
        atomic_write(path, blob); packs = [path]
    require(packs, 'Missing historical data package '+crc)
    return packs[0]
