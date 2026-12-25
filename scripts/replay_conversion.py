"""Durable conversion queue and one-replay export -> verified shard transaction."""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import redirect_stdout
from itertools import groupby
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
import traceback
from types import SimpleNamespace

import export_players

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'.cache/replay-converter'
CATALOG = ROOT/'replays/catalog/replay-catalog.sqlite3'
POLICY = ROOT/'replay-runtime/policy.json'
# 25 Dec 2026, profile-optimised (commit 48d48edaa): caea99b6 with EMPs and Spectre gunships followed, which cut 9% of its
# games short. All 64 cut games tried play to the end.
ENGINE = ROOT/'replay-runtime/game/engine-78ee58a0e14b6afb.exe'
ENGINE_SHA = '78ee58a0e14b6afbcaf23746fcca0c01d2bd6f8b292af4b9d138dad3c6dd6c07'
ENGINE_HAS_REPLAY_SERVER = True
# Earlier pins whose shards this engine reproduces, except the games they cut short (export_result crc_mismatch). Only
# those are exported again; training takes the rest as they are. Every entry needs that evidence in
# notes/replay_converter.md. caea99b6: 300 whole games, every field equal but for SCIENCE_MOAB among USA's purchasable
# sciences (cleared as rows are read, generals_policy.drop_unbuyable) and GLA Supply Stashes among the units that can
# attack (never ordered to).
SAME_OUTPUT_ENGINES = ('caea99b6532b39acc8a275e8f1c17e29d8d4174ff3c8ed0461a01896fc1e7270',)
DATA = ROOT/'training-data'
RAW = ROOT/'replays/vanilla-china'
RULES = ROOT/'replay-runtime/revision-data'
ACTIVE = ('running', 'exported', 'preparing')
# Releases whose replays need a historical engine build (a revision adapter) this
# pipeline lacks. They stay collected but are excluded from conversion, so they
# are not recorded as replay failures. Remove an entry to queue them again.
GENR12 = 'Parked for scripts/genonline_conversion.py: this Generals Online release plays only on its own engine'
PARKED_RELEASES = {
    'BA34EFFE': GENR12,  # client v2026.12.2 (6 Dec 2026)
    '7165B2A5': GENR12,  # client v2026.12.3 (12 Dec 2026)
    '81B83699': GENR12,  # client v2026.12.4 (15 Dec 2026)
    '366BD4F4': GENR12,  # client v2026.12.5 (16 Dec 2026)
}
# Releases recorded before a simulation fix play back with that release's logic
# (engine -replayLogic, GeneralsMD/.../Common/ReplayLogic.h). Part of the pipeline identity.
REPLAY_LOGIC = {
    '3DF43954': '081326',  # 081326_QFE3, commit c929fa068; 6/6 test replays matched every CRC
    # 062026 on the retail INI (FEAAE3F3 pack in revision-data); folded in from the retired side
    # converter at the v6 re-pin (12 Nov 2026). It needs a fresh engine process per replay.
    '48D67663': '062026',
}


# How one engine family plays its replays. The service converts with GENERALS_ONLINE;
# other backends (retail_conversion.py) pass their own and carry a
# different identity. logic: True picks REPLAY_LOGIC by release, False plays current logic,
# a string fixes the -replayLogic; rules_root (default RULES) holds the INI packages;
# releases lists the parked releases a side backend converts.
GENERALS_ONLINE = dict(name='generalsonline', engine=ENGINE, ticks_per_second=60, quiet_capture='scheduled',
                       native_ini_crc=None, logic=True)


def stage_maps(header, profile):
    from engine_runtime import isolation_profile
    isolation_profile(ROOT/'replay-runtime/profile', profile, maps=[header['map']])


def replay_logic(exe_crc):
    return REPLAY_LOGIC.get(str(exe_crc).upper(), 'current')


def release_exclusion(exe_crc):
    from harvest_china_replays import replay_release_exclusion
    return replay_release_exclusion(exe_crc) or PARKED_RELEASES.get(str(exe_crc).upper())


def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.part')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def connect(path=CATALOG):
    from replay_catalog import connect as catalog_connect
    db=catalog_connect(path)
    db.row_factory=__import__('sqlite3').Row
    db.executescript('''
        CREATE TABLE IF NOT EXISTS conversion_job (
            pipeline TEXT NOT NULL, replay_sha256 TEXT NOT NULL,
            match_key TEXT NOT NULL, source_path TEXT NOT NULL, split TEXT NOT NULL,
            priority INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0, stage TEXT NOT NULL DEFAULT 'queued',
            owner TEXT, retry_after REAL NOT NULL DEFAULT 0,
            message TEXT, updated REAL NOT NULL,
            PRIMARY KEY(pipeline,replay_sha256));
        CREATE INDEX IF NOT EXISTS conversion_pending
            ON conversion_job(pipeline,status,priority,retry_after);
        CREATE INDEX IF NOT EXISTS conversion_claim
            ON conversion_job(pipeline,status,(CASE WHEN stage!='queued' THEN 0 ELSE 1 END),priority);
    ''')
    return db


def source_closure(entry='replay_converter.py'):
    """Every local module the converter can import, including function-local imports."""
    directory, seen, pending = Path(__file__).parent, set(), [entry]
    while pending:
        name = pending.pop()
        if name in seen or not (directory/name).is_file():
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((directory/name).read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                pending.extend(alias.name.split('.')[0]+'.py' for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                pending.append(node.module.split('.')[0]+'.py')
    return sorted(seen)


def accepted_engines(engine_sha):
    """The engines whose shards count as this one's, itself first (SAME_OUTPUT_ENGINES belong to the pinned engine)."""
    return (engine_sha,*(SAME_OUTPUT_ENGINES if engine_sha==ENGINE_SHA else ()))


def runtime_deployment(catalog):
    """The live engine identity a checkpoint trained on these shards must play against."""
    return {'engine_sha256': catalog['engine_exe_sha256'], 'engine_ini_crc': catalog['engine_ini_crc'],
            'ticks_per_second': catalog['ticks_per_second']}


def contract():
    from event_store import feature_identity
    from generals_policy import NeuralPolicy
    from replay_training import file_sha256
    if file_sha256(ENGINE)!=ENGINE_SHA:
        raise ValueError('Direct-capture executable changed')
    config=json.loads(POLICY.read_text(encoding='utf-8'))
    rules={p.relative_to(ROOT).as_posix():file_sha256(p) for p in RULES.glob('*/*.big')}
    if not rules:raise ValueError('No installed replay rule packages')
    # Resource controls are intentionally absent: resizing does not change data.
    identity=dict(engine_sha256=ENGINE_SHA,feature_key=feature_identity(NeuralPolicy(config,parameters=False)),
                  policy_sha256=file_sha256(POLICY),rules=rules,storage='binary',interval_ms=100,
                  quiet_capture='scheduled',replay_logic=REPLAY_LOGIC,min_player_rating=export_players.MIN_RATING,
                  min_player_estimate=export_players.MIN_ESTIMATE)
    identity['pipeline']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    # Editing learner, evaluation or tooling sources never interrupts conversion.
    identity['source_pins']={name:file_sha256(Path(__file__).with_name(name)) for name in source_closure()}
    return identity


def source_guard(identity):
    from replay_training import file_sha256
    for name,sha in identity['source_pins'].items():
        if file_sha256(Path(__file__).with_name(name))!=sha:
            raise ValueError('Converter source changed; stop and restart: '+name)
    engine=ROOT/identity.get('engine_path',ENGINE.relative_to(ROOT).as_posix())
    if file_sha256(POLICY)!=identity['policy_sha256'] or file_sha256(engine)!=identity['engine_sha256']:
        raise ValueError('Converter policy/native inputs changed; stop and restart')
    for name,sha in identity['rules'].items():
        if file_sha256(ROOT/name)!=sha:raise ValueError('Replay rules changed: '+name)


def verified_catalog(metadata,executable,expected_sha):
    from replay_training import file_sha256
    actual=file_sha256(executable)
    if actual!=expected_sha:raise ValueError('Native executable changed during handshake')
    if metadata.get('event')!='ready' or metadata.get('protocol_version')!=1 or metadata.get('ticks_per_second')!=60:
        raise ValueError('Unexpected native handshake protocol/rate')
    # The native protocol exposes CRCs, not its own SHA-256. Bind the catalogue
    # to the executable we actually launched and independently hashed.
    return dict(metadata,engine_exe_sha256=actual)


def recover(db,pipeline):
    placeholders=','.join('?' for _ in ACTIVE)
    changed=db.execute(f'''UPDATE conversion_job SET status='pending',owner=NULL,
        message='Recovered interrupted conversion',updated=?
        WHERE pipeline=? AND status IN ({placeholders})''',(time.time(),pipeline,*ACTIVE)).rowcount
    db.commit();return changed


# Crawler archives and the prefix that makes their file paths relative to RAW (13 Nov 2026: China Tank and
# Nuke matches without a vanilla China player are crawled into replays/china-generals; their match IDs never
# overlap the vanilla archive's, which already holds every match with a vanilla China player).
# 29 Nov 2026: replays/strata-1500 holds API-listed 1500+ matches the crawler never collected (mostly Infantry
# General games without vanilla China), fetched by match ID with scripts/strata_fetch.py; IDs never overlap.
ARCHIVES=((RAW/'harvest.sqlite3',''),(RAW.parent/'china-generals'/'harvest.sqlite3','../china-generals/'),
          (RAW.parent/'strata-1500'/'harvest.sqlite3','../strata-1500/'),
          # 21 Dec 2026: 1500+ USA/GLA matches without a China player (scripts/strata_fetch.py).
          (RAW.parent/'strata-usa-gla'/'harvest.sqlite3','../strata-usa-gla/'))


def refresh_collection(db,archive=None,prefix=''):
    """Import only changed crawler rows; the crawler database stays read-only.

    Compare all small (id, updated) pairs rather than assuming timestamps or
    match IDs arrive monotonically. Old failed downloads can be repaired later.
    Without `archive`, every crawler archive in ARCHIVES (an absent optional one is skipped).
    """
    if archive is None:
        return sum(refresh_collection(db,path,path_prefix) for path,path_prefix in ARCHIVES
                   if not path_prefix or Path(path).exists())
    db.execute('''CREATE TABLE IF NOT EXISTS replay (
        match_key TEXT PRIMARY KEY,match_id INTEGER NOT NULL,raw_status TEXT NOT NULL,
        raw_path TEXT,raw_sha256 TEXT,raw_error TEXT,raw_updated TEXT,
        listing_json TEXT NOT NULL,synced_utc TEXT NOT NULL)''')
    archive=Path(archive)
    if not archive.exists():raise ValueError('Crawler collection database is missing: '+str(archive))
    known=dict(db.execute('SELECT match_id,raw_updated FROM replay'))
    source=sqlite3.connect(f'file:{archive.resolve().as_posix()}?mode=ro',uri=True)
    try:
        changed=[key for key,stamp in source.execute('SELECT id,updated FROM matches')
                 if key not in known or known[key]!=(str(stamp) if stamp is not None else None)]
        for offset in range(0,len(changed),500):
            ids=changed[offset:offset+500]
            rows=source.execute('SELECT id,candidate,status,target,sha256,error,updated FROM matches WHERE id IN ('+','.join('?' for _ in ids)+')',ids)
            db.executemany('''INSERT INTO replay VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(match_key) DO UPDATE SET match_id=excluded.match_id,
                raw_status=excluded.raw_status,raw_path=excluded.raw_path,raw_sha256=excluded.raw_sha256,
                raw_error=excluded.raw_error,raw_updated=excluded.raw_updated,
                listing_json=excluded.listing_json,synced_utc=excluded.synced_utc''',
                [(f'pgo:{key}',key,status,prefix+path if path else path,sha,error,str(stamp) if stamp is not None else None,
                  candidate,str(time.time())) for key,candidate,status,path,sha,error,stamp in rows])
            db.commit()
        return len(changed)
    finally:source.close()


def resolve_recording(text,archive_root):
    relative=Path(text or '')
    source=(relative if relative.is_absolute() else RAW/relative).resolve()
    if not source.is_relative_to(archive_root):raise ValueError('Raw replay path escapes the replay archive')
    return source


def converted_exports(db,identity):
    """{raw replay hash: shard path} of the games that need no export: a shard with this feature key from this engine or
    an earlier pin of it. The pipeline is no guide: it changes with every new pin and policy file."""
    from replay_catalog import refresh_availability
    # Disk is the truth for exports: a deleted or moved shard no longer counts as converted, unless
    # shard_offload.py verified it into object storage before deleting it (offloaded_shard).
    refresh_availability(db)
    # Training selects shards by export engine too, so only this engine's count, and those of its earlier pins that it
    # would not improve on: a game they cut short stays queued until this engine has exported it.
    converted={}
    for engine in reversed(accepted_engines(identity['engine_sha256'])):
        if engine!=identity['engine_sha256']:
            short={r[0] for r in db.execute("SELECT replay_sha256 FROM export_result WHERE status='exported' AND crc_mismatch=1 AND engine_sha256=?",(engine,))}
        else:short=()
        converted.update((sha,path) for sha,path in db.execute('''SELECT replay_sha256,storage_path FROM prepared_shard
            WHERE (available=1 OR archive_sha256 IN (SELECT archive_sha256 FROM offloaded_shard))
            AND feature_key=? AND engine_sha256=? AND replay_sha256 IS NOT NULL''',(identity['feature_key'],engine)) if sha not in short)
    return converted


def settle_converted(db,pipeline,converted):
    """Mark a side exporter's queued games done when their shard exists after all; returns how many."""
    ready=[(sha,) for (sha,) in db.execute("SELECT replay_sha256 FROM conversion_job WHERE pipeline=? AND status='pending'",(pipeline,)) if sha in converted]
    db.executemany("UPDATE conversion_job SET status='done',stage='prepared',message=?,updated=? WHERE pipeline=? AND replay_sha256=?",
                   [('Existing shard: '+converted[sha],time.time(),pipeline,sha) for (sha,) in ready])
    return len(ready)


def inventory(db,identity,reserve=None):
    """Read the crawler catalogue, never its website or training manifests."""
    from replay_bootstrap import partition
    pipeline=identity['pipeline']
    roles={}
    for key,split in db.execute('SELECT match_key,split FROM replay_assignment'):
        if split=='test' or (split=='validation' and roles.get(key)!='test'):
            roles[key]=split
    if reserve is None:
        reserve=json.loads((ROOT/'replays/test-reserve.json').read_text())
    for row in reserve.get('matches',[]):roles[row['match_key']]='test'
    known={r[0] for r in db.execute("SELECT DISTINCT replay_sha256 FROM export_result WHERE status='exported'")}
    existing=dict(db.execute('SELECT replay_sha256,split FROM conversion_job WHERE pipeline=?',(pipeline,)))
    archive_root=(ROOT/'replays').resolve()
    from replay_catalog import open_failures
    converted=converted_exports(db,identity)
    failed=open_failures(db)
    def known_failure(sha):
        return 'Known %s failure: %s (see replay_failure; retry to re-attempt)'%failed[sha]
    sql="SELECT match_key,raw_path,raw_sha256 FROM replay WHERE raw_status='downloaded' AND raw_sha256 IS NOT NULL"
    params=[]
    if identity.get('only_match_keys'):
        sql+=' AND match_key IN ('+','.join('?' for _ in identity['only_match_keys'])+')'
        params=identity['only_match_keys']
    rows=db.execute(sql+' ORDER BY raw_sha256,match_key',params).fetchall()
    # Players rated 1500+ or estimated at 1400+ only (export_players); listings are read for unqueued games alone.
    unseen=[r['match_key'] for r in rows if r['raw_sha256'] not in existing]
    listings={}
    for offset in range(0,len(unseen),500):
        keys=unseen[offset:offset+500]
        listings.update(db.execute('SELECT match_key,listing_json FROM replay WHERE match_key IN ('+','.join('?'*len(keys))+')',keys).fetchall())
    qualify=export_players.qualifying(listings)
    added=0
    for sha,group in groupby(rows,key=lambda r:r['raw_sha256']):
        aliases=list(group)
        splits={roles.get(r['match_key'],partition(r['match_key'])) for r in aliases}
        split='test' if 'test' in splits else 'validation' if 'validation' in splits else 'train'
        row=aliases[0]
        if sha in existing:
            if split=='test' and existing[sha]!='test':
                raise ValueError('New test-reserve alias conflicts with an existing conversion: '+row['match_key'])
            continue
        try:
            source=resolve_recording(row['raw_path'],archive_root)
            path_error=None
        except ValueError as error:
            source=RAW/'invalid-source';path_error=str(error)
        if path_error:status,message='blocked',path_error
        elif split=='test':status,message='heldout','Protected test recording'
        elif release_exclusion(source.parent.name):
            status,message='excluded',release_exclusion(source.parent.name)
        elif not qualify[row['match_key']][1]:status,message='excluded',export_players.NONE_QUALIFY
        elif sha in converted:status,message='done','Existing shard: '+converted[sha]
        elif sha in failed:status,message='rejected',known_failure(sha)
        else:status,message='pending',None
        priority=0 if sha in known else 1 if source.parent.name.upper()=='216B3EEA' else 2
        added+=db.execute('''INSERT OR IGNORE INTO conversion_job
            (pipeline,replay_sha256,match_key,source_path,split,priority,status,stage,message,updated)
            VALUES(?,?,?,?,?,?,?,?,?,?)''',(pipeline,sha,row['match_key'],str(source),split,priority,status,
            'prepared' if status=='done' else 'queued',message,time.time())).rowcount
        existing[sha]=split
    # Queued work follows the catalogue too: a deleted shard is work to do again,
    # and a replay converted or failed since it was queued is not exported again.
    reopened=0
    for sha,status,source,message in db.execute("""SELECT replay_sha256,status,source_path,message FROM conversion_job
            WHERE pipeline=? AND status IN ('done','pending','excluded')""",(pipeline,)).fetchall():
        exclusion=release_exclusion(Path(source).parent.name)
        if status=='excluded':
            if not (message or '').startswith('Parked ') or exclusion:continue
            # An unparked release returns to the queue.
            change=dict(status='pending',stage='queued',message=None)
        elif status=='pending' and exclusion:
            change=dict(status='excluded',stage='queued',message=exclusion)
        elif status=='done' and sha not in converted:
            change=dict(status='pending',stage='queued',message='Prepared shard missing');reopened+=1
        elif status=='pending' and sha in converted:
            change=dict(status='done',stage='prepared',message='Existing shard: '+converted[sha])
        elif status=='pending' and sha in failed:
            change=dict(status='rejected',stage='rejected',message=known_failure(sha))
        else:continue
        db.execute('UPDATE conversion_job SET '+','.join(k+'=?' for k in change)+',updated=? WHERE pipeline=? AND replay_sha256=?',
                   (*change.values(),time.time(),pipeline,sha))
    db.commit();return dict(added=added,reopened=reopened)


def claim(db,pipeline,owner,match_keys=None,prefer_release=None):
    db.execute('BEGIN IMMEDIATE')
    try:
        sql="SELECT * FROM conversion_job WHERE pipeline=? AND status='pending' AND retry_after<=?"
        params=[pipeline,time.time()]
        if match_keys:
            sql+=' AND match_key IN ('+','.join('?' for _ in match_keys)+')';params+=match_keys
        # conversion_claim serves this order without sorting the whole queue, which
        # would hold the write lock for ~140 ms per claim on a 60,000-job queue.
        order=" ORDER BY CASE WHEN stage!='queued' THEN 0 ELSE 1 END,priority,rowid LIMIT 1"
        row=db.execute(sql+order,params).fetchone()
        # A reused engine serves one INI package: stay on its release while it has work,
        # among the jobs of the first resumption state and priority.
        if row and prefer_release:
            same=db.execute(sql+" AND CASE WHEN stage!='queued' THEN 0 ELSE 1 END=? AND priority=? AND instr(source_path,?)>0"+order,
                [*params,0 if row['stage']!='queued' else 1,row['priority'],os.sep+prefer_release+os.sep]).fetchone()
            row=same or row
        if row:
            db.execute("UPDATE conversion_job SET status='running',owner=?,attempts=attempts+1,updated=? WHERE pipeline=? AND replay_sha256=?",(owner,time.time(),pipeline,row['replay_sha256']))
        db.commit()
        return dict(row) if row else None
    except BaseException:db.rollback();raise


def update(db,pipeline,sha,**changes):
    changes['updated']=time.time()
    db.execute('UPDATE conversion_job SET '+','.join(k+'=?' for k in changes)+' WHERE pipeline=? AND replay_sha256=?',(*changes.values(),pipeline,sha))
    db.commit()


def counts(db,pipeline,match_keys=None):
    sql='SELECT status,count(*) FROM conversion_job WHERE pipeline=?';params=[pipeline]
    if match_keys:
        sql+=' AND match_key IN ('+','.join('?' for _ in match_keys)+')';params+=match_keys
    return dict(db.execute(sql+' GROUP BY status',params))


def due(db,pipeline,match_keys=None):
    sql="SELECT 1 FROM conversion_job WHERE pipeline=? AND status='pending' AND retry_after<=?"
    params=[pipeline,time.time()]
    if match_keys:
        sql+=' AND match_key IN ('+','.join('?' for _ in match_keys)+')';params+=match_keys
    return db.execute(sql+' LIMIT 1',params).fetchone() is not None


def job_directory(job,identity):
    sha=job['replay_sha256']
    if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('Invalid replay SHA-256')
    # Short on purpose: the engine names its export after the replay inside this folder with ANSI file APIs, so the
    # whole path must stay under MAX_PATH (260). The old 81-character name blocked 496 long special replays (24 Nov).
    return WORK/'jobs'/(identity['pipeline'][:8]+'-'+sha[:32])


def remove_owned(path,root=WORK):
    path=Path(path).resolve();root=Path(root).resolve()
    if path==root or not path.is_relative_to(root):raise ValueError('Unsafe converter cleanup path')
    for attempt in range(150):
        try:
            if path.exists():shutil.rmtree(path)
            return
        except OSError as error:
            if getattr(error,'winerror',None) not in (32,33) or attempt==149:raise
            time.sleep(.2)


def reusable(db,job,identity):
    from replay_catalog import reusable_prepared,document_bytes
    from event_ingest import verify_prepared
    matches=reusable_prepared(db,job['match_key'],job['replay_sha256'],identity['feature_key'],identity['engine_sha256'])
    for match in matches:
        row=db.execute('SELECT * FROM prepared_shard WHERE archive_sha256=?',(match['archive_sha256'],)).fetchone()
        profile=db.execute('SELECT document_sha256 FROM prepared_profile WHERE profile_id=?',(row['profile_id'],)).fetchone()
        doc=json.loads(document_bytes(db,profile[0]))
        entry=json.loads(document_bytes(db,row['entry_document_sha256']))
        path=Path(match['path']).resolve()
        if path.parent!=DATA.resolve():raise ValueError('Existing shard is outside the flat training-data directory')
        entry.update(path=path.name,split=job['split'])
        manifest=DATA/('.conversion-'+job['replay_sha256']+'.json')
        save(manifest,dict(schema=1,kind='generals_event_dataset',complete=True,**doc,entries=[entry]))
        verify_prepared(manifest)
        return manifest
    return None


def finish_files(job,manifest,identity):
    """Shard has passed full verification and catalogue registration at this point."""
    doc=json.loads(Path(manifest).read_text())
    for entry in doc['entries']:
        sidecar=DATA/Path(entry['path']).with_suffix('.json')
        if sidecar.parent.resolve()!=DATA.resolve():raise ValueError('Invalid shard sidecar')
        sidecar.unlink(missing_ok=True)
    Path(manifest).unlink(missing_ok=True)
    remove_owned(job_directory(job,identity))


def log_tail(path,lines=60):
    try:return Path(path).read_text(encoding='utf-8',errors='replace').splitlines()[-lines:]
    except OSError:return None


def convert(job,identity,settings,runtime,profile,catalog,progress,session=None,backend=None):
    backend=backend or GENERALS_ONLINE
    from harvest_china_replays import parse_replay
    from replay_training import export,file_sha256,ExportPlaybackError
    from replay_bootstrap import data_pack,verify_entry,KIND
    from replay_storage import manifest_path
    from event_ingest import prepare_batch,verify_prepared,retire_exports
    from replay_catalog import record_export,register_prepared,import_retirement
    source_guard(identity)
    db=connect()
    try:
        # Reuse is physical, source- and feature-bound, and fully verified.
        existing=reusable(db,job,identity)
        if existing:
            finish_files(job,existing,identity)
            return dict(status='done',stage='prepared',reused=True)
        source=Path(job['source_path'])
        if file_sha256(source)!=job['replay_sha256']:raise ValueError('Original replay hash changed')
        header=parse_replay(source.read_bytes())
        # A side backend serves releases the main converter parks for it.
        exclusion=None if str(header['exe_crc']).upper() in backend.get('releases',()) else release_exclusion(header['exe_crc'])
        if exclusion:return dict(status='excluded',stage='excluded',message=exclusion)
        # A desync can't be verified: playback checks only the recorder's CRCs, so the
        # opponent's view after it is unknown. A disconnection flag only says a player
        # dropped; playback still has to pass every CRC, and cleaning's afk/early_end
        # filters judge whether enough game was played (8 Nov 2026: 18 of 20 such
        # GenTool replays passed every CRC to the end).
        if header['desync']:
            return dict(status='rejected',stage='rejected',message='Replay header flags a desync',
                failure=dict(stage='header',reason='desync',
                    evidence=dict(desync=header['desync'],player_disconnections=header['player_disconnections'])))
        slots=export_players.slots(job['match_key'],header)
        if not slots:return dict(status='excluded',stage='excluded',message=export_players.NONE_QUALIFY)
        sidecar=source.with_suffix('.json')
        metadata=json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.exists() else {}
        row=dict(replay=str(source),header=header,metadata=metadata)
        # A replay recorded on the engine's own INI needs no historical package.
        pack=None if header['ini_crc']==backend['native_ini_crc'] else data_pack(row,backend.get('rules_root',RULES),False)
        backend.get('stage_maps',stage_maps)(header,profile)
        owned=job_directory(job,identity);owned.mkdir(parents=True,exist_ok=True)
        trajectory=owned/'export'/header['exe_crc']/(source.name+'.training.bin')
        proof_path=manifest_path(trajectory)
        # A crash after a complete export resumes at preparation, not simulation.
        if trajectory.exists() and proof_path.exists():
            proof=json.loads(proof_path.read_text())
            if proof['engine_sha256']!=identity['engine_sha256'] or proof['replay_sha256']!=job['replay_sha256']:
                raise ValueError('Recovered export has a different native/source identity')
        else:
            if (owned/'export').exists():remove_owned(owned/'export')
            progress('exporting')
            logic=(backend['logic'] if isinstance(backend['logic'],str)
                   else replay_logic(header['exe_crc']) if backend['logic'] else 'current')
            try:
                proof=export(SimpleNamespace(exe=runtime/backend['engine'].name,replay=source,output=owned/'export',
                    user_data=profile,data_pack=pack,interval_ms=100,timeout=settings['timeout_seconds'],
                    ticks_per_second=backend['ticks_per_second'],storage='binary',placement_mode='fast',
                    audit_level=settings['audit_level'],quiet_capture=backend['quiet_capture'],capture_policy=POLICY,
                    replay_logic=logic,player_slots=slots,
                    # A fresh engine for 062026: before 25 Dec 2026 only its playback loaded the particle templates, at start.
                    engine_session=None if logic=='062026' else session))
            except ExportPlaybackError as error:
                # The job directory (and its engine log) is deleted below; keep the log tail.
                evidence=dict(error.evidence,log_tail=log_tail(error.evidence['log']))
                record_export(db,dict(replay=str(source),backend='direct-capture',**evidence,error=str(error)),
                    match_key=job['match_key'],replay_sha256=job['replay_sha256'],engine_sha256=identity['engine_sha256'])
                db.commit()
                remove_owned(owned)
                return dict(status='rejected',stage='rejected',message=str(error),reason=error.evidence.get('status'),
                    failure=dict(stage='playback',reason=error.evidence.get('status') or 'unknown',evidence=evidence))
        entry=dict(trajectory=proof['trajectory'],sha256=proof['trajectory_sha256'],replay_sha256=job['replay_sha256'],
            match_key=job['match_key'],replay_exe_crc=header['exe_crc'],replay_ini_crc=header['ini_crc'],
            engine_sha256=identity['engine_sha256'],backend='direct-capture',
            ticks_per_second=backend['ticks_per_second'],split=job['split'])
        verify_entry(entry)
        record_export(db,dict(status='exported',replay=str(source),entry=entry,validation=proof['native_validation']),
            match_key=job['match_key'],replay_sha256=job['replay_sha256'],engine_sha256=identity['engine_sha256'])
        db.commit();progress('exported')
        native=owned/'dataset.json'
        save(native,dict(schema_version=1,kind=KIND,bootstrap_mode='cross_version_transfer',entries=[entry],deployment=runtime_deployment(json.loads(catalog.read_text())),
            action_catalog=dict(path=str(catalog),sha256=file_sha256(catalog))))
        progress('preparing')
        manifest=prepare_batch(native,DATA,POLICY,action_catalog=catalog,minimum_ram=settings['reserve_ram_mib']*1024**2,
            workers=1,manifest_name='.conversion-'+job['replay_sha256']+'.json',flat=True)
        data=verify_prepared(manifest)
        doc=json.loads(manifest.read_text())
        source_guard(identity)
        for item in data.document['entries']:
            register_prepared(db,item,doc,data.shard_path(item),verified=True)
        db.commit()
        # Journaled deletion follows the verified, durably registered shard.
        retire_exports(native,manifest,owned)
        import_retirement(db,owned/'retired-exports.json');db.commit()
        finish_files(job,manifest,identity)
        return dict(status='done',stage='prepared',reused=False)
    finally:db.close()


def run_job(job,identity,settings,runtime,profile,catalog,session,emit,log_path,backend=None):
    """One claimed job in a worker: its result, with an investigable failure when blocked."""
    def progress(stage):emit(event='stage',sha=job['replay_sha256'],stage=stage)
    with Path(log_path).open('w',encoding='utf-8') as log,redirect_stdout(log):
        try:
            return convert(job,identity,settings,runtime,profile,catalog,progress,
                session if settings['reuse_engine'] else None,backend)
        except (OSError,ValueError,RuntimeError) as error:
            text=str(error)
            resource=any(s in text.lower() for s in ('ram/disk','resource boundary','resource reserve','insufficient memory','not enough memory'))
            result=dict(status='pending' if resource else 'blocked',stage='interrupted' if resource else 'blocked',message=text[:4000])
            if not resource:
                from replay_catalog import failure_reason
                result['failure']=dict(stage='conversion',reason=failure_reason(text),
                    evidence=dict(error=text[:4000],traceback=traceback.format_exc().splitlines()[-40:]))
                # Valid raw data for this policy cannot be prepared; its
                # original recording and failure remain in the catalogue.
                # A reused engine that finished the game can still hold its
                # export open (4 Nov: a locked .training.bin killed the service).
                session.close()
                # 7 Nov: a file still locked after the retries (another process held a
                # retail export) killed a 12-worker run; one leftover folder must not.
                try:remove_owned(job_directory(job,identity))
                except PermissionError as locked:result['message']=(text+'; cleanup left '+str(locked))[:4000]
                (DATA/('.conversion-'+job['replay_sha256']+'.json')).unlink(missing_ok=True)
            return result


def worker_main(slot,inbox,outbox,identity):
    # The parent assigns this worker to a kill-on-close process family before
    # permitting any native process to be created.
    if inbox.get()!='boot':return
    def emit(**event):outbox.put(dict(slot=slot,pid=os.getpid(),**event))
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    import gc
    from engine_runtime import clone_file,disable_power_throttling,isolation_profile,preflight
    from event_resources import snapshot
    from replay_training import file_sha256
    from scheduled_capture import EngineSession
    disable_power_throttling()
    session=EngineSession()
    directory=WORK/'workers'/str(slot);directory.mkdir(parents=True,exist_ok=True)
    runtime,profile=directory/'runtime',directory/'profile'
    try:
        source_guard(identity)
        if not runtime.exists():
            def ignore(parent,names):
                return [n for n in names if (Path(n).suffix.lower()=='.exe' and n!=ENGINE.name)
                        or Path(n).suffix.lower() in ('.log','.dmp','.tmp')]
            shutil.copytree(ENGINE.parent,runtime,copy_function=clone_file,ignore=ignore)
        if file_sha256(runtime/ENGINE.name)!=identity['engine_sha256']:raise ValueError('Staged engine differs')
        isolation_profile(ROOT/'replay-runtime/profile',profile,maps=[])
        os.environ['GENERALS_AI_USER_DATA']=str(profile)
        preflight(runtime/ENGINE.name,profile,directory/'preflight.log',120)
        ready=[json.loads(s[4:]) for s in (directory/'preflight.log').read_text().splitlines() if s.startswith('GAI ')]
        metadata=verified_catalog(next(r for r in ready if r.get('event')=='ready'),runtime/ENGINE.name,identity['engine_sha256'])
        catalog=directory/'action-catalog.json';save(catalog,metadata)
        emit(event='ready')
        while True:
            request=inbox.get()
            if request is None:break
            if request=='release':
                session.close();continue
            job,settings=request
            session.max_games=settings['engine_games']
            if not settings['reuse_engine']:session.close()
            result=run_job(job,identity,settings,runtime,profile,catalog,session,emit,directory/'worker.log')
            # A finished job leaves reference cycles worth up to ~80 MiB; collecting takes ~10 ms.
            gc.collect()
            emit(event='result',sha=job['replay_sha256'],result=result,engine=session.live(),private=snapshot(directory).get('private_bytes',0))
    except BaseException as error:
        emit(event='fatal',message=repr(error))
        raise
    finally:session.close()
