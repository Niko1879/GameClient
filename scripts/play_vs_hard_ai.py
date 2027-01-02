"""One checkpoint against the skirmish AI: the fixed 96-game benchmark (RL milestone 1's yardstick, 6 Dec 2026), or
RL training games (--training).

The benchmark: every one of the 12 AI generals (named per game: the engine's 'random' always gives Superweapon
General) x 2 maps x both start positions x 2 seeds, ordered so any prefix is balanced. Training games (--training
START) cycle the same generals, maps and sides on fresh seeds: game i has seed 3,000,000+i and synthetic match ID
pgo:9,100,000,000+i, so each collection of an RL run takes its own range of i.
Hard AI runs the --scripts SkirmishScripts.scb (default: the user's fixed scripts in the repo root), copied into this
run's own runtime (the shipped file is hard-linked to many runtimes and is never touched).
--mod DIR plays a script AI mod instead (e.g. the repo root's 'advanced AI/community-patch-port'): DIR/INI/** is
copied over the run runtime's Data/INI (loose files override the .big archives) and DIR/SkirmishScripts.scb replaces
the scripts. Its INIs change rules for both sides, not only the AI.

After a game, a post-game job (one per 3 games at once, at least --workers) plays its replay back headless with
-exportStats on the same runtime and runs the hand critic (rl_critic.py) on every 10 s snapshot: a time-limit game's
verdict is the critic's last p (>= 0.5: ours). With --export the job also exports the replay to training rows (the converter's capture, AI
slots allowed, the mod's types aliased as live play does) into OUTPUT/shards, for RL (rl_vs_ai.py); with
--critic-snapshots, a playback keeps both players' 10 s snapshots (OUTPUT/critic) for the learned critic (~19 s a
game) and the stats playback is skipped: the learned critic judges the game on the GPU (time limits stay 'time
limit' here). Each game's
post.json keeps the critic series; results.json keeps the engine outcome, the critic's last p and the verdict.

Games run on a local inference server, or on --inference-address servers (a rented GPU through an SSH tunnel;
GENERALS_INFERENCE_KEY set by the caller), dealt out by slot.

Rerun to continue: finished games are kept. Refuses to start a game below 3 GiB available, stops below 1 GiB.
OUTPUT/DRAIN: start no more games, finish the running ones. OUTPUT/DONE is written when everything has finished.

  python -B scripts/play_vs_hard_ai.py --checkpoint X.npz --output DIR [--parallel 24] [--rating-input]
  python -B scripts/play_vs_hard_ai.py parallel FILE N   (set a running collector's game count; see --parallel-file)
  python -B scripts/play_vs_hard_ai.py post GAME_DIR CRITIC   (internal: one game's post-game job)

Everything runs on one engine, the RL engine (rl_engine.py: the official release v2026.12.5 with our AI, 30 Dec 2026),
pinned in meta.json.

--observation-format binary (default, 7 Dec 2026): the engine sends each look's observation as the replay export's binary encoding instead of a JSON tree (about half of a live engine's CPU went to the JSON).
It must be one of replay_bootstrap.LIVE_ENGINES. both: each observation in both forms, checked equal.

--live-export (with --export, 9 Dec 2026): the game's engine writes the replay's export as it plays (self-play reset's
export: the same capture a playback runs, with its own observation memory), so the post job only audits it against
the replay (replay_training.adopt_live) and prepares it: no export playback (~20% of the PC's CPU at 24 games).
With --critic-snapshots the engine writes the critic's export live too (10 Dec 2026; critic_export.live_snapshots):
no playback is left in the post job.
--check-live-export also plays every replay back and requires the two exports equal (replay_training.
export_difference: every record; the playback may add only a light row one frame past the game's end). Each LIVE_
ENGINES build that exports live is checked so first.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import rl_engine
from surrender import plays_on
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

FACTIONS = ('FactionAmerica', 'FactionChina', 'FactionGLA', 'FactionAmericaLaserGeneral', 'FactionChinaTankGeneral',
            'FactionGLAToxinGeneral', 'FactionAmericaAirForceGeneral', 'FactionChinaInfantryGeneral',
            'FactionGLADemolitionGeneral', 'FactionAmericaSuperWeaponGeneral', 'FactionChinaNukeGeneral',
            'FactionGLAStealthGeneral')
# The fixed evaluation set's maps (games()); training games draw from the ranked 1v1 pool (RANKED_MAPS, 15 Dec, user:
# not one map, no overfitting to Tournament Desert).
MAPS = ('[RANK] TD NoBugsCars ZH v1', 'Tournament Desert')
# Out (smoke 15 Dec, .cache/vs-ai/maps-smoke): Dammed Scorpion (the Advanced AI hoards $17-23k by 3 min from either
# start) and Canyon of the Dead (stalls from one start: $11k at 3 min, $30k at 6, its base shrinking). Sand Scorpion
# out after the all-maps evaluation (eval-u41-ranked): GLA, America and Stealth AIs hoard $15-58k there, our wins come in 5-8 min.
RANKED_MAPS = (
    '[RANK] AKAs Magic ZH v1',
    '[RANK] Arctic Arena ZH v1',
    '[RANK] Arctic Lagoon ZH v2',
    '[RANK] Barren Badlands Balanced ZH v2',
    '[RANK] Battle Plan ZH v1',
    '[RANK] Black Hell ZH v1',
    '[RANK] Blossoming Valley ZH v1',
    '[RANK] Blue Hole ZH v1',
    '[RANK] Desolated District ZH v1',
    '[RANK] Drallim Desert ZH v2',
    '[RANK] Egyptian Oasis ZH v1',
    '[RANK] Farmlands of the Fallen ZH v1',
    '[RANK] Hanamura Temple ZH v1',
    '[RANK] Imminent Victory ZH v2',
    '[RANK] Liquid Gold ZH v2',
    '[RANK] Mountain Mayhem v2',
    '[RANK] Natural Threats ZH v4',
    '[RANK] Sakura Forest II ZH v1',
    '[RANK] Snowy Drought ZH v5',
    '[RANK] Sovereignty ZH v1',
    '[RANK] TD NoBugsCars ZH v1',
    '[RANK] Vendetta ZH v1',
    '[RANK] ZH Carrier is Over v2',
)
# Ranked maps with too little room for the Advanced AI's buildings (user, 28 Dec 2026): of 2,747 kept games, 7-41% had
# it on $20,000 unspent at 7 minutes there, from both starts, 0-13% (18% at worst) elsewhere. A win there says little.
CRAMPED_MAPS = ('[RANK] Blue Hole ZH v1', '[RANK] Arctic Arena ZH v1', '[RANK] TD NoBugsCars ZH v1',
                '[RANK] Blossoming Valley ZH v1', '[RANK] ZH Carrier is Over v2', '[RANK] Liquid Gold ZH v2')
ROOMY_MAPS = tuple(name for name in RANKED_MAPS if name not in CRAMPED_MAPS)
SEEDS = 2
FPS = 60
START_RAM, SHED_RAM, STOP_RAM = 5*1024**3, 3*1024**3, 1024**3  # free RAM to start a game; to stop one; to stop them all
TRAINING_SEED, TRAINING_MATCH_ID, MATCHUP_SEED = 3_000_000, 9_100_000_000, 50_000_000
DEFAULT_CRITIC = ROOT/'.cache/rl-ai/critic.json'


def games():
    """The fixed set, ordered so any prefix is balanced: each block of 12 has every general once, and the blocks
    rotate map and side."""
    out = []
    for block in range(len(MAPS)*2*SEEDS):
        m, side, s = block % len(MAPS), (block//len(MAPS)) % 2, block//(2*len(MAPS))
        for f, faction in enumerate(FACTIONS):
            out.append(dict(name=f'{faction[7:]}-m{m}-a{side}-s{s}', map=MAPS[m], side=side, faction=faction,
                            seed=904000+1000*m+100*f+s))
    return out


def training_games(start, count=100_000, weights=None, ranked=False):
    """Training games start .. start+count-1: generals cycle fastest; the map is drawn from RANKED_MAPS, each block
    of len(RANKED_MAPS) games a seeded shuffle of the pool (every map once a block, in random order); the side flips
    each block. weights {faction: weight} (rl_vs_ai's matchup weighting): each game's general is drawn with these
    weights instead, seeded by the game index (the same list on every restart). ranked False: MAPS instead, cycled
    (generals fastest, then maps, then sides), as before the pool."""
    out = []
    names = [f for f in FACTIONS if weights is None or weights.get(f, 0) > 0]
    pool = len(RANKED_MAPS)
    for i in range(start, start+count):
        block = i//pool
        f, m, side = i % len(FACTIONS), random.Random(f'maps {block}').sample(range(pool), pool)[i % pool], block % 2
        if not ranked:
            m, side = (i//len(FACTIONS)) % len(MAPS), (i//(len(FACTIONS)*len(MAPS))) % 2
        if weights is not None:
            f = FACTIONS.index(random.Random(TRAINING_SEED+i).choices(names, [weights[n] for n in names])[0])
        out.append(dict(name=f'{FACTIONS[f][7:]}-m{m}-a{side}-t{i}', map=(RANKED_MAPS if ranked else MAPS)[m], side=side, faction=FACTIONS[f],
                        seed=TRAINING_SEED+i, match_id=TRAINING_MATCH_ID+i))
    return out


def matchup_games(rounds, seed=0, self_play=False, opponent=None, weights=None):
    """Every one of our 12 armies against every AI army, `rounds` times (user, 28 Dec 2026: 144 matchups, one deck, no
    random draw): any prefix is balanced, each 12 games in a row holding every army once on each side. Start positions
    alternate between rounds, maps are dealt from shuffled ROOMY_MAPS. The same seed is the same list, and more rounds
    only add to it.

    self_play: the same deal for games of the checkpoint against itself ('faction' is then the other side's army), on
    all RANKED_MAPS and with match IDs and seeds of their own.

    opponent: a name for the other checkpoint of --opponent, kept in the game ('own' is still ours); self-play's rules,
    another deal, match IDs and seeds of their own.

    weights: {'FactionOurs v FactionTheirs': how often} (matchup_weights.py). The first round stays even; each later one holds
    144 games, a matchup about its weight times."""
    rng, out, deck = random.Random(f"{'opponent ' if opponent else 'self-play ' if self_play else ''}matchups {seed}"), [], []
    maps, base = (RANKED_MAPS, 70_000_000 if opponent else 50_000_000) if self_play else (ROOMY_MAPS, 0)
    first = {(own, ai): rng.randrange(2) for own in range(12) for ai in range(12)}
    owed, dealt = dict.fromkeys(first, 0.), dict.fromkeys(first, 0)
    for k in range(rounds):
        # Drawn as they are dealt, between the maps' draws: an even list must never change under a run.
        pairs = ((own, (own+shift) % 12) for shift in rng.sample(range(12), 12) for own in rng.sample(range(12), 12))
        if weights and k:
            pairs = list(pairs)
            share = {(a, b): weights[f'{FACTIONS[a]} v {FACTIONS[b]}'] for a, b in pairs}
            mean = sum(share.values())/144
            for pair in pairs:
                owed[pair] += share[pair]/mean
            round_ = []
            for _ in range(144):
                pair = max(pairs, key=owed.get)
                owed[pair] -= 1
                round_.append(pair)
            pairs = rng.sample(round_, 144)
        for own, ai in pairs:
            i, turn = len(out), dealt[own, ai]
            dealt[own, ai] += 1
            if not deck:
                deck = rng.sample(maps, len(maps))
            side = (first[own, ai]+turn) % 2
            out.append(dict(name=f'{FACTIONS[own][7:]}-v-{FACTIONS[ai][7:]}-g{turn}', map=deck.pop(), side=side,
                            faction=FACTIONS[ai], own=FACTIONS[own], seed=MATCHUP_SEED+base+100_000*seed+i,
                            match_id=TRAINING_MATCH_ID+500_000_000+base+100_000*seed+i,
                            **({'self_play': True} if self_play else {}), **({'opponent': opponent} if opponent else {})))
    return out


def post(folder, critic_path):
    """A finished game's post-game job: -exportStats playback of its replay on this run's runtime and the critic's
    series for our player; with the run's export setting, the replay's training rows too. Writes folder/post.json.
    With critic snapshots (the learned critic) there is no stats playback: the learned critic scores the game on the
    GPU, time limits included, so a time limit's verdict here stays 'time limit'."""
    from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile
    disable_power_throttling()
    folder = Path(folder).resolve()
    output = folder.parents[1]
    meta = json.loads((output/'meta.json').read_text(encoding='utf-8'))
    game = json.loads((folder/'game.json').read_text(encoding='utf-8'))
    runtime = output/'runtime'
    # value_metrics.play_one's header parser refuses AI slots; its playback is only this. The game was recorded on
    # this run's runtime with no data pack, so it plays back there as is (same engine, same AI scripts and INIs).
    profile = output/'post-profiles'/folder.name
    shutil.rmtree(profile, ignore_errors=True)
    isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=[game['map']])
    replays = profile/'Replays'
    for old in replays.iterdir():
        old.unlink()
    shutil.copy2(folder/'episode.rep', replays/'episode.rep')
    rl_engine.write_settings(profile, runtime)
    os.environ[PROFILE_ENV] = str(profile)
    os.environ['GENERALS_AI_USER_DATA'] = str(profile)
    try:  # the profile is a copy of the game (~0.85 GB): never leave one behind (failed jobs filled C:, 11 Dec)
        result = {} if meta.get('critic_snapshots') else hand_judgement(folder, profile, runtime, output, critic_path)
        if meta.get('export'):
            result.update(export_rows(folder, game, profile, output, meta))
        if meta.get('critic_snapshots'):
            result.update(critic_snapshots(folder, game, profile, output))
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    (folder/'post.json').write_text(json.dumps(result))
    if result.get('manifest'):  # exported: the raw dumps (~25 MB/game) are spent; 122 GB of them filled C: (20 Dec)
        for spent in folder.glob('episode.rep.*.bin'):
            spent.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in result.items() if k != 'series'}), flush=True)


def hand_judgement(folder, profile, runtime, output, critic_path):
    """The -exportStats playback and the hand critic's series for our player (p_ours: its last p)."""
    import rl_critic
    from scheduled_capture import run_engine
    replays = profile/'Replays'
    started = time.time()
    code = run_engine([str(runtime/rl_engine.ENGINE.name), '-headless', '-replay', 'episode.rep', '-exportStats'],
                      cwd=runtime, log_path=profile/'engine.log', timeout=1800, creationflags=subprocess.CREATE_NO_WINDOW)
    written = list(replays.glob('*.gz'))
    if len(written) != 1:
        raise SystemExit(f'stats playback: exit {code}, {len(written)} stats files; see {profile/"engine.log"}')
    stats_path = output/'stats'/f'{folder.name}.json.gz'
    stats_path.parent.mkdir(exist_ok=True)
    shutil.move(str(written[0]), stats_path)
    stats = json.load(gzip.open(stats_path))
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    # Stats index = engine player - 1 (header slot s plays as engine player s+2); our side is an AgentN.
    ours = summary['controlled_players'][0]-1
    names = {p['index']: p.get('displayName') for p in stats['players']}
    if not str(names.get(ours, '')).startswith('Agent'):
        raise SystemExit(f'our stats index {ours} is not an agent: stats players {names}')
    series = rl_critic.series(stats, ours, json.loads(Path(critic_path).read_text()))
    if not series:
        raise SystemExit(f'critic rows empty: stats players {names}')
    return dict(p_ours=series[-1][1], minute=round(series[-1][0]/3600, 2), our_player=ours+1,
                stats=str(stats_path), stats_seconds=round(time.time()-started, 1), series=series)


def critic_snapshots(folder, game, profile, output):
    """Both players' 10 s snapshots for the learned critic (critic_export.ai_snapshots): OUTPUT/critic/GAME.jsonl.gz."""
    from critic_export import live_snapshots, playback_export, snapshots
    from harvest_china_replays import parse_replay
    from replay_training import export_difference
    started = time.time()
    replay = profile/'Replays'/'episode.rep'
    (replay.parent/'episode.json').write_text(json.dumps({'match_id': game['match_id']}))
    destination = output/'critic'/f'{folder.name}.jsonl.gz'
    crc = parse_replay(replay.read_bytes(), allow_ai=True)['exe_crc']
    meta = json.loads((output/'meta.json').read_text(encoding='utf-8'))
    if meta.get('live_export'):  # the game's engine wrote the critic's export too (evaluate_events --critic-export)
        live = folder/'episode.rep.critic.bin'
        if meta.get('check_live_export'):
            difference = export_difference(live, playback_export(output/'runtime', profile, replay,
                                                                 profile/'critic-check',
                                                                 meta.get('critic_interval_ms', 10000),
                                                                 rl_engine.ENGINE.name))
            if difference:
                raise SystemExit(f'live critic export differs from the playback export: {difference}')
        kept = live_snapshots(live, destination, crc)
    else:
        kept = snapshots(playback_export(output/'runtime', profile, replay, profile/'critic-export',
                                         engine=rl_engine.ENGINE.name), destination, crc)
    return dict(critic_snapshots=destination.name, critic_players=kept['snapshots'], critic_minutes=kept['minutes'],
                critic_seconds=round(time.time()-started, 1))


def export_rows(folder, game, profile, output, meta):
    """The game's training rows: the converter's capture of the replay on this run's runtime (AI slots allowed, no
    data pack: the game ran on this runtime's own data), prepared into OUTPUT/shards with the mod's types aliased
    against this game's AI general, as live play saw them. Only our player may be exported."""
    from types import SimpleNamespace
    import replay_conversion as rc
    from event_ingest import prepare_batch, verify_prepared
    from event_policy import mod_type_aliases
    from harvest_china_replays import parse_replay
    from replay_bootstrap import KIND, match_key, verify_entry
    from replay_training import adopt_live, export, export_difference, file_sha256
    started = time.time()
    replay = profile/'Replays'/'episode.rep'
    header = parse_replay(replay.read_bytes(), allow_ai=True)
    # Preparation keys a match by its sidecar's match_id ('pgo:N'), synthetic and unique per training game.
    (replay.parent/'episode.json').write_text(json.dumps({'match_id': game['match_id']}))
    key = match_key(header, {'match_id': game['match_id']}, replay)
    catalog = output/'action-catalog.json'
    playback = lambda destination: export(SimpleNamespace(exe=output/'runtime'/rl_engine.ENGINE.name, replay=replay,
        output=destination, user_data=profile, data_pack=None, interval_ms=100, timeout=2400, ticks_per_second=60,
        storage='binary', placement_mode='fast', audit_level='integrity', quiet_capture='scheduled',
        capture_policy=rc.POLICY, replay_logic='current', engine_session=None, allow_ai=True))
    checked = {}
    if meta.get('live_export'):
        # The game's engine wrote this export as it played (evaluate_events --export): no playback.
        trajectory = profile/'export'/header['exe_crc']/(replay.name+'.training.bin')
        trajectory.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder/'episode.rep.training.bin', trajectory)
        proof = adopt_live(output/'runtime'/rl_engine.ENGINE.name, replay, trajectory, allow_ai=True)
        if meta.get('check_live_export'):
            difference = export_difference(trajectory, playback(profile/'export-check')['trajectory'])
            if difference:
                raise SystemExit(f'live export differs from the playback export: {difference}')
            checked = dict(live_export_checked=True)
    else:
        proof = playback(profile/'export')
    entry = dict(trajectory=proof['trajectory'], sha256=proof['trajectory_sha256'], replay_sha256=file_sha256(replay),
                 match_key=key, replay_exe_crc=header['exe_crc'], replay_ini_crc=header['ini_crc'],
                 engine_sha256=proof['engine_sha256'], backend='direct-capture', ticks_per_second=60, split='train')
    verify_entry(entry)
    native = profile/'dataset.json'
    rc.save(native, dict(schema_version=1, kind=KIND, bootstrap_mode='cross_version_transfer', entries=[entry],
                         deployment=rc.runtime_deployment(json.loads(catalog.read_text())),
                         action_catalog=dict(path=str(catalog), sha256=file_sha256(catalog))))
    manifest = prepare_batch(native, output/'shards', rc.POLICY, action_catalog=catalog, workers=1,
                             manifest_name=f'.rl-{folder.name}.json', flat=True,
                             type_aliases=None if game.get('self_play') else mod_type_aliases(game['faction']))
    verify_prepared(manifest)
    prepared = json.loads(Path(manifest).read_text())['entries'][0]
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    ours = summary['controlled_players']  # self-play: both sides
    exported = sorted(e['player'] for e in prepared['index']['episodes'])
    if exported != sorted(ours) or len(ours) != (2 if game.get('self_play') else 1):
        raise SystemExit(f'export holds players {exported}; expected ours ({ours})')
    other = (next(p for p in ours if p != our_player(game, summary)) if game.get('self_play') else
             next(p['slot']+2 for p in header['players'] if p.get('ai')))
    return dict(match_key=key, manifest=str(manifest), ai_player=other, rows=sum(e['length'] for e in prepared['index']['episodes']),
                export_seconds=round(time.time()-started, 1), **checked)


def make_runtime(output, meta, scripts, mod):
    """OUTPUT/runtime: the RL engine's runtime with the AI's scripts and the mod's INI overrides, each checked against
    meta.json."""
    import cycle_runtime as cycle
    runtime = output/'runtime'
    if not runtime.exists():
        rl_engine.stage(runtime)
        target = runtime/'Data/Scripts/SkirmishScripts.scb'
        target.unlink()  # break the hard link before writing: never touch the shared original
        shutil.copyfile(scripts, target)
        for path in (sorted(p for p in (mod/'INI').rglob('*') if p.is_file()) if mod else []):
            destination = runtime/'Data'/path.relative_to(mod)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.unlink(missing_ok=True)  # a cloned file may be a hard link to the shared original
            shutil.copyfile(path, destination)
    assert cycle.digest(runtime/'Data/Scripts/SkirmishScripts.scb') == meta['scripts_sha256']
    for name, digest in meta.get('mod_ini_sha256', {}).items():
        assert cycle.digest(runtime/'Data'/name) == digest, name
    assert cycle.digest(runtime/rl_engine.ENGINE.name) == meta['engine_sha256'], 'the engine changed since this run began'
    return runtime


def our_player(game, summary):
    """The engine player of the game's 'own' army: the only controlled one, or in self-play the learning side's."""
    return summary['controlled_players'][game['side'] if game.get('self_play') else 0]


def outcome(folder, game):
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    reward = summary['rewards'][str(our_player(game, summary))]
    if summary.get('ended') == 'hunted':  # the dozer curriculum's stop rule (evaluate_events --end-on-hunt)
        return summary, 'hunted'
    if summary.get('ended') == 'surrendered':
        return summary, 'loss' if summary['referee']['surrender']['player'] == our_player(game, summary) else 'win'
    if summary['truncated']:
        return summary, 'time limit'
    return summary, 'win' if reward > 0 else 'loss' if reward < 0 else 'draw'


def tally(results):
    count = {}
    for r in results.values():
        count[r['verdict']] = count.get(r['verdict'], 0)+1
    by, own = {}, {}
    for r in results.values():
        by.setdefault(r['game']['faction'][7:], []).append(r['verdict'][0])
        if 'own' in r['game']:
            own.setdefault(r['game']['own'][7:], []).append(r['verdict'][0])
    lines = lambda table: {k: ''.join(sorted(v)) for k, v in sorted(table.items())}
    return dict(games=len(results), verdicts=count, by_faction=lines(by), **({'by_own': lines(own)} if own else {}))


def set_parallel(path, count):
    """The live game count of a collector (play_vs_hard_ai parallel FILE N)."""
    if count < 0:
        raise SystemExit('Game count must be 0 or more')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name+'.part')
    part.write_text(f'{count}\n')
    os.replace(part, path)


def newest(running):
    """The slot whose game has played the least, so the least is lost when RAM runs short."""
    return max(running, key=lambda slot: running[slot][-1])


def read_parallel(path, previous):
    """The file's game count; the previous one while it is missing or mid-edit (a hand edit can be anything)."""
    try:
        count = int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return previous
    if count != previous:
        print(json.dumps({'event': 'parallel', 'games': count, 'was': previous}), flush=True)
    return max(0, count)


def main():
    if sys.argv[1:2] == ['post']:
        return post(sys.argv[2], sys.argv[3])
    if sys.argv[1:2] == ['parallel']:
        return set_parallel(sys.argv[2], int(sys.argv[3]))
    import cycle_runtime as cycle
    from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile, preflight
    from pipeline_resources import tree
    import run_prepared_training as runner
    from play_head_to_head import MAPS as MAP_SHA, game_apm, start_inference_server
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--parallel', type=int, default=24,
                        help='Games at once; with --parallel-file, only its starting value when the file is missing')
    parser.add_argument('--parallel-file', help='Live game count, reread every few seconds (default OUTPUT/parallel.txt): '
                        'raising it starts games at once, lowering it lets running games finish and starts no new ones')
    parser.add_argument('--workers', type=int, default=2, help='Post-game jobs at once, at least (also one per 3 games at once: stats playback, export, critic)')
    parser.add_argument('--minutes', type=float, default=25)
    parser.add_argument('--scripts', help="The AI's SkirmishScripts.scb (default: --mod's, else the repo root's)")
    parser.add_argument('--mod', help='A script AI mod folder: INI/ overrides and SkirmishScripts.scb')
    parser.add_argument('--critic', default=str(DEFAULT_CRITIC))
    parser.add_argument('--training', type=int, metavar='START',
                        help='RL training games from index START (fresh seeds) instead of the fixed set')
    parser.add_argument('--matchups', type=int, metavar='ROUNDS',
                        help='Every army of ours against every AI army, ROUNDS times (matchup_games), instead of the fixed set')
    parser.add_argument('--self-play', action='store_true',
                        help='With --matchups: the checkpoint plays both sides (same settings, no script AI), on every ranked map')
    parser.add_argument('--opponent', metavar='CHECKPOINT', help='With --self-play: this older checkpoint plays the other '
                        'side (same settings); RL trains on our side only (rl_generation)')
    parser.add_argument('--matchup-weights', metavar='JSON', help='With --matchups: after an even first round, how often each '
                        'matchup is played (matchup_weights.py). Fixed for a run: kept in its meta.json')
    parser.add_argument('--matchups-seed', type=int, default=0, help='Another deal of maps, order and game seeds')
    parser.add_argument('--faction-apm', action='store_true',
                        help="The APM input of the army we play (play_head_to_head.FACTION_APM) instead of --apm")
    parser.add_argument('--delay-cap-ms', type=float, help='Action delay, asleep at most this long (evaluate_events)')
    parser.add_argument('--export', action='store_true', help='Export every game to training rows (OUTPUT/shards)')
    parser.add_argument('--live-export', action='store_true',
                        help="With --export: the game's engine writes the export as it plays (no export playback)")
    parser.add_argument('--check-live-export', action='store_true',
                        help='With --live-export: also play every replay back and require the two exports equal')
    parser.add_argument('--critic-snapshots', action='store_true',
                        help="Also both players' 10 s snapshots for the learned critic (OUTPUT/critic)")
    parser.add_argument('--inference-address', action='append', metavar='HOST:PORT',
                        help='Use these inference servers (repeatable; key in GENERALS_INFERENCE_KEY) instead of a local one')
    parser.add_argument('--servers', type=int, default=1,
                        help='Local inference servers sharing the GPU, the games split between them. A server is one '
                             'busy Python thread, the GPU mostly idle (28 Dec: 154 looks/s with 1, 246 with 2, 279 with 3)')
    parser.add_argument('--end-on-hunt', type=float, default=0.0, metavar='MINUTES',
                        help='RL dozer curriculum: a game whose player is locked out (no dozer, no Command Center) '
                             "before this minute ends there, outcome 'hunted' (evaluate_events --end-on-hunt); 0: never")
    parser.add_argument('--full-game-every', type=int, default=4, metavar='N',
                        help='With --end-on-hunt: a random 1 in N of the games (drawn from its seed) plays to the end (0: none): the '
                             'honest win rate')
    parser.add_argument('--faction-weights', metavar='JSON',
                        help="With --training: {faction: weight}, each game's AI general drawn with these weights")
    parser.add_argument('--money-scales', metavar='JSON',
                        help="{faction: scale}: the AI's scripted money gifts times scale (the money curriculum; the "
                             'engine reads GENERALS_AI_MONEY_SCALE). A share of games (--full-money-share, drawn from '
                             "the seed) plays at full money: the benchmark. game.json records the game's money_scale")
    parser.add_argument('--full-money-share', type=float, default=0.1)
    parser.add_argument('--ranked-maps', action='store_true',
                        help='Training games draw their maps from the ranked 1v1 pool (RANKED_MAPS), not MAPS')
    parser.add_argument('--critic-interval-ms', type=int, default=10000,
                        help="With --live-export --critic-snapshots: the critic's snapshot interval (default 10 s)")
    parser.add_argument('--max-dozers', type=int, default=0,
                        help='RL dozer curriculum (every game): drop dozer train orders past this many dozers alive or on order (0: off)')
    parser.add_argument('--no-cc-before', type=float, default=0.0, metavar='MINUTES',
                        help='RL dozer curriculum (every game): drop Command Center build orders before this minute')
    parser.add_argument('--rating', type=float, default=2500)
    parser.add_argument('--opponent-rating', type=float, default=2500, help='Rating input for the AI side')
    parser.add_argument('--rating-input', action='store_true', help='The model was trained with the rating input')
    parser.add_argument('--apm', type=float, default=50)
    parser.add_argument('--pace-bias', type=float, default=0.85)
    parser.add_argument('--look-ms', type=float, default=500)
    parser.add_argument('--inference-device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--surrender-critic', help='Self-play: end a game once this critic has given a side almost no chance for a minute (surrender.py)')
    parser.add_argument('--surrender-init', help='The policy checkpoint that critic was copied from')
    parser.add_argument('--play-on-share', type=float, default=.25, help='The share of games played to the end all the same')
    parser.add_argument('--opponent-age', type=int, default=2, choices=(2, 3), help='--opponent: 2 the generation before, 3 older')
    parser.add_argument('--limit', type=int, help='Play only the first N games of the set (smoke tests)')
    parser.add_argument('--observation-format', choices=('binary', 'json', 'both'), default='binary',
                        help='binary/both: games on the run\'s copy of the local build (a LIVE_ENGINES entry); '
                             'both checks every binary observation against the JSON one')
    args = parser.parse_args()
    mod = Path(args.mod).resolve() if args.mod else None
    if args.scripts is None:
        args.scripts = str(mod/'SkirmishScripts.scb' if mod else ROOT/'SkirmishScripts.scb')
    mod_files = sorted(p for p in (mod/'INI').rglob('*') if p.is_file()) if mod else []
    import value_metrics as vm
    if (args.live_export and (not args.export or args.observation_format != 'binary')) or (
            args.check_live_export and not args.live_export):
        raise SystemExit('--live-export needs --export and binary observations; --check-live-export needs --live-export')
    if args.servers < 1:
        raise SystemExit('--servers: at least 1')
    if args.self_play and (args.matchups is None or args.mod or args.end_on_hunt or args.max_dozers or args.no_cc_before):
        raise SystemExit('--self-play goes with --matchups, without --mod or the dozer curriculum')
    if args.opponent and not args.self_play:
        raise SystemExit('--opponent goes with --self-play')
    if args.matchups is not None and args.training is not None:
        raise SystemExit('--matchups and --training are two lists of games: pass one')
    if (args.export or args.critic_snapshots) and args.training is None and args.matchups is None:
        raise SystemExit('--export/--critic-snapshots are for training games (--training, --matchups): the fixed set has no match IDs')
    disable_power_throttling()
    if (Path(args.checkpoint).parent/'RATING_INPUT').exists() != args.rating_input:
        raise SystemExit('Pass --rating-input exactly when the checkpoint has a RATING_INPUT marker')
    output = Path(args.output).resolve()
    (output/'logs').mkdir(parents=True, exist_ok=True)
    (output/'DONE').unlink(missing_ok=True)
    frozen = output/'checkpoint.npz'
    if not frozen.exists():
        shutil.copy2(args.checkpoint, frozen)
    rival = output/'opponent.npz' if args.opponent else None
    if rival and not rival.exists():
        shutil.copy2(args.opponent, rival)
    meta = dict(checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=cycle.digest(frozen),
                engine_sha256=cycle.digest(rl_engine.ENGINE), scripts_sha256=cycle.digest(args.scripts),
                critic_sha256=cycle.digest(args.critic),
                minutes=args.minutes, rating=args.rating,
                opponent_rating=args.opponent_rating, rating_input=args.rating_input, apm=args.apm,
                pace_bias=args.pace_bias, look_ms=args.look_ms, observation_format=args.observation_format,
                **({'mod_ini_sha256': {p.relative_to(mod).as_posix(): cycle.digest(p) for p in mod_files}} if mod else {}),
                **({'training': args.training, 'export': args.export} if args.training is not None else {}),
                **({'matchups_seed': args.matchups_seed, 'export': args.export} if args.matchups is not None else {}),
                **({'matchup_weights': json.loads(Path(args.matchup_weights).read_text(encoding='utf-8'))} if args.matchup_weights else {}),
                **({'self_play': True} if args.self_play else {}),
                **({'opponent_sha256': cycle.digest(rival)} if rival else {}),
                **({'faction_apm': True} if args.faction_apm else {}),
                **({'delay_cap_ms': args.delay_cap_ms} if args.delay_cap_ms else {}),
                **({'live_export': True} if args.live_export else {}),
                **({'check_live_export': True} if args.check_live_export else {}),
                **({'critic_snapshots': True} if args.critic_snapshots else {}),
                **({'end_on_hunt': args.end_on_hunt, 'full_game_every': args.full_game_every}
                   if args.end_on_hunt > 0 else {}),
                **({'max_dozers': args.max_dozers} if args.max_dozers else {}),
                **({'critic_interval_ms': args.critic_interval_ms} if args.critic_interval_ms != 10000 else {}),
                **({'no_cc_before': args.no_cc_before} if args.no_cc_before else {}))
    previous = cycle.load(output/'meta.json')
    if previous and 'mod_ini_crc' in previous:  # read from the first preflight; checked again after this one
        meta['mod_ini_crc'] = previous['mod_ini_crc']
    # The critic only labels time limits here (RL refits it between updates): not part of a run's identity.
    # Nor is the observation encoding: the same observations, checked equal (a collection may switch on resume).
    same = lambda m: {k: v for k, v in m.items() if k not in ('critic_sha256', 'observation_format')}
    if previous and same(previous) != same(meta):
        raise SystemExit('Output directory holds a different setup; use a new --output')
    cycle.save(output/'meta.json', meta)

    runtime = make_runtime(output, meta, args.scripts, mod)
    engine = runtime/rl_engine.ENGINE.name
    profiles = {}

    def profile_for(slot):
        """Slot's private profile, made when the slot first plays (the game count can rise while running)."""
        if slot not in profiles:
            profile = output/f'profile-{slot}'
            if not (profile/'Maps').is_dir():
                isolation_profile(ROOT/'replay-runtime/gameplay-profile', profile, maps=list(MAPS+RANKED_MAPS))
            for name in MAPS+RANKED_MAPS:
                assert cycle.digest(profile/'Maps'/name/(name+'.map')) == MAP_SHA[name]
            rl_engine.write_settings(profile, runtime)
            profiles[slot] = profile
        return profiles[slot]
    parallel_file = Path(args.parallel_file).resolve() if args.parallel_file else output/'parallel.txt'
    if not parallel_file.exists():
        set_parallel(parallel_file, args.parallel)
    preflight(engine, profile_for(0), output/'logs'/'preflight.log', 120)
    preflight_text = (output/'logs'/'preflight.log').read_text(encoding='utf-8', errors='replace')
    import re
    crc = int(re.search(r'"engine_ini_crc":\s*(\d+)', preflight_text).group(1))
    if (crc == rl_engine.INI_CRC) == bool(mod):  # loose files of another folder, or a mod that was not read
        raise SystemExit(f'Rules {crc:08X}: '+('the mod did not load' if mod else "not the release's"))
    if meta.setdefault('mod_ini_crc', crc) != crc:
        raise SystemExit('The runtime INI CRC changed since this run started')
    cycle.save(output/'meta.json', meta)
    if args.export:  # the export's action catalogue: this runtime's own, as the converter verifies it
        import replay_conversion as rc
        ready = next(r for r in (json.loads(s[4:]) for s in preflight_text.splitlines() if s.startswith('GAI '))
                     if r.get('event') == 'ready')
        rc.save(output/'action-catalog.json', rc.verified_catalog(ready, engine, rl_engine.ENGINE_SHA))

    results_path = output/'results.json'
    results = {r['game']['name']: r for r in (cycle.load(results_path) or [])}
    weights = json.loads(Path(args.faction_weights).read_text(encoding='utf-8')) if args.faction_weights else None
    pool = (matchup_games(args.matchups, args.matchups_seed, args.self_play, rival and meta['opponent_sha256'][:12], meta.get('matchup_weights')) if args.matchups is not None else
            training_games(args.training, weights=weights, ranked=args.ranked_maps) if args.training is not None else games())
    if args.money_scales:  # fixed per collection, so a restarted collector draws the same scales
        scales = json.loads(Path(args.money_scales).read_text(encoding='utf-8'))
        for g in pool:
            full = random.Random(f"full-money {g['seed']}").random() < args.full_money_share
            g['money_scale'] = 1.0 if full else float(scales.get(g['faction'], 1.0))
    todo = [g for g in pool[:args.limit] if g['name'] not in results]
    failures, running, posting, waiting = {}, {}, {}, []
    # Finished games whose post-game job had not run when the collector last stopped.
    for folder in sorted((output/'games').glob('*')) if (output/'games').exists() else []:
        if folder.name not in results and (folder/'summary.json').exists() and (folder/'game.json').exists():
            waiting.append(json.loads((folder/'game.json').read_text(encoding='utf-8')))
            todo = [g for g in todo if g['name'] != folder.name]
    frames = str(round(args.minutes*60*FPS))
    servers, rivals = [], []
    if args.surrender_critic and (not args.self_play or not args.surrender_init or args.inference_address):
        raise SystemExit('--surrender-critic needs --self-play, --surrender-init and local servers')
    if args.opponent and args.inference_address:
        raise SystemExit('--opponent needs local inference servers')
    if args.inference_address:
        addresses = args.inference_address
    elif todo:
        import secrets
        from inference_server import KEY_ENV
        os.environ[KEY_ENV] = secrets.token_hex(16)
        try:
            for index in range(args.servers):
                servers.append(start_inference_server(args, output, [frozen], f'a{index or ""}'))
            for index in range(args.servers if rival else 0):
                servers.append(start_inference_server(args, output, [rival], f'o{index or ""}'))
                rivals.append(servers[-1][2])
        except BaseException:
            for process, *_ in servers:
                process.kill()
            raise
        addresses = [address for *_, address in servers if address not in rivals]

    def hunt_rule(game):
        """The game's --end-on-hunt minute (0: plays to the end)."""
        # Drawn from the seed, not seed % N: the general cycles with the seed, so a modulus picked the same generals
        # (12 Dec: every 4th = always America, China Tank and GLA Demolition). Its own stream, not Random(seed): the
        # weighted general draw (training_games) takes Random(seed)'s first number too, so under PFSP the full games
        # were exactly the generals early in FACTIONS (14 Dec: America/China/GLA always full, SWG/AFG/Infantry never).
        # full_game_every 0: none plays on (15 Dec, user: a hunt is a loss whenever it happens).
        full = args.full_game_every > 0 and random.Random(f"full-game {game['seed']}").random() < 1/args.full_game_every
        return 0.0 if args.end_on_hunt <= 0 or full else args.end_on_hunt

    def record(game, folder, summary, engine_outcome, judgement=None):
        """judgement: the post-game job's result; a time limit's verdict is its critic's last p."""
        verdict = engine_outcome
        if engine_outcome == 'time limit' and judgement and 'p_ours' in judgement:
            verdict = 'win' if judgement['p_ours'] >= 0.5 else 'loss'
        results[game['name']] = dict(game=game, outcome=engine_outcome, verdict=verdict, hunt_rule=hunt_rule(game),
                                     minutes=round(summary['frame']/FPS/60, 2),
                                     **({'critic': {k: v for k, v in judgement.items() if k != 'series'}}
                                        if judgement else {}),
                                     **({'referee': {k: v for k, v in summary['referee'].items() if k != 'chances'}} if summary.get('referee') else {}),
                                     side_stats=summary.get('side_stats'))
        cycle.save(results_path, sorted(results.values(), key=lambda r: r['game']['name']))
        print(json.dumps({'event': 'finished', 'game': game['name'], 'outcome': engine_outcome, 'verdict': verdict,
                          **({'p_ours': judgement['p_ours']} if judgement and 'p_ours' in judgement else {}),
                          'minutes': results[game['name']]['minutes']}), flush=True)

    referee_sha = args.surrender_critic and cycle.digest(args.surrender_critic)
    wanted, ceiling = read_parallel(parallel_file, args.parallel), float('inf')  # ceiling: what RAM allowed, for the rest of this run
    try:
        while todo or running or posting or waiting:
            if todo and (output/'DRAIN').exists():
                todo.clear()
                print(json.dumps({'event': 'draining', 'running': len(running)}), flush=True)
            if tree().get('available_ram_bytes', 0) < STOP_RAM:
                raise SystemExit('Under 1 GiB of RAM available; stopped. Rerun to continue.')
            wanted = read_parallel(parallel_file, wanted)
            if len(running) > 1 and tree().get('available_ram_bytes', 0) < SHED_RAM:
                game, process, family, log, _ = running.pop(newest(running))
                family.close()
                if process.poll() is None:
                    process.kill()
                process.wait()
                log.close()
                todo.append(game)  # not a failure: played again from its start, last
                ceiling = len(running)
                print(json.dumps({'event': 'shed', 'game': game['name'], 'games': ceiling}), flush=True)
            for slot in range(wanted):
                # A count, not slot numbers: after lowering it, games in higher slots finish before new ones start.
                if slot in running or not todo or len(running) >= min(wanted, ceiling) or tree().get('available_ram_bytes', 0) < START_RAM:
                    continue
                game = todo.pop(0)
                folder = output/'games'/game['name']
                if folder.exists():
                    shutil.rmtree(folder)
                profile = profile_for(slot)
                for stale in (profile/'Replays').glob('00000000*.rep'):
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                command = [sys.executable, '-B', str(ROOT/'scripts/evaluate_events.py'),
                           '--checkpoint', str(frozen), '--exe', str(engine),
                           '--observation-format', args.observation_format,
                           '--map', str(profile/'Maps'/game['map']/(game['map']+'.map')),
                           *(['--opponent-kind', 'policy', '--opponent-policy-faction', game['faction'],
                              '--opponent-apm', str(game_apm(game['faction'], None if args.faction_apm else args.apm, args.faction_apm)),
                              '--opponent-pace-bias', str(args.pace_bias),
                              *(['--opponent-delay-cap-ms', str(args.delay_cap_ms)] if args.delay_cap_ms else []),
                              *(['--opponent', str(rival), '--opponent-inference-server', rivals[slot % len(rivals)]] if rival else []),
                              *(['--opponent-rating-input'] if rival and args.rating_input else [])]
                             if args.self_play else ['--opponent-kind', 'hard_ai', '--bot-faction', game['faction']]),
                           '--learning-side', str(game['side']), '--seed', str(game['seed']),
                           '--max-frames', frames, '--ticks', '6', '--output', str(folder),
                           '--rating', str(args.rating), '--opponent-rating', str(args.opponent_rating),
                           '--faction', game.get('own', 'FactionChina'),
                           '--apm', str(game_apm(game.get('own', 'FactionChina'), None if args.faction_apm else args.apm, args.faction_apm)),
                           '--pace-bias', str(args.pace_bias), '--look-ms', str(args.look_ms),
                           *(['--delay-cap-ms', str(args.delay_cap_ms)] if args.delay_cap_ms else []),
                           '--record-replay', '--no-trajectory', '--inference-server', addresses[slot % len(addresses)],
                           *(['--export'] if meta.get('live_export') else []),
                           *(['--critic-export', '--critic-interval-ms', str(args.critic_interval_ms)]
                             if meta.get('live_export') and args.critic_snapshots else []),
                           '--mod-ini-crc', str(meta['mod_ini_crc']),
                           *(['--end-on-hunt', str(hunt_rule(game))] if hunt_rule(game) else []),
                           *(['--max-dozers', str(args.max_dozers)] if args.max_dozers else []),
                           *(['--no-cc-before', str(args.no_cc_before)] if args.no_cc_before else [])]
                if args.rating_input:
                    command += ['--rating-input']
                if args.surrender_critic:
                    command += ['--referee', addresses[slot % len(addresses)], '--referee-critic', referee_sha,
                                '--referee-opponent', str(args.opponent_age if rival else 1),
                                *(['--plays-on'] if plays_on(game['seed'], args.play_on_share) else [])]
                os.environ[PROFILE_ENV] = str(profile.resolve())
                os.environ['GENERALS_AI_MONEY_SCALE'] = str(game.get('money_scale', 1.0))  # the engine reads it at start
                log = (output/'logs'/(game['name']+'.log')).open('w', encoding='utf-8')
                process, family = runner.spawn_owned_python(command, log)
                running[slot] = (game, process, family, log, time.monotonic())
                print(json.dumps({'event': 'started', 'game': game['name'], 'slot': slot}), flush=True)
                time.sleep(2)
            for slot, (game, process, family, log, start) in list(running.items()):
                if process.poll() is None:
                    continue
                family.close()
                log.close()
                del running[slot]
                folder = output/'games'/game['name']
                if process.returncode or not (folder/'summary.json').exists():
                    failures[game['name']] = failures.get(game['name'], 0)+1
                    kept = Path(log.name).with_suffix(f".failed{failures[game['name']]}.log")  # the retry reuses the name
                    os.replace(log.name, kept)
                    print(json.dumps({'event': 'game_failed', 'game': game['name'],
                                      'attempt': failures[game['name']], 'exit': process.returncode, 'log': str(kept)}), flush=True)
                    if failures[game['name']] < 3:
                        todo.append(game)
                    continue
                (folder/'game.json').write_text(json.dumps(game))
                summary, engine_outcome = outcome(folder, game)
                if engine_outcome == 'time limit' or args.export:
                    waiting.append(game)
                else:
                    record(game, folder, summary, engine_outcome)
            # Post jobs keep pace with the live game count: a game takes ~3.8 min at 12 at once and its post job
            # ~65 s (benchmark 9 Dec 2026), so one job per 3 games, never fewer than --workers.
            while waiting and len(posting) < max(args.workers, -(-wanted//3)):
                game = waiting.pop(0)
                folder = output/'games'/game['name']
                log = (output/'logs'/(game['name']+'.post.log')).open('w', encoding='utf-8')
                process, family = runner.spawn_owned_python(
                    [sys.executable, '-B', str(ROOT/'scripts/play_vs_hard_ai.py'), 'post', str(folder), args.critic], log)
                posting[game['name']] = (game, process, family, log)
            for name, (game, process, family, log) in list(posting.items()):
                if process.poll() is None:
                    continue
                family.close()
                log.close()
                del posting[name]
                folder = output/'games'/name
                summary, engine_outcome = outcome(folder, game)
                if process.returncode or not (folder/'post.json').exists():
                    print(json.dumps({'event': 'post_failed', 'game': name, 'log': log.name}), flush=True)
                    record(game, folder, summary, engine_outcome)  # a time limit's verdict stays 'time limit'
                else:
                    record(game, folder, summary, engine_outcome, json.loads((folder/'post.json').read_text()))
            time.sleep(3)
    finally:
        for game, process, family, log, start in running.values():
            family.close()
            if process.poll() is None:
                process.kill()
            log.close()
        for game, process, family, log in posting.values():
            family.close()
            if process.poll() is None:
                process.kill()
            log.close()
        for process, log, _ in servers:
            process.kill(); process.wait(); log.close()
    (output/'DONE').touch()
    print(json.dumps({'event': 'all_games_done', **tally(results), 'results': str(results_path)}), flush=True)


if __name__ == '__main__':
    main()
