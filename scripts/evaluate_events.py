"""Play an event-policy checkpoint against Hard AI, a human, or another checkpoint."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shutil import copy2

from engine_runtime import PROFILE_ENV, isolation_profile
from event_policy import LOOK_TICKS
from generals_env import GeneralsEnv, run_episode
from generals_policy import PLAY_APM, PLAY_RATING
from prepared_io import _digest, _write_json
from replay_bootstrap import check_live_provenance, check_live_rules


def rating_view(own, other, view):
    """(own, opponent) rating inputs for one actor: 'true' sees the other side's rating,
    'mirror' assumes an evenly matched game at its own rating (isolates own-rating effects)."""
    return (own, other) if view == 'true' else (own, own)


def configure_timing(actor, apm, look_ms, longest_look_ms=None, delay_cap_ms=None, steadiness=None):
    """The policy's APM input and look intervals, or (delay_cap_ms) its action delay."""
    actor.configure_apm(PLAY_APM if apm is None else apm)
    # An older version's player (--opponent-code) takes the plain interval only.
    actor.configure_look(look_ms, **({} if longest_look_ms is None else {'longest': longest_look_ms}))
    if delay_cap_ms:
        actor.configure_delay(delay_cap_ms, **({} if steadiness is None else {'steadiness': steadiness}))


def evaluate(args, *, profile_source=None, write_trajectory=True):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    if profile_source is not None:
        profile = isolation_profile(profile_source, output/'profile')
        source_map = Path(args.map)
        if source_map.is_relative_to(profile_source/'Maps'):
            args.map = str(profile/source_map.relative_to(profile_source))
        else:
            destination = profile/'Maps'/source_map.stem
            destination.mkdir(parents=True, exist_ok=True)
            for source in source_map.parent.glob(source_map.stem+'.*'):
                copy2(source, destination/source.name)
            args.map = str(destination/source_map.name)
        os.environ[PROFILE_ENV] = str(profile.resolve())
    from policy_checkpoints import actor_class, live_policy, load_policy, read_document
    device = getattr(args, 'device', None) or ('cuda' if args.headed else None)

    def load(path, rating_input, server, **mix):
        """The playing policy: on the inference server (batched, no weights here), or loaded in this process."""
        if server:
            from inference_server import remote_policy
            host, port = server.rsplit(':', 1)
            policy = remote_policy((host, int(port)), path, **mix)
        else:
            policy, _, _ = load_policy(path, optimizer=False)
        policy.rating_input = rating_input
        if server:
            return policy
        # Without a device, headless games use the NumPy reference policy (the comparison network has none).
        if device is None and not policy.config.get('network'):
            return policy
        return live_policy(policy, device=device or 'cpu')

    # Only the deployment is kept: the document's training sources (~280 MB of JSON, ~0.5 GB as objects) are not
    # held for the whole game (6 Dec 2026: most of a game process's RAM).
    deployment = read_document(args.checkpoint)['metadata']['deployment']
    if args.mod_ini_crc is not None:  # a script AI mod's rules, declared by the caller (play_vs_hard_ai --mod)
        deployment = {**deployment, 'engine_ini_crc': args.mod_ini_crc}
    mix = {} if not args.production else dict(groups=args.production_groups, production=load(
        args.production, args.rating_input, args.production_server or args.inference_server))
    policy = load(args.checkpoint, args.rating_input, getattr(args, 'inference_server', None), **mix)
    keep = write_trajectory and not args.no_trajectory
    observation_format = getattr(args, 'observation_format', 'json')
    # Without a trajectory file only our players' observations are decoded, each when the policy looks.
    with GeneralsEnv(args.exe, log_path=output/'engine.log', headed=args.headed, observation_format=observation_format,
                     observe='controlled' if not keep and observation_format == 'binary' else 'all') as env:
        engine_sha256 = _digest(args.exe)
        if args.headed:
            # The explicitly chosen local engine includes the headed bridge.
            check_live_rules(env.metadata, deployment)
        else:
            check_live_provenance(env.metadata, engine_sha256, deployment)
        policy.constant_pace, policy.pace_bias = args.constant_pace, args.pace_bias
        policy.choice_floor, policy.place_top_p = args.choice_floor, args.place_top_p
        actors = [actor_class(policy)(policy, args.seed, deterministic=args.deterministic)]
        actors[0].configure_ratings(*rating_view(args.rating, args.opponent_rating, args.rating_view))
        configure_timing(actors[0], args.apm, args.look_ms, args.longest_look_ms, args.delay_cap_ms,
                         args.delay_steadiness)
        actors[0].configure_lag(args.lag_ms)
        foreign = None
        if args.opponent_kind == 'policy':
            if getattr(args, 'opponent_code', None):
                from foreign_player import ForeignActor
                foreign = ForeignActor(args.opponent_code, args.opponent, seed=args.seed+1, faction=args.opponent_policy_faction,
                                       deterministic=args.deterministic, rating_input=args.opponent_rating_input,
                                       constant_pace=args.opponent_constant_pace, pace_bias=args.opponent_pace_bias,
                                       device=device or 'cpu', server=args.opponent_inference_server)
                actors.append(foreign)
            else:
                other = load(args.opponent or args.checkpoint,
                             args.opponent_rating_input if args.opponent else args.rating_input,
                             getattr(args, 'opponent_inference_server', None) or getattr(args, 'inference_server', None))
                other.constant_pace, other.pace_bias = args.opponent_constant_pace, args.opponent_pace_bias
                actors.append(actor_class(other)(other, args.seed+1, deterministic=args.deterministic))
            actors[1].configure_ratings(*rating_view(args.opponent_rating, args.rating, args.rating_view))
            configure_timing(actors[1], args.opponent_apm,
                             args.look_ms if args.opponent_look_ms is None else args.opponent_look_ms,
                             args.opponent_longest_look_ms, args.opponent_delay_cap_ms, args.opponent_delay_steadiness)
            if args.opponent_lag_ms:
                actors[1].configure_lag(args.opponent_lag_ms)
            if args.learning_side == 1:
                actors.reverse()
        policy_factions = None
        if (args.faction, args.opponent_policy_faction) != ('FactionChina', 'FactionChina'):
            policy_factions = ['FactionChina', 'FactionChina']
            policy_factions[args.learning_side] = args.faction
            policy_factions[1-args.learning_side] = args.opponent_policy_faction
        # Per-player stats as the game runs (play_head_to_head's side stats), with or without a trajectory file.
        from game_stats import SideStats
        stats = {}

        no_cc_sell = os.environ.get('GENERALS_NO_CC_SELL') == '1'  # side experiment (generals_policy's sell mask)
        command_centers = {}

        def on_transition(observations, next_observations, next_frame, feedback, actions):
            if no_cc_sell:
                for player, observation in next_observations.items():
                    command_centers[str(player)] = {e['id'] for e in observation.get('own_entities', ())
                                                    if e['type'].endswith('CommandCenter')}
            for player in next_observations:
                stats.setdefault(player, SideStats(player)).update(observations, next_observations, next_frame,
                                                                   feedback, actions)
            frames[0] = next_frame
        frames = [0]

        def hunted(state, terrain):  # locked out: no dozer and no Command Center (one rebuilt can make dozers again)
            if frames[0] < args.end_on_hunt*60*60 and any(s.locked_out for s in stats.values()):
                return 'hunted'

        def veto(actions):
            """The dozer curriculum's rules: no dozer beyond --max-dozers, no Command Center before --no-cc-before."""
            kept = {}
            for player, batch in actions.items():
                side, out = stats.get(str(player)), []
                for action in batch or ():
                    if not isinstance(action, dict):
                        out.append(action)
                        continue
                    template = str(action.get('template', ''))
                    if (args.max_dozers and action.get('kind') == 'train' and template.endswith('VehicleDozer')
                            and side is not None and side.dozers_committed() >= args.max_dozers):
                        continue
                    if (action.get('kind') == 'build' and template.endswith('CommandCenter')
                            and frames[0] < args.no_cc_before*60*60):
                        continue
                    if no_cc_sell and action.get('kind') == 'sell':
                        ccs = command_centers.get(str(player), set())
                        units = [u for u in action.get('units', ()) if u not in ccs]
                        if not units:
                            continue
                        action = dict(action, units=units)
                    out.append(action)
                kept[player] = out
            return kept
        referee = None
        if args.referee:
            from inference_server import remote_critic
            from surrender import Referee
            host, port = args.referee.rsplit(':', 1)
            config, ask = remote_critic((host, int(port)), args.referee_critic)
            referee = Referee(ask, config, lambda: [env.controlled_players[side] for side in (args.learning_side, 1-args.learning_side)],
                              args.referee_opponent, env.metadata['ticks_per_second'], args.plays_on)
        summary = run_episode(env, actors, args.map, seed=args.seed, max_frames=args.max_frames,
                              ticks=args.ticks, trajectory=output/'episode.jsonl' if keep else None,
                              opponent_kind=args.opponent_kind,
                              opponent_faction=args.bot_faction, learning_side=args.learning_side,
                              record_replay=args.record_replay, policy_factions=policy_factions,
                              export=output/'episode.rep.training.bin' if args.export else None,
                              critic_export=output/'episode.rep.critic.bin' if args.critic_export else None,
                              on_transition=on_transition, stop=referee or (hunted if args.end_on_hunt > 0 else None),
                              veto=veto if args.max_dozers or args.no_cc_before or no_cc_sell else None,
                              critic_interval_ms=args.critic_interval_ms if args.critic_export else None,
                              # Both sides wait on the inference server at once (one network round trip per look).
                              concurrent_sides=bool(getattr(args, 'inference_server', None)) and not args.headed)
        if foreign:
            foreign.close()
            summary['opponent_code'] = str(args.opponent_code)
        if referee:
            summary['referee'] = referee.result()
        summary['side_stats'] = {player: s.result() for player, s in stats.items()}
        if getattr(env, 'compared', 0):  # --observation-format both: each one equal to its JSON observation
            summary['binary_observations_checked'] = env.compared
        if args.headed and args.keep_window and not summary['truncated']:
            print('Match finished. Close the game window to return to the launcher.', flush=True)
            env.process.wait()
    if args.record_replay:
        # The engine wrote the private profile's Last Replay; keep it with the episode.
        # Concurrent engines suffix it with _InstanceNN; a private profile has only this one.
        written = list((Path(os.environ[PROFILE_ENV])/'Replays').glob('00000000*.rep'))
        if len(written) != 1:
            raise RuntimeError('Expected exactly one replay in the private profile')
        os.replace(written[0], output/'episode.rep')
        if args.critic_snapshots:
            from critic_export import live_snapshots
            from harvest_china_replays import parse_replay
            export = output/'episode.rep.critic.bin'
            live_snapshots(export, Path(args.critic_snapshots), parse_replay((output/'episode.rep').read_bytes(), allow_ai=True)['exe_crc'])
            export.unlink()
    summary.update(checkpoint_sha256=_digest(args.checkpoint), engine_sha256=engine_sha256,
                   map_sha256=_digest(args.map), seed=args.seed, ticks=args.ticks, deterministic=args.deterministic,
                   factions=dict(checkpoint=args.faction, opponent=args.opponent_policy_faction),
                   ratings=dict(checkpoint=args.rating, opponent=args.opponent_rating, view=args.rating_view,
                                checkpoint_input=args.rating_input, opponent_input=args.opponent_rating_input),
                   apm=dict(checkpoint=args.apm, opponent=args.opponent_apm), look_ms=args.look_ms,
                   **({} if (args.opponent_look_ms, args.longest_look_ms, args.opponent_longest_look_ms) == (None,)*3 else
                      {'looks': dict(opponent=args.opponent_look_ms, longest=args.longest_look_ms,
                                     opponent_longest=args.opponent_longest_look_ms)}),
                   **({} if not (args.delay_cap_ms or args.opponent_delay_cap_ms) else
                      {'delay_cap_ms': dict(checkpoint=args.delay_cap_ms, opponent=args.opponent_delay_cap_ms)}),
                   **({'lag_ms': dict(checkpoint=args.lag_ms, opponent=args.opponent_lag_ms)}
                      if args.lag_ms or args.opponent_lag_ms else {}),
                   **({} if (args.delay_steadiness, args.opponent_delay_steadiness) == (None, None) else
                      {'delay_steadiness': dict(checkpoint=args.delay_steadiness, opponent=args.opponent_delay_steadiness)}),
                   **({'choices': dict(floor=args.choice_floor, place_top_p=args.place_top_p)} if args.choice_floor or args.place_top_p else {}),
                   constant_pace=dict(checkpoint=args.constant_pace, opponent=args.opponent_constant_pace),
                   pace_bias=dict(checkpoint=args.pace_bias, opponent=args.opponent_pace_bias))
    if args.production:
        summary['production'] = dict(sha256=_digest(args.production), groups=args.production_groups)
    # The waits the delay heads drew, by engine player: the behaviour policy's record for RL (event_policy._delay).
    if any(getattr(actor, 'delays', None) for actor in actors):
        _write_json(output/'delays.json', {str(player): actor.delays for player, actor in
                                           zip(summary['controlled_players'], actors) if getattr(actor, 'delays', None)})
    _write_json(output/'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = make_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    evaluate(args)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--headed', action='store_true', help='Run windowed at normal speed with GPU inference')
    parser.add_argument('--device', help='Torch inference device (cuda = the ROCm/CUDA GPU, cpu); default: headless '
                        'games use the NumPy policy, headed games cuda')
    parser.add_argument('--keep-window', action='store_true', help='Keep a headed game open after victory or defeat')
    parser.add_argument('--observation-format', choices=('json', 'binary', 'both'), default='json',
                        help="Headless: the engine's observation encoding (generals_env.GeneralsEnv); binary needs an "
                             'engine with TrainingObservationBinary (replay_bootstrap.LIVE_ENGINES)')
    parser.add_argument('--inference-server', metavar='HOST:PORT',
                        help='Decide on inference_server.py (batched across games; key in GENERALS_INFERENCE_KEY): this '
                             'process only encodes, and loads no weights or torch')
    parser.add_argument('--opponent-inference-server', metavar='HOST:PORT',
                        help='The --opponent side\'s server (default: --inference-server), so each model batches alone')
    parser.add_argument('--production', metavar='CHECKPOINT', help='This model decides all of the --checkpoint side but unit control: '
                        'training, building, upgrades, sciences, sales, rally points (production.py); needs --inference-server')
    parser.add_argument('--production-server', metavar='HOST:PORT', help="The --production model's server (default: --inference-server)")
    from production import GROUPS
    parser.add_argument('--production-groups', nargs='+', choices=tuple(GROUPS), help='Only these from --production (default: all)')
    parser.add_argument('--no-trajectory', action='store_true',
                        help='Write no episode.jsonl (~0.5 GB per 2 game minutes); summary.json still has the side stats')
    parser.add_argument('--opponent-kind', choices=('policy', 'hard_ai', 'human'), default='hard_ai')
    parser.add_argument('--opponent', help='Opponent checkpoint for policy games; defaults to the same checkpoint')
    parser.add_argument('--opponent-code', metavar='DIR', help="The --opponent plays on this older checkout's scripts folder, "
                        'in its own process (foreign_player.py); its --opponent-inference-server must be that code\'s too')
    parser.add_argument('--bot-faction', default='random', help='random or an engine faction name')
    parser.add_argument('--learning-side', type=int, choices=(0, 1), default=0)
    from generals_identity import PLAYER_FACTIONS
    parser.add_argument('--faction', choices=tuple(PLAYER_FACTIONS), default='FactionChina',
                        help='Faction of the checkpoint side')
    parser.add_argument('--opponent-policy-faction', choices=tuple(PLAYER_FACTIONS), default='FactionChina',
                        help='Faction of the --opponent side in policy games')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--mod-ini-crc', type=int, help='Expect this live INI CRC instead of the deployment one: a '
                        'declared INI mod (play_vs_hard_ai --mod); the engine itself must still match')
    parser.add_argument('--max-frames', type=int, default=36000)
    parser.add_argument('--ticks', type=int, default=6)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--rating', type=float, default=PLAY_RATING, help='Rating input of the --checkpoint side')
    parser.add_argument('--opponent-rating', type=float, default=PLAY_RATING, help='Rating input of the --opponent side')
    parser.add_argument('--apm', type=float, help='APM input of the --checkpoint side (default %d)' % PLAY_APM)
    parser.add_argument('--opponent-apm', type=float, help='The same for the --opponent side')
    parser.add_argument('--constant-pace', action='store_true', help='The --checkpoint side acts at its APM input rate '
                        'in every state, never choosing no-op (pace off; a forced rate for other policies)')
    parser.add_argument('--opponent-constant-pace', action='store_true', help='The same for the --opponent side')
    parser.add_argument('--pace-bias', type=float, default=0., help='Paced networks: add this to the pace head, '
                        'multiplying the --checkpoint side\'s order rate by exp(bias) in every state (APM input unchanged)')
    parser.add_argument('--opponent-pace-bias', type=float, default=0., help='The same for the --opponent side')
    parser.add_argument('--look-ms', type=float, default=1000*LOOK_TICKS/60, help='Game time between looks of both sides')
    parser.add_argument('--opponent-look-ms', type=float, help='Another look interval for the --opponent side')
    parser.add_argument('--longest-look-ms', type=float, help='The --checkpoint side keeps its look interval after an '
                        'order only and doubles it with every look that waits, up to this')
    parser.add_argument('--opponent-longest-look-ms', type=float, help='The same for the --opponent side')
    parser.add_argument('--delay-cap-ms', type=float, help='Action delay: the --checkpoint side draws the time to its '
                        'next order from the pace head and sleeps until then, at most this long before it looks and draws '
                        'again (EventActor.configure_delay); the look intervals are not used')
    parser.add_argument('--opponent-delay-cap-ms', type=float, help='The same for the --opponent side')
    parser.add_argument('--delay-steadiness', type=float, help='Action delay: the same mean delays, less random the '
                        'higher (gamma shape; default 1: exponential)')
    parser.add_argument('--choice-floor', type=float, help='The --checkpoint side never takes an order, unit, target or place less than this '
                        'share as likely as the likeliest (NeuralPolicy.choice_floor)')
    parser.add_argument('--place-top-p', type=float, help='Its moves, attack-moves, guards and rally points go only to the likeliest '
                        'places that hold this share of the odds')
    parser.add_argument('--opponent-delay-steadiness', type=float, help='The same for the --opponent side')
    parser.add_argument('--lag-ms', type=float, default=0., help="The --checkpoint side's orders reach the game this long "
                        'after the look they were decided on, as from a model on a server (EventActor.configure_lag)')
    parser.add_argument('--opponent-lag-ms', type=float, default=0., help='The same for the --opponent side')
    parser.add_argument('--rating-input', action='store_true',
                        help='The --checkpoint model was trained with the rating input (GENERALS_RATING_INPUT=1)')
    parser.add_argument('--opponent-rating-input', action='store_true',
                        help='The --opponent model was trained with the rating input')
    parser.add_argument('--rating-view', choices=('true', 'mirror'), default='true',
                        help="Opponent rating each actor conditions on: the other side's (true) or its own (mirror)")
    parser.add_argument('--record-replay', action='store_true',
                        help=f'Also save a viewable episode.rep; requires a private profile in {PROFILE_ENV}')
    parser.add_argument('--critic-export', action='store_true',
                        help="With --record-replay: the engine also writes the critic's export live (OUTPUT/"
                             "episode.rep.critic.bin: every player, 10 s), so no critic playback is needed")
    parser.add_argument('--critic-snapshots', metavar='FILE', help='With --critic-export: keep its snapshots here (critic_export.snapshots) '
                        'instead of the export')
    parser.add_argument('--export', action='store_true',
                        help="With --record-replay: the engine writes the replay's export live (OUTPUT/"
                             "episode.rep.training.bin, as a playback export names it), so no export playback is needed")
    parser.add_argument('--referee', metavar='HOST:PORT', help='Self-play: the inference server whose critic says when a side has lost (surrender.py)')
    parser.add_argument('--referee-critic', help="That critic's sha256")
    parser.add_argument('--referee-opponent', type=int, default=1, help='critic.WHO code of the other side: 1 the same model, 2 the one before, 3 older')
    parser.add_argument('--plays-on', action='store_true', help='Play to the end all the same, noting who would have surrendered and when')
    parser.add_argument('--end-on-hunt', type=float, default=0.0, metavar='MINUTES',
                        help="RL dozer curriculum: end the episode (summary 'ended': 'hunted') when a controlled player "
                             "is locked out (no dozer, no Command Center) before this game minute; 0: never")
    parser.add_argument('--critic-interval-ms', type=int, default=10000,
                        help="With --critic-export: the critic's snapshot interval (the RL critic's per-decision values)")
    parser.add_argument('--max-dozers', type=int, default=0,
                        help='RL dozer curriculum: drop dozer train orders once this many dozers are alive or on order')
    parser.add_argument('--no-cc-before', type=float, default=0.0, metavar='MINUTES',
                        help='RL dozer curriculum: drop Command Center build orders before this game minute')
    return parser


def validate_args(parser, args):
    if (args.export or args.critic_export) and (not args.record_replay or getattr(args, 'observation_format', 'json') != 'binary' or args.headed):
        parser.error('--export needs --record-replay, binary observations and a headless engine')
    if args.record_replay and not os.environ.get(PROFILE_ENV):
        parser.error(f'--record-replay needs {PROFILE_ENV} so the user profile Last Replay is untouched')
    if args.critic_snapshots and not args.critic_export:
        parser.error('--critic-snapshots needs --critic-export')
    if not 1 <= args.ticks <= 600 or args.max_frames < 1:
        parser.error('ticks must be 1..600 and max-frames positive')
    if (args.headed and args.opponent_kind == 'policy') or (not args.headed and args.opponent_kind == 'human'):
        parser.error('Headed games support human or Hard AI opponents. Headless games support policy or Hard AI.')
    if args.opponent_code and (args.opponent_kind != 'policy' or not args.opponent):
        parser.error('--opponent-code needs --opponent-kind policy and an --opponent')
    if args.production and not args.inference_server:
        parser.error('--production needs --inference-server')
    if args.opponent_policy_faction != 'FactionChina' and args.opponent_kind != 'policy':
        parser.error('--opponent-policy-faction requires --opponent-kind policy')


if __name__ == '__main__':
    # GENERALS_AI_CPROFILE=FILE: profile this game's process into FILE (pstats), for throughput passes.
    if os.environ.get('GENERALS_AI_CPROFILE'):
        import cProfile
        cProfile.run('main()', os.environ['GENERALS_AI_CPROFILE'])
    else:
        main()
