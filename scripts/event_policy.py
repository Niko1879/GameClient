"""Event policy configuration and the deployed actor, which looks at a fixed interval."""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np

import order_cleaning
from event_schedule import canonical_frame, native_deadline
from own_state import OwnState, map_side
from generals_identity import every_production
from generals_policy import (ARCHITECTURE, OBSERVATION_VERSION, PLAY_APM, PLAY_RATING, UNRATED, apm_inputs, drop_unbuyable,
                             initial_home, order_rate, rating_inputs, unbuyable_sciences)
from nn_numpy import no_grad
from replay_sequences import normalize_demonstration

PLACEMENT_MODES = ('fast', 'full_mask')

# Objects a script AI mod adds that the model never saw, read as the type it plays like, by the enemy's lobby
# faction (None: unknown). Advanced AI (6 Dec 2026): its Chinook for supply drops (Side America, shown as 'Chinook')
# is built from the vanilla, Laser and Superweapon supply centres; each general's own Chinook is a separate type.
# Air Force never gets it; were it to, it maps to the regular AFG_ Chinook, not the AirF_ Combat Chinook.
MOD_TYPE_ALIASES = {'AmericaVehicleChinookForDrops': {
    None: 'AmericaVehicleChinook', 'FactionAmerica': 'AmericaVehicleChinook',
    'FactionAmericaLaserGeneral': 'Lazr_AmericaVehicleChinook',
    'FactionAmericaSuperWeaponGeneral': 'SupW_AmericaVehicleChinook',
    'FactionAmericaAirForceGeneral': 'AFG_AmericaVehicleChinook'}}


def mod_type_aliases(enemy_faction):
    """{mod type: vocabulary type} against this enemy faction (live play and event_ingest.prepare_batch)."""
    return {name: by_faction.get(enemy_faction, by_faction[None]) for name, by_faction in MOD_TYPE_ALIASES.items()}


def alias_mod_types(observation, enemy_faction):
    """The observation with MOD_TYPE_ALIASES applied to every entity (unchanged when none occurs)."""
    aliases = mod_type_aliases(enemy_faction)

    def fix(entities):
        if not any(e['type'] in aliases for e in entities):
            return entities
        return [{**e, 'type': aliases[e['type']]} if e['type'] in aliases else e for e in entities]
    return {**observation, 'own_entities': fix(observation['own_entities']),
            'known_nonowned_entities': fix(observation['known_nonowned_entities'])}


def command_vocabulary(command_catalog):
    """Canonical commands, general's promotions and upgrades from the native catalogue."""
    commands = command_catalog['commands']
    return {'commands': sorted(name for name, info in commands.items() if info['kind'] in ('upgrade', 'ability')),
            'command_info': {name: [info['kind'], info['target']] for name, info in sorted(commands.items())},
            'command_menus': command_catalog['menus'], 'command_shortcuts': command_catalog['shortcuts'],
            'promotions': command_catalog['promotions'], 'upgrades': sorted(command_catalog['upgrades']),
            # Special powers, for v11 launch-sound cues (generals_policy.Encoder._effects).
            'powers': sorted({info['special_power'] for info in commands.values() if info.get('special_power')})}


def default_config(vocabulary, placement_mode='fast', base=None):
    config = {'types': vocabulary['types'], 'templates': vocabulary['templates'], 'menus': vocabulary['menus'],
              'commands': vocabulary['commands'], 'command_info': vocabulary['command_info'],
              'command_menus': vocabulary['command_menus'], 'command_shortcuts': vocabulary['command_shortcuts'],
              'promotions': vocabulary['promotions'], 'upgrades': vocabulary['upgrades'], 'powers': vocabulary['powers'],
              'sciences': sorted({name for names in vocabulary['promotions'].values() for name in names}),
              'architecture': ARCHITECTURE, 'observation_policy_version': OBSERVATION_VERSION,
              # Widths are model-only and never change shard columns; the rest are generals_policy.WIDTHS.
              'embedding': 64, 'map_side': 16, 'map_hidden': 128, 'max_group': 64,
              'position_bins': 256, 'angle_bins': 16,
              # The exporter's quiet grid, and how many no-op snapshots a second the shards store.
              'event_observation_ms': 100, 'snapshot_rate': .5,
              # No 'argument_loss_weights': every head weighs 1, the true full-action likelihood (user, 1 Dec 2026:
              # the hand-set defaults (angle .1, unit/target/offset .5, cell .75) matched all-1 in an A/B at 5.75
              # epochs; weighting is added deliberately when there is call for it, as a model-only config entry).
              'variant_l2': 1e-4,
              # Positions relative to references, not map coordinates (relative_positions; user, 20 Dec 2026).
              # Model-only: checkpoints without the entry are 'absolute' and read the same shards.
              'positions': 'relative',
              # The site first, then the angle from bearings at that site to the builder, both starts and the
              # nearest supply (construction_bearings; user, 21 Dec 2026). Model-only; fast placement only.
              'angle_bearings': True,
              # Weapon-set art: GLA salvage level, visible upgrade weapons (21 Dec 2026; generals_policy.weapon_art).
              'weapon_art': True,
              # Cash and the clock on plain scales too (user, 21 Dec 2026; generals_policy.scalar_inputs). Model-only.
              'plain_scalars': True,
              # USA battle plans, public once announced (user, 21 Dec 2026; Encoder._battle_plans). Model-only.
              'battle_plans': True,
              # Enemy buildings remembered in the fog, counted per type (user, 21 Dec 2026). Model-only.
              'remembered_counts': True,
              # No APM input: the policy plays at the calibrated pace the pace head and the actor's APM set
              # (generals_policy.apm_input; user, 21 Dec 2026). Model-only.
              'apm_input': False}
    # Whose games this policy plays and learns from; absent for the export, which covers every side. Model-only.
    if base is not None:
        config['base_faction'] = base
    return placement_config(every_production(config), placement_mode)


def training_config(policy, base=None):
    """A new model's config over existing shards: what shapes the stored rows (event_store.DATA_CONFIG) from the
    converter's `policy` (replay-runtime/policy.json), every model setting from default_config. policy.json is as old as
    the last format change, so a dataset that copied it whole silently missed each default added since (v16's bundle
    kept old loss weights; relative positions, weapon_art and the rest would have been dropped; 21 Dec 2026)."""
    from event_store import DATA_CONFIG
    current = default_config(policy, policy['placement_mode'], base)
    return {**{k: v for k, v in policy.items() if k in DATA_CONFIG},
            **{k: v for k, v in current.items() if k not in DATA_CONFIG}}


# Model settings default_config leaves out because absence means something; a listing must name them.
OPTIONAL_SETTINGS = ('network', 'effects', 'core_width', 'entity_width', 'entity_heads',
                     'entity_head_width', 'head_hidden', 'argument_loss_weights', 'order_cleaning', 'delay_bins', 'own_state',
                     'memory')


# What a policy knows of earlier moments (own_state.py, policy_memory.py) and its weights' prefix.
EARLIER = {'own_state': 'own_', 'memory': 'memory_'}


def with_own_state(policy, seed=0):
    """The policy with own_state.py's inputs added: their output weights are zero, everything else is the checkpoint's."""
    from generals_policy import NeuralPolicy
    config = {**policy.config, 'own_state': 1}
    added = NeuralPolicy(config, seed)
    for name, parameter in policy.parameters.items():
        added.parameters[name].data[...] = parameter.data
    if {name for name in added.parameters if name not in policy.parameters} != {name for name in added.parameters if name.startswith('own_')}:
        raise ValueError('The model differs by more than own_state')
    added.snapshot_rate = policy.snapshot_rate
    return added


def check_settings(config):
    """{setting: value} of everything but the vocabularies, for printing before a run (None: not set). Raises when a
    model setting of default_config is missing."""
    from event_store import DATA_CONFIG
    missing = sorted(k for k in default_config(config, config['placement_mode']) if k not in config)
    if missing:
        raise ValueError('The model config lacks current settings: '+', '.join(missing))
    return {**{k: None for k in OPTIONAL_SETTINGS},
            **{k: v for k, v in sorted(config.items())
               if k not in DATA_CONFIG or not isinstance(v, (dict, list))}}


def frozen_config(catalog, placement_mode='fast', base=None):
    """Fixed vocabulary from the engine handshake: every object type, menu and production choice."""
    menus = {key: sorted(values) for key, values in sorted(catalog['action_menus'].items())}
    # The engine lists each builder's first command set. A GLA worker swaps to a second one, its decoy buildings.
    for owner, names in catalog['command_catalog']['menus'].items():
        if 'Command_UpgradeGLAWorkerFakeCommandSet' in names and owner+'|build' in menus:
            decoys = owner[:-len('GLAInfantryWorker')]+'FakeGLA'
            menus[owner+'|build'] = sorted({*menus[owner+'|build'], *(
                name for name in catalog['template_catalog'].values() if name.startswith(decoys))})
    return default_config({'types': ['<unknown>'] + sorted(set(catalog['template_catalog'].values()) - {'<unknown>'}),
                           'templates': sorted({name for values in menus.values() for name in values}),
                           'menus': menus, **command_vocabulary(catalog['command_catalog'])}, placement_mode, base)


def placement_config(config, mode):
    """Fast mode trains on accepted sites and snaps locally; full-mask mode uses exact native grids."""
    if mode not in PLACEMENT_MODES:
        raise ValueError('Placement mode must be fast or full_mask')
    # placement_search 'model' (TODO #6): an illegal fast site falls back to the model's next most likely sites
    # within build_search_radius (generals_policy.placement_candidates), and live play samples the site from its
    # site_top_p nucleus (generals_policy.site_nucleus). Absent, as in checkpoints from before 20 Dec: the nearest
    # legal point and the full distribution.
    fast = mode == 'fast'
    search = ('placement_search', 'build_search_sites', 'build_search_radius', 'site_top_p')
    config = {k: v for k, v in config.items() if k not in search+(() if fast else ('angle_bearings',))}
    return dict(config, placement_mode=mode, build_snap_radius=32.0 if fast else 0.0, build_snap_step=4.0,
                **({'placement_search': 'model', 'build_search_radius': 160.0, 'site_top_p': .9} if fast else {}))


# Live play's default look interval (canonical ticks): 200 ms. Nothing about it is learned.
LOOK_TICKS = 12
# At most ten orders a second, whatever the look interval.
MIN_ORDER_TICKS = 6
# Action delay's shortest wait after an order (user, 27 Dec 2026): 0.25 s. The environment's is for experiments (1: none).
MIN_DELAY_TICKS = int(os.environ.get('GENERALS_MIN_DELAY_TICKS', 15))
# A file each actor appends one line per look to (play_headed --decisions); unset: no log.
DECISION_LOG_ENV = 'GENERALS_DECISION_LOG'
# Opt-in (order_cleaning.dozer_disarm): a dozers-only move is sent as Disarm Mines at the same point.
DOZER_DISARM_ENV = 'GENERALS_DOZER_DISARM'


def decision_line(frame, actions, trace):
    """One look, roughly: game time, P(act) at this look, and no-op or the order."""
    seconds = frame/60
    acting = trace.get('act_probability')
    head = '%02d:%04.1f  p(act) %s  ' % (seconds//60, seconds % 60, '  -  ' if acting is None else '%.3f' % acting)
    if not actions:
        return head+('no-op (no placement)' if trace.get('placement_unavailable') else 'no-op')+top_orders(trace)
    order = actions[0]
    parts = [order['kind']]
    for key in ('template', 'command', 'science'):
        if isinstance(order.get(key), str):
            parts.append(order[key])
    units = order.get('units')
    parts.append('%d unit%s' % (len(units), '' if len(units) == 1 else 's') if units else '')
    if 'target' in order:
        parts.append('-> unit %s' % order['target'])
    elif 'position' in order or 'x' in order:
        parts.append('-> point')
    return head+'  '.join(part for part in parts if part)+top_orders(trace)


def top_orders(trace):
    """The look's likeliest orders (NeuralPolicy._top_orders) on a second line, or nothing."""
    top = trace.get('top')
    return '\n           top: '+',  '.join('%s %.*f%%' % (name, 1 if p < .1 else 0, 100*p) for name, p in top) if top else ''


class EventActor:
    """One instance per player, sharing immutable weights during collection.

    The actor looks every look_ticks and decides each time whether to act (notes/wait_snapshots.md).
    Training rows are every command but only a known rate of no-op moments, so the pace they imply is
    rate x P(act)/P(no-op) orders a second, and a look acts with that pace x the time since the last look
    (NeuralPolicy.decide). The core memory advances at
    rows, as in training: at an order, and at a no-op look with probability rate x time."""
    def __init__(self, policy, seed=1, deterministic=False):
        self.policy, self.rng, self.deterministic = policy, np.random.default_rng(seed), deterministic
        # Default to an evenly matched rated game (strong play is the goal);
        # configure_ratings persists across reset(). Training includes unrated
        # games (rated flag off) since 7 Nov 2026; models from before saw only
        # rated matches, so pass None only to a model trained with them.
        self.ratings = rating_inputs(PLAY_RATING, PLAY_RATING)
        self.look_ticks = self.longest_look_ticks = LOOK_TICKS
        self.delay_cap, self.steadiness, self.wait_left = None, None, None
        self.lag_ticks = 0
        self.apm = apm_inputs(PLAY_APM)
        log = os.environ.get(DECISION_LOG_ENV)
        self.decision_log = open(log, 'a', encoding='utf-8', buffering=1) if log else None
        if log:
            policy.explain = True  # decide adds the top orders to the trace (decision_line)
        # A model trained on cleaned orders (order_cleaning) has its live guard; dozer disarm is opt-in.
        self.cleaning = order_cleaning.enabled(policy.config)
        self.unbuyable = unbuyable_sciences(policy.config)
        self.dozer_disarm = os.environ.get(DOZER_DISARM_ENV) == '1'
        self.reset()

    def reset(self):
        # The last look's frame and the next look's.
        self.last_look = None
        self.next_decision_frame = 0
        self.waits = 0  # looks without an order since the last one
        self.delays = []  # delay head: [frame, bin, its probability] of every wait drawn (RL's behaviour policy)
        self.on_the_way = []  # lag: [frame, actions] of the orders the game has not got yet
        self.order_due = False  # action delay: the next look is where the drawn delay ends
        self.home_position = None
        self.rate = 60
        self.enemy_identity = (0, 0)
        self.enemy_faction = None
        self.own_state = OwnState(self.policy.config) if self.policy.config.get('own_state') else None
        self.unit_numbers = {}  # own_state's: a number per unit id
        self.counters = Counter()
        self.last = {}
        # The policy's core LSTM state at this player's last committed row (None: game start).
        self.memory = None

    def configure_clock(self, rate):
        canonical_frame(0, rate)
        self.rate = rate

    def configure_enemy(self, faction):
        """The opponent's native faction name, as a lobby shows it; None or a random pick is unknown."""
        self.enemy_identity = self.policy.encoder.identity.player_identity(faction)
        self.enemy_faction = faction

    def configure_ratings(self, own=PLAY_RATING, opponent=PLAY_RATING):
        """Pre-match ratings to condition on (default: an evenly matched rated game).

        None marks a side unrated (rated flag off); pass it only to a model
        trained with unrated matches (selection since 7 Nov 2026)."""
        self.ratings = rating_inputs(own, opponent)

    def configure_apm(self, apm=PLAY_APM):
        """The pace to play at, as the model's APM input (commands per minute); None is unknown."""
        self.apm = apm_inputs(apm)

    def configure_look(self, milliseconds=1000*LOOK_TICKS/60, longest=None):
        """Game time between looks: reaction time and compute. 100-200 ms by design.

        longest (user, 27 Dec 2026): that interval holds after an order only and doubles with every look that waits,
        up to this many ms: 200, 400, 800, 1000. Half of human orders come under 450 ms after the last one, so the
        looks go where orders do; an order starts again at the short interval."""
        ticks = round(milliseconds*60/1000)
        most = ticks if longest is None else round(longest*60/1000)
        if not 1 <= ticks <= most <= 60:
            raise ValueError('The look interval must be in 17..1000 ms, the longest one no shorter')
        self.look_ticks, self.longest_look_ticks = ticks, most

    def configure_delay(self, longest, steadiness=None):
        """Action delay (user, 27 Dec 2026) instead of looks that act or wait: at an order the time to the next one is
        drawn from the pace head (exponential, what it was trained on, at that same state), the actor sleeps until
        then, looks and orders. A draw past `longest` ms (250..6000) sleeps that long, looks without ordering and draws
        again from that state: an exponential has no memory, so the order rate stays the pace's. None: off.

        A policy with a delay head (network_alphastar 'delay_bins') draws the wait from that head's odds after each order
        instead; what is left of it at `longest` carries over the same way.

        steadiness: not that head: the delays are gamma with this shape: the same mean, less random the higher (1: exponential). In a
        kiting test the randomness of the delays cost more Humvees than their mean (micro_map.py). Such a draw does have
        a memory: what is left of it at `longest` carries over, at the pace of the new state.

        The delay is not in the log-probabilities: self.delays keeps what the delay head drew, its frame and its
        probability (evaluate_events writes them to delays.json for RL)."""
        ticks = None if longest is None else round(longest*60/1000)
        if ticks is not None and not MIN_DELAY_TICKS <= ticks <= 360:
            raise ValueError('The longest action delay must be in 250..6000 ms')
        if steadiness is not None and not 1 <= steadiness <= 100:
            raise ValueError('Delay steadiness must be in 1..100')
        self.delay_cap, self.steadiness, self.wait_left = ticks, steadiness, None

    def configure_lag(self, milliseconds=0):
        """The model on a server (user, 29 Dec 2026): an order reaches the game this long after the look it was decided
        on, the game going on meanwhile. The looks keep their times, so the order rate stays; a look before an order has
        arrived does not show it. 0..2000 ms."""
        if not 0 <= milliseconds <= 2000:
            raise ValueError('The lag must be in 0..2000 ms')
        self.lag_ticks = round(milliseconds*60/1000)

    def _delay(self, encoded, trace):
        """Ticks to the next look; order_due: whether it orders."""
        if trace.get('pace') is None:
            raise ValueError('Action delay needs a live policy with a pace head')
        # The wait in mean delays: used up at the pace of each state it passes through.
        if self.wait_left is None:
            odds = trace.pop('delay_odds', None)
            if odds is None or self.steadiness is not None:
                steadiness = self.steadiness or 1.
                self.wait_left = self.rng.gamma(steadiness, 1/steadiness)
            else:
                from generals_policy import DELAY_LOW, delay_edges
                edges = delay_edges(len(odds))
                edges = [DELAY_LOW/2, *edges, edges[-1]*1.5]
                bin_ = int(self.rng.choice(len(odds), p=np.asarray(odds)/sum(odds)))
                # Even in log time inside the bin; in the player's mean orders, then in mean delays at this pace.
                self.wait_left = edges[bin_]*(edges[bin_+1]/edges[bin_])**self.rng.random()*trace['delay_scale']
                trace['delay_bin'] = bin_
                trace['delay_probability'] = odds[bin_]/sum(odds)
        mean = 60/(order_rate(encoded)*math.exp(trace['pace']))
        ticks = self.wait_left*mean
        self.order_due = ticks <= self.delay_cap
        self.wait_left = None if self.order_due else self.wait_left-self.delay_cap/mean
        return max(MIN_DELAY_TICKS, round(ticks)) if self.order_due else self.delay_cap

    @property
    def next_deadline_native(self):
        return native_deadline(min([self.next_decision_frame, *(due for due, _ in self.on_the_way)]), self.rate)

    def act(self, observation, terrain, frame):
        frame = canonical_frame(frame, self.rate)
        arrived = []
        while self.on_the_way and self.on_the_way[0][0] <= frame:
            arrived += self.on_the_way.pop(0)[1]
        if frame < self.next_decision_frame:
            self.counters['skipped_inferences'] += 1
            return arrived
        actions = self._look(observation, terrain, frame)
        if self.lag_ticks and actions:
            self.on_the_way.append((frame+self.lag_ticks, actions))
            return arrived
        return arrived+actions

    def _look(self, observation, terrain, frame):
        encoded = self._encode(observation, terrain, frame)
        elapsed = self.look_ticks if self.last_look is None else frame-self.last_look
        # Snapshots the training rows would hold in this time: the action rate, and the memory's commit rate.
        expected = self.policy.snapshot_rate*elapsed/60
        # Action delay: this look orders for certain, or not at all.
        snapshots = expected if self.delay_cap is None else 1e9 if self.order_due else 1e-9
        seconds = frame/60
        if self.own_state is not None:
            tracks = [self.unit_numbers.setdefault(entity['id'], len(self.unit_numbers)) for entity in encoded['entities']]
            tracks += [-1]*(len(encoded['numeric'])-len(tracks))  # the dummy of an empty look
            encoded['own_state'] = self.own_state.view(encoded, tracks, seconds, map_side(self.policy.config))
        with no_grad():
            actions, trace, memory, value, logp, entropy = self.policy.decide(
                encoded, self.memory, rng=self.rng, deterministic=self.deterministic, snapshots=snapshots)
        if actions and self.cleaning:
            rule = order_cleaning.redundant(self.policy.config, {'target': trace, 'encoded': encoded})
            if rule is not None:  # never trained on, so never sent: this look waits
                self.counters['suppressed:'+rule] += 1
                actions, trace = [], {**trace, 'suppressed': rule}
        if actions and self.own_state is not None:
            self.own_state.order(trace, tracks, seconds)
        if self.dozer_disarm:
            actions = [order_cleaning.dozer_disarm(self.policy.config, encoded, action) for action in actions]
        self.last_look = frame
        self.waits = 0 if actions else self.waits+1
        fresh = self.delay_cap is not None and self.wait_left is None
        self.next_decision_frame = frame + (self._delay(encoded, trace) if self.delay_cap is not None else
                                            max(self.look_ticks, MIN_ORDER_TICKS) if actions else
                                            min(self.look_ticks << min(self.waits, 6), self.longest_look_ticks))
        if fresh and 'delay_bin' in trace:
            self.delays.append([frame, trace['delay_bin'], round(trace['delay_probability'], 6)])
        # A memory steps at orders only: the rows it trains on.
        if actions or not self.policy.config.get('memory') and self.rng.random() < expected:
            self.memory = memory
            self.counters['memory_commits'] += 1
        self._decided(encoded, trace, frame, actions, value, logp, entropy)
        if self.decision_log is not None:
            self.decision_log.write(decision_line(frame, actions, trace)+'\n')
        self.counters['science_purchases'] += sum(action['kind'] == 'science' for action in actions)
        return actions

    def _encode(self, observation, terrain, frame):
        observation = normalize_demonstration({'frame': 0, 'hold_ticks': 0,
            'observation': observation}, self.rate)['observation']
        observation = alias_mod_types(observation, self.enemy_faction)
        if self.home_position is None:
            self.home_position = initial_home(observation)
        encoded = self.policy.encoder.encode(observation, terrain, frame, home_position=self.home_position,
            source_ticks_per_second=self.rate)
        drop_unbuyable(encoded, self.unbuyable)
        encoded['event_rate'] = self.rate
        encoded['enemy_identity'] = self.enemy_identity
        # Only a model trained with the rating input is conditioned: config rating_input (default off), or a
        # policy flagged rating_input=True by its loader (trained with GENERALS_RATING_INPUT=1, which the
        # config does not record; evaluate_events --rating-input).
        rated = self.policy.config.get('rating_input', False) or getattr(self.policy, 'rating_input', False)
        encoded['ratings'] = self.ratings if rated else UNRATED
        encoded['apm'] = self.apm
        if self.policy.config['placement_mode'] == 'full_mask':
            if not hasattr(self, 'placement_query'):
                raise ValueError('Placement-aware event actor needs a placement-capable environment')
            encoded['placement_query'] = self.placement_query
        return encoded

    def _decided(self, encoded, trace, frame, actions, value, logp, entropy):
        self.counters['decisions'] += 1
        self.counters['commands' if actions else 'defers'] += 1
        self.last = {'encoded': encoded, 'trace': trace, 'frame': frame,
                     'value': float(value.data), 'logp': float(logp.data), 'entropy': float(entropy.data)}

    def feedback(self, feedback):
        for result in feedback:
            self.counters['accepted' if result['accepted'] else 'rejected'] += 1
            if result.get('placement_adjusted'):
                self.counters['placement_adjusted'] += 1
                self.counters['placement_distance_total'] += result.get('placement_distance', 0)
                if result.get('placement_distance', 0) > 100:  # a move the builder must walk (placement search, #6)
                    self.counters['placement_moved_over_100'] += 1
            if result.get('placement_rotated'):  # built at another angle than drawn (the search turned it to fit)
                self.counters['placement_rotated'] += 1
                if not result.get('placement_distance'):
                    self.counters['placement_rotated_in_place'] += 1
            # Build orders and their failures, for placement search comparisons (TODO #6).
            if result.get('action', {}).get('kind') == 'build':
                self.counters['build_orders'] += 1
                if not result['accepted']:
                    self.counters['build_rejected:'+str(result.get('reason', 'unknown'))[:48]] += 1
