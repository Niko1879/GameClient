"""AlphaGenerals event policy: encoder, factual action masks, teacher targets and NumPy inference.

The network is StarCraft Commander's (SCC, ICML 2021, supplement Fig. 4; notes/plan.md §1): a
group transformer over own, enemy, neutral and effect tokens, attention pooling, a spatial
ResNet, a residual LSTM core stepped once per decision, and independent heads conditioned on
one flat selected action. The PyTorch learner (torch_policy_v3.py) trains these same parameters
on whole episodes; this module is the test reference.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from collections import OrderedDict
import threading

import numpy as np

from event_schedule import grid_ticks
from generals_identity import (IdentityHierarchy, in_production_scope, policy_factions, production_twin,
                               validate_production_scope)
from nn_numpy import Adam, Tensor, categorical, concatenate, conv2d, conv_transpose2d, scatter_sum, tensor

# v6 (re-export, Nov 2026): logit caps on every head (exact shift gradient), weapon/armour inputs,
# full production queue, visible-only enemies (observation v10). Older models
# play from their own code snapshot (their run's sources.zip), never through compatibility branches.
# The name is the stored data's contract (config architecture, part of the feature key).
ARCHITECTURE = 'generals-relational-v6-event'
OBSERVATION_VERSION = 13
KINDS = ('wait', 'move', 'attack_move', 'attack', 'stop', 'sell', 'build', 'train', 'rally', 'dock',
         'resume_construction', 'upgrade', 'ability', 'enter', 'exit', 'evacuate',
         'guard', 'guard_air', 'cancel_production', 'cancel_construction', 'scatter', 'add_waypoint',
         'force_attack', 'force_attack_ground', 'repair', 'get_repaired', 'science')
# Decisions without units: no-op, and a general's promotion (user, 22 Dec 2026: the model buys its own; a script
# did before). Their rows score the selected action only, no argument head.
UNITLESS_KINDS = ('wait', 'science')
# Ability commands add an entity target or a position according to their command.
TARGET_KINDS = ('attack', 'dock', 'resume_construction', 'enter', 'force_attack', 'repair', 'get_repaired')
BUILDER_KINDS = ('build', 'resume_construction')
GUARD_KINDS = ('guard', 'guard_air')
GROUP_KINDS = ('move', 'attack_move', 'attack', 'stop', 'sell', 'dock', 'ability', 'enter', 'exit', 'evacuate',
               'cancel_construction', 'scatter', 'add_waypoint', 'force_attack', 'force_attack_ground',
               'repair', 'get_repaired') + GUARD_KINDS
SPATIAL_KINDS = ('move', 'attack_move', 'build', 'rally', 'add_waypoint', 'force_attack_ground') + GUARD_KINDS
# Native build-queue buttons; cancel_production chooses one occupied slot.
QUEUE_SLOTS = 9
# Owned actor/observable target pairs exported by the engine for each kind.
PAIR_FIELDS = {'dock': 'dock_targets', 'enter': 'enter_targets', 'repair': 'repair_targets',
               'get_repaired': 'repair_depots'}
COMMAND_KINDS = ('upgrade', 'ability')
# Position, health, ownership, construction, the production queue (current item's progress), cooldown, under attack,
# motion, facing, veterancy, supply boxes, firing now and capturable (by me; for my own buildings, by an enemy: the
# engine's capture rules, seen units only). No ghost age, poisoned or burning (user review, 26 Nov).
# Then (v13, user 4 Dec) what the screen draws on a seen unit, each copying the client's draw condition: the
# disabled icon (one icon for hacked/EMP/subdued/paralyzed/underpowered: no type), a sold building's scaffold coming
# down, a capture flash or hack stream or laser landing on it, and its stealth look (stealthed: own see-through or
# detected; detected: the overlay). The drawn links (ability_target, firing_at) are unit_tasks relations.
STATUS_FIELDS = ('disabled_icon', 'selling', 'ability_targeted', 'stealthed', 'detected')
ENTITY_FEATURES = 23+len(STATUS_FIELDS)
# Divides world units per second, so a fast ground unit is near 1.
VELOCITY_SCALE = 100
# Numeric columns read back when building model inputs.
HEALTH_COLUMN, CONSTRUCTED_COLUMN = 3, 8
OWN_COLUMN, VISIBLE_COLUMN, ENEMY_COLUMN, COOLDOWN_COLUMN, UNDER_ATTACK_COLUMN = 5, 6, 7, 13, 14
SUPPLY_COLUMN, FIRING_COLUMN, CAPTURABLE_COLUMN = 20, 21, 22
# Own (and garrisonable) entities: inside a container, and a container's fill. Menus, buttons and charging are the
# type embedding's and the button inputs' (user review, 26 Nov). Then a production building's rally point (28 Nov):
# set, and its map position (fractions, mirrored with the map, as entity positions; user: a position, not an
# offset). Without it a set rally is invisible, so the model re-issued them (~10% of orders vs ~5% for the 70M).
# Then (v12) the current weapon's clip: has one, the fraction of shots left, and shots left / CLIP_SCALE (a MiG out of
# rockets must rearm at its airfield; its cooldown alone reads as ready). Any faction's clips, none hard-coded; the
# largest is 12 (upgraded Rocket Buggy). Own units only: an enemy's clip is hidden (a buggy reloads unseen).
EXTRA_ENTITY_FEATURES = 8
CLIP_SCALE = 12
ENTITY_UPGRADE_SLOTS = 4
# Upgrade/ability buttons per owned entity: (available, ready fraction) each. Vanilla
# China's command center has the most (its menu plus the faction shortcuts, 14).
ENTITY_COMMAND_SLOTS = 16
# A full supply dock holds a few hundred boxes.
SUPPLY_BOX_SCALE = 8
# Pre-match Overall ladder rating, the player's and the opponent's: (rating-centre)/scale, a
# rated flag (a ladder rating, or the player's own rating found by name) and an estimated flag
# (scripts/rating_estimator.py's joint estimate, for players with neither; re-export fix 7).
# Vanilla China players, 3 Nov 2026: median 1094, sd 291. Live play conditions on the 95th
# percentile (1730).
RATING_CENTER, RATING_SCALE, PLAY_RATING = 1100, 300, 1730
RATING_FEATURES = 6
# The player's own pace: ln(retained commands per minute over the whole game / APM_CENTER) and a known flag. In
# training it contains the episode's future, as a coarse style input; live it is set freely (wait_snapshots.md).
# Rating explains only ~9% of its variance (23 Nov 2026), so it is its own input. 50 is the median at 1800-2000.
APM_CENTER, PLAY_APM, APM_FEATURES = 50, 50, 2
# Cash, net power (made - used, negative when short), radar, rank, progress to the next rank [0, 1) (the engine's
# level-down/level-up skill points; 0 at max rank), science points, game clock, own unit count, map extent; economy
# (user review, 26 Nov): oil derricks on the map, supply sources in my half of it (static map knowledge), own units
# collecting supplies now; the source rate; then the public superweapon timers, own then enemy: present, soonest ready
# (/SUPERWEAPON_SECONDS), ready now.
SCALAR_FEATURES = 20
# Config 'battle_plans': the public plans, own then enemy (Encoder._battle_plans); stored apart from SCALAR_FEATURES so
# that older checkpoints keep their width.
BATTLE_PLAN_FEATURES = 6
# One supply source: the supply objects one supply center serves, the AI's rule (AIPlayer::findSupplyCenter:
# SUPPLY_CENTER_CLOSE_DIST = 20 pathfinding cells of 10 world units), chained.
SUPPLY_SOURCE_RADIUS = 200
SUPERWEAPON_SECONDS = 600
# Current perception (TrainingExporter: effects, audio_cues): projectiles and hazards visible now, and special-power
# launch sounds heard in the last CUE_SECONDS (10 s, user review 26 Nov; the cue age tells fresh from old). Painted
# on the map where the source or target is visible (effects='map'). Columns: x, y, z, has position, velocity x/y/z,
# radius, own, enemy, projectile, hazard, cue, cue age.
EFFECT_FEATURES = 14
CUE_SECONDS = 10
EFFECT_RADIUS_SCALE = 50
# Width of the map summary (map_fc), AlphaStar's 256 whatever the entity width (15 Nov 2026).
MAP_EMBEDDING = 256
# No time-since-decision or time-since-command input (feature review, 26 Nov): since_command made the model act in
# bursts in play (its own orders reset it: 198 orders/min at 200 ms looks, 23 Nov). The exporter refreshes sightings on
# the quiet grid, so the game clock and a remembered sighting's last-seen clock are floored to it (Encoder.floor).
# Height, cliff, supply, x, y; three visibility states; own, seen enemy, remembered enemy and neutral counts; alert.
# Height, cliff, supply, x, y, oil derricks, other tech buildings (static map knowledge, like the supply locations).
STATIC_MAP_CHANNELS = 7
MAP_CHANNELS = 15
POSITION_BITS = 16
# Attack cooldown as AlphaStar encodes it: one-hot in 45 ms game steps, capped at 31.
COOLDOWN_BINS = 32
COOLDOWN_BIN_SECONDS = .045
MAX_COOLDOWN_SECONDS = 10


def derived_features(config):
    """Derived entity columns: the position bits, or relative_positions.POSITION_FEATURES, then the cooldown one-hot,
    then (config weapon_art) the weapon-set art."""
    from relative_positions import POSITION_FEATURES, relative
    return (POSITION_FEATURES if relative(config) else POSITION_BITS)+COOLDOWN_BINS+(WEAPON_ART_FEATURES if config.get('weapon_art') else 0)


# Weapon-set art on every seen unit (user, 21 Dec 2026: salvage level is graphically communicated and must be known):
# GLA salvage level / 2 (one or two crates collected) and a player upgrade's visible weapon (a Humvee's TOW). Then the
# scaffold: under construction and its percentage / 100, which the client draws on any seen building; the owner-only
# construction columns read finished for every enemy. Then (user, 21 Dec 2026) an Overlord's or Helix's add-on (Gattling,
# propaganda tower, bunker), the combat bonuses drawn on any seen unit (horde, with nationalism, with fanaticism,
# propaganda, subliminal, frenzy) and, for own units, the current weapon's exact damage, range and fire-rate bonuses
# (multiplier - 1: rank, garrison, upgrades and spin-up included). Stored per row as `weapon_art`; a model input only with
# config weapon_art (new models), so older checkpoints keep their entity width.
ADDONS, MORALE_BITS = 10, 6  # add-ons 1-3 on an Overlord or Helix, 4-10 a Combat Bike's rider
WEAPON_ART_FEATURES = 4+ADDONS+MORALE_BITS+3


def weapon_art(config, encoded):
    """The row's weapon-set art block when the model reads it, else None."""
    if not config.get('weapon_art'):
        return None
    art = encoded.get('weapon_art')
    if art is None:
        raise ValueError("weapon_art needs rows exported with salvage_level/upgrade_art (re-export)")
    return art
# A unit counts as under attack on the alert map for this long after taking damage.
UNDER_ATTACK_TICKS = 120
ATTENTION_LAYERS = 3
# The stored grids are this many times map_side per axis (128). The network reads them pooled MAP_POOL-fold,
# as SCC's 64x64 map, then halves its image MAP_STAGES times.
SCATTER_SCALE = 8
MAP_POOL = 2
MAP_STAGES = 2
# Up to this many entities on one scatter pixel add fully; more share that total.
SCATTER_VOLUME = 4
MAP_RESIDUAL_BLOCKS = 4
LOCATION_BLOCKS = 4
# Every head's logits, shifted so the best legal choice is 0, are soft-capped to
# (-cap, 0]: no choice is more than e^cap times less likely than the best, bounding any
# one decision's loss near cap+log(choices). The position map is capped as a whole
# before its cell/offset split; the other heads at their categorical draw. The
# upsampling stages before the position logits are layer-normalised so their gains
# cannot compound. Uncapped action-kind and angle logits reached NLL 107 and 377 in
# v10 (11 Nov 2026).
LOGIT_CAP = 50.0
# Each selected unit's key enters the unit query divided by this constant, as AlphaStar's
# mean over its fixed 512 entity slots does (12 Nov 2026: 16 is about the smallest entity count).
SELECTED_UNIT_DIVISOR = 16
# Live sampling temperature of the selected action and its arguments; acting or not is drawn at 1.
SAMPLING_TEMPERATURE = .8
# AlphaGenerals (notes/plan.md Â§1): SCC's policy network. Unit groups as SCC's own, enemy and
# neutral, plus the v11 effect and sound-cue tokens; the transformer and pooling run per group.
GROUPS = ('own', 'enemy', 'neutral', 'effects')
UNIT_GROUPS = 3
LSTM_LAYERS = 3
# The heads that read an action embedding of the selected action, each its own (SCC Fig. 4).
ARGUMENT_HEADS = ('unit', 'target', 'position', 'slot', 'angle')
# Widths SCC does not give: AlphaStar's where a counterpart exists, otherwise ours (plan.md Â§6).
# 'core' is the pre-LSTM FC and every LSTM layer, chosen so the model has 45-49M parameters.
# Fixed constants. A config 'widths' entry shrinks them for tests; it is part of the feature key
# (event_store.DATA_CONFIG), so it never rides on a real dataset.
WIDTHS = {'entity': 256, 'ffn': 1024, 'heads': 2, 'head_width': 32, 'key': 32, 'pool_queries': 2,
          'scatter': 32, 'map_out': 32, 'map_embedding': 256, 'scalar': 512, 'scalar_out': 256,
          'core': 1024, 'action_embedding': 256, 'unit_query': 32}


def widths(config):
    """The network widths: WIDTHS, overridden only by a test model's config 'widths'."""
    if config.get('network'):  # Temporary comparison networks (network_alphastar.py).
        from network_alphastar import variant_widths
        return {**WIDTHS, **variant_widths(config), **config.get('widths', {})}
    return {**WIDTHS, **config.get('widths', {})}


def paced_network(config):
    """Networks with no trained no-op and a pace head that sets the live order rate (network_alphastar)."""
    return config.get('network') in ('paced', 'deep')


def token_groups(config):
    """The transformer's token groups: GROUPS, or only the unit groups when effects are painted on the map
    (config effects='map', network_alphastar.EFFECTS_MAP: no effect tokens; units read the map at their cell)."""
    return GROUPS[:UNIT_GROUPS] if config.get('effects') == 'map' else GROUPS


def group_sources(group, count=len(GROUPS)):
    """Source groups of one query group's attention blocks, in concat order: itself, then the others."""
    return [group]+[other for other in range(count) if other != group]


def unit_groups(own, owners, real):
    """Each entity row's unit group: 0 own, 1 enemy (seen or remembered), 2 neutral; -1 for padding."""
    own, owners, real = np.asarray(own, dtype=bool), np.asarray(owners), np.asarray(real, dtype=bool)
    return np.where(~real, -1, np.where(own, 0, np.where(owners >= 2, 1, 2)))


def action_vocabulary(config):
    """SCC's selected action as one flat vocabulary: (kind index, object index or -1) per entry.

    The object is the production template for build/train, the science for science and the command for upgrade/ability
    (the kinds whose stored target carries one); every other kind, wait included, is one entry."""
    entries = []
    for k, kind in enumerate(KINDS):
        if kind in ('build', 'train'):
            entries += [(k, t) for t in range(len(config['templates']))]
        elif kind == 'science':
            entries += [(k, s) for s in range(len(config['sciences']))]
        elif kind in COMMAND_KINDS:
            entries += [(k, c) for c, name in enumerate(config['commands']) if config['command_info'][name][0] == kind]
        else:
            entries.append((k, -1))
    return np.asarray(entries, dtype=np.int64)


def action_object(target):
    """The object index of a teacher or decision target: template, science, command or -1."""
    if target['kind'] == 'science':
        return target['science']
    if target['kind'] in ('build', 'train'):
        return target['template']
    return target['command'] if target['kind'] in COMMAND_KINDS else -1


def scalar_input_slices(config):
    """{input: rows of scalar_in_w}, in the scalar input's concatenation order (NeuralPolicy._scalars).

    Unit counts per type (square-rooted, as AlphaStar's): own units, enemy units visible now and, with config
    'remembered_counts' (user, 21 Dec 2026), enemy buildings remembered in the fog, apart as they may be out of date."""
    e = config['embedding']
    widths = [('scalars', SCALAR_FEATURES+(PLAIN_SCALARS if config.get('plain_scalars') else 0)
               +(BATTLE_PLAN_FEATURES if config.get('battle_plans') else 0)), ('player_identity', e), ('enemy_identity', e), ('ratings', RATING_FEATURES),
              ('apm', APM_FEATURES), ('player_flags', len(config['upgrades'])+2*len(config['sciences'])),
              ('own_counts', len(config['types'])), ('enemy_counts', len(config['types'])),
              *([('remembered_counts', len(config['types']))] if config.get('remembered_counts') else []),
              ('available_actions', len(KINDS))]
    slices, start = {}, 0
    for name, width in widths:
        slices[name] = slice(start, start+width)
        start += width
    return slices


# The MOAB is an upgrade the Strategy Center researches: its science costs 0, which the game reads as "not purchasable", on
# a hidden button. The exporter read the 0 as free until 24 Dec 2026, so every USA player's rows offer it all game long,
# and live the order did nothing.
UNBUYABLE_SCIENCES = ('SCIENCE_MOAB',)


def unbuyable_sciences(config):
    """UNBUYABLE_SCIENCES for drop_unbuyable: (science, its 'purchasable' player flag, its flat action) indices."""
    sciences, actions = config['sciences'], action_vocabulary(config)
    found = [sciences.index(name) for name in UNBUYABLE_SCIENCES if name in sciences]
    # Player flags: upgrades, owned sciences, purchasable sciences (Encoder._player_flags).
    return [(science, len(config['upgrades'])+len(sciences)+science,
             int(np.flatnonzero((actions == (KINDS.index('science'), science)).all(axis=1))[0])) for science in found]


def drop_unbuyable(encoded, unbuyable):
    """Take the unbuyable sciences out of what a row offers: its list, its player flags and its stored legality masks. In
    place, for training rows as they are read (their shards hold the exporter's list) and live observations alike."""
    def clear(arrays, name, index):
        arrays[name] = np.array(arrays[name])  # The encoder and the decoded chunk keep the original.
        arrays[name][index] = 0
    for science, flag, action in unbuyable:
        if not encoded['purchasable_sciences'][science]:
            continue
        clear(encoded, 'purchasable_sciences', science)
        clear(encoded, 'player_flags', flag)
        stored = encoded.get('_training_legality')
        if stored is not None:
            clear(stored, 'action', action)
            if not encoded['purchasable_sciences'].any():
                clear(stored, 'verb', KINDS.index('science'))


# Config 'plain_scalars' (user, 21 Dec 2026): cash and the clock on plain scales beside their stored logarithms, which
# move by only .07 from $1,000 to $2,000. Cash / 1,000 and / 5,000, each capped at 5; minutes capped at 5 (the opening)
# and minutes / 10 capped at 10. Then (24 Dec 2026) the power balance / 5, capped at 4 either way, and whether it is short
# (base defences off, production slow). It is stored / 100, and people build power on differences of a few units: about 30
# of 1,000 orders when short, 7-18 with 0-3 to spare, under 1 with more. v16 never rebuilt a lost Power Plant.
# Model-only, computed from the stored columns; checkpoints without the entry keep their width.
PLAIN_SCALARS = 6
CASH_SCALAR, POWER_SCALAR, CLOCK_SCALAR = 0, 1, 6


def scalar_inputs(config, encoded):
    """A row's stored scalars, with the plain cash, clock and power and the battle plans appended when the config has them."""
    scalars = np.asarray(encoded['scalars'], dtype=float)
    parts = [scalars]
    if config.get('plain_scalars'):
        cash, seconds = np.expm1(scalars[[CASH_SCALAR, CLOCK_SCALAR]]*10)
        power = scalars[POWER_SCALAR]*100
        parts.append([min(cash/1000, 5.), min(cash/5000, 5.), min(seconds/60, 5.), min(seconds/600, 10.),
                      min(max(power/5, -4.), 4.), float(power < 0)])
    if config.get('battle_plans'):
        if 'battle_plans' not in encoded:
            raise ValueError('battle_plans needs rows that store them (re-export)')
        parts.append(np.asarray(encoded['battle_plans'], dtype=float))
    return np.concatenate(parts)


def unit_counts(encoded):
    """(own mask, visible enemy mask, remembered enemy mask, types) of a row's real entities, for the per-type counts
    (scalar_input_slices), from stored arrays only (as training_preparation's pool_own, pool_visible, pool_hidden)."""
    count = encoded['entity_count'] if 'entity_count' in encoded else len(encoded['entities'])
    numeric = np.asarray(encoded['numeric'])[:count]
    own = np.asarray(encoded['own'], dtype=bool)[:count]
    enemy, visible = ~own & (numeric[:, ENEMY_COLUMN] > .5), numeric[:, VISIBLE_COLUMN] > .5
    return own, enemy & visible, enemy & ~visible, np.asarray(encoded['types'])[:count]


def scalar_input_size(config):
    """Width of the scalar input concatenation (NeuralPolicy._scalars)."""
    return scalar_input_slices(config)['available_actions'].stop


# The engine's cap on a ranked placement search (SelfPlay.cpp MAX_PLACEMENT_CANDIDATES).
MAX_PLACEMENT_CANDIDATES = 2048  # (site, angle) pairs; SelfPlay.cpp's own limit


def _location_values(logits):
    """The location head's (cell, offset) logits as float64 numpy: torch in live play (TorchLivePolicy), else nn_numpy."""
    torch_tensor = type(logits).__module__.startswith('torch')
    values = logits.detach().float().cpu().numpy() if torch_tensor else np.asarray(getattr(logits, 'data', logits))
    return values.astype(np.float64)


def likely(logits, mask, floor):
    """mask without the choices less than floor times as likely as the likeliest one it allows."""
    mask, values = np.asarray(mask, dtype=bool), np.asarray(getattr(logits, 'data', logits)).reshape(-1)
    return mask & (values >= values[mask].max()+math.log(floor)) if mask.any() else mask


# Kinds whose place NeuralPolicy.place_top_p limits.
PLACED_KINDS = ('move', 'attack_move', 'guard', 'rally')


def site_nucleus(logits, top_p, temperature=SAMPLING_TEMPERATURE):
    """(cell, offset) bool: the smallest set of grid squares holding top_p of the site distribution as live play
    samples it (at temperature). Live sampling only (TODO #6, 21 Dec): fast-mode site heads train without a legality
    mask, so their tail is smeared over unbuildable ground; sampling from the nucleus drops those picks. RL is
    unaffected: it learns from the converted replay (the site actually built) scored under the full head."""
    values = _location_values(logits)
    scaled = values.reshape(-1)/temperature
    p = np.exp(scaled-scaled.max())
    p /= p.sum()
    order = np.argsort(-p, kind='stable')
    keep = np.zeros(p.size, dtype=bool)
    keep[order[:int(np.searchsorted(np.cumsum(p[order]), top_p))+1]] = True
    return keep.reshape(values.shape)


def candidate_sites(config, encoded, logits, x, y):
    """Fast placement's search sites (TODO #6, user 20 Dec 2026: reuse the model's "where to build" probabilities
    rather than snapping its first choice to the nearest legal point): (world points (K, 2), log-probability of the
    grid square each falls in (K,)). The sampled site (x, y on the position grid) first, then every grid square within
    build_search_radius of it and the snap lattice around it (build_snap_radius, build_snap_step). Local only: ranked
    over the whole map, the first A/B moved a quarter of builds by a mean 812 units (21 Dec)."""
    values = _location_values(logits).reshape(-1)  # (cell, offset), row-major as the draw
    logp = values-(values.max()+np.log(np.exp(values-values.max()).sum()))
    bins, n = config['position_bins'], config['map_side']
    fine = bins//n
    low, span, rotated = np.asarray(encoded['low'], float), np.asarray(encoded['span'], float), bool(encoded['rotated'])

    def world(gx, gy):
        normalized = (np.stack([gx, gy], axis=-1)+.5)/bins
        return low+span*(1-normalized if rotated else normalized)

    def index(points):
        normalized = (points-low)/span
        g = np.clip(np.floor((1-normalized if rotated else normalized)*bins), 0, bins-1).astype(np.int64)
        gx, gy = g[..., 0], g[..., 1]
        return ((gy//fine)*n+gx//fine)*(fine*fine)+(gy % fine)*fine+gx % fine

    sample = world(np.asarray(x), np.asarray(y))
    gy, gx = np.mgrid[0:bins, 0:bins]
    squares = world(gx.reshape(-1), gy.reshape(-1))
    search = float(config['build_search_radius'])
    sites = squares[((squares-sample)**2).sum(axis=1) <= search*search]
    radius, step = float(config['build_snap_radius']), float(config['build_snap_step'])
    extent = int(radius//step)
    grid = np.asarray([(i, j) for j in range(-extent, extent+1) for i in range(-extent, extent+1)
                       if (i*i+j*j)*step*step <= radius*radius and (i or j)], dtype=float).reshape(-1, 2)
    points = np.concatenate([sites, sample+grid*step])
    points = points[np.all((points >= low) & (points <= low+span), axis=1) & np.any(points != sample, axis=1)]
    points = np.concatenate([sample[None], points])
    return points, logp[index(points)]


def canonical_points(encoded, points):
    """World points as the row's canonical normalised positions (rotated rows flipped)."""
    normalized = (np.asarray(points, dtype=np.float64)-encoded['low'])/encoded['span']
    return 1-normalized if encoded['rotated'] else normalized


def world_angle(config, encoded, angle):
    """An angle bin (canonical frame) as the engine's building angle."""
    value = math.tau*angle/config['angle_bins']
    return (value+math.pi) % math.tau if encoded['rotated'] else value


def placement_candidates(config, encoded, points, site_logp, angle_logits, angle):
    """The ranked search as (site, angle) pairs (user, 21 Dec 2026: players rotate a building to fit it where they
    want it). angle_logits (K, angle_bins): the angle head at each site (with its own bearings under angle_bearings;
    one row repeated without). The sampled site and angle first; then every other pair by its joint log-probability,
    site + angle given site, so turning in place and moving a little are traded by the model's own odds (nearer the
    sample, then nearer the drawn angle, on ties). [x, y, engine angle] lists; the engine builds at the first legal one."""
    values = np.asarray(getattr(angle_logits, 'data', angle_logits), dtype=np.float64)
    values = values-values.max(axis=1, keepdims=True)
    angle_logp = values-np.log(np.exp(values).sum(axis=1, keepdims=True))
    bins = config['angle_bins']
    # Each site's likely angles only (its site_top_p angle nucleus), so turns do not crowd out sites; the drawn angle
    # everywhere (a sampled angle can lie outside the nucleus, and must still be tried at the other sites).
    keep = np.zeros_like(angle_logp, dtype=bool)
    order = np.argsort(-angle_logp, axis=1, kind='stable')
    mass = np.cumsum(np.take_along_axis(np.exp(angle_logp), order, axis=1), axis=1)
    count = (mass < float(config.get('site_top_p', 1.))).sum(axis=1)+1
    np.put_along_axis(keep, order, np.arange(bins)[None] < count[:, None], axis=1)
    keep[:, int(angle)] = True
    score = np.where(keep, np.asarray(site_logp, dtype=np.float64)[:, None]+angle_logp, -np.inf).reshape(-1)
    site, turn = np.divmod(np.arange(score.size), bins)
    distance = ((points[site]-points[0])**2).sum(axis=1)
    rotation = np.minimum((turn-angle) % bins, (angle-turn) % bins)
    order = np.lexsort((rotation, distance, -score))
    order = order[np.isfinite(score[order])]
    first = int(angle)  # site 0, the drawn angle
    order = [first, *(k for k in order[:MAX_PLACEMENT_CANDIDATES] if k != first)][:MAX_PLACEMENT_CANDIDATES]
    # The angle exactly as the order's own (world_angle), so the engine can tell a turn from the drawn angle.
    return [[round(float(points[site[k], 0]), 3), round(float(points[site[k], 1]), 3),
             world_angle(config, encoded, int(turn[k]))] for k in order]


def angle_bearing_width(config):
    """The angle head's extra inputs: construction_bearings (TODO #7) under config 'angle_bearings', fast placement
    only (full_mask masks the site per angle, so the angle must come first)."""
    if not config.get('angle_bearings'):
        return 0
    if config['placement_mode'] != 'fast':
        raise ValueError("angle_bearings needs placement_mode 'fast'")
    from construction_bearings import BEARING_FEATURES
    return BEARING_FEATURES


def selection_limit(config, kind):
    return 1 if kind not in GROUP_KINDS or kind in ('exit', 'cancel_construction') else config['max_group']


def command_target(config, target):
    """'entity', 'position' or None for a teacher/decision target dictionary."""
    kind = target['kind']
    if kind in TARGET_KINDS:
        return 'entity'
    if kind in SPATIAL_KINDS:
        return 'position'
    if kind == 'ability':
        mode = config['command_info'][config['commands'][target['command']]][1]
        return {'object': 'entity', 'position': 'position'}.get(mode)
    return None


class Unrepresentable(ValueError):
    pass


def entity_key(entity):
    # IDs are only used to resolve commands. They are never neural features.
    return (not entity['own'], not entity['visible'], entity['owner'] < 2, entity['type'],
            tuple(entity['position']), entity['last_seen_frame'])


def entity_command_inputs(p, ids, states, e):
    """Sum over an entity's command slots: ready buttons, or charging ones scaled by progress."""
    flat = ids.reshape(-1)
    ready = states[..., 0].reshape(-1, 1)
    charging = Tensor((1-ready)*(flat[:, None] > 0))
    slots = (p['entity_command_ready_embedding'][flat]*Tensor(ready)
             + (p['entity_command_charging_embedding'][flat]
                + p['entity_command_progress_embedding'][flat]*Tensor(states[..., 1].reshape(-1, 1)))*charging)
    return slots.reshape((len(ids), ids.shape[1], e)).sum(axis=1)


def rating_inputs(own, opponent):
    """Model rating inputs from two pre-match ratings.

    A rating is a number (rated), {'rating': value, 'estimated': bool} (replay_cleaning.player_ratings)
    or None (unknown). Each side gives (scaled value, rated flag, estimated flag)."""
    values = []
    for rating in (own, opponent):
        if rating is None:
            values += [0., 0., 0.]
            continue
        estimated = bool(rating['estimated']) if isinstance(rating, dict) else False
        value = rating['rating'] if isinstance(rating, dict) else rating
        values += [float(np.clip((value-RATING_CENTER)/RATING_SCALE, -3, 5)), float(not estimated), float(estimated)]
    return np.asarray(values)


UNRATED = rating_inputs(None, None)


def apm_inputs(apm):
    """Model APM input from a player's commands per minute, or None (unknown)."""
    if apm is None:
        return np.zeros(APM_FEATURES)
    if not 0 < apm <= 600:
        raise ValueError('APM must be in (0, 600]')
    return np.asarray([math.log(apm/APM_CENTER), 1.])


UNKNOWN_APM = apm_inputs(None)


def apm_input(config, encoded):
    """The model's APM input for a row. Config 'apm_input' False (user, 21 Dec 2026): always unknown, so the policy
    never conditions on the player's whole-game pace (a statistic of the future in training, a constant in play); the
    row's APM still sets the live base order rate (order_rate). Absent: the input as before."""
    if config.get('apm_input', True) is False:
        return UNKNOWN_APM
    return np.asarray(encoded.get('apm', UNKNOWN_APM), dtype=float)


def position_bits(xy):
    """(..., 2) normalized positions as 8 bits per axis."""
    cells = np.clip((np.asarray(xy, dtype=np.float64)*256).astype(np.int64), 0, 255).astype(np.uint8)
    return np.unpackbits(cells[..., None], axis=-1).reshape(*cells.shape[:-1], POSITION_BITS)


def derived_inputs(numeric, position=None, art=None):
    """Model-only entity inputs from stored columns: position bits (or, for relative positions, the
    relative_positions block in their place), the cooldown one-hot, and the weapon-set art when given."""
    numeric = np.asarray(numeric, dtype=np.float64)
    bins = np.minimum((numeric[..., COOLDOWN_COLUMN]/COOLDOWN_BIN_SECONDS+1e-6).astype(np.int64), COOLDOWN_BINS-1)
    position = position_bits(numeric[..., :2]) if position is None else position
    return np.concatenate([position, np.eye(COOLDOWN_BINS)[bins], *([] if art is None else [art])], axis=-1)


def map_channels(config):
    """Map planes the network reads: MAP_CHANNELS, plus relative_positions.RELATIVE_MAP_CHANNELS when relative."""
    from relative_positions import RELATIVE_MAP_CHANNELS, relative
    return MAP_CHANNELS+(RELATIVE_MAP_CHANNELS if relative(config) else 0)


def count_channels(numeric, count):
    """The count plane of each real entity (own, seen enemy, remembered enemy, neutral)."""
    own, visible, enemy = (numeric[:count, column] > .5 for column in (OWN_COLUMN, VISIBLE_COLUMN, ENEMY_COLUMN))
    return np.where(own, 0, np.where(~enemy, 3, np.where(visible, 1, 2)))


def coarse_pixels(pixels, side, pool=MAP_POOL):
    """Flat pixels of a (side, side) grid as flat pixels of the grid pooled pool-fold per axis."""
    pixels = np.asarray(pixels)
    return pixels//side//pool*(side//pool)+pixels%side//pool


def pool_grid(values, side, pool=MAP_POOL):
    """(..., side*side) averaged over pool x pool blocks: (..., (side//pool)**2)."""
    values = np.asarray(values)
    coarse = side//pool
    return values.reshape(*values.shape[:-1], coarse, pool, coarse, pool).mean(axis=(-3, -1)).reshape(*values.shape[:-1], coarse*coarse)


def map_planes(encoded, pool=1, config=None):
    """(map_channels(config), side, side): terrain, visibility, entity counts and the under-attack alert; for
    relative positions (relative_positions) the relative static map and then the idle-builder distance.

    pool > 1: on a grid pooled pool-fold per axis (terrain and visibility shares averaged, entities recounted)."""
    from relative_positions import idle_builder_plane, relative, relative_static
    if config is not None and relative(config):
        static = relative_static(encoded)
        planes = map_planes({**encoded, 'map_static': static[:, :STATIC_MAP_CHANNELS]}, pool)
        side = planes.shape[-1]
        full = int(math.isqrt(len(static)))
        extra = pool_grid(static[:, STATIC_MAP_CHANNELS:].T, full, full//side)
        return np.concatenate([planes[:STATIC_MAP_CHANNELS], extra.reshape(-1, side, side),
                               planes[STATIC_MAP_CHANNELS:],
                               idle_builder_plane(config, encoded, side).reshape(1, side, side)])
    numeric, pixels = np.asarray(encoded['numeric']), np.asarray(encoded['cells'])
    count = len(encoded['entities']) if 'entities' in encoded else encoded['entity_count']
    visibility = np.asarray(encoded['map_visibility'])
    full = int(math.isqrt(visibility.size))
    side = full//pool
    pixels = coarse_pixels(pixels, full, pool)
    planes = np.zeros((MAP_CHANNELS, side*side))
    planes[:STATIC_MAP_CHANNELS] = pool_grid(np.asarray(encoded['map_static']).T, full, pool)
    for category in range(3):
        planes[STATIC_MAP_CHANNELS+category] = pool_grid(visibility == category, full, pool)
    if count:
        counts = np.zeros((4, side*side))
        np.add.at(counts, (count_channels(numeric, count), pixels[:count]), 1)
        planes[STATIC_MAP_CHANNELS+3:STATIC_MAP_CHANNELS+7] = np.log1p(counts)/4
        attacked = pixels[:count][numeric[:count, UNDER_ATTACK_COLUMN] > .5]
        planes[STATIC_MAP_CHANNELS+7, attacked] = 1
    return planes.reshape(MAP_CHANNELS, side, side)


def scatter_weights(pixels, real, side):
    """Each real entity's share of its pixel: 1 up to SCATTER_VOLUME entities there."""
    counts = np.bincount(np.asarray(pixels)[real], minlength=side*side)
    return SCATTER_VOLUME/np.maximum(counts[pixels], SCATTER_VOLUME)*real


def location_order(config):
    """Flat 256x256 indices laid out as (map cell, offset within it)."""
    n, bins = config['map_side'], config['position_bins']
    fine = bins//n
    cell, offset = np.meshgrid(np.arange(n*n), np.arange(fine*fine), indexing='ij')
    return ((cell//n)*fine+offset//fine)*bins+(cell%n)*fine+offset%fine


def cap_logits(logits, mask):
    """LOGIT_CAP's soft cap on one head's logits (a Tensor), shifted by the best legal one.

    The shift is that logit itself, not a detached copy: under the cap the shift changes the
    distribution, so the gradient must flow through it to be exact."""
    legal = np.flatnonzero(np.asarray(mask, dtype=bool))
    top = logits[int(legal[np.argmax(logits.data[legal])])]
    return ((logits-top)/LOGIT_CAP).tanh()*LOGIT_CAP


def order_rate(encoded):
    """The acting player's own orders per second, from the APM input (the play default when unknown)."""
    apm = np.asarray(encoded.get('apm', UNKNOWN_APM), dtype=float)
    return (APM_CENTER*math.exp(apm[0]) if apm[1] else PLAY_APM)/60


def complement(logp):
    """ln(1-p) of a Tensor of log-probabilities below 0."""
    share = np.exp(logp.data)/np.expm1(logp.data)
    return Tensor(np.log(-np.expm1(logp.data)), (logp,), lambda g: logp.add_grad(g*share))


def location_stages(config):
    """Output channels of each 2x upsampling from map_side to position_bins."""
    fine, channels = config['position_bins']//config['map_side'], config['map_hidden']
    stages = int(math.log2(fine))
    return [max(1, channels >> (i+1)) for i in range(stages-1)]+[1]


def supply_sources(positions, radius=SUPPLY_SOURCE_RADIUS):
    """Supply objects grouped into sources: chains of objects within `radius` of one another. (n, 2) -> labels."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    labels = np.arange(len(positions))
    def root(i):
        while labels[i] != i:
            labels[i] = labels[labels[i]]
            i = labels[i]
        return i
    for i in range(len(positions)):
        near = np.flatnonzero(((positions[i+1:]-positions[i])**2).sum(axis=1) <= radius*radius)+i+1
        for j in near:
            labels[root(j)] = root(i)
    return np.asarray([root(i) for i in range(len(positions))])


def economy_map(terrain, home, low, high):
    """(oil derricks on the map, supply sources in my half): a source is mine when its centre is nearer my start than
    the point opposite it through the map centre (the enemy's start on symmetric 1v1 maps). Native coordinates."""
    derricks = sum(bool(t.get('income')) for t in terrain.get('tech_buildings', ()))
    positions = [s['position'][:2] for s in terrain.get('supply_sources', ())]
    if home is None or not positions:
        return derricks, 0
    labels = supply_sources(positions)
    home, opposite = np.asarray(home[:2], dtype=float), np.asarray(low+high, dtype=float)-np.asarray(home[:2], dtype=float)
    mine = 0
    for label in np.unique(labels):
        centre = np.asarray(positions, dtype=float)[labels == label].mean(axis=0)
        mine += ((centre-home)**2).sum() < ((centre-opposite)**2).sum()
    return derricks, mine


def initial_home(observation):
    entities = observation['own_entities']
    return np.mean([e['position'][:2] for e in entities], axis=0).tolist() if entities else None


# Rows whose actor masks stay cached: above one shard chunk (128 rows). Each keeps its whole encoded row (1-3 MB), so
# live play keeps only the looks being decided (NeuralPolicy.mask_cache_rows; 28 Dec 2026: 300 MB a game).
MASK_CACHE_ROWS = 160
# Config 'delay_bins' (model-only; absent: no such head): the action delay itself (user, 28 Dec 2026), a distribution
# over the time to the player's next order, in their own mean orders (seconds x own orders/s), given the order just
# made (AlphaStar's delay head reads its action too). Bin 0 is below DELAY_LOW, the last above DELAY_HIGH, log-even between.
DELAY_LOW, DELAY_HIGH = .02, 10.


def delay_edges(bins):
    """The bins-1 inner edges."""
    if type(bins) is not int or not 8 <= bins <= 128:
        raise ValueError('delay_bins must be in 8..128')
    return [DELAY_LOW*(DELAY_HIGH/DELAY_LOW)**(i/(bins-2)) for i in range(bins-1)]


class Encoder:
    def __init__(self, config):
        self.config, self.grid = config, grid_ticks(config)
        self.factions = policy_factions(config)
        self.types = {name: i for i, name in enumerate(config['types'])}
        self.identity = IdentityHierarchy(config)
        self.upgrade_ids = {name: i+1 for i, name in enumerate(config['upgrades'])}
        # Special powers (v11 sound cues); 0 is an unknown power.
        self.power_ids = {name: i+1 for i, name in enumerate(config['powers'])}
        # Row 0 is the empty command slot.
        self.command_ids = {name: i+1 for i, name in enumerate(config['commands'])}
        # Per-game inputs, found by the identity of the game's terrain record.
        self._extent, self._static, self._player, self._home = None, {}, {}, None

    def _bounds(self, terrain):
        extent = self._extent
        if extent is None or extent[0] is not terrain:
            if terrain['grid_size'] != self.config['map_side']*SCATTER_SCALE:
                raise ValueError('Observation grid differs from the policy map')
            low, high = np.asarray(terrain['extent_low'][:2]), np.asarray(terrain['extent_high'][:2])
            span = high - low
            if np.any(span <= 0):
                raise ValueError('Invalid map extent')
            extent = self._extent = (terrain, low, high, span)
        return extent[1:]

    def _static_map(self, terrain, low, high, span, rotated):
        """Map columns that do not change during a game, in one orientation."""
        entry = self._static.get(rotated)
        if entry is not None and entry[0] is terrain:
            return entry[1]
        side = terrain['grid_size']
        height, cliff = np.asarray(terrain['height'], dtype=float), np.asarray(terrain['cliff'], dtype=float)
        sources = terrain.get('supply_sources', [])
        derricks = [t for t in terrain.get('tech_buildings', ()) if t.get('income')]
        others = [t for t in terrain.get('tech_buildings', ()) if not t.get('income')]
        def place(items):
            if rotated:
                return [[*(low+high-np.asarray(s['position'][:2])).tolist(), *s['position'][2:]] for s in items]
            return [s['position'] for s in items]
        if rotated:
            height, cliff = (grid.reshape(side, side)[::-1, ::-1].reshape(-1) for grid in (height, cliff))
        sources, derricks, others = place(sources), place(derricks), place(others)
        base = np.zeros((side*side, STATIC_MAP_CHANNELS))
        base[:, 0] = height / 512
        base[:, 1] = cliff
        # Public static supply positions are available before scouting. Never
        # import supply quantities or enemy entities from the global simulator.
        for source in sources:
            pos = (np.asarray(source[:2])-low)/span
            x, y = np.clip((pos*side).astype(int), 0, side-1)
            base[y*side+x, 2] += 1
        base[:, 2] = np.log1p(base[:, 2]) / 4
        base[:, 3:5] = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2) + .5) / side
        # Tech buildings where they stand, whoever owns them now (ownership is the entity's).
        for channel, items in ((5, derricks), (6, others)):
            for item in items:
                pos = (np.asarray(item[:2])-low)/span
                x, y = np.clip((pos*side).astype(int), 0, side-1)
                base[y*side+x, channel] = 1
        self._static[rotated] = (terrain, base)
        return base

    def _economy(self, terrain, home, low, high):
        """economy_map, once per game (its terrain record) and start."""
        key = (id(terrain), None if home is None else tuple(np.round(home[:2], 3)))
        cached = self._static.get(('economy', key))
        if cached is None or cached[0] is not terrain:
            cached = self._static[('economy', key)] = (terrain, economy_map(terrain, home, low, high))
        return cached[1]

    def _player_flags(self, player):
        """Completed player upgrades, owned promotions and currently purchasable promotions."""
        key = (tuple(player.get('upgrades', [])), tuple(player.get('sciences', [])),
               tuple(player.get('purchasable_sciences', [])))
        flags = self._player.get(key)
        if flags is None:
            upgrades, sciences = self.config['upgrades'], self.config['sciences']
            owned_upgrades, owned_sciences, purchasable = map(set, key)
            if len(self._player) > 4096:
                self._player = {}
            flags = self._player[key] = (
                np.asarray([name in owned_upgrades for name in upgrades]
                           + [name in owned_sciences for name in sciences]
                           + [name in purchasable for name in sciences], dtype=float),
                np.asarray([name in purchasable for name in sciences], dtype=bool))
        return flags

    def floor(self, ticks):
        """Canonical ticks floored to the quiet grid, on which the exporter refreshes sightings."""
        return ticks//self.grid*self.grid

    @staticmethod
    def _superweapons(observation):
        """Public timers (every player's, as the UI shows them), own then enemy: present, soonest, ready."""
        me, values = observation['player']['index'], []
        for own in (True, False):
            timers = [t for t in observation['superweapons'] if (t['owner'] == me) == own]
            values += [float(bool(timers)),
                       min(t['ready_seconds'] for t in timers)/SUPERWEAPON_SECONDS if timers else 0.,
                       float(any(t['ready'] for t in timers))]
        return np.minimum(np.asarray(values), 1.)

    @staticmethod
    def _battle_plans(observation):
        """Deployed USA battle plans (bombardment, hold the line, search and destroy), own then enemy: announced to every
        player as they deploy, so known unscouted (user, 21 Dec 2026)."""
        me, values = observation['player']['index'], np.zeros(BATTLE_PLAN_FEATURES)
        for item in observation.get('battle_plans', []):
            values[(0 if item['owner'] == me else 3)+item['plan']-1] = 1
        return values

    def _effects(self, observation, low, high, span, rotated, source_ticks_per_second):
        """(numeric (n, EFFECT_FEATURES), catalog types, power ids): v11's projectiles, hazards and sound cues.

        Ordered without ids, like entities; positions and velocities in the canonical (mirrored) frame."""
        me = observation['player']['index']
        mirror = -1. if rotated else 1.
        rows, types, powers = [], [], []
        def place(position):
            if position is None:
                return [0., 0., 0., 0.]
            xy = (low+high-np.asarray(position[:2], dtype=float)) if rotated else np.asarray(position[:2], dtype=float)
            xy = (xy-low)/span
            return [float(xy[0]), float(xy[1]), position[2]/512, 1.]
        effects = sorted(observation['effects'], key=lambda e: (e['kind'], e['type'], tuple(e['position']), e['owner']))
        for e in effects:
            vx, vy, vz = (v*source_ticks_per_second/VELOCITY_SCALE for v in e['velocity'])
            rows.append(place(e['position']) + [mirror*vx, mirror*vy, vz, min(e['radius']/EFFECT_RADIUS_SCALE, 1.),
                        float(e['owner'] == me), float(e['owner'] >= 2 and e['owner'] != me),
                        float(e['kind'] == 'projectile'), float(e['kind'] == 'hazard'), 0., 0.])
            types.append(self.types.get(e['type'], 0)); powers.append(0)
        cues = sorted(observation['audio_cues'], key=lambda c: (c['power'], c['owner'], c['ticks_since']))
        for c in cues:
            age = min(c['ticks_since']/source_ticks_per_second/CUE_SECONDS, 1.)
            rows.append(place(c['position']) + [0., 0., 0., 0., float(c['owner'] == me),
                        float(c['owner'] >= 2 and c['owner'] != me), 0., 0., 1., age])
            types.append(0); powers.append(self.power_ids.get(c['power'], 0))
        return (np.asarray(rows, dtype=float).reshape(-1, EFFECT_FEATURES), np.asarray(types, dtype=int),
                np.asarray(powers, dtype=int))

    def encode(self, observation, terrain, frame, *, home_position=None, source_ticks_per_second=60):
        if observation.get('observation_policy_version') != OBSERVATION_VERSION:
            raise ValueError('Policy requires observation version %d' % OBSERVATION_VERSION)
        # A policy plays one base faction, vanilla and its three generals; "my general" is the player_identity input.
        if observation['player']['faction'] not in self.factions:
            raise ValueError('Policy does not play '+str(observation['player']['faction']))
        low, high, span = self._bounds(terrain)
        # Canonical coordinates: every player starts in the same half of the map.
        home_position = home_position if home_position is not None else initial_home(observation)
        cached = self._home
        if cached is not None and cached[0] is home_position and home_position is not None and cached[1] is low:
            rotated = cached[2]
        else:
            home = (np.asarray(home_position)-low)/span-.5 if home_position is not None else np.zeros(2)
            rotated = bool(home[int(np.argmax(abs(home)))] > 0)
            self._home = (home_position, low, rotated)
        side = terrain['grid_size']
        if rotated:
            def rotate(rows):
                # The mirrored position for every row at once: the same float64 operations.
                if not rows:
                    return []
                xy = (low+high-np.asarray([e['position'][:2] for e in rows], dtype=float)).tolist()
                return [{**e, 'position': [*point, *e['position'][2:]]} for e, point in zip(rows, xy)]
            observation = {**observation,
                           'own_entities': rotate(observation['own_entities']),
                           'known_nonowned_entities': rotate(observation['known_nonowned_entities']),
                           'visibility_grid': np.asarray(observation['visibility_grid']).reshape(side, side)[::-1, ::-1].reshape(-1)}
        entities = sorted(observation['own_entities'] + observation['known_nonowned_entities'], key=entity_key)
        real_count = len(entities)
        types = [self.types.get(entity['type'], 0) for entity in entities]
        owns = [e['own'] for e in entities]
        visibles = [e['visible'] for e in entities]
        if real_count:
            # Column-wise, with the same float64 operations as a per-entity row.
            def column(name, default=None):
                return np.asarray([e[name] if default is None else e.get(name, default) for e in entities], dtype=float)
            position = np.asarray([e['position'][:3] for e in entities], dtype=float)
            xy = (position[:, :2] - low) / span
            health, maximum = column('health'), column('max_health')
            construction = column('construction_percent', -1)
            queues = [e.get('production_queue', []) for e in entities]
            since_damage = column('ticks_since_damage', -1)
            mirror, facing = -1. if rotated else 1., column('facing', 0)
            numeric = np.column_stack([
                xy[:, 0], xy[:, 1], position[:, 2] / 512,
                health / np.maximum(maximum, 1),
                np.log1p(np.maximum(maximum, 0)) / 10,
                np.asarray(owns, dtype=float), np.asarray(visibles, dtype=float),
                np.asarray([e['owner'] >= 2 and not e['own'] for e in entities], dtype=float),
                (construction == -1).astype(float),
                np.maximum(0, construction) / 100,
                np.asarray([min(len(q), 20) / 20 for q in queues], dtype=float),
                # The item in production now (slot 0); the rest wait.
                np.asarray([q[0]['progress'] / 100 if q else 0 for q in queues], dtype=float),
                np.asarray([min(sum(item['remaining_quantity'] for item in q), 20) / 20 for q in queues], dtype=float),
                # Exported for owned entities only. Native frames become seconds and canonical ticks.
                # A weapon that cannot fire again reports a huge next-shot frame.
                np.minimum(column('weapon_cooldown_ticks', 0) / source_ticks_per_second, MAX_COOLDOWN_SECONDS),
                np.logical_and(since_damage >= 0, since_damage*60/source_ticks_per_second <= UNDER_ATTACK_TICKS).astype(float),
                # Mirrored maps reverse directions. A hidden sighting keeps its last facing and rank, but its motion is unknown.
                mirror*column('velocity_x', 0)*source_ticks_per_second/VELOCITY_SCALE*np.asarray(visibles, dtype=float),
                mirror*column('velocity_y', 0)*source_ticks_per_second/VELOCITY_SCALE*np.asarray(visibles, dtype=float),
                mirror*np.sin(facing), mirror*np.cos(facing),
                column('veterancy', 0) / 3,
                # Public: a seen pile's depletion; a fogged sighting keeps its last count.
                np.log1p(column('supply_boxes')) / SUPPLY_BOX_SCALE,
                # Visible now (the exporter clears it on fog ghosts).
                column('firing'),
                np.asarray([bool(e.get('capturable')) and e['visible'] for e in entities], dtype=float),
                # v13: what the screen draws on the unit now (cleared on fog ghosts, like firing).
                *(column(name) for name in STATUS_FIELDS)])
        else:
            # A zero row keeps pooling and pointer shapes defined after defeat.
            numeric = np.asarray([[0] * ENTITY_FEATURES])
        p = observation['player']
        scalars = np.concatenate([np.minimum(np.maximum(np.asarray([
            np.log1p(p['cash']) / 10, (p['power_production'] - p['power_consumption']) / 100,
            float(p['radar']), p['rank'] / 5, min(max(p['rank_progress'], 0.), 1.), p['science_points'] / 10,
            np.log1p(self.floor(frame) / 60) / 10, len(observation['own_entities']) / 100,
            span[0] / 4000, span[1] / 4000]), -10), 10),
            np.asarray([*self._economy(terrain, home_position, low, high),
                        sum(e.get('task', {}).get('kind') in ('collect', 'return_supplies')
                            for e in observation['own_entities'])]) / np.asarray([10, 10, 20]),
            [source_ticks_per_second/60],
            self._superweapons(observation)])
        visible_target = np.asarray([not e['own'] and e['visible'] and e['health'] > 0 and e['max_health'] > 0
                                     for e in entities] if real_count else [False])
        encoded = {'entities': entities, 'ids': {e['id']: i for i, e in enumerate(entities)},
                   'numeric': numeric, 'types': np.asarray(types if types else [0], dtype=int),
                   'own': np.asarray(owns if real_count else [False]),
                   'visible_target': visible_target, 'scalars': scalars,
                   'low': low, 'span': span, 'rotated': rotated, 'frame': frame}
        if self.config['placement_mode'] == 'full_mask':
            encoded['placement_records'] = observation.get('build_placements', [])
            encoded['placement_source_rate'] = source_ticks_per_second
        # Map cells retain categorical shroud information. The native enum is
        # 0=clear, 1=fogged, 2=unseen, not a continuous visibility score.
        visibility = np.asarray(observation['visibility_grid'], dtype=np.uint8)
        base = self._static_map(terrain, low, high, span, rotated)
        upgrade_ids, catalog_types = self.upgrade_ids, self.types
        entity_upgrades = np.zeros((max(real_count, 1), ENTITY_UPGRADE_SLOTS), dtype=int)
        entity_commands = np.zeros((max(real_count, 1), ENTITY_COMMAND_SLOTS), dtype=int)
        command_states = np.zeros((max(real_count, 1), ENTITY_COMMAND_SLOTS, 2))
        command_ids = self.command_ids
        grid_xy = np.clip((numeric[:real_count, :2] * side).astype(int), 0, side-1)
        cells = (grid_xy[:, 1]*side+grid_xy[:, 0]).tolist()
        # Every queue slot (re-export fix 6): a unit type (catalog id, -1 when the slot holds none)
        # or an upgrade (upgrade id, 0 when none); slot 0 is the item in production now.
        queue_units = np.full((max(real_count, 1), QUEUE_SLOTS), -1, dtype=int)
        queue_upgrades = np.zeros((max(real_count, 1), QUEUE_SLOTS), dtype=int)
        extra_rows, extra_index = [], []
        # Whether each own entity can place a building / queue a unit now: the training action mask's superset
        # (NeuralPolicy.object_masks), stored but never a model input.
        production_ready = np.zeros((max(real_count, 1), 2), dtype=bool)
        for index, e in enumerate(entities):
            if not e['own']:
                # A seen container's garrison, where the observation carries it; otherwise zero.
                if e.get('occupants') and e.get('capacity'):
                    extra_index.append(index)
                    extra_rows.append([0., min(e['occupants']/e['capacity'], 1.), 0., 0., 0., 0., 0., 0.])
                continue
            production_ready[index] = bool(e.get('buildable_templates')), bool(e.get('trainable_templates'))
            commands = e.get('commands', [])
            charging = e.get('command_cooldowns', [])
            capacity = e.get('capacity', 0)
            # Each button's own state: ready now, or charging with its progress
            # (Red Guard capture, Dragon Tank firewall, general's powers).
            # Evacuate is outside the command vocabulary.
            slots = sorted([(command_ids[name], 1., 1.) for name in commands if name in command_ids]
                           + [(command_ids[c['command']], 0., min(max(c['ready_percent'], 0), 100)/100)
                              for c in charging if c['command'] in command_ids])
            if len(slots) > ENTITY_COMMAND_SLOTS:
                raise ValueError('Entity has more commands than command slots')
            if slots:
                entity_commands[index, :len(slots)] = [slot[0] for slot in slots]
                command_states[index, :len(slots)] = [slot[1:] for slot in slots]
            rally = [0., 0., 0.]
            if e.get('has_rally'):
                point = np.asarray(e['rally_point'][:2], dtype=float)
                if rotated:  # Mirrored as the entities' own positions are (rotate above).
                    point = low+high-point
                position = np.clip((point-low)/span, 0, 1)
                rally = [1., float(position[0]), float(position[1])]
            clip, ammo = e.get('clip_size', 0), e.get('ammo', 0)  # clip 0: no clip
            if clip < 0 or not 0 <= ammo <= clip:
                raise ValueError('Invalid clip ammo')
            extra_index.append(index)
            extra_rows.append([float(bool(e.get('container_id', 0))), e.get('occupants', 0)/max(capacity, 1), *rally,
                               float(clip > 0), ammo/max(clip, 1), ammo/CLIP_SCALE])
            names = e.get('upgrades')
            if names:
                known = [upgrade_ids[name] for name in names if name in upgrade_ids]
                entity_upgrades[index, :len(known[:ENTITY_UPGRADE_SLOTS])] = known[:ENTITY_UPGRADE_SLOTS]
            for slot, item in enumerate(e.get('production_queue', [])[:QUEUE_SLOTS]):
                if item.get('unit_type'):
                    queue_units[index, slot] = catalog_types.get(item['unit_type'], 0)
                if item.get('upgrade'):
                    queue_upgrades[index, slot] = upgrade_ids.get(item['upgrade'], 0)
        if real_count:
            extra = np.zeros((real_count, EXTRA_ENTITY_FEATURES))
            if extra_rows:
                extra[extra_index] = extra_rows
        else:
            extra = np.asarray([[0]*EXTRA_ENTITY_FEATURES])
        player_flags, purchasable_sciences = self._player_flags(p)
        effect_numeric, effect_types, effect_powers = self._effects(observation, low, high, span, rotated,
                                                                    source_ticks_per_second)
        encoded.update(effect_numeric=effect_numeric, effect_types=effect_types, effect_powers=effect_powers)
        encoded.update(map_visibility=visibility, map_static=base, cells=np.asarray(cells or [0]),
                       extra_numeric=extra, production_ready=production_ready,
                       queue_units=queue_units, queue_upgrades=queue_upgrades,
                       entity_upgrades=entity_upgrades, entity_commands=entity_commands,
                       entity_command_states=command_states, player_flags=player_flags,
                       purchasable_sciences=purchasable_sciences,
                       player_identity=self.identity.player_identity(p['faction']))
        # Own start, enemy start (two-start maps: public) and its known flag, canonical and normalised like the
        # entity columns: the references for relative positions (relative_positions; model-only, read time).
        from relative_positions import enemy_start, references
        encoded['references'] = references(home_position, enemy_start(terrain, home_position), low, span, rotated)
        # Weapon-set art (WEAPON_ART_FEATURES), in entity order: zero where the export has none (crates, structures).
        drawn = column('drawn_construction', -1) if real_count else None  # -1: no scaffold drawn
        encoded['weapon_art'] = (np.column_stack([column('salvage_level', 0)/2, column('upgrade_art', 0),
                                                  drawn >= 0, np.maximum(drawn, 0)/100,
                                                  column('addon', 0)[:, None] == np.arange(1, ADDONS+1),
                                                  column('morale', 0).astype(int)[:, None] >> np.arange(MORALE_BITS) & 1,
                                                  np.asarray([e.get('weapon_bonus') or (1, 1, 1) for e in entities], dtype=float)-1])
                                 if real_count else np.zeros((1, WEAPON_ART_FEATURES)))
        encoded['battle_plans'] = self._battle_plans(observation)
        # The map's ground-distance table (ground_distance.py; zeros without one).
        from ground_distance import key_array
        encoded['ground_key'] = key_array(terrain)
        from unit_tasks import encode
        # Unit-task coordinates remain native world coordinates in the
        # transport snapshot; this helper rotates them exactly once.
        encode(self.config, observation, encoded, rotated=rotated)
        return encoded


class NeuralPolicy:
    def __init__(self, config, seed=1, *, parameters=True):
        """parameters=False builds the encoder, masks and targets only (preparation and identities)."""
        if config.get('architecture') != ARCHITECTURE or config.get('network') not in (None, 'alphastar', 'memoryfree', 'paced', 'movement', 'deep'):
            raise ValueError('Unsupported policy architecture')
        validate_production_scope(config)
        self.config, self.encoder = config, Encoder(config)
        self.kinds = KINDS
        self._masks = threading.local()
        self.command_index = {name: i for i, name in enumerate(config['commands'])}
        self.science_index = {name: i for i, name in enumerate(config['sciences'])}
        self._choices, self._menus = set(config['templates']), {}
        self.parameters = {}
        self.mobile_types, self.structure_types = set(), set()
        for key, choices in config['menus'].items():
            name, operation = key.rsplit('|', 1)
            if operation == 'train':
                self.mobile_types.update(choices)
                self.structure_types.add(name)
            else:
                self.mobile_types.add(name)
                self.structure_types.update(choices)
        # Units no menu lists under the type they have on the map: a trained Technical becomes one of three chassis
        # (the engine's build variations), and a pilot leaves its wreck.
        self.mobile_types.update(name for name in config['types'] if name.endswith('AmericaInfantryPilot')
                                 or name.partition('Chassis')[0] in self.mobile_types)
        self.structure_types -= self.mobile_types
        n, bins = config['map_side'], config['position_bins']
        if n <= 0 or 32 % n or bins % n or bins <= n or (bins//n) & (bins//n-1):
            raise ValueError('Invalid map/attention dimensions')
        # The no-op rate per second of game time that p(no-op) is set against in live play (decide). No longer a data
        # setting: exports hold no no-op rows (26 Nov). Checkpoints carry their own rate.
        if not 0 < config['snapshot_rate']*grid_ticks(config)/60 <= 1:
            raise ValueError('The snapshot rate must be positive and at most one per grid frame')
        self.snapshot_rate = config['snapshot_rate']
        if not np.isfinite(config.get('variant_l2', 0)) or config.get('variant_l2', 0) < 0:
            raise ValueError('Variant regularization must be finite and nonnegative')
        if config['placement_mode'] == 'full_mask' and config['angle_bins'] != 16:
            raise ValueError('Build angles must match the native 16-bin vocabulary')
        # SCC's selected action: one flat vocabulary of (kind, object) entries (action_vocabulary).
        self.actions = action_vocabulary(config)
        self.action_index = {(int(k), int(o)): i for i, (k, o) in enumerate(self.actions)}
        self._template_positions = {name: i for i, name in enumerate(config['templates'])}
        # The weight matrices and conv kernels the trainer decays (train_events.WEIGHT_DECAY, AdamW's usual
        # split): never biases, norms, embeddings, queries or keys learned as vectors.
        self.decayed = set()
        if not parameters:
            return
        rng = np.random.default_rng(seed)
        identity_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        W = widths(config)
        d, e, m, n = W['entity'], config['embedding'], config['map_hidden'], config['map_side']
        inner, key, core, a = W['heads']*W['head_width'], W['key'], W['core'], W['action_embedding']
        def w(name, shape, gain=1, *, generator=None):
            self.parameters[name] = Tensor((generator or rng).normal(0, gain/math.sqrt(shape[0]), shape), requires_grad=True)
            if not name.endswith('embedding'):
                self.decayed.add(name)
        def b(name, count, value=0):
            self.parameters[name] = Tensor(np.full(count, value), requires_grad=True)
        def c(name, outputs, inputs, size, gain=math.sqrt(2)):
            self.parameters[name] = Tensor(rng.normal(0, gain/math.sqrt(inputs*size*size), (outputs, inputs, size, size)),
                                           requires_grad=True)
            self.decayed.add(name)
            b(name+'_b', (outputs, 1, 1))
        def norm(name, size):
            b(name+'_g', size, 1.); b(name+'_b', size)
        vocab = self.encoder.identity.config
        # Unit input (plan Â§1a): type embedding, position and every other entity feature.
        # Embedding scale depends on vector width, not vocabulary size.
        self.parameters['family_embedding'] = Tensor(
            identity_rng.normal(0, 1/math.sqrt(e), (len(vocab['families']), e)), requires_grad=True)
        self.parameters['base_faction_embedding'] = Tensor(
            identity_rng.normal(0, .25/math.sqrt(e), (len(vocab['base_factions']), e)), requires_grad=True)
        self.parameters['base_faction_embedding'].data[0] = 0
        b('general_embedding', (len(vocab['generals']), e))
        b('variant_embedding', (len(vocab['objects']), e))
        w('entity_w', (ENTITY_FEATURES+EXTRA_ENTITY_FEATURES+derived_features(config)+5*e, d)); b('entity_b', d)
        # Row 0 is the empty upgrade slot; it is masked out of every sum.
        w('upgrade_embedding', (len(config['upgrades'])+1, e), .5)
        # v11 effect and sound-cue tokens (Encoder._effects); power 0 is none or unknown.
        w('effect_w', (EFFECT_FEATURES, d)); b('effect_b', d)
        w('effect_type_w', (e, d), .5); w('effect_power_w', (e, d), .5)
        w('power_embedding', (len(config['powers'])+1, e), .5)
        self.parameters['power_embedding'].data[0] = 0
        self.parameters['upgrade_embedding'].data[0] = 0
        # Per-entity buttons: ready, or charging plus progress. Row 0 is the empty slot.
        for name in ('entity_command_ready', 'entity_command_charging', 'entity_command_progress'):
            w(name+'_embedding', (len(config['commands'])+1, e), .5)
            self.parameters[name+'_embedding'].data[0] = 0
        from unit_tasks import NUMERIC, RELATIONS, RELATION_FEATURES
        w('task_w', (NUMERIC, d), .5)
        for role in RELATIONS:
            w('task_'+role+'_w', (d, d), .25)
            w('task_'+role+'_features_w', (RELATION_FEATURES, d), .25)
        # Group transformer (plan Â§1b): per layer and query group, one self- and three cross-attention
        # blocks with their own weights, concatenated into the group's FC; pre-norm, per-group FFN.
        groups = token_groups(config)
        for layer in range(ATTENTION_LAYERS):
            for g, group in enumerate(groups):
                name = f'attn{layer}_{group}'
                norm(name+'_ln', d)
                for s in group_sources(g, len(groups)):
                    for projection in ('q', 'k', 'v'):
                        w(f'{name}_{groups[s]}_{projection}', (d, inner))
                w(name+'_out_w', (len(groups)*inner, d), .5); b(name+'_out_b', d)
                norm(f'ffn{layer}_{group}_ln', d)
                w(f'ffn{layer}_{group}_in_w', (d, W['ffn']), math.sqrt(2)); b(f'ffn{layer}_{group}_in_b', W['ffn'])
                w(f'ffn{layer}_{group}_out_w', (W['ffn'], d), .5); b(f'ffn{layer}_{group}_out_b', d)
            # Relative positions: a per-head bias on unit-pair attention from their ground and straight-line distance
            # buckets (relative_positions.pair_buckets); zero at first, so attention starts as without it.
            from relative_positions import GROUND_BUCKETS, LINE_BUCKETS, relative
            if relative(config):
                b(f'attn{layer}_ground_bias', (GROUND_BUCKETS, W['heads']))
                b(f'attn{layer}_line_bias', (LINE_BUCKETS, W['heads']))
        # Group outputs (plan Â§1c): final norm, attention pooling, attention keys and the unit maps.
        for g, group in enumerate(GROUPS):
            # Every group is pooled; effects painted on the map (token_groups) skip the transformer and its norm,
            # and their pool reads the effect tokens directly (heard launches without a position reach the core).
            if group in groups:
                norm(f'final_{group}_ln', d)
            self.parameters[f'pool_{group}_query'] = Tensor(rng.normal(0, 1, (W['pool_queries'], inner)), requires_grad=True)
            w(f'pool_{group}_k', (d, inner)); w(f'pool_{group}_v', (d, inner))
            if g < UNIT_GROUPS:
                w(f'key_{group}_w', (d, key)); b(f'key_{group}_b', key)
                w(f'scatter_{group}_w', (d, W['scatter']), .5); b(f'scatter_{group}_b', W['scatter'])
        # Spatial (plan Â§1d): map planes and unit maps, our ResNet, a 1x1 conv, flatten and FC.
        scatter = W['scatter']
        c('map_project', scatter, MAP_CHANNELS+scatter, 1)
        from relative_positions import RELATIVE_MAP_CHANNELS, RELATIVE_STATIC_CHANNELS, relative
        if relative(config):
            # Relative positions' extra planes (map_planes: after the static map, and the idle-builder plane after
            # the dynamic ones), drawn from their own generator so every other weight starts as without them.
            weight = self.parameters['map_project'].data
            extra = np.random.default_rng([seed, 20261220]).normal(
                0, math.sqrt(2)/math.sqrt(MAP_CHANNELS+scatter), (scatter, RELATIVE_MAP_CHANNELS, 1, 1))
            self.parameters['map_project'] = Tensor(np.concatenate(
                [weight[:, :STATIC_MAP_CHANNELS], extra[:, :RELATIVE_STATIC_CHANNELS],
                 weight[:, STATIC_MAP_CHANNELS:MAP_CHANNELS], extra[:, RELATIVE_STATIC_CHANNELS:],
                 weight[:, MAP_CHANNELS:]], axis=1), requires_grad=True)
        c('map_down0', max(1, m//2), scatter, 4)
        c('map_down1', m, max(1, m//2), 4)
        for block in range(MAP_RESIDUAL_BLOCKS):
            c(f'map_res{block}_a', m, m, 3)
            c(f'map_res{block}_b', m, m, 3)
        c('map_out', W['map_out'], m, 1)
        w('map_fc_w', (n*n*W['map_out'], W['map_embedding']), math.sqrt(2)); b('map_fc_b', W['map_embedding'])
        # Scalars (plan Â§1e): every scalar input concatenated, FC-ReLU, FC-ReLU. The task validation
        # receipt starts with no effect, as its entity counterpart (task_w's validation columns).
        w('scalar_in_w', (scalar_input_size(config), W['scalar']), math.sqrt(2)); b('scalar_in_b', W['scalar'])
        w('scalar_hidden_w', (W['scalar'], W['scalar_out']), math.sqrt(2)); b('scalar_hidden_b', W['scalar_out'])
        # Core: FC-ReLU, then a residual LSTM of LSTM_LAYERS layer-normed layers (AlphaStar's internals).
        pooled = len(GROUPS)*W['pool_queries']*inner
        w('core_in_w', (W['scalar_out']+pooled+W['map_embedding'], core), math.sqrt(2)); b('core_in_b', core)
        actions = len(self.actions)
        if config.get('network'):  # Temporary comparison networks (network_alphastar.py).
            from network_alphastar import add_parameters
            add_parameters(w, b, c, W, config, actions)
        for layer in range(0 if config.get('network') else LSTM_LAYERS):
            w(f'core_lstm{layer}_x_w', (core, 4*core)); w(f'core_lstm{layer}_h_w', (core, 4*core))
            # Gate order (input, forget, cell, output); each gate normalised on its own; forget bias 1.
            self.parameters[f'core_lstm{layer}_gate_g'] = Tensor(np.ones((4, core)), requires_grad=True)
            gate_bias = np.zeros((4, core))
            gate_bias[1] = 1
            self.parameters[f'core_lstm{layer}_gate_b'] = Tensor(gate_bias, requires_grad=True)
            norm(f'core_lstm{layer}_cell', core)
        # Heads (plan Â§1f): every head reads the core output; the selected action is one flat softmax,
        # and each argument head has its own embedding of that action.
        hidden = config.get('head_hidden', 0)

        def head_in(head, size):
            """A head's input width. Config 'head_hidden' (model-only; user, 30 Nov): one ReLU layer of that width
            between the head's input [core, action embedding, summary] and its first layer (head_input)."""
            if not hidden:
                return size
            w(head+'_head_w', (size, hidden), math.sqrt(2)); b(head+'_head_b', hidden)
            return hidden
        if config.get('network') != 'alphastar':  # It has its own (network_alphastar).
            w('action_w', (head_in('action', core), actions), .1); b('action_b', actions)
        for head in ARGUMENT_HEADS:
            w(head+'_action_embedding', (actions, a), 1)
        # Selected units: a pointer network; the query LSTM steps once per chosen unit (end token last).
        uq = W['unit_query']
        w('unit_in_w', (head_in('unit', core+a), a)); b('unit_in_b', a)
        w('unit_ar_w', (key, a), .5); b('unit_ar_b', a)
        w('unit_query_w', (a, uq), .5); b('unit_query_b', uq)
        w('unit_lstm_input_w', (uq, 4*uq), .5); w('unit_lstm_hidden_w', (uq, 4*uq), .5); b('unit_lstm_b', 4*uq)
        w('unit_score_q_w', (uq, a)); w('unit_score_k_w', (key, a)); b('unit_score_b', a)
        self.parameters['unit_end_key'] = Tensor(rng.normal(0, 1/math.sqrt(key), key), requires_grad=True)
        summary = 2*d
        w('target_in_w', (head_in('target', core+a+summary), a)); b('target_in_b', a)
        w('target_score_k_w', (key, a))
        w('slot_w', (head_in('slot', core+a+summary), QUEUE_SLOTS), .1); b('slot_b', QUEUE_SLOTS)
        w('angle_w', (head_in('angle', core+a+angle_bearing_width(config)), config['angle_bins']), .1)
        b('angle_b', config['angle_bins'])
        # Target position: a query reshaped to 4 n x n planes beside the 1x1 map, FiLM blocks, upsampling.
        w('location_query_w', (head_in('position', core+a+summary), 4*n*n), .5); b('location_query_b', 4*n*n)
        w('location_film_w', (4*n*n, 2*LOCATION_BLOCKS*m), .1); b('location_film_b', 2*LOCATION_BLOCKS*m)
        c('location_input', m, W['map_out']+4, 1)
        for block in range(LOCATION_BLOCKS):
            c(f'location_block{block}_a', m, m, 1)
            c(f'location_block{block}_b', m, m, 3)
        if config['placement_mode'] == 'full_mask':
            w('build_map_w', (1, m), .2)
        channels = m
        stages = location_stages(config)
        for stage, outputs in enumerate(stages):
            # Transposed kernels are (in, out, K, K); the final logits start small.
            self.parameters[f'location_up{stage}'] = Tensor(rng.normal(
                0, (.1 if stage == len(stages)-1 else math.sqrt(2))/math.sqrt(channels*16), (channels, outputs, 4, 4)), requires_grad=True)
            self.decayed.add(f'location_up{stage}')
            b(f'location_up{stage}_b', (outputs, 1, 1))
            channels = outputs
        # Value: untrained in imitation (RL replaces it).
        w('value_w', (core, 1), .1); b('value_b', 1)

    def object_embedding(self, objects):
        """Shared family/base faction plus zero-initialized general/type residuals."""
        identity, p = self.encoder.identity, self.parameters
        return (p['family_embedding'][identity.families[objects]]
                + p['base_faction_embedding'][identity.base_factions[objects]]
                + p['general_embedding'][identity.generals[objects]]
                + p['variant_embedding'][objects])

    def type_embedding(self, types):
        return self.object_embedding(self.encoder.identity.type_objects[types])

    def queue_inputs(self, units, upgrades):
        """(current, pending): the item in production now (queue slot 0) and the sum of the rest,
        each a unit type embedding or an upgrade embedding; empty slots add nothing."""
        p, e = self.parameters, self.config['embedding']

        def items(u, g):
            u, g = np.asarray(u), np.asarray(g)
            unit = self.type_embedding(np.maximum(u, 0)) * Tensor((u >= 0).astype(float)[:, None])
            upgrade = p['upgrade_embedding'][g] * Tensor((g > 0).astype(float)[:, None])
            return unit + upgrade
        rows, slots = units.shape
        current = items(units[:, 0], upgrades[:, 0])
        pending = items(units[:, 1:].reshape(-1), upgrades[:, 1:].reshape(-1)).reshape((rows, slots-1, e)).sum(axis=1)
        return current, pending

    def regularization_loss(self):
        if not self.config.get('variant_l2', 0):
            return Tensor(0)
        # Apply once per optimizer update. There is no shrinkage on the shared
        # families or base faction representations.
        loss = Tensor(0)
        for name in ('general_embedding', 'variant_embedding'):
            parameter = self.parameters[name]
            loss = loss + (parameter*parameter).sum()
        return loss*self.config['variant_l2']

    def actor_mask(self, encoded, kind):
        """Owned actors that can perform `kind` now (a fresh copy; callers may modify it).

        Masks depend only on one encoded observation. Preparation asks for each
        kind several times per row (verb mask and target, then legality when a
        chunk of up to 128 rows is written), so recent observations' masks are
        kept per thread. Entries hold their observation, so ids are not reused.
        """
        return self._cached_mask(encoded, kind)[0].copy()

    mask_cache_rows = MASK_CACHE_ROWS

    def _cached_mask(self, encoded, kind):
        """(mask, whether any actor passes): the caller must not modify the mask."""
        cache = getattr(self._masks, 'recent', None)
        if cache is None:
            cache = self._masks.recent = OrderedDict()
        entry = cache.get(id(encoded))
        if entry is None or entry[0] is not encoded:
            rows = [(i, e) for i, e in enumerate(encoded['entities']) if e['own']]
            entry = cache[id(encoded)] = (encoded, {}, rows)
            if len(cache) > self.mask_cache_rows:
                cache.popitem(last=False)
        masks = entry[1]
        cached = masks.get(kind)
        if cached is None:
            mask = self._actor_mask(encoded, kind, entry[2])
            cached = masks[kind] = (mask, bool(mask.any()))
        return cached

    def production_available(self, actor, kind):
        """The actor's current build/train options as vanilla twins (generals_identity.production_twin)."""
        return {production_twin(self.config, name)
                for name in actor['buildable_templates' if kind == 'build' else 'trainable_templates']}

    def production_native(self, actor, kind, template):
        """The actor's own template whose twin is `template`: what a Tank/Nuke player sends to the engine."""
        for name in actor['buildable_templates' if kind == 'build' else 'trainable_templates']:
            if production_twin(self.config, name) == template:
                return name
        return template

    def _production_menu(self, name, kind):
        """The templates this type offers for `kind`, within the production scope."""
        key = (name, kind)
        menu = self._menus.get(key)
        if menu is None:
            name = production_twin(self.config, name)
            menu = self.config['menus'].get(name + '|' + ('train' if kind == 'rally' else kind), [])
            if kind in ('build', 'train') and self.config.get('production_scope') is not None:
                choices = self._choices
                menu = [template for template in menu if template in choices] if in_production_scope(self.config, name) else []
            menu = self._menus[key] = frozenset(menu)
        return menu

    def _actor_mask(self, encoded, kind, rows):
        """`rows` lists the owned entities: every other mask entry starts and stays False."""
        mask = encoded['own'].copy()
        if kind in PAIR_FIELDS:
            mask[[i for i, e in rows if not self._has_pair(encoded, i, e, kind)]] = False
        elif kind == 'resume_construction':
            entities, ids = encoded['entities'], encoded['ids']
            def resumes(i, actor):
                if actor.get('health', 0) <= 0 or actor.get('construction_percent', -1) != -1:
                    return False
                for identity in actor['resume_targets']:
                    j = ids.get(identity)
                    if j is not None and i != j:
                        target = entities[j]
                        if target['own'] and target.get('health', 0) > 0 and target.get('construction_percent', -1) >= 0:
                            return True
                return False
            mask[[i for i, e in rows if not resumes(i, e)]] = False
        elif kind in ('build', 'train', 'rally'):
            field = 'buildable_templates' if kind == 'build' else 'trainable_templates'
            for i, e in rows:
                menu = self._production_menu(e['type'], kind)
                passes = bool(menu and (kind == 'rally' or e.get('construction_percent') == -1))
                if kind == 'rally' and production_twin(self.config, e['type']) == 'GLATunnelNetwork':
                    passes = True  # units leaving a tunnel gather at its rally point, though it trains nothing
                if kind != 'rally' and passes:
                    passes = not menu.isdisjoint(self.production_available(e, kind))
                mask[i] = passes
        elif kind in ('move', 'attack_move', 'add_waypoint', 'stop'):
            # Stop too (user, 26 Nov): a Stop on buildings is the engine sending Stop alongside a train hotkey (the
            # War Factory's Listening Outpost key: the train follows ~0.1 s later), a duplicate, never a decision.
            mobile = self.mobile_types
            mask[[i for i, e in rows if e['type'] not in mobile]] = False
        elif kind == 'sell':
            structure = self.structure_types
            mask[[i for i, e in rows if e['type'] not in structure]] = False
        elif kind in COMMAND_KINDS:
            mask[[i for i, e in rows if not (e.get('commands') and self._commands(e, kind))]] = False
        elif kind == 'exit':
            observable = encoded['ids']
            mask[[i for i, e in rows if e.get('container_id', 0) not in observable]] = False
        elif kind == 'evacuate':
            info = self.config['command_info']
            mask[[i for i, e in rows if not any(info.get(name, [''])[0] == 'evacuate' for name in e.get('commands', ()))]] = False
        elif kind in GUARD_KINDS or kind == 'scatter':
            # Owner-only native flag: the group dispatch reaches every mobile AI.
            mask[[i for i, e in rows if not e.get('can_guard', False)]] = False
        elif kind == 'cancel_production':
            mask[[i for i, e in rows if not (e.get('construction_percent', -1) == -1 and e.get('production_queue'))]] = False
        elif kind == 'cancel_construction':
            mask[[i for i, e in rows if not (e['health'] > 0 and e.get('construction_percent', -1) >= 0)]] = False
        if kind in ('attack', 'attack_move', 'force_attack', 'force_attack_ground'):
            # Owner-only engine flags: garrisons and disabled/deploying weapons need more than a type.
            moving = kind == 'attack_move'
            mask[[i for i, e in rows if not (e['can_attack'] and (not moving or e['can_attack_move'])
                                             and e['health'] > 0 and e.get('construction_percent', -1) == -1)]] = False
        return mask

    def _has_pair(self, encoded, i, actor, kind):
        """Whether this owned actor has a target in dock_matrix or pair_matrix."""
        entities, ids = encoded['entities'], encoded['ids']
        if kind == 'dock':
            if actor['health'] <= 0 or actor.get('construction_percent', -1) != -1:
                return False
            for identity in actor['dock_targets']:
                j = ids.get(identity)
                if j is not None and j != i:
                    e = entities[j]
                    if ((e['own'] or e['visible']) and e.get('construction_percent', -1) == -1
                            and not (e['max_health'] > 0 and e['health'] <= 0)):
                        return True
            return False
        if actor['health'] <= 0:
            return False
        for identity in actor.get(PAIR_FIELDS[kind], ()):
            j = ids.get(identity)
            if j is not None and j != i and (entities[j]['own'] or entities[j]['visible']):
                return True
        return False

    def dock_matrix(self, encoded):
        """Owned actor/observable target pairs from the engine's own docking legality."""
        entities = encoded['entities']
        pairs = np.zeros((len(encoded['own']), len(encoded['own'])), dtype=bool)
        observable = np.asarray([(e['own'] or e['visible'])
            and e.get('construction_percent', -1) == -1
            and not (e['max_health'] > 0 and e['health'] <= 0) for e in entities] or [False])
        for i, actor in enumerate(entities):
            if not actor['own'] or actor['health'] <= 0 or actor.get('construction_percent', -1) != -1:
                continue
            for target_id in actor['dock_targets']:
                j = encoded['ids'].get(target_id)
                if j is not None:
                    pairs[i, j] = observable[j]
            pairs[i, i] = False
        return pairs

    def _commands(self, entity, kind):
        """Owned, currently usable commands of one kind, as policy vocabulary indices."""
        if not entity['own'] or entity.get('health', 0) <= 0 or entity.get('construction_percent', -1) != -1:
            return set()
        info, index = self.config['command_info'], self.command_index
        return {index[name] for name in entity.get('commands', ()) if name in index and info[name][0] == kind}

    def command_mask(self, encoded, kind, selected):
        """Commands every selected actor can use now (the native group dispatch)."""
        mask = np.zeros(len(self.config['commands']), dtype=bool)
        if selected:
            common = set.intersection(*(self._commands(encoded['entities'][i], kind) for i in selected))
            mask[sorted(common)] = True
        return mask

    def science_mask(self, encoded):
        return np.asarray(encoded['purchasable_sciences'], dtype=bool).reshape(len(self.config['sciences']))

    def enter_matrix(self, encoded):
        """Owned actor/observable container pairs from the engine's own enter legality."""
        return self.pair_matrix(encoded, 'enter')

    def pair_matrix(self, encoded, kind):
        """Owned actor/observable target pairs from a native owner-only legality list."""
        entities, field = encoded['entities'], PAIR_FIELDS[kind]
        pairs = np.zeros((len(encoded['own']), len(encoded['own'])), dtype=bool)
        for i, actor in enumerate(entities):
            if not actor['own'] or actor['health'] <= 0:
                continue
            for target_id in actor.get(field, ()):
                j = encoded['ids'].get(target_id)
                if j is not None and j != i and (entities[j]['own'] or entities[j]['visible']):
                    pairs[i, j] = True
        return pairs

    def slot_mask(self, encoded, selected):
        mask = np.zeros(QUEUE_SLOTS, dtype=bool)
        if len(selected) == 1:
            mask[:min(len(encoded['entities'][selected[0]].get('production_queue', ())), QUEUE_SLOTS)] = True
        return mask

    def force_targets(self, encoded, selected):
        """Any currently observable live object other than the attackers themselves."""
        mask = np.asarray([(e['own'] or e['visible']) and not (e['max_health'] > 0 and e['health'] <= 0)
                           for e in encoded['entities']] or [False])
        mask[list(selected)] = False
        return mask

    def command_targets(self, encoded, selected, command):
        """Observable objects every selected actor may target with this command."""
        name = self.config['commands'][command]
        mask = np.zeros(len(encoded['own']), dtype=bool)
        sets = []
        for i in selected:
            entry = next((t for t in encoded['entities'][i].get('command_targets', ()) if t['command'] == name), None)
            sets.append(set(entry['targets']) if entry else set())
        for identity in set.intersection(*sets) if sets else ():
            j = encoded['ids'].get(identity)
            if j is not None and (encoded['entities'][j]['own'] or encoded['entities'][j]['visible']):
                mask[j] = True
        return mask

    def resume_matrix(self, encoded):
        """Exact native owner-only legality."""
        pairs = np.zeros((len(encoded['own']), len(encoded['own'])), dtype=bool)
        for i, actor in enumerate(encoded['entities']):
            if not actor['own'] or actor.get('health', 0) <= 0 or actor.get('construction_percent', -1) != -1:
                continue
            for identity in actor['resume_targets']:
                j = encoded['ids'].get(identity)
                if j is None or i == j:
                    continue
                target = encoded['entities'][j]
                pairs[i, j] = bool(target['own'] and target.get('health', 0) > 0
                    and target.get('construction_percent', -1) >= 0)
        return pairs

    def target_mask(self, encoded, kind, selected, command=None):
        if kind == 'attack':
            return encoded['visible_target']
        if kind == 'dock':
            return self.dock_matrix(encoded)[selected].all(axis=0) if selected else np.zeros_like(encoded['own'])
        if kind == 'resume_construction':
            return self.resume_matrix(encoded)[selected].all(axis=0) if len(selected) == 1 else np.zeros_like(encoded['own'])
        if kind in PAIR_FIELDS and kind != 'dock':
            return self.pair_matrix(encoded, kind)[selected].all(axis=0) if selected else np.zeros_like(encoded['own'])
        if kind == 'force_attack':
            return self.force_targets(encoded, selected)
        if kind == 'ability' and command is not None:
            return self.command_targets(encoded, selected, command)
        raise ValueError('Command has no entity target')

    def selection_mask(self, encoded, kind, selected, actors=None):
        mask = self.actor_mask(encoded, kind) if actors is None else actors.copy()
        if kind in PAIR_FIELDS and selected:
            pairs = self.dock_matrix(encoded) if kind == 'dock' else self.pair_matrix(encoded, kind)
            mask &= (pairs & pairs[selected].all(axis=0)).any(axis=1)
        if kind == 'ability' and selected:
            # Group dispatch needs one command shared by every member.
            common = set.intersection(*(self._commands(encoded['entities'][i], kind) for i in selected))
            mask &= np.asarray([bool(common & self._commands(e, kind)) for e in encoded['entities']] or [False])
        return mask

    def verb_mask(self, encoded):
        mask = np.asarray([True] + [k not in UNITLESS_KINDS and self._cached_mask(encoded, k)[1] for k in KINDS[1:]])
        mask[KINDS.index('science')] = bool(np.any(encoded['purchasable_sciences']))
        mask[KINDS.index('attack')] &= bool(encoded['visible_target'].any())
        # A forced attack needs some other observable object to aim at.
        mask[KINDS.index('force_attack')] &= int(self.force_targets(encoded, []).sum()) > 1
        return mask

    def target(self, encoded, actions):
        if not actions:
            return {'kind': 'wait'}
        if len(actions) != 1 or actions[0]['kind'] not in KINDS:
            raise Unrepresentable('Only one supported command per decision; resignation is excluded')
        a, target = actions[0], {'kind': actions[0]['kind']}
        kind = a['kind']
        config = self.config
        try:
            if not self.verb_mask(encoded)[KINDS.index(kind)]:
                raise Unrepresentable('Verb outside current action mask')
            if kind == 'science':
                target['science'] = self.science_index[a['science']]
                if not self.science_mask(encoded)[target['science']]:
                    raise Unrepresentable('Science not purchasable now')
                return target
            ids = a['units'] if kind in GROUP_KINDS else [a.get('builder', a.get('producer'))]
            selection = sorted({encoded['ids'][i] for i in ids})
            if kind in ('attack', 'force_attack', 'move', 'attack_move', 'add_waypoint', 'stop'):
                # The engine sends the order to the whole selection; members that cannot follow it (an ambulance told
                # to attack among Humvees, a captured car wreck told to move) ignore it: the decision is the others'.
                able = self.actor_mask(encoded, kind)
                selection = [i for i in selection if able[i]] or selection
            if not selection or len(selection) > selection_limit(config, kind):
                raise Unrepresentable('Invalid or oversized selected group')
            if kind == 'resume_construction' and len(selection) != 1:
                raise Unrepresentable('Resume construction requires one chosen builder')
            if not all(self.actor_mask(encoded, kind)[i] for i in selection):
                raise Unrepresentable('Actor outside structural action mask')
            target['selection'] = selection
            if kind in COMMAND_KINDS:
                if a['command'] not in self.command_index:
                    raise Unrepresentable('Command outside policy command scope')
                target['command'] = self.command_index[a['command']]
                if not self.command_mask(encoded, kind, selection)[target['command']]:
                    raise Unrepresentable('Command not usable by every selected actor')
            if command_target(config, target) == 'entity':
                target['target'] = encoded['ids'][a['target']]
                if not self.target_mask(encoded, kind, selection, target.get('command'))[target['target']]:
                    raise Unrepresentable('Target outside observable compatible entities')
            if kind == 'cancel_production':
                target['slot'] = a['slot']
                if type(a['slot']) is not int or not 0 <= a['slot'] < QUEUE_SLOTS or not self.slot_mask(encoded, selection)[a['slot']]:
                    raise Unrepresentable('Cancelled queue slot is empty')
            if kind in ('build', 'train'):
                template = production_twin(config, a['template'])
                target['template'] = config['templates'].index(template)
                actor = encoded['entities'][selection[0]]
                if template not in config['menus'].get(production_twin(config, actor['type']) + '|' + kind, []):
                    raise Unrepresentable('Template outside producer menu')
                if template not in self.production_available(actor, kind):
                    raise Unrepresentable('Template outside current capabilities')
            if command_target(config, target) == 'position':
                bins = config['position_bins']
                normalized = (np.asarray(a['position'][:2]) - encoded['low']) / encoded['span']
                # A click off the map's edge (0.4% of orders, 23 Nov) is clamped to the edge cell, not dropped.
                x, y = np.clip(np.floor(normalized * bins), 0, bins - 1).astype(int).tolist()
                # Quantize once in world coordinates; then mirror the grid index.
                if encoded['rotated']:
                    x, y = bins-1-x, bins-1-y
                n, fine = config['map_side'], bins//config['map_side']
                target.update(x=x, y=y, cell=(y//fine)*n + x//fine, offset=(y%fine)*fine + x%fine)
            if kind == 'build':
                target['angle'] = (round(a.get('angle', 0) / math.tau * config['angle_bins'])
                                   + (config['angle_bins']//2 if encoded['rotated'] else 0)) % config['angle_bins']
        except Unrepresentable:
            raise
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise Unrepresentable(str(error)) from error
        if kind == 'build' and config['placement_mode'] == 'full_mask':
            # A missing grid is an export defect, not an unrepresentable label.
            from build_placement import mask_for
            mask = mask_for(config, encoded, target['selection'][0], target['template'], target['angle'])
            if not mask[target['y'], target['x']]:
                raise Unrepresentable('Quantized build placement outside observed legality mask')
        return target

    def action_choice(self, target):
        """The flat action index of a teacher or decision target."""
        return self.action_index[(KINDS.index(target['kind']), action_object(target))]

    def object_masks(self, encoded):
        """{kind: objects some own unit offers} for the object kinds, from the stored arrays alone.

        A template counts when a complete own unit has it on its (production-scope) menu and has
        any choice available now; a command when a live complete own unit has its button ready.
        The stored arrays hold no per-unit prerequisites, so this is a superset of the exact
        choices; the teacher's object is always in it (test_alphagenerals)."""
        config = self.config
        numeric, ready = np.asarray(encoded['numeric']), np.asarray(encoded['production_ready'])
        own = np.asarray(encoded['own'], dtype=bool)
        complete = own & (numeric[:, CONSTRUCTED_COLUMN] > .5)
        alive = complete & (numeric[:, HEALTH_COLUMN] > 0)
        types = np.asarray(encoded['types'])
        index = self._template_positions
        masks = {}
        for kind, column in (('build', 0), ('train', 1)):
            mask = np.zeros(len(config['templates']), dtype=bool)
            for t in np.unique(types[complete & ready[:, column]]):
                mask[[index[name] for name in self._production_menu(config['types'][t], kind) if name in index]] = True
            masks[kind] = mask
        ids, states = np.asarray(encoded['entity_commands'])[alive], np.asarray(encoded['entity_command_states'])[alive]
        ready = np.unique(ids[(states[..., 0] > .5) & (ids > 0)])-1
        info = config['command_info']
        for kind in COMMAND_KINDS:
            mask = np.zeros(len(config['commands']), dtype=bool)
            mask[[c for c in ready if info[config['commands'][c]][0] == kind]] = True
            masks[kind] = mask
        masks['science'] = self.science_mask(encoded)
        return masks

    def action_mask(self, encoded, verb=None):
        """Flat action mask: the kind mask (verb_mask, or the stored one) times object_masks."""
        verb = np.asarray(self.verb_mask(encoded) if verb is None else verb, dtype=bool)
        mask = verb[self.actions[:, 0]].copy()
        objects = self.object_masks(encoded)
        for kind, values in objects.items():
            rows = self.actions[:, 0] == KINDS.index(kind)
            mask[rows] &= values[self.actions[rows, 1]]
        return mask

    def object_actors(self, encoded, kind, obj):
        """Owned units that can perform `kind` with this object now (live play: exact)."""
        mask = self.actor_mask(encoded, kind)
        for i, e in enumerate(encoded['entities']):
            if not mask[i]:
                continue
            if kind in ('build', 'train'):
                template = self.config['templates'][obj]
                mask[i] = template in self._production_menu(e['type'], kind) and template in self.production_available(e, kind)
            else:
                mask[i] = obj in self._commands(e, kind)
        return mask

    def exact_action_mask(self, encoded, mask=None):
        """action_mask (computed, or this one's copy) narrowed to the objects some actor can use now (live play only)."""
        mask = self.action_mask(encoded) if mask is None else mask.copy()
        for i in np.flatnonzero(mask & (self.actions[:, 1] >= 0)):
            k, obj = self.actions[i]
            if KINDS[k] in UNITLESS_KINDS:
                continue
            mask[i] = bool(self.object_actors(encoded, KINDS[k], int(obj)).any())
        return mask

    def live_mask(self, encoded):
        """The action mask live play samples from: only objects some unit can use now (all of action_mask if none).
        decide(live_mask=...) takes it precomputed, so an inference server's game processes work it out in parallel."""
        mask = self.action_mask(encoded)
        exact = self.exact_action_mask(encoded, mask)
        return exact if exact.any() else mask

    # AlphaGenerals network (notes/plan.md Â§1), one observation at a time. torch_policy_v3 batches
    # the same equations; test_alphagenerals holds them equal.

    def _layer_norm(self, x, name):
        p = self.parameters
        return x.layer_norm()*p[name+'_g']+p[name+'_b']

    def _conv(self, values, name, stride=1, padding=0):
        return conv2d(values, self.parameters[name], stride, padding)+self.parameters[name+'_b']

    def _attend(self, q, k, v, bias=None):
        """Multi-head attention of query rows over source rows, heads concatenated. bias: (layer, ground buckets,
        line buckets) of each (query, source) pair, for relative positions' per-head distance bias."""
        W = widths(self.config)
        width, parts = W['head_width'], []
        for head in range(W['heads']):
            sl = slice(head*width, (head+1)*width)
            logits = q[:, sl] @ k[:, sl].transpose()/math.sqrt(width)
            if bias is not None:
                layer, ground, line = bias
                p = self.parameters
                logits = logits+p[f'attn{layer}_ground_bias'][(ground, head)]+p[f'attn{layer}_line_bias'][(line, head)]
            weights = logits.softmax(axis=1)
            parts.append(weights @ v[:, sl])
        return concatenate(parts, axis=1)

    def _entity_inputs(self, encoded):
        """(units (count, d), effect tokens (k, d) or None): each unit's embedded input (plan Â§1a)."""
        p, e = self.parameters, self.config['embedding']
        from relative_positions import relative, relative_view
        view = relative_view(self.config, encoded) if relative(self.config) else None
        if view is not None:
            features = np.concatenate([view['numeric'], view['extra_numeric'],
                                       derived_inputs(encoded['numeric'], view['position'],
                                                      weapon_art(self.config, encoded))], axis=1)
        else:
            features = np.concatenate([encoded['numeric'], encoded['extra_numeric'],
                                       derived_inputs(encoded['numeric'], art=weapon_art(self.config, encoded))], axis=1)
        task_numeric = encoded['task_numeric'] if view is None else view['task_numeric']
        relation_features = (encoded if view is None else view)['task_relation_features']
        effect_numeric = encoded['effect_numeric'] if view is None else view['effect_numeric']
        offset = features.shape[1]
        slots = encoded['entity_upgrades']
        filled = Tensor((slots.reshape(-1) > 0).astype(float)[:, None])
        upgrades = (p['upgrade_embedding'][slots.reshape(-1)]*filled).reshape((len(slots), slots.shape[1], e)).sum(axis=1)
        commands = entity_command_inputs(p, encoded['entity_commands'], encoded['entity_command_states'], e)
        current, pending = self.queue_inputs(encoded['queue_units'], encoded['queue_upgrades'])
        base = (Tensor(features) @ p['entity_w'][:offset]
                + self.type_embedding(encoded['types']) @ p['entity_w'][offset:offset+e]
                + current @ p['entity_w'][offset+e:offset+2*e]
                + pending @ p['entity_w'][offset+2*e:offset+3*e]
                + upgrades @ p['entity_w'][offset+3*e:offset+4*e]
                + commands @ p['entity_w'][offset+4*e:offset+5*e]
                + p['entity_b']).tanh()
        from unit_tasks import RELATIONS
        addition = Tensor(task_numeric) @ p['task_w']
        for i, role in enumerate(RELATIONS):
            linked = base[encoded['task_relations'][:, i]]
            addition = addition + (linked @ p['task_'+role+'_w']) * Tensor(encoded['task_relation_valid'][:, i:i+1])
            addition = addition + Tensor(relation_features[:, i]) @ p['task_'+role+'_features_w']
        units = (base+addition).tanh()
        effects = None
        if len(encoded['effect_numeric']):
            effects = (Tensor(effect_numeric) @ p['effect_w']
                       + self.type_embedding(encoded['effect_types']) @ p['effect_type_w']
                       + p['power_embedding'][encoded['effect_powers']] @ p['effect_power_w'] + p['effect_b']).tanh()
        return units, effects

    def _group_transformer(self, rows, pairs=None):
        """Per-group features (Tensor (n_g, d), or None for an empty group) after the plan Â§1b layers.
        pairs: (ground buckets, line buckets, members) for relative positions' unit-pair attention bias."""
        p, W = self.parameters, widths(self.config)
        inner = W['heads']*W['head_width']
        x = list(rows)
        for layer in range(ATTENTION_LAYERS):
            normed = [None if value is None else self._layer_norm(value, f'attn{layer}_{GROUPS[g]}_ln')
                      for g, value in enumerate(x)]
            updated = []
            for g, value in enumerate(x):
                if value is None:
                    updated.append(None)
                    continue
                name, ffn = f'attn{layer}_{GROUPS[g]}', f'ffn{layer}_{GROUPS[g]}'
                parts = []
                for s in group_sources(g):
                    if normed[s] is None:  # An empty source group contributes zeros.
                        parts.append(Tensor(np.zeros((len(value.data), inner))))
                        continue
                    pair = f'{name}_{GROUPS[s]}'
                    bias = None
                    if pairs is not None and g < UNIT_GROUPS and s < UNIT_GROUPS:
                        ground, line, members = pairs
                        cross = np.ix_(members[g], members[s])
                        bias = (layer, ground[cross].astype(np.int64), line[cross].astype(np.int64))
                    parts.append(self._attend(normed[g] @ p[pair+'_q'], normed[s] @ p[pair+'_k'], normed[s] @ p[pair+'_v'],
                                              bias))
                value = value+concatenate(parts, axis=1) @ p[name+'_out_w']+p[name+'_out_b']
                hidden = (self._layer_norm(value, ffn+'_ln') @ p[ffn+'_in_w']+p[ffn+'_in_b']).relu()
                updated.append(value+hidden @ p[ffn+'_out_w']+p[ffn+'_out_b'])
            x = updated
        return [None if value is None else self._layer_norm(value, f'final_{GROUPS[g]}_ln') for g, value in enumerate(x)]

    def _pool(self, value, group):
        """Attention pooling (SCC Â§A.3): learned queries over a group's units, heads flattened."""
        p, W = self.parameters, widths(self.config)
        heads, width, queries = W['heads'], W['head_width'], W['pool_queries']
        if value is None:
            return Tensor(np.zeros(queries*heads*width))
        k, v, q = value @ p[f'pool_{group}_k'], value @ p[f'pool_{group}_v'], p[f'pool_{group}_query']
        parts = []
        for j in range(queries):
            for head in range(heads):
                sl = slice(head*width, (head+1)*width)
                parts.append((k[:, sl] @ q[j, sl]/math.sqrt(width)).softmax() @ v[:, sl])
        return concatenate(parts)

    @staticmethod
    def _entity_order(values, members, count, width):
        """Unit-group rows back in entity order (count, width); padding rows are zero."""
        present = [(value, rows) for value, rows in zip(values, members) if value is not None]
        stacked = concatenate([value for value, _ in present]+[Tensor(np.zeros((1, width)))])
        position = np.full(count, len(stacked.data)-1)
        if present:
            position[np.concatenate([rows for _, rows in present])] = np.arange(len(stacked.data)-1)
        return stacked[position]

    def _encode_map(self, encoded, scattered):
        """(1x1 map (map_out, n, n), map embedding): plan Â§1d."""
        p, config = self.parameters, self.config
        side = config['map_side']*SCATTER_SCALE//MAP_POOL
        real = np.zeros(len(scattered.data), dtype=bool)
        real[:len(encoded['entities'])] = True
        pixels = coarse_pixels(encoded['cells'], side*MAP_POOL)
        image = scatter_sum(scattered*Tensor(scatter_weights(pixels, real, side)[:, None]), pixels, side)
        x = self._conv(concatenate([Tensor(map_planes(encoded, MAP_POOL, config)), image]), 'map_project').relu()
        for stage in range(MAP_STAGES):
            x = self._conv(x, f'map_down{stage}', 2, 1).relu()
        for block in range(MAP_RESIDUAL_BLOCKS):
            residual = x
            x = self._conv(x.relu(), f'map_res{block}_a', padding=1)
            x = self._conv(x.relu(), f'map_res{block}_b', padding=1)+residual
        out = self._conv(x.relu(), 'map_out').relu()
        return out, (out.reshape((-1,)) @ p['map_fc_w']+p['map_fc_b']).relu()

    def _scalars(self, encoded):
        """Every scalar input, concatenated in scalar_input_size's order, through FC-ReLU, FC-ReLU."""
        p = self.parameters
        faction, general = encoded['player_identity']
        identity = p['base_faction_embedding'][faction]+p['general_embedding'][general]
        # Known from the lobby in fair play. (0, 0) is the unknown row.
        faction, general = encoded.get('enemy_identity', (0, 0))
        enemy = p['base_faction_embedding'][faction]+p['general_embedding'][general]
        own, seen, remembered, types = unit_counts(encoded)
        size = len(self.config['types'])
        parts = [Tensor(scalar_inputs(self.config, encoded)), identity, enemy,
                 # Set per game by the dataset or the live actor; absent means both unrated.
                 Tensor(np.asarray(encoded.get('ratings', UNRATED), dtype=float)),
                 Tensor(apm_input(self.config, encoded)), Tensor(encoded['player_flags']),
                 Tensor(np.sqrt(np.bincount(types[own], minlength=size))), Tensor(np.sqrt(np.bincount(types[seen], minlength=size))),
                 *([Tensor(np.sqrt(np.bincount(types[remembered], minlength=size)))]
                   if self.config.get('remembered_counts') else []),
                 Tensor(np.asarray(self.verb_mask(encoded), dtype=float))]
        x = (concatenate(parts) @ p['scalar_in_w']+p['scalar_in_b']).relu()
        return (x @ p['scalar_hidden_w']+p['scalar_hidden_b']).relu()

    def initial_state(self):
        """The core LSTM's (h, c) per layer at a game's start."""
        size = widths(self.config)['core']
        return [(np.zeros(size), np.zeros(size)) for _ in range(LSTM_LAYERS)]

    def _core(self, core_input, state):
        """(core output, next state): FC-ReLU u, then u + a residual LSTM step (plan Â§1e)."""
        if self.config.get('network'):
            raise ValueError('The comparison networks play only through TorchLivePolicy')
        p, size = self.parameters, widths(self.config)['core']
        u = (core_input @ p['core_in_w']+p['core_in_b']).relu()
        x, following = u, []
        for layer, (h, c) in enumerate(self.initial_state() if state is None else state):
            h, c = tensor(h), tensor(c)
            gates = ((x @ p[f'core_lstm{layer}_x_w']+h @ p[f'core_lstm{layer}_h_w']).reshape((4, size)).layer_norm()
                     * p[f'core_lstm{layer}_gate_g']+p[f'core_lstm{layer}_gate_b'])
            c = gates[1].sigmoid()*c+gates[0].sigmoid()*gates[2].tanh()
            h = gates[3].sigmoid()*self._layer_norm(c, f'core_lstm{layer}_cell').tanh()
            following.append((h, c))
            x = h
        return u+x, following

    def encode_observation(self, encoded):
        """Encoder outputs for one observation: unit features, keys, the 1x1 map and the core input."""
        p, W = self.parameters, widths(self.config)
        units, effects = self._entity_inputs(encoded)
        count, real = len(units.data), len(encoded['entities'])
        owners = [e['owner'] for e in encoded['entities']]+[-1]*(count-real)
        groups = unit_groups(encoded['own'], owners, np.arange(count) < real)
        members = [np.flatnonzero(groups == g) for g in range(UNIT_GROUPS)]
        from relative_positions import pair_buckets, relative
        pairs = (*pair_buckets(encoded, count), members) if relative(self.config) else None
        final = self._group_transformer([units[rows] if len(rows) else None for rows in members]+[effects], pairs)
        units = final[:UNIT_GROUPS]
        def project(name, width, activation=False):
            values = [None if value is None else value @ p[f'{name}_{GROUPS[g]}_w']+p[f'{name}_{GROUPS[g]}_b']
                      for g, value in enumerate(units)]
            if activation:
                values = [None if value is None else value.relu() for value in values]
            return self._entity_order(values, members, count, width)
        spatial, map_embedding = self._encode_map(encoded, project('scatter', W['scatter'], True))
        pools = [self._pool(value, GROUPS[g]) for g, value in enumerate(final)]
        return {'features': self._entity_order(units, members, count, W['entity']),
                'keys': project('key', W['key']), 'map': spatial,
                'core_input': concatenate([self._scalars(encoded), *pools, map_embedding])}

    def _trunk(self, encoded, state=None):
        if self.config.get('network'):  # Before encoding: effects='map' has no NumPy encoder either.
            raise ValueError('The comparison networks play only through TorchLivePolicy')
        trunk = self.encode_observation(encoded)
        trunk['core'], trunk['state'] = self._core(trunk['core_input'], state)
        p = self.parameters
        trunk['value'] = (trunk['core'] @ p['value_w']+p['value_b'])[0]
        return trunk

    def _with_action(self, trunk, head, action, summary=None):
        """[core output â€– this head's embedding of the selected action â€– selected units' mean, max]."""
        parts = [trunk['core'], self.parameters[head+'_action_embedding'][action]]
        return self._head_input(concatenate(parts+([summary] if summary is not None else [])), head)

    def _head_input(self, x, head):
        """The optional per-head ReLU layer (config 'head_hidden')."""
        if not self.config.get('head_hidden'):
            return x
        p = self.parameters
        return (x @ p[head+'_head_w']+p[head+'_head_b']).relu()

    def _pace(self, trunk):
        """log(order rate / own mean) for networks with a pace head (paced_network), else None."""
        return None

    def _order_logits(self, trunk, mask):
        """The order head's capped logits, to draw an order from in live play."""
        return cap_logits(self._sampling_logits(self._action_logits(trunk)), mask)

    def _action_logits(self, trunk):
        p = self.parameters
        return self._head_input(trunk['core'], 'action') @ p['action_w']+p['action_b']

    def _lstm_step(self, query, state):
        """One step of torch's LSTM equations; state is (hidden, cell)."""
        p, key = self.parameters, len(query.data)
        gates = query @ p['unit_lstm_input_w']+state[0] @ p['unit_lstm_hidden_w']+p['unit_lstm_b']
        cell = gates[key:2*key].sigmoid()*state[1]+gates[:key].sigmoid()*gates[2*key:3*key].tanh()
        return gates[3*key:].sigmoid()*cell.tanh(), cell

    def _unit_begin(self, trunk, action):
        p, size = self.parameters, widths(self.config)['unit_query']
        zeros = Tensor(np.zeros(size))
        return {'context': self._with_action(trunk, 'unit', action) @ p['unit_in_w']+p['unit_in_b'],
                'state': (zeros, zeros), 'embedding': p['unit_action_embedding'][action]}

    def _unit_scores(self, trunk, unit):
        """(scores over every entity then the end token, next unit state): SCC's conditioned
        concat-attention, score_i = e_a . tanh(W [query; key_i])."""
        p = self.parameters
        state = self._lstm_step(unit['context'].relu() @ p['unit_query_w']+p['unit_query_b'], unit['state'])
        keys = concatenate([trunk['keys'], p['unit_end_key'].reshape((1, -1))])
        hidden = (keys @ p['unit_score_k_w']+(state[0] @ p['unit_score_q_w']+p['unit_score_b'])).tanh()
        return hidden @ unit['embedding'], {**unit, 'state': state}

    def _unit_add(self, trunk, unit, index):
        p = self.parameters
        return {**unit, 'context': unit['context']+(trunk['keys'][index]/SELECTED_UNIT_DIVISOR) @ p['unit_ar_w']+p['unit_ar_b']}

    def _selection_summary(self, trunk, selected):
        """[Mean, Max] of the selected units' final features; zeros without a selection."""
        if not selected:
            return Tensor(np.zeros(2*widths(self.config)['entity']))
        rows = trunk['features'][np.asarray(selected)]
        return concatenate([rows.mean(axis=0), rows.max(axis=0)])

    def _slot_logits(self, trunk, action, summary):
        p = self.parameters
        return self._with_action(trunk, 'slot', action, summary) @ p['slot_w']+p['slot_b']

    def _target_logits(self, trunk, action, summary):
        p = self.parameters
        query = self._with_action(trunk, 'target', action, summary) @ p['target_in_w']+p['target_in_b']
        return (trunk['keys'] @ p['target_score_k_w']+query).tanh() @ p['target_action_embedding'][action]

    def _angle_logits_many(self, trunk, action, bearings):
        """(K, angle_bins) angle logits at K sites: bearings (K, BEARING_FEATURES). Values only (placement search)."""
        p, rows = self.parameters, len(bearings)
        parts = [np.tile(trunk['core'].data, (rows, 1)), np.tile(p['angle_action_embedding'].data[action], (rows, 1)),
                 np.asarray(bearings, dtype=np.float64)]
        x = self._head_input(Tensor(np.concatenate(parts, axis=1)), 'angle')
        return x @ p['angle_w']+p['angle_b']

    def _angle_logits(self, trunk, action, bearings=None):
        """bearings: construction_bearings from the drawn site (config 'angle_bearings'), else None."""
        p = self.parameters
        extra = None if bearings is None else Tensor(np.asarray(bearings, dtype=np.float64))
        return self._with_action(trunk, 'angle', action, extra) @ p['angle_w']+p['angle_b']

    def _location(self, trunk, action, summary, build_features=None):
        """Logits (n*n, offsets) for one position argument: one 256x256 map, capped as a whole."""
        p, config = self.parameters, self.config
        n, m = config['map_side'], config['map_hidden']
        query = self._with_action(trunk, 'position', action, summary) @ p['location_query_w']+p['location_query_b']
        x = self._conv(concatenate([trunk['map'], query.reshape((4, n, n))]).relu(), 'location_input').relu()
        film = query @ p['location_film_w']+p['location_film_b']
        for block in range(LOCATION_BLOCKS):
            residual = self._conv(x, f'location_block{block}_a').relu()
            y = self._conv(residual, f'location_block{block}_b', padding=1)
            gamma = film[2*block*m:(2*block+1)*m].reshape((m, 1, 1))+1
            beta = film[(2*block+1)*m:(2*block+2)*m].reshape((m, 1, 1))
            x = ((y*gamma+beta).relu()+residual).relu()
        if build_features is not None:
            x = x+(Tensor(build_features) @ p['build_map_w']).transpose().reshape((m, n, n))
        y = x
        stages = location_stages(config)
        for stage in range(len(stages)):
            y = conv_transpose2d(y, p[f'location_up{stage}'], 2, 1)+p[f'location_up{stage}_b']
            if stage < len(stages)-1:
                y = y.reshape((1, -1)).layer_norm().reshape(y.data.shape).relu()
        fine = config['position_bins']//n
        flat = y.reshape((-1,))
        flat = ((flat-flat[int(np.argmax(flat.data))])/LOGIT_CAP).tanh()*LOGIT_CAP
        return flat[location_order(config)].reshape((n*n, fine*fine))

    def _sampling_logits(self, logits):
        return logits

    def _top_orders(self, logits, orders, count=5):
        """[(label, probability)] of the likeliest orders as live play samples them (SAMPLING_TEMPERATURE)."""
        legal = np.flatnonzero(orders)
        scaled = logits.data[legal]/SAMPLING_TEMPERATURE
        p = np.exp(scaled-scaled.max())
        p /= p.sum()
        top = []
        for i in np.argsort(-p)[:count]:
            k, obj = (int(v) for v in self.actions[legal[i]])
            kind = KINDS[k]
            name = '' if obj < 0 else self.config[{'build': 'templates', 'train': 'templates', 'science': 'sciences'}.get(kind, 'commands')][obj]
            top.append((' '.join(filter(None, (kind, name.replace('Command_', '').replace('China', '')))), float(p[i])))
        return top

    # The network calls decide_steps yields, as (method name, arguments): one at a time here; an inference server
    # runs the same call for many looks at once (inference_server.Batched).
    HEAD_CALLS = ('_unit_begin', '_unit_scores', '_unit_add', '_selection_summary', '_slot_logits', '_target_logits',
                  '_angle_logits', '_angle_logits_many', '_location')

    def decide(self, *args, **kwargs):
        """decide_steps, with each network call it yields made here, one look at a time."""
        steps, reply = self.decide_steps(*args, **kwargs), None
        while True:
            try:
                name, call = steps.send(reply)
            except StopIteration as done:
                return done.value
            reply = self._head(name, call)

    def _head(self, name, call):
        return getattr(self, name)(*call)

    # Live play (evaluate_events --choice-floor, --place-top-p; user, 31 Dec 2026): do unlikely choices cost games? None: every choice as
    # often as its odds say. choice_floor: never one less than this share as likely as the likeliest; place_top_p: PLACED_KINDS' places from
    # the likeliest ones that hold this share. Not for RL's own games: its trainer scores orders under the full odds.
    choice_floor = place_top_p = None

    def decide_steps(self, encoded, memory=None, *, teacher=None, rng=None, deterministic=False, snapshots=None,
                     live_mask=None):
        """One look and the next core state: whether to act, the selected action, then its arguments.
        A generator: it yields each head's network call (HEAD_CALLS) and is sent its result; decide() runs it.
        Everything that reads per-look settings of self (the trunk, pace) runs before the first yield.

        memory is the core LSTM state from this player's previous committed row (None at a game's start).
        snapshots (live): how many no-op rows training would hold in the time since the last look (EventActor).
        The no-op rows are a constant-rate sample of time, so the odds of acting x snapshots is the number of
        orders expected in that time, and the look acts with that probability (at most 1): the average pace is
        kept up to one order per look. None draws the training softmax. Acting or not is sampled at temperature 1 even when deterministic, if an rng is given:
        a look is far shorter than a human gap, so the likelier answer is nearly always not to act.
        live_mask (live play): self.live_mask(encoded), when the caller worked it out already.
        Returns (actions, trace, next memory, value, log-probability, entropy)."""
        trunk = self._trunk(encoded, memory)
        config, trace = self.config, {}
        logp, entropy = Tensor(0), Tensor(0)
        def draw(name, logits, mask, override=None):
            nonlocal logp, entropy
            logits = self._sampling_logits(logits)
            if name not in ('cell', 'offset'):  # Position: capped in _location.
                logits = cap_logits(logits, mask)
            if teacher is None and not deterministic:
                logits = logits/SAMPLING_TEMPERATURE
                if self.choice_floor:
                    mask = likely(logits, mask, self.choice_floor)
            choice, lp, ent = categorical(logits, mask, choice=override, rng=rng, deterministic=deterministic)
            logp, entropy = logp+lp, entropy+ent
            trace[name] = choice
            return choice
        # Teacher or not, the live mask: training freezes the same one (training_legality, TODO #5).
        mask = self.live_mask(encoded) if live_mask is None else live_mask
        noop, acting = self.action_index[(0, -1)], None
        if teacher is not None:
            action = draw('decision', self._action_logits(trunk), mask, self.action_choice(teacher))
        else:
            # Act or not at temperature 1 (the training calibration), then what at SAMPLING_TEMPERATURE.
            logits = self._order_logits(trunk, mask)
            orders, action = mask.copy(), noop
            orders[noop] = False
            pace = self._pace(trunk)
            if orders.any() and getattr(self, 'explain', False):  # play_headed --decisions: the top orders
                trace['top'] = self._top_orders(logits, orders)
            if orders.any():
                stay, act = logits[noop:noop+1], logits[np.flatnonzero(orders)].reshape((1, -1)).logsumexp(1)
                if pace is not None:  # paced_network: no trained no-op; orders/s = own pace x exp(pace).
                    stay, act = Tensor(np.asarray([math.log(self.snapshot_rate)])), Tensor(np.asarray([pace+math.log(order_rate(encoded))]))
                if snapshots is not None:
                    act = act-stay+math.log(snapshots)
                    stay = complement(act) if act.data[0] < 0 else None
                acts, acting = 1, 1.
                if stay is not None:
                    pair = concatenate([stay, act])
                    acts, lp, ent = categorical(pair, [True, True], rng=rng, deterministic=deterministic and rng is None)
                    logp, entropy = logp+lp, entropy+ent
                    acting = round(float(1/(1+np.exp(pair.data[0]-pair.data[1]))), 6)
                if acts:
                    if self.choice_floor and not deterministic:
                        orders = likely(logits/SAMPLING_TEMPERATURE, orders, self.choice_floor)
                    action, lp, ent = categorical(logits if deterministic else logits/SAMPLING_TEMPERATURE, orders,
                                                  rng=rng, deterministic=deterministic)
                    logp, entropy = logp+lp, entropy+ent
        k, obj = (int(value) for value in self.actions[action])
        kind = KINDS[k]
        if kind == 'wait':
            return [], {'kind': 'wait', 'act_probability': acting, **({'top': trace['top']} if 'top' in trace else {})}, trunk['state'], trunk['value'], logp, entropy
        if kind == 'science':
            return ([{'kind': 'science', 'science': config['sciences'][obj]}],
                    {'kind': 'science', 'science': obj, 'act_probability': acting, **({'top': trace['top']} if 'top' in trace else {})},
                    trunk['state'], trunk['value'], logp, entropy)
        actors = self.actor_mask(encoded, kind)
        if obj >= 0:
            actors &= self.object_actors(encoded, kind, obj)
        selected, limit = [], selection_limit(config, kind)
        selection = teacher['selection'] if teacher else None
        unit = yield '_unit_begin', (trunk, action)
        for ordinal in range(limit):
            scores, unit = yield '_unit_scores', (trunk, unit)
            available = self.selection_mask(encoded, kind, selected, actors)
            actor_mask = np.concatenate([available, [ordinal > 0]])
            actor_mask[selected] = False
            forced = (selection[ordinal] if ordinal < len(selection) else len(actors)) if teacher else None
            index = draw('unit', scores, actor_mask, forced)
            if index == len(actors):
                break
            selected.append(index)
            unit = yield '_unit_add', (trunk, unit, index)
            available = self.selection_mask(encoded, kind, selected, actors)
            if not any(available[i] for i in range(len(actors)) if i not in selected):
                break
        trace = {'kind': kind, 'selection': selected, 'act_probability': acting, **({'top': trace['top']} if 'top' in trace else {})}
        ids = [encoded['entities'][i]['id'] for i in selected]
        result = {'kind': kind}
        if kind in GROUP_KINDS:
            result['units'] = ids
        else:
            result['builder' if kind in BUILDER_KINDS else 'producer'] = ids[0]
        if kind in COMMAND_KINDS:
            trace['command'] = obj
            result['command'] = config['commands'][obj]
        if kind in ('build', 'train'):
            trace['template'] = obj
            result['template'] = self.production_native(encoded['entities'][selected[0]], kind, config['templates'][obj])
        summary = yield '_selection_summary', (trunk, selected)
        trunk['selected'] = selected  # The movement network's location head marks them on its map.
        if kind == 'cancel_production':
            logits = yield '_slot_logits', (trunk, action, summary)
            result['slot'] = draw('slot', logits, self.slot_mask(encoded, selected), teacher.get('slot') if teacher else None)
        mode = command_target(config, trace)
        if mode == 'entity':
            logits = yield '_target_logits', (trunk, action, summary)
            index = draw('target', logits, self.target_mask(encoded, kind, selected, trace.get('command')),
                         teacher.get('target') if teacher else None)
            result['target'] = encoded['entities'][index]['id']
        build_mask, placement_unavailable = None, False
        # angle_bearings (TODO #7): the site first, then the angle from bearings measured at that site.
        site_first = kind == 'build' and bool(config.get('angle_bearings'))
        if kind == 'build' and not site_first:
            logits = yield '_angle_logits', (trunk, action)
            angle_logits = logits
            angle = draw('angle', logits, np.ones(config['angle_bins'], bool), teacher.get('angle') if teacher else None)
            if config['placement_mode'] == 'full_mask':
                from build_placement import mask_for
                build_mask = mask_for(config, encoded, selected[0], obj, angle)
                placement_unavailable = not build_mask.any()
                result['angle'] = math.tau*((angle+8*encoded['rotated'])%16)/16
                if placement_unavailable:
                    trace.update(kind='wait', attempted_kind='build', placement_unavailable=True)
            else:
                result['angle'] = math.tau*angle/config['angle_bins']
                if encoded['rotated']:
                    result['angle'] = (result['angle']+math.pi)%math.tau
        if mode == 'position' and not placement_unavailable:
            bins, n = config['position_bins'], config['map_side']
            fine = bins//n
            cell_mask, offset_mask = np.ones(n*n, dtype=bool), np.ones(fine*fine, dtype=bool)
            build_features = None
            if build_mask is not None:
                from build_placement import categorical_masks, coarse_features
                build_features = coarse_features(build_mask, n)
                cell_mask, _ = categorical_masks(build_mask, n)
            logits = yield '_location', (trunk, action, summary, build_features)
            nucleus = None
            if kind == 'build' and teacher is None and not deterministic and config.get('site_top_p'):
                nucleus = site_nucleus(logits, config['site_top_p'])
            elif kind in PLACED_KINDS and teacher is None and not deterministic and self.place_top_p:
                nucleus = site_nucleus(logits, self.place_top_p)
            if nucleus is not None:
                cell_mask = cell_mask & nucleus.any(axis=1)
            # One 256x256 distribution, drawn as its map cell and then the offset within it.
            cell = draw('cell', logits.logsumexp(1), cell_mask, teacher.get('cell') if teacher else None)
            if build_mask is not None:
                _, offset_mask = categorical_masks(build_mask, n, cell)
            if nucleus is not None:
                offset_mask = offset_mask & nucleus[cell]
            offset = draw('offset', logits[cell], offset_mask, teacher.get('offset') if teacher else None)
            x, y = (cell%n)*fine+offset%fine, (cell//n)*fine+offset//fine
            trace['x'], trace['y'] = x, y
            normalized = (np.asarray([x, y])+.5)/bins
            if encoded['rotated']:
                normalized = 1-normalized
            xy = encoded['low']+encoded['span']*normalized
            result['position'] = [float(xy[0]), float(xy[1]), 0]
            site_logits = logits
        if site_first and not placement_unavailable:
            from construction_bearings import bearings, site_point
            builder = selected[0] if selected else None
            logits = yield '_angle_logits', (trunk, action, bearings(encoded, site_point(config, x, y), builder))
            angle = draw('angle', logits, np.ones(config['angle_bins'], bool), teacher.get('angle') if teacher else None)
            result['angle'] = world_angle(config, encoded, angle)
        if (kind == 'build' and teacher is None and config.get('placement_search') == 'model'
                and not placement_unavailable):
            points, site_logp = candidate_sites(config, encoded, site_logits, x, y)
            if not config.get('search_angles'):
                # Sites only, at the drawn angle. Turning to fit (search_angles) is off until a site-aware angle head
                # shows a gain: with u82's site-blind head it built 12% of buildings turned and failed 3.5% of builds
                # against 1.7% (32 games an arm, 21 Dec; notes/placement-search.md).
                angle_logits = np.full((len(points), config['angle_bins']), -1e3)
                angle_logits[:, int(angle)] = 0.
            elif site_first:  # the angle head again at every candidate site, from that site's own bearings
                many = np.stack([bearings(encoded, point, builder) for point in canonical_points(encoded, points)])
                angle_logits = yield '_angle_logits_many', (trunk, action, many)
            else:  # the angle does not depend on the site: one row for every site
                angle_logits = np.tile(_location_values(angle_logits).reshape(1, -1), (len(points), 1))
            result['candidates'] = placement_candidates(config, encoded, points, site_logp,
                                                        _location_values(angle_logits), angle)
        return ([] if placement_unavailable else [result]), trace, trunk['state'], trunk['value'], logp, entropy

    def weight_hash(self):
        h = hashlib.sha256()
        for k, p in sorted(self.parameters.items()):
            h.update(k.encode()); h.update(p.data.tobytes())
        return h.hexdigest()

    def identity_hash(self):
        h = hashlib.sha256(json.dumps(self.config, sort_keys=True, separators=(',', ':')).encode())
        h.update(self.weight_hash().encode())
        return h.hexdigest()

    def save(self, path, optimizer=None, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {'config': self.config, 'weight_hash': self.weight_hash(),
                    'policy_identity_hash': self.identity_hash(), 'metadata': metadata or {},
                    'optimizer_step': optimizer.step_count if optimizer else 0,
                    'optimizer_lr': optimizer.lr if optimizer else None}
        arrays = {'metadata': np.asarray(json.dumps(document, allow_nan=False))}
        arrays.update({'p_' + k: p.data for k, p in self.parameters.items()})
        if optimizer:
            arrays.update({'m_' + k: v for k, v in optimizer.m.items()})
            arrays.update({'v_' + k: v for k, v in optimizer.v.items()})
        temporary = path.with_name(path.name + '.part')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path, lr=None, *, optimizer=True):
        """(policy, optimizer, document); optimizer=False skips the Adam moments (play: None for the optimizer)."""
        want = optimizer
        with np.load(path, allow_pickle=False) as data:
            document = json.loads(str(data['metadata']))
            policy = cls(document['config'])
            optimizer = Adam(policy.parameters, lr or document.get('optimizer_lr') or 3e-4) if want else None
            if optimizer:
                optimizer.step_count = document['optimizer_step']
            for name, p in policy.parameters.items():
                value = data['p_' + name]
                if value.shape != p.data.shape or not np.isfinite(value).all():
                    raise ValueError('Invalid checkpoint weights')
                p.data[:] = value
                if optimizer and 'm_' + name in data:
                    if not np.isfinite(data['m_' + name]).all() or not np.isfinite(data['v_' + name]).all():
                        raise ValueError('Nonfinite optimizer checkpoint state')
                    optimizer.m[name][:] = data['m_' + name]
                    optimizer.v[name][:] = data['v_' + name]
            if policy.weight_hash() != document['weight_hash'] or policy.identity_hash() != document['policy_identity_hash']:
                raise ValueError('Checkpoint weight/configuration hash mismatch')
            if optimizer:
                optimizer.parameter_steps = document['metadata'].get('event_optimizer_steps', {})
            policy.snapshot_rate = document['metadata'].get('event_snapshot_rate', policy.snapshot_rate)
        return policy, optimizer, document
