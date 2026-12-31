"""CPU-side learner preparation: microbatches, padded inputs and teacher plans.

NumPy only, so a reader process can prepare upcoming updates while the learner
process uses the GPU. Arrays carry dtype tags ('float', 'int64', 'bool'); the
learner's stager maps 'float' to its own precision.
"""
from __future__ import annotations

from collections import OrderedDict
import functools
import os

import numpy as np

from generals_policy import (UNITLESS_KINDS, EFFECT_FEATURES, GROUPS, MAP_POOL, SCATTER_SCALE, UNIT_GROUPS,
                             UNRATED, NeuralPolicy, apm_input, coarse_pixels, command_target, count_channels,
                             derived_features, derived_inputs, scalar_inputs, weapon_art,
                             paced_network, pool_grid, unit_groups)
from training_legality import cached_legality

# Modelled encoder cost: per microbatch, per padded token, per padded pair. The fixed cost is the CPU launch
# time (5090, 22 Nov 2026: 50 ms beat the Radeon fit's 12.8 ms, 24 real updates in 151 s against 163 s).
MICROBATCH_COST = (50e-3, 2.6e-6, 1.4e-9)
# Rows per microbatch, whatever the pair budget allows. The budget bounds attention (entities
# squared), but the map encoder and location upsampler grow with rows. Measured on a 5090 (22 Nov 2026,
# AlphaGenerals, 240 lanes): 512 peaks at 9.5 GB; 1,024 is no faster (the GPU is the limit by then).
# A split changes only speed: an update's loss is a sum.
MICROBATCH_ROWS = 512


class PreparationSpec:
    """What preparation needs from a learner, without its weights or device."""
    def __init__(self, config, legality_key, *, float_dtype=np.float32, device_type='cuda', reference=None):
        self.config, self.legality_key = config, legality_key
        self.float_dtype, self.device_type = np.dtype(float_dtype), device_type
        self.reference = reference or NeuralPolicy(config, parameters=False)


def order_distance(row, selected, target, bins):
    """Pixel distance from the selected units' centre to a position target; None without units.

    Entity columns 0-1 are positions normalised to the (possibly mirrored) map, the same
    frame the target pixel was quantised in.
    """
    if not len(selected):
        return None
    centre = np.asarray(row['numeric'])[np.asarray(selected), :2].mean(axis=0)*bins
    return float(np.hypot(target['x']+.5-centre[0], target['y']+.5-centre[1]))


def microbatches(rows, pair_budget, cost=MICROBATCH_COST):
    """Split one update by entity count, minimising modelled padded work.

    Each microbatch respects the padded pair budget; larger observations run
    individually. An update's loss is a sum, so grouping changes only speed.
    """
    fixed, token, pair = cost
    # A row's size bounds every group's width: its entities, or its effect tokens when there are more
    # (rare, up to 3x its entities; they would set the padding of every row they share a chunk with).
    def size(row):
        return max(len(row['encoded']['numeric']), len(row['encoded'].get('effect_numeric', ())))
    ordered = sorted(rows, key=size)
    sizes = [size(row) for row in ordered]
    best, cut = np.zeros(len(sizes)+1), np.zeros(len(sizes)+1, dtype=np.int64)
    for end in range(1, len(sizes)+1):
        largest = sizes[end-1]
        start = max(0, end-min(MICROBATCH_ROWS, max(1, pair_budget//max(largest*largest, 1))))
        costs = best[start:end]+fixed+(end-np.arange(start, end))*largest*(token+pair*largest)
        choice = int(np.argmin(costs))
        best[end], cut[end] = costs[choice], start+choice
    bounds, end = [], len(sizes)
    while end:
        bounds.append((int(cut[end]), end)); end = int(cut[end])
    for start, end in reversed(bounds):
        yield ordered[start:end]


def available_actions(spec, row):
    cached = row.get('_training_legality')
    if cached is not None and cached['key'] == spec.legality_key:
        return cached['verb']
    return spec.reference.verb_mask(row)


def visibility_counts(visibility, side):
    """(batch, 3, pooled area) uint8: the stored pixels of each visibility category in the pooled pixel. The networks
    divide by MAP_POOL**2 (map_planes' shares) on the device: as floats these were a sixth of a prepared update."""
    coarse = side//MAP_POOL
    grid = visibility.reshape(len(visibility), side, side)
    counts = np.empty((len(visibility), 3, coarse, coarse), dtype=np.uint8)
    for category in range(3):
        present = (grid == category).view(np.uint8)
        # Whole rows first, then every MAP_POOL-th column: far cheaper than a sum over two block axes.
        rows = functools.reduce(np.add, (present[:, y::MAP_POOL] for y in range(MAP_POOL)))
        counts[:, category] = functools.reduce(np.add, (rows[:, :, x::MAP_POOL] for x in range(MAP_POOL)))
    return counts.reshape(len(visibility), 3, coarse*coarse)


# Players' games kept: more than a reader's lanes play at once, or an inference server's games.
STATIC_PLANES = 256
_STATIC_PLANES = OrderedDict()


def static_planes(spec, row, side):
    """(key, planes): a row's static map planes on the network's grid, kept for the games in play.

    The key holds values and the address of the stored map, which the row itself keeps alive. The address of a derived
    array would not do: once a cache drops it, another game's array can take it over within the same batch (found
    24 Dec 2026: 2% of the rows of 64-game parts got another game's terrain; relative positions only, never trained on)."""
    from relative_positions import relative, relative_static, static_key
    terrain, placed = row['map_static'], relative(spec.config)
    key = (id(terrain), side, np.dtype(spec.float_dtype).str, *(static_key(row) if placed else ()))
    hit = _STATIC_PLANES.get(key)
    if hit is None or hit[0] is not terrain:
        full = relative_static(row) if placed else np.asarray(terrain)
        hit = _STATIC_PLANES[key] = (terrain, pool_grid(full.T, side).T.astype(spec.float_dtype))
        if len(_STATIC_PLANES) > STATIC_PLANES:
            _STATIC_PLANES.popitem(last=False)
    _STATIC_PLANES.move_to_end(key)
    return key, hit[1]


def encode_values(spec, encoded):
    """({input: (array, device dtype)}, padded entities). Pads only this chunk's entity dimension; padding never enters
    attention/pooling. Arrays are as narrow as the values allow: an update of 15,360 rows is gigabytes, in the readers'
    shared memory and twice on the device (the update in use and the one staged behind it)."""
    batch, count = len(encoded), max(len(row['numeric']) for row in encoded)
    side = spec.config['map_side']*SCATTER_SCALE  # Stored grids; the network reads them pooled (MAP_POOL).
    numeric_size = encoded[0]['numeric'].shape[1] + encoded[0]['extra_numeric'].shape[1]
    derived_end = numeric_size+derived_features(spec.config)
    # Model-only switch, default off (user decision, 12 Nov 2026): without it every row is
    # unrated, so ratings_w adds nothing. Reports still band rows by row['rating'].
    # GENERALS_RATING_INPUT=1 turns it on without a config key, for checkpoints trained before rating_input became
    # model-only (event_store.DATA_CONFIG, 26 Nov); their run directories hold a RATING_INPUT marker.
    rated = bool(spec.config.get('rating_input', False)) or os.environ.get('GENERALS_RATING_INPUT') == '1'
    # Columns as generals_policy._entity_inputs: stored numeric, extra, then derived.
    numeric = np.zeros((batch, count, derived_end), dtype=spec.float_dtype)
    types = np.zeros((batch, count), dtype=np.int64)
    pixels, owners = types.copy(), np.full_like(types, -1)
    queue_slots = encoded[0]['queue_units'].shape[1]
    # Padding entities hold empty queues: no unit (-1), no upgrade (0).
    queue_units = np.full((batch, count, queue_slots), -1, dtype=np.int32)
    queue_upgrades = np.zeros((batch, count, queue_slots), dtype=np.int32)
    # Entities outside the four count planes, including padding, land in a fifth that is discarded.
    channels = np.full_like(types, 4)
    # Rows of one game share their terrain; stage it once per game in this microbatch.
    statics, static_index, static_ids = [], np.zeros(batch, dtype=np.int64), {}
    slots = encoded[0]['entity_upgrades'].shape[1]
    upgrades = np.zeros((batch, count, slots), dtype=np.int32)
    command_slots = encoded[0]['entity_commands'].shape[1]
    commands = np.zeros((batch, count, command_slots), dtype=np.int32)
    command_states = np.zeros((batch, count, command_slots, 2), dtype=spec.float_dtype)
    valid, real, own, visible = [np.zeros((batch, count), dtype=bool) for _ in range(4)]
    # Relative positions (relative_positions, model-only): the replaced inputs, per row; the rows keep absolute
    # positions for scattering and effect painting below.
    from relative_positions import idle_builder_plane, relative, relative_view
    views = [relative_view(spec.config, row) for row in encoded] if relative(spec.config) else None
    for index, row in enumerate(encoded):
        length = len(row['numeric'])
        width = row['numeric'].shape[1]
        view = row if views is None else views[index]
        numeric[index, :length, :width] = view['numeric']
        numeric[index, :length, width:numeric_size] = view['extra_numeric']
        numeric[index, :length, numeric_size:derived_end] = derived_inputs(
            row['numeric'], None if views is None else view['position'], weapon_art(spec.config, row))
        types[index, :length] = row['types']
        queue_units[index, :length], queue_upgrades[index, :length] = row['queue_units'], row['queue_upgrades']
        upgrades[index, :length] = row['entity_upgrades']
        commands[index, :length], command_states[index, :length] = row['entity_commands'], row['entity_command_states']
        pixels[index, :length] = coarse_pixels(row['cells'], side)
        valid[index, :length] = True  # Includes the reference's single empty-entity dummy.
        entities = row['entity_count'] if 'entity_count' in row else len(row['entities'])
        real[index, :entities] = True
        channels[index, :entities] = count_channels(row['numeric'], entities)
        game, planes = static_planes(spec, row, side)
        if game not in static_ids:
            static_ids[game] = len(statics)
            statics.append(planes)
        static_index[index] = static_ids[game]
        own[index, :length] = row['own']
        cached = row.get('_training_legality')
        if cached is not None and cached['key'] == spec.legality_key:
            owners[index, :length], visible[index, :length] = cached['owners'], cached['visible']
        else:
            for entity_index, entity in enumerate(row['entities']):
                owners[index, entity_index], visible[index, entity_index] = entity['owner'], entity['visible']
    enemy = real & ~own & (owners >= 2)
    neutral = real & ~own & (owners < 2)
    values = {'numeric': (numeric, 'float'), 'types': (types, 'int64'),
        'queue_units': (queue_units, 'int32'), 'queue_upgrades': (queue_upgrades, 'int32'),
        'scatter_pixels': (pixels, 'int64'),
        'valid': (valid, 'bool'), 'real': (real, 'float'),
        'pool_own': (own, 'bool'), 'pool_visible': (enemy & visible, 'bool'),
        'pool_hidden': (enemy & ~visible, 'bool'), 'pool_neutral': (neutral, 'bool'),
        'map_channels': (channels, 'int64'),
        'map_statics': (np.stack(statics), 'float'), 'map_static_index': (static_index, 'int64'),
        'map_visibility': (visibility_counts(np.stack([row['map_visibility'] for row in encoded]), side), 'uint8'),
        'scalars': (np.stack([scalar_inputs(spec.config, row) for row in encoded]), 'float'),
        'entity_upgrades': (upgrades, 'int32'),
        'entity_commands': (commands, 'int32'), 'entity_command_states': (command_states, 'float'),
        'player_flags': (np.stack([row['player_flags'] for row in encoded]), 'float'),
        'available_actions': (np.stack([available_actions(spec, row) for row in encoded]), 'float'),
        'identities': ([row['player_identity'] for row in encoded], 'int64'),
        'enemy_identities': ([row.get('enemy_identity', (0, 0)) for row in encoded], 'int64'),
        'ratings': (np.stack([np.asarray(row.get('ratings', UNRATED) if rated else UNRATED, dtype=spec.float_dtype) for row in encoded]), 'float'),
        # The player's own pace (generals_policy.apm_inputs), set per row by event_dataset; absent means unknown.
        'apm': (np.stack([np.asarray(apm_input(spec.config, row), dtype=spec.float_dtype) for row in encoded]), 'float')}
    # v11 effect and sound-cue tokens (generals_policy.Encoder._effects), padded per chunk; padding is never a key.
    effects = max(len(row['effect_numeric']) for row in encoded)
    effect_numeric = np.zeros((batch, effects, EFFECT_FEATURES), dtype=spec.float_dtype)
    effect_types, effect_powers = np.zeros((batch, effects), dtype=np.int64), np.zeros((batch, effects), dtype=np.int64)
    effect_valid = np.zeros((batch, effects), dtype=bool)
    # Where each effect is painted when effects go on the map (network_alphastar effect_image): its pixel on
    # the entities' scatter grid; effects without a position (column 3 clear) are not painted.
    effect_pixels, effect_placed = np.zeros((batch, effects), dtype=np.int64), np.zeros((batch, effects), dtype=spec.float_dtype)
    for index, row in enumerate(encoded):
        length = len(row['effect_numeric'])
        effect_numeric[index, :length] = row['effect_numeric'] if views is None else views[index]['effect_numeric']
        effect_types[index, :length], effect_powers[index, :length] = row['effect_types'], row['effect_powers']
        effect_valid[index, :length] = True
        if length:
            grid = np.clip((np.asarray(row['effect_numeric'])[:, :2]*side).astype(np.int64), 0, side-1)
            effect_pixels[index, :length] = coarse_pixels(grid[:, 1]*side+grid[:, 0], side)
            effect_placed[index, :length] = np.asarray(row['effect_numeric'])[:, 3] > 0
    if views is not None:
        values['map_extra'] = (np.stack([idle_builder_plane(spec.config, row, side//MAP_POOL) for row in encoded])[:, None], 'float')
        # Unit-pair distance buckets for the attention bias (relative_positions.pair_buckets), uint8 to the device.
        from relative_positions import pair_buckets
        buckets = [pair_buckets(row, count) for row in encoded]
        values['ground_buckets'] = np.stack([g for g, _ in buckets]), 'uint8'
        values['line_buckets'] = np.stack([l for _, l in buckets]), 'uint8'
    values.update(effect_numeric=(effect_numeric, 'float'), effect_types=(effect_types, 'int64'),
                  effect_powers=(effect_powers, 'int64'), effect_valid=(effect_valid, 'bool'),
                  effect_pixels=(effect_pixels, 'int64'), effect_placed=(effect_placed, 'float'))
    # unit_tasks fills task inputs for owned entities, and for others only their drawn links (v13); every other
    # row is zero and adds exactly nothing. Stage those rows compactly,
    # with relation targets as flat (row*count+entity) indices.
    owned = [np.flatnonzero(np.asarray(row['own'], dtype=bool)
                            | np.asarray(row['task_relation_features']).reshape(len(row['own']), -1).any(axis=1))
             for row in encoded]
    values['task_rows'] = np.concatenate([index*count+rows for index, rows in enumerate(owned)]), 'int64'
    values['task_relations'] = np.concatenate([index*count+np.asarray(row['task_relations'])[rows]
        for index, (row, rows) in enumerate(zip(encoded, owned))]), 'int64'
    for name, dtype in (('task_numeric', 'float'), ('task_relation_valid', 'bool'),
                        ('task_relation_features', 'float')):
        source = encoded if name == 'task_relation_valid' or views is None else views
        values[name] = np.concatenate([np.asarray(row[name])[rows] for row, rows in zip(source, owned)]), dtype
    # Unit groups (generals_policy.unit_groups) as gather indices into each row's tokens: its
    # entities (padded to `count`), then its effect tokens. Padding is never a group member.
    groups = unit_groups(own, owners, real)
    members = [[np.flatnonzero(groups[index] == group) for index in range(batch)] for group in range(UNIT_GROUPS)]
    members.append([count+np.arange(len(row['effect_numeric'])) for row in encoded])
    for group, rows in zip(range(len(GROUPS)), members):
        width = max(1, max(len(item) for item in rows))
        index, present = np.zeros((batch, width), dtype=np.int64), np.zeros((batch, width), dtype=bool)
        for position, item in enumerate(rows):
            index[position, :len(item)], present[position, :len(item)] = item, True
        values[f'group{group}_index'], values[f'group{group}_valid'] = (index, 'int64'), (present, 'bool')
    if spec.config.get('own_state'):
        from own_state import ENTITY_VALUES as OWN_VALUES
        own_entities = np.zeros((batch, count, OWN_VALUES), dtype=spec.float_dtype)
        own_buttons, own_strikes = np.zeros((batch, count), dtype=np.int32), np.zeros((batch, count), dtype=np.int32)
        for index, row in enumerate(encoded):
            view = row['own_state']
            length = len(view['own_entities'])
            own_entities[index, :length], own_buttons[index, :length] = view['own_entities'], view['own_buttons']
            own_strikes[index, :length] = view['own_strikes']
        values.update(own_entities=(own_entities, 'float'), own_buttons=(own_buttons, 'int32'), own_strikes=(own_strikes, 'int32'),
                      own_map=(np.stack([row['own_state']['own_map'] for row in encoded]), 'float'),
                      own_scalars=(np.stack([row['own_state']['own_scalars'] for row in encoded]), 'float'))
    # Encoded float64 columns take the learner's precision here rather than at the upload: the same single rounding.
    values = {name: (value.astype(spec.float_dtype) if dtype == 'float' and value.dtype == np.float64 else value, dtype)
              for name, (value, dtype) in ((name, (np.asarray(value), dtype)) for name, (value, dtype) in values.items())}
    return values, count


# merge_values: what an entity row past a look's own holds (0 unless named), and the arrays with an entity dimension.
ENTITY_PADDING = {'queue_units': -1, 'map_channels': 4}
ENTITY_VALUES = {'numeric', 'types', 'queue_units', 'queue_upgrades', 'scatter_pixels', 'valid', 'real', 'pool_own', 'pool_visible',
                 'pool_hidden', 'pool_neutral', 'map_channels', 'entity_upgrades', 'entity_commands', 'entity_command_states',
                 'own_entities', 'own_buttons', 'own_strikes'}
PAIR_VALUES = {'ground_buckets', 'line_buckets'}
FLAT_VALUES = {'task_numeric', 'task_relation_valid', 'task_relation_features'}


def merge_values(rows):
    """encode_values of many looks from encode_values of each alone, without its map_statics and map_static_index: an
    inference server's looks arrive prepared by their games' own processes."""
    batch, counts = len(rows), [row['numeric'][0].shape[1] for row in rows]
    count, merged = max(counts), {}
    for name, (first, dtype) in rows[0].items():
        if name in ('map_statics', 'map_static_index'):
            continue
        arrays = [row[name][0] for row in rows]
        if name in FLAT_VALUES:
            value = np.concatenate(arrays)
        elif name in ('task_rows', 'task_relations'):  # flat (look*count+entity) indices
            value = np.concatenate([array+index*count for index, array in enumerate(arrays)])
        elif name in PAIR_VALUES:
            value = np.zeros((batch, count, count), dtype=first.dtype)
            for index, array in enumerate(arrays):
                value[index, :counts[index], :counts[index]] = array[0]
        elif name in ENTITY_VALUES or name.startswith(('effect_', 'group')):
            width = count if name in ENTITY_VALUES else max(array.shape[1] for array in arrays)
            value = np.full((batch, width, *first.shape[2:]), ENTITY_PADDING.get(name, 0), dtype=first.dtype)
            for index, array in enumerate(arrays):
                value[index, :array.shape[1]] = array[0]
            if name == f'group{len(GROUPS)-1}_index':  # effect tokens come after the entities, which are now padded to count
                present = np.arange(width) < np.asarray([row[f'group{len(GROUPS)-1}_valid'][0].sum() for row in rows])[:, None]
                value += present*(count-np.asarray(counts))[:, None]
        else:
            value = np.concatenate(arrays)
        merged[name] = value, dtype
    return merged


def teacher_plan(spec, encoded, teachers, entity_count):
    """Teacher-forced head inputs: masks, choices and the rows each argument head scores.

    The selected action is one flat categorical (generals_policy.action_vocabulary) masked by
    NeuralPolicy.action_mask over the stored kind mask; every argument head reads it."""
    config, reference = spec.config, spec.reference
    masks = [cached_legality(spec, row, teacher) for row, teacher in zip(encoded, teachers)]
    values, categories = {}, {}

    def add(name, value, dtype='int64'):
        values[name] = value, dtype

    def categorical(name, mask, choices, rows=None):
        mask, choices = np.asarray(mask, dtype=bool), np.asarray(choices, dtype=np.int64)
        if (mask.ndim != 2 or choices.shape != (len(mask),) or not mask.any(axis=1).all()
                or (choices < 0).any() or (choices >= mask.shape[1]).any()
                or not mask[np.arange(len(mask)), choices].all()):
            raise ValueError('Target outside categorical mask')
        add(name+'_mask', mask, 'bool'); add(name+'_choices', choices)
        if rows is not None:
            global_rows = command_rows[np.asarray(rows, dtype=int)]
            add(name+'_global', global_rows)
            categories[name] = global_rows

    actions = [reference.action_choice(t) for t in teachers]
    categorical('decision', [mask['action'] for mask in masks], actions)
    add('actions', actions)
    command_rows = np.asarray([i for i, target in enumerate(teachers) if target['kind'] not in UNITLESS_KINDS], dtype=np.int64)
    add('command_rows', command_rows)
    # Every order, also one without units (a science purchase): the rows whose decision the paced networks score.
    order_rows = np.asarray([i for i, target in enumerate(teachers) if target['kind'] != 'wait'], dtype=np.int64)
    add('order_rows', order_rows)
    plan = {'values': values, 'categories': categories, 'command_rows': command_rows, 'order_count': len(order_rows),
            'command_count': len(command_rows), 'batch': len(teachers), 'unit_tokens': 0}
    for name in ('slot', 'target', 'angle', 'spatial'):
        plan[name+'_rows'] = np.zeros(0, dtype=np.int64)
    # The encoder's [Mean, Max] summary reads every command row's selection.
    selected = [masks[i]['selected'] for i in command_rows]
    plan['selected'] = selected
    longest = max([1, *map(len, selected)])
    selected_indices = np.zeros((len(command_rows), longest), dtype=np.int64)
    for i, selection in enumerate(selected):
        selected_indices[i, :len(selection)] = selection
    add('selected_indices', selected_indices)
    add('selected_lengths', list(map(len, selected)))
    if not len(command_rows):
        return plan
    rows = [encoded[i] for i in command_rows]
    targets = [teachers[i] for i in command_rows]
    legal = [masks[i] for i in command_rows]
    unit_rows, unit_prefixes, unit_masks, unit_choices = [], [], [], []
    for i, (row, entry) in enumerate(zip(rows, legal)):
        real_count = len(row['numeric'])
        for ordinal, (mask, choice) in enumerate(zip(entry['unit_masks'], entry['unit_choices'])):
            padded = np.zeros(entity_count+1, dtype=bool)
            padded[:real_count], padded[-1] = mask[:-1], mask[-1]
            unit_rows.append(i); unit_prefixes.append(ordinal); unit_masks.append(padded)
            unit_choices.append(entity_count if choice == real_count else choice)
    add('command_range', np.arange(len(rows)))
    add('unit_rows', unit_rows); add('unit_prefixes', unit_prefixes)
    # A microbatch without unit tokens skips the unit head.
    if unit_rows:
        categorical('unit', unit_masks, unit_choices, unit_rows)
    plan['unit_tokens'] = len(unit_rows)

    def branch(name, predicate):
        indices = np.asarray([i for i, target in enumerate(targets) if predicate(target)], dtype=np.int64)
        add(name+'_rows', indices)
        plan[name+'_rows'] = indices
        return indices

    indices = branch('slot', lambda t: t['kind'] == 'cancel_production')
    if len(indices):
        categorical('slot', [legal[i]['slot'] for i in indices], [targets[i]['slot'] for i in indices], indices)
    indices = branch('target', lambda t: command_target(config, t) == 'entity')
    if len(indices):
        padded = np.zeros((len(indices), entity_count), dtype=bool)
        for j, i in enumerate(indices):
            padded[j, :len(legal[i]['target'])] = legal[i]['target']
        categorical('target', padded, [targets[i]['target'] for i in indices], indices)
    indices = branch('angle', lambda t: t['kind'] == 'build')
    if len(indices):
        mask, choices = np.ones((len(indices), config['angle_bins']), dtype=bool), [targets[i]['angle'] for i in indices]
        categorical('angle', mask, choices, indices)
        if config.get('angle_bearings'):  # TODO #7: bearings from the human site, for the human builder
            from construction_bearings import bearings, grid_square, site_point
            add('angle_bearings', np.stack([
                bearings(rows[i], site_point(config, *grid_square(config, targets[i]['cell'], targets[i]['offset'])),
                         selected[i][0] if len(selected[i]) else None) for i in indices]), 'float')
    indices = branch('spatial', lambda t: command_target(config, t) == 'position')
    if len(indices):
        add('spatial_range', np.arange(len(indices)))
        categorical('cell', [legal[i]['cell'] for i in indices], [targets[i]['cell'] for i in indices], indices)
        categorical('offset', [legal[i]['offset'] for i in indices], [targets[i]['offset'] for i in indices], indices)
        # Order lengths (pixels, None without units): the validation report's
        # distance-to-click bands (train_events.position_report).
        distances = [order_distance(rows[i], selected[i], targets[i], config['position_bins']) for i in indices]
        plan['order_distances'] = distances
        if config['placement_mode'] == 'full_mask':
            build_spatial = [j for j, i in enumerate(indices) if targets[i]['kind'] == 'build']
            add('build_spatial', build_spatial)
            if build_spatial:
                add('build_features', np.stack([rows[indices[j]]['build_features'] for j in build_spatial]), 'float')
    return plan


# The unit (selection) head's weight per token, the same for every row (user, 21 Dec 2026). Averaging over each row's
# own tokens favoured short selections: after the first unit, a 1-unit demonstration's END outweighed a 9-unit one's
# "another" 5:1, so two equally common demonstrations put the learned stop chance at ~83%, not 50%. Any constant
# removes that; 1 / the mean tokens per selection row (2.87: 106,804 rows of human data, 21 Dec) keeps the head's
# total share of the loss where the averaging had it. Deliberate weighting against other heads is a separate choice.
UNIT_TOKEN_WEIGHT = 1/2.87


def head_factor(name, weights, counts):
    """An argument head's per-row loss factor: a constant per token for the unit head, else the row's token average
    (one token a row for every other head)."""
    if name == 'unit':
        return weights.get(name, 1)*UNIT_TOKEN_WEIGHT*np.ones_like(np.asarray(counts, dtype=float))
    return weights.get(name, 1)/np.maximum(counts, 1)


def head_counts(plan):
    """Scored tokens per row and head (loss factors: head_factor)."""
    batch = plan['batch']
    counts = {'decision': np.ones(batch, dtype=int)}
    for name, rows in plan['categories'].items():
        if name != 'decision':
            np.add.at(counts.setdefault(name, np.zeros(batch, dtype=int)), rows, 1)
    return counts


def acting_general(row):
    """The acting player's side ('China vanilla', 'USA laser', ...), for reporting only (train_events by_general)."""
    from generals_identity import BASE_FACTIONS, GENERALS
    identity = row.get('encoded', {}).get('player_identity')
    return BASE_FACTIONS[identity[0]]+' '+GENERALS[identity[1]] if identity is not None else '<unknown>'


# A delay shorter than one canonical tick (same-tick orders) counts as one tick: the rate stays finite.
MIN_DELAY_TICKS = 1


def pace_plan(plan, rows, delay=False):
    """network='paced': each row's own order rate (per second; the play default when unknown) and the pace head's
    rows (orders with a known own pace) with their delay to the next order in seconds and whether it was observed
    (False: at least that long; event_dataset.delay_targets). delay: the delay head trains on the same rows, and on the
    waits RL games drew (row 'drawn_wait')."""
    from generals_policy import PLAY_APM
    rate = np.asarray([(row.get('apm') or PLAY_APM)/60 for row in rows])
    scored = [i for i, row in enumerate(rows) if row.get('delay') and row.get('apm')]
    seconds = np.asarray([max(rows[i]['delay'][0], MIN_DELAY_TICKS)/60 for i in scored], dtype=float)
    observed = np.asarray([float(rows[i]['delay'][1]) for i in scored], dtype=float)
    plan['values'].update(order_rate=(rate, 'float'), pace_rows=(np.asarray(scored, dtype=np.int64), 'int64'),
                          pace_delay=(seconds, 'float'), pace_observed=(observed, 'float'))
    if scored:
        plan['categories']['pace'] = np.asarray(scored, dtype=np.int64)
        if delay:
            plan['categories']['delay'] = plan['categories']['pace']
    drawn = [i for i, row in enumerate(rows) if row.get('drawn_wait') is not None] if delay else []
    if drawn:  # RL games' orders: the bin the policy drew. Never the pace head's rows: it draws nothing in play.
        plan['values'].update(drawn_rows=(np.asarray(drawn, dtype=np.int64), 'int64'),
                              drawn_bins=(np.asarray([rows[i]['drawn_wait'] for i in drawn], dtype=np.int64), 'int64'))
        plan['categories']['delay'] = np.asarray(sorted(scored+drawn), dtype=np.int64)


def prepare_update(spec, rows, pair_budget):
    """Everything an update needs from the CPU, independent of the learner's device."""
    parts = []
    for micro in microbatches(rows, pair_budget):
        encoded = [row['encoded'] for row in micro]
        values, count = encode_values(spec, encoded)
        teachers = [row['target'] for row in micro]
        plan = teacher_plan(spec, encoded, teachers, count)
        if paced_network(spec.config):
            pace_plan(plan, micro, delay=bool(spec.config.get('delay_bins')))
        parts.append({'values': values, 'plan': plan,
                      # Sequence training: each row's lane and step in its update (plan §2).
                      'lanes': np.asarray([row.get('lane', -1) for row in micro], dtype=np.int64),
                      'steps': np.asarray([row.get('step', -1) for row in micro], dtype=np.int64),
                      'rows': [{'target': row['target'], 'frame': row.get('frame'),
                                'source_ticks_per_second': row.get('source_ticks_per_second', 60),
                                'rating': row.get('rating'), 'match_key': row.get('match_key'),
                                'player': row.get('player'), 'general': acting_general(row)} for row in micro],
                      'entity_count': count})
    return {'rows': len(rows), 'microbatches': parts}
