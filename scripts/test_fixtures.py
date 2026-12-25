"""Small vanilla China fixtures shared by the policy, learner and pipeline tests."""
import atexit
import copy
import gc
import os
import shutil
import tempfile

import numpy as np

from event_policy import default_config
from generals_policy import OBSERVATION_VERSION

VOCABULARY = {'types': ['<unknown>', 'ChinaVehicleDozer', 'ChinaCommandCenter', 'ChinaPowerPlant', 'Enemy'],
              'templates': ['ChinaPowerPlant', 'ChinaVehicleDozer'],
              'menus': {'ChinaVehicleDozer|build': ['ChinaPowerPlant'],
                        'ChinaCommandCenter|train': ['ChinaVehicleDozer']},
              # Native command catalogue shape (event_policy.command_vocabulary).
              'commands': ['Command_ArtilleryBarrage', 'Command_Capture', 'Command_UpgradeChinaRadar'],
              'command_info': {'Command_ArtilleryBarrage': ['ability', 'position'],
                               'Command_Capture': ['ability', 'object'],
                               'Command_ChinookUnload': ['evacuate', 'none'],
                               'Command_UpgradeChinaRadar': ['upgrade', 'none']},
              'command_menus': {'ChinaCommandCenter': ['Command_UpgradeChinaRadar', 'Command_ArtilleryBarrage'],
                                'ChinaVehicleDozer': ['Command_Capture']},
              'command_shortcuts': {'FactionChina': ['Command_ArtilleryBarrage']},
              'promotions': {'FactionChina': ['SCIENCE_ArtilleryBarrage1', 'SCIENCE_Frenzy1']},
              'upgrades': ['Upgrade_ChinaRadar', 'Upgrade_InfantryCaptureBuilding'],
              'powers': ['SuperweaponArtilleryBarrage', 'SuperweaponCarpetBomb']}
# Every quiet grid frame is a no-op row in the fixtures (one snapshot per 100 ms, probability 1).
SMALL = dict(embedding=4, map_hidden=6, map_side=4, position_bins=16, snapshot_rate=10,
             widths={'entity': 8, 'ffn': 16, 'heads': 2, 'head_width': 2, 'key': 4, 'pool_queries': 2, 'scatter': 2,
                     'map_out': 3, 'map_embedding': 8, 'scalar': 8, 'scalar_out': 6, 'core': 16,
                     'action_embedding': 8, 'unit_query': 4})


def trunk_arrays(trunk):
    """Every array a decision's network trunk computes, for equality checks: a NeuralPolicy._trunk
    dict, or TorchPolicyV3.events' (core outputs, encoder outputs)."""
    if isinstance(trunk, dict):
        return ([trunk[name].data for name in ('features', 'keys', 'map', 'core_input', 'core')]
                + [value.data for pair in trunk['state'] for value in pair])
    core, outputs = trunk
    return [core.detach().cpu().numpy()]+[outputs[name].detach().cpu().numpy()
                                          for name in ('core_input', 'features', 'keys', 'map')]


def task(kind='idle', **changes):
    return {'available': True, 'kind': kind, 'destination': None,
            'target': {'status': 'none'}, 'combat_target': {'status': 'none'},
            'cargo': {'available': False}, **changes}


def entity(identifier, name, own, position, visible=True, **changes):
    row = {'id': identifier, 'type': name, 'own': own, 'owner': 2 if own else 3, 'position': position,
           'health': 100, 'max_health': 100, 'visible': visible, 'last_seen_frame': 1, 'supply_boxes': 0,
           'firing': False, 'poisoned': False, 'burning': False, 'disabled_icon': False, 'selling': False,
           'ability_targeted': False, 'stealthed': False, 'detected': False, 'ability_target': 0, 'firing_at': 0}
    if own:
        mobile = name != 'ChinaCommandCenter'
        row.update(construction_percent=-1, production_queue=[], task=task(), radius=10,
                   has_weapon=mobile, can_attack=mobile, has_atk_move_cmd=mobile, can_attack_move=mobile,
                   dock_targets=[], resume_targets=[],
                   buildable_templates=['ChinaPowerPlant'] if name == 'ChinaVehicleDozer' else [],
                   trainable_templates=['ChinaVehicleDozer'] if name == 'ChinaCommandCenter' else [],
                   commands=[], command_cooldowns=[], command_targets=[], enter_targets=[],
                   container_id=0, occupants=0, capacity=0, upgrades=[], can_guard=mobile,
                   repair_targets=[], repair_depots=[])
    row.update(changes)
    return row


# Ground-distance tables (ground_distance.py) for the fixture maps, in a temporary cache the tests read.
GROUND_CACHE = tempfile.mkdtemp(prefix='ground-distance-test-')


@atexit.register
def _remove_ground_cache():
    import ground_distance
    ground_distance._TABLES.clear()  # Windows keeps a file while it is mapped.
    gc.collect()
    shutil.rmtree(GROUND_CACHE, True)


os.environ['GENERALS_GROUND_CACHE'] = GROUND_CACHE


def ground_table(key='00000000000000f1', extent=1000., side=16, walled=False):
    """An open map's table (straight-line steps of 2 world units between the coarse cells' centres); walled: the
    last column of cells unreachable. Returns the map record's 'ground_distance' entry."""
    from ground_distance import UNREACHABLE, write_table
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)+.5)*extent/side
    steps = np.round(np.sqrt(((centres[:, None]-centres[None])**2).sum(axis=-1))/2)
    if walled:
        wall = np.arange(side*side) % side == side-1
        steps[np.ix_(wall, ~wall)] = steps[np.ix_(~wall, wall)] = UNREACHABLE
    if not os.path.exists(os.path.join(GROUND_CACHE, key+'.gd')):  # Written once: a mapped table can't be replaced.
        write_table(GROUND_CACHE, key, steps)
    return {'key': key, 'side': side, 'step_units': 2}


def observation_fixture():
    terrain = {'grid_size': 32, 'extent_low': [0, 0, 0], 'extent_high': [1000, 1000, 100],
               'height': [0] * 1024, 'cliff': [0] * 1024, 'ground_distance': ground_table()}
    observation = {'player': {'index': 2, 'faction': 'FactionChina', 'cash': 10000,
                              'power_production': 0, 'power_consumption': 0, 'radar': False,
                              'rank': 1, 'skill_points': 0, 'rank_progress': .25, 'science_points': 1, 'dead': False,
                              'sciences': [], 'purchasable_sciences': [], 'upgrades': []},
                   'own_entities': [entity(10, 'ChinaVehicleDozer', True, [100, 100, 0],
                                           task=task('move', moving=True, destination=[300, 400, 0])),
                                    entity(20, 'ChinaCommandCenter', True, [120, 120, 0], builder_id=10)],
                   'known_nonowned_entities': [entity(99, 'Enemy', False, [800, 800, 0]),
                                               entity(100, 'Enemy', False, [850, 850, 0], False)],
                   'visibility_grid': [2] * 1024, 'observation_policy_version': OBSERVATION_VERSION,
                   'effects': [], 'superweapons': [], 'audio_cues': [],
                   'last_submission': {'available': True, 'kind': 'move', 'actors': [10],
                                       'position': [300, 400, 0], 'result': 'submitted', 'age_seconds': .1},
                   'last_validation': {'available': False}}
    return copy.deepcopy(VOCABULARY), observation, terrain


def fixture(placement_mode='fast'):
    vocabulary, observation, terrain = observation_fixture()
    config = default_config(vocabulary, placement_mode)
    config.update(SMALL)
    return config, observation, terrain


# The original recording's SHA-256, which draws a game's no-op snapshots.
RECORDING = '0123456789abcdef'*4


def raw_row(frame, observation, actions=(), *, ui=False, unsupported=False, terminal=False):
    return {'frame': frame, 'observation': copy.deepcopy(observation), 'actions': list(actions),
            'unsupported': [{'name': 'unavailable', 'reason': 'test'}] if unsupported else [],
            'imitation_loss_mask': not (ui or unsupported), 'hold_ticks': None if terminal else 6,
            'terminal_sample': terminal}


def grid(mask, *, angle=0, frame=0, builder=10, template='ChinaPowerPlant'):
    """A native placement preview record for one builder, template and rotation."""
    return {'schema': 1, 'bins': len(mask), 'angle_bins': 16, 'angle_index': angle,
            'builder': builder, 'template': template, 'frame': frame,
            'mask_hex': np.packbits(mask.reshape(-1), bitorder='little').tobytes().hex(),
            'legal_sites': int(mask.sum())}
