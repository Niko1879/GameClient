"""Individual task identity, causal context and CPU/Torch/portable agreement."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from collections import Counter

import numpy as np

from event_store import feature_identity
from generals_policy import NeuralPolicy
from nn_numpy import no_grad
from replay_events import encoded_events
from replay_sequences import normalize_demonstration
from tensor_replay_store import project, encode_columns, decode_columns, TensorRows
from test_fixtures import RECORDING, fixture, grid, raw_row, task, trunk_arrays
from train_events import EventLearner
from training_legality import build_legality
from unit_tasks import TASKS, RELATIONS


def fixture_tasks():
    """Unit tasks with exact native placement grids."""
    return fixture('full_mask')


class UnitTaskTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture_tasks()
        self.policy = NeuralPolicy(self.config, 5)

    def encode(self, obs=None, **kwargs):
        return self.policy.encoder.encode(self.obs if obs is None else obs, self.terrain, 6,
                                          home_position=kwargs.pop('home_position', [100, 100]), **kwargs)

    def test_policy_requires_observation_version_and_owned_task_data(self):
        for remove in ('observation_policy_version', 'task'):
            obs = copy.deepcopy(self.obs)
            if remove == 'task':
                del obs['own_entities'][0]['task']
            else:
                del obs[remove]
            with self.assertRaises(ValueError):
                self.encode(obs)
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['task']['kind'] = 'raw-engine-state-42'
        with self.assertRaises(ValueError):
            self.encode(obs)

    def test_idle_move_attack_build_and_collection_are_distinct(self):
        values = []
        for kind in ('idle', 'move', 'attack', 'construct', 'collect', 'return_supplies'):
            obs = copy.deepcopy(self.obs)
            obs['own_entities'][0]['task'] = task(kind)
            encoded = self.encode(obs)
            vector = encoded['task_numeric'][encoded['ids'][10]]
            self.assertEqual(vector[TASKS.index(kind)], 1)
            values.append(vector.tobytes())
        self.assertEqual(len(set(values)), 6)

    def test_relationships_resolve_exact_observation_rows(self):
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['task'] = task('attack', target={'status': 'current', 'id': 99},
            combat_target={'status': 'current', 'id': 99})
        encoded = self.encode(obs)
        # What a unit is attacking and the container it is in; no builder, producer or last-order links (user
        # review, 26 Nov; container, 2 Dec); the drawn ability and firing links (4 Dec).
        self.assertEqual(RELATIONS, ('target', 'combat_target', 'container', 'ability_target', 'firing_at'))
        for actor, role, target in ((10, 'target', 99), (10, 'combat_target', 99)):
            row, column = encoded['ids'][actor], RELATIONS.index(role)
            self.assertTrue(encoded['task_relation_valid'][row, column])
            self.assertEqual(encoded['task_relations'][row, column], encoded['ids'][target])

    def test_boarding_unloading_and_helicopter_phases_are_their_own_tasks(self):
        # v12: the dozer walking to board the command center links to it, and the destination is the container.
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['task'] = task('enter', target={'status': 'current', 'id': 20},
                                              destination=obs['own_entities'][1]['position'])
        encoded = self.encode(obs)
        row, column = encoded['ids'][10], RELATIONS.index('target')
        self.assertEqual(encoded['task_numeric'][row, TASKS.index('enter')], 1)
        self.assertTrue(encoded['task_relation_valid'][row, column])
        self.assertEqual(encoded['task_relations'][row, column], encoded['ids'][20])
        values = set()
        kinds = ('exit', 'evacuate', 'landing', 'landed', 'take_off', 'make_way', 'deploying', 'packing', 'deployed',
                 'returning', 'rearming', 'other')
        for kind in kinds:
            obs['own_entities'][0]['task'] = task(kind)
            vector = self.encode(obs)['task_numeric'][row]
            self.assertEqual(vector[TASKS.index(kind)], 1)
            values.add(vector.tobytes())
        self.assertEqual(len(values), len(kinds))

    def test_a_passenger_links_to_its_container(self):
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['container_id'] = 20
        encoded = self.encode(obs)
        column = RELATIONS.index('container')
        passenger, container = encoded['ids'][10], encoded['ids'][20]
        self.assertTrue(encoded['task_relation_valid'][passenger, column])
        self.assertEqual(encoded['task_relations'][passenger, column], container)
        # Outside anything: status none, no link.
        self.assertFalse(encoded['task_relation_valid'][container, column])
        np.testing.assert_array_equal(encoded['task_relation_features'][container, column, :3], [1, 0, 0])

    def test_clip_ammo_is_an_own_unit_input(self):
        # v12: has a clip, fraction left, shots left / CLIP_SCALE; no clip reads as zeros.
        from generals_policy import CLIP_SCALE
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0].update(clip_size=2, ammo=1)
        encoded = self.encode(obs)
        np.testing.assert_allclose(encoded['extra_numeric'][encoded['ids'][10], -3:], [1, .5, 1/CLIP_SCALE])
        np.testing.assert_array_equal(encoded['extra_numeric'][encoded['ids'][20], -3:], [0, 0, 0])
        obs['own_entities'][0].update(clip_size=2, ammo=3)
        with self.assertRaises(ValueError):
            self.encode(obs)

    def test_id_renaming_and_input_order_do_not_change_neural_features(self):
        original = self.encode()
        obs = copy.deepcopy(self.obs)
        rename = {10: 440, 20: 7, 99: 10101, 100: 22}
        for key in ('own_entities', 'known_nonowned_entities'):
            for entity in obs[key]:
                entity['id'] = rename[entity['id']]
                for field in ('builder_id', 'producer_id', 'container_id'):
                    if entity.get(field):
                        entity[field] = rename[entity[field]]
            obs[key].reverse()
        obs['last_submission']['actors'] = [rename[i] for i in obs['last_submission']['actors']]
        changed = self.encode(obs)
        for name in ('task_numeric', 'task_relations', 'task_relation_valid', 'task_relation_features'):
            np.testing.assert_array_equal(original[name], changed[name])
        with no_grad():
            for a, b in zip(trunk_arrays(self.policy._trunk(original)), trunk_arrays(self.policy._trunk(changed))):
                np.testing.assert_array_equal(a, b)

    def test_drawn_links_of_seen_units_and_own_ability_targets(self):
        # v13: an enemy capturing our command center (its capture flash drawn) while shooting our dozer, and our
        # dozer's own ability aimed at the enemy. A fog ghost links nothing, whatever its stale fields say.
        obs = copy.deepcopy(self.obs)
        enemy, ghost = obs['known_nonowned_entities']
        enemy.update(ability_target=20, firing_at=10)
        ghost.update(ability_target=20, firing_at=10)
        obs['own_entities'][0]['ability_target'] = 99
        encoded = self.encode(obs)
        ids = encoded['ids']
        for actor, role, target in ((99, 'ability_target', 20), (99, 'firing_at', 10), (10, 'ability_target', 99)):
            row, column = ids[actor], RELATIONS.index(role)
            self.assertTrue(encoded['task_relation_valid'][row, column])
            self.assertEqual(encoded['task_relations'][row, column], ids[target])
            np.testing.assert_array_equal(encoded['task_relation_features'][row, column, :3], [0, 1, 0])
        self.assertFalse(encoded['task_relation_valid'][ids[100]].any())
        self.assertFalse(encoded['task_relation_features'][ids[100]].any())
        # Only own rows get task numbers and the other roles; an unlinked enemy row stays all zero.
        self.assertFalse(encoded['task_numeric'][ids[99]].any())
        self.assertFalse(encoded['task_relation_features'][ids[99], RELATIONS.index('target')].any())
        own_firing = RELATIONS.index('firing_at')
        self.assertFalse(encoded['task_relation_valid'][ids[10], own_firing])
        np.testing.assert_array_equal(encoded['task_relation_features'][ids[10], own_firing, :3], [1, 0, 0])

    def test_drawn_status_columns_are_current_only(self):
        from generals_policy import ENTITY_FEATURES, STATUS_FIELDS
        obs = copy.deepcopy(self.obs)
        for entity in obs['known_nonowned_entities']:
            entity.update({name: True for name in STATUS_FIELDS})
        obs['known_nonowned_entities'][1].update({name: False for name in STATUS_FIELDS})
        encoded = self.encode(obs)
        first = ENTITY_FEATURES-len(STATUS_FIELDS)
        numeric = np.asarray(encoded['numeric'])
        np.testing.assert_array_equal(numeric[encoded['ids'][99], first:ENTITY_FEATURES], 1)
        np.testing.assert_array_equal(numeric[encoded['ids'][100], first:ENTITY_FEATURES], 0)

    def test_enemy_link_rows_train_and_match_reference(self):
        # Torch stages own rows plus other rows with a drawn link; with one it must match the reference and
        # the link weights must learn.
        obs = copy.deepcopy(self.obs)
        obs['known_nonowned_entities'][0].update(ability_target=20, firing_at=10)
        key = feature_identity(self.policy)
        encoded = self.encode(obs)
        target = self.policy.target(encoded, [])
        encoded['_training_legality'] = build_legality(self.policy, encoded, target, key)
        rows = [{'encoded': encoded, 'target': target, 'scope': 'event'}]
        learner = EventLearner(self.policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        learner.model.legality_key = key
        output = learner.model.teacher_heads([encoded], [target], *learner.model.events([encoded]))
        with no_grad():
            expected = float(self.policy.decide(encoded, None, teacher=target)[4].data)
        np.testing.assert_allclose(output['logp'].detach().cpu().numpy(), [expected], rtol=4e-6, atol=3e-5)
        learner.batch(rows, train=True)
        for role in ('ability_target', 'firing_at'):
            gradient = learner.model.weights['task_'+role+'_w'].grad
            self.assertIsNotNone(gradient)
            self.assertGreater(float(gradient.abs().sum().cpu()), 0)

    def test_hidden_target_does_not_resolve_or_import_nonowned_orders(self):
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['task'] = task('attack', target={'status': 'current', 'id': 100})
        first = self.encode(obs)
        for entity in obs['known_nonowned_entities']:
            entity['task'] = task('construct', destination=[999, 999, 0])
        second = self.encode(obs)
        i, role = first['ids'][10], RELATIONS.index('target')
        self.assertFalse(first['task_relation_valid'][i, role])
        np.testing.assert_array_equal(first['task_relation_features'][i, role, :3], [0, 0, 1])
        np.testing.assert_array_equal(first['task_numeric'], second['task_numeric'])
        np.testing.assert_array_equal(first['task_relation_features'], second['task_relation_features'])

    def test_destinations_and_relationships_rotate_with_spawn(self):
        original = self.encode()
        obs = copy.deepcopy(self.obs)
        for key in ('own_entities', 'known_nonowned_entities'):
            for entity in obs[key]:
                entity['position'][:2] = (1000-np.asarray(entity['position'][:2])).tolist()
                entity['facing'] = np.pi
                if entity.get('task', {}).get('destination') is not None:
                    entity['task']['destination'][:2] = (1000-np.asarray(entity['task']['destination'][:2])).tolist()
        obs['last_submission']['position'][:2] = (1000-np.asarray(obs['last_submission']['position'][:2])).tolist()
        rotated = self.encode(obs, home_position=[900, 900])
        for name in ('numeric', 'task_numeric', 'task_relation_features'):
            np.testing.assert_allclose(original[name], rotated[name], atol=1e-15)

    def test_unseen_validation_receipts_start_neutral_and_preserve_actual_task(self):
        before = self.encode()
        obs = copy.deepcopy(self.obs)
        obs['last_validation'] = {'available': True, 'kind': 'build', 'actors': [10],
            'target': {'status': 'current', 'id': 99}, 'position': [900, 600, 0],
            'template': 'ChinaPowerPlant', 'result': 'rejected', 'reason': 'placement', 'age_seconds': .02}
        after = self.encode(obs)
        self.assertEqual(after['task_numeric'][after['ids'][10], TASKS.index('move')], 1)
        with no_grad():
            for a, b in zip(trunk_arrays(self.policy._trunk(before)), trunk_arrays(self.policy._trunk(after))):
                np.testing.assert_array_equal(a, b)

    def test_future_teacher_command_does_not_change_earlier_inputs(self):
        def convert(kind):
            rows = [raw_row(0, self.obs), raw_row(60, self.obs,
                [{'kind': kind, 'units': [10], **({'target': 99} if kind == 'attack' else {})}])]
            return list(encoded_events(self.policy, {'rows': rows, 'map': self.terrain,
                'player': 2, 'source_ticks_per_second': 60, 'replay_sha256': RECORDING}, Counter()))[0]
        left, right = convert('stop'), convert('attack')
        for name in ('task_numeric', 'task_relations'):
            np.testing.assert_array_equal(left['encoded'][name], right['encoded'][name])

    def test_the_players_last_order_never_reaches_the_model(self):
        # Memory-free (user review, 26 Nov): no receipt of the last order, no membership of it, no click offset.
        before = self.encode()
        obs = copy.deepcopy(self.obs)
        obs['last_submission'] = {'available': True, 'kind': 'attack', 'actors': [10], 'position': [900, 600, 0],
                                  'target': {'status': 'current', 'id': 99}, 'result': 'submitted', 'age_seconds': 3}
        after = self.encode(obs)
        with no_grad():
            for a, b in zip(trunk_arrays(self.policy._trunk(before)), trunk_arrays(self.policy._trunk(after))):
                np.testing.assert_array_equal(a, b)

    def test_using_an_ability_is_its_own_task(self):
        obs = copy.deepcopy(self.obs)
        obs['own_entities'][0]['task'] = task('ability')
        encoded = self.encode(obs)
        self.assertEqual(encoded['task_numeric'][encoded['ids'][10], TASKS.index('ability')], 1)

    def test_replay_pretraining_keeps_unseen_receipt_inputs_neutral(self):
        before = self.encode()
        learner = EventLearner(self.policy)
        rows = [{'encoded': before, 'target': self.policy.target(before, [{'kind': 'stop', 'units': [10]}])}]
        learner.batch(rows, train=True)
        obs = copy.deepcopy(self.obs)
        obs['last_validation'] = {'available': True, 'kind': 'move', 'actors': [10],
            'position': [50, 50, 0], 'result': 'rejected', 'reason': 'placement', 'age_seconds': 0}
        after = self.encode(obs)
        first = learner.model.events([before])
        second = learner.model.events([after])
        for a, b in zip(trunk_arrays(first), trunk_arrays(second)):
            np.testing.assert_array_equal(a, b)

    def test_invalid_cargo_or_destination_is_rejected(self):
        for changes in ({'cargo': {'available': True, 'boxes': 9, 'capacity': 1}},
                        {'destination': [float('nan'), 0, 0]}):
            obs = copy.deepcopy(self.obs)
            obs['own_entities'][0]['task'].update(changes)
            with self.assertRaises(ValueError):
                self.encode(obs)

    def test_engine_debug_state_never_enters_inputs(self):
        obs = copy.deepcopy(self.obs)
        obs['last_submission'].update(kind='other', age_seconds=.25)
        left = self.encode(obs)
        obs['own_entities'][0]['ai_state'] = 'unrelated-engine-debug-state'
        right = self.encode(obs)
        for name in ('scalars', 'numeric', 'extra_numeric', 'task_numeric'):
            np.testing.assert_array_equal(left[name], right[name])

    def test_empty_owned_and_target_tables_keep_defeat_inputs_defined(self):
        obs = copy.deepcopy(self.obs)
        obs['own_entities'], obs['known_nonowned_entities'] = [], []
        obs['player']['dead'] = True
        encoded = self.encode(obs)
        self.assertEqual(len(encoded['task_numeric']), 1)
        self.assertFalse(encoded['task_relation_valid'].any())
        with no_grad():
            actions, trace, *_ = self.policy.decide(encoded, None, deterministic=True)
        self.assertEqual(actions, [])
        self.assertEqual(trace['kind'], 'wait')

    def test_every_head_portable_columns_gradients_and_resume(self):
        obs = copy.deepcopy(self.obs)
        obs['last_validation'] = {'available': True, 'kind': 'attack', 'actors': [10],
            'target': {'status': 'current', 'id': 99}, 'result': 'rejected',
            'reason': 'unavailable_target', 'age_seconds': .05}
        obs['build_placements'] = [grid(np.ones((16, 16), bool), angle=0, frame=6)]
        # A unit attacking something, so both relation blocks learn.
        obs['own_entities'][0]['task'] = task('attack', target={'status': 'current', 'id': 99},
                                              combat_target={'status': 'current', 'id': 99})
        actions = [[], [{'kind': 'stop', 'units': [10]}],
            [{'kind': 'move', 'units': [10], 'position': [300, 400, 0]}],
            [{'kind': 'attack', 'units': [10], 'target': 99}],
            [{'kind': 'train', 'producer': 20, 'template': 'ChinaVehicleDozer'}],
            [{'kind': 'build', 'builder': 10, 'template': 'ChinaPowerPlant', 'position': [300, 400, 0], 'angle': 0}]]
        rows = []
        for action in actions:
            encoded = self.encode(obs)
            target = self.policy.target(encoded, action)
            rows.append({'encoded': encoded, 'target': target, 'scope': 'event'})
        key = feature_identity(self.policy)
        for row in rows:
            row['encoded']['_training_legality'] = build_legality(self.policy, row['encoded'], row['target'], key)
        packed = project(rows, {}, self.policy, key)
        arrays, metadata = decode_columns(encode_columns(packed.columns, packed.metadata))
        portable = list(TensorRows(arrays, metadata, {}, key))
        learner = EventLearner(self.policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        learner.model.legality_key = key
        for batch in (rows, portable):
            encoded = [row['encoded'] for row in batch]
            output = learner.model.teacher_heads(encoded, [row['target'] for row in batch], *learner.model.events(encoded))
            with no_grad():
                expected = [float(self.policy.decide(row['encoded'], None, teacher=row['target'])[4].data) for row in rows]
            np.testing.assert_allclose(output['logp'].detach().cpu().numpy(), expected, rtol=4e-6, atol=3e-5)
        learner.batch(portable, train=True)
        for name in ('task_w', 'task_target_w', 'task_combat_target_w'):
            self.assertGreater(float(learner.model.weights[name].grad.abs().sum().cpu()), 0, name)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)/'checkpoint.npz'
            learner.save(checkpoint, {})
            policy, optimizer, document = NeuralPolicy.load(checkpoint)
            other = EventLearner(policy, optimizer, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
            other.restore_rng(document['metadata'])
            learner.batch(portable, train=True); other.batch(portable, train=True)
            for name in learner.model.weights:
                np.testing.assert_array_equal(learner.model.weights[name].detach().cpu().numpy(),
                    other.model.weights[name].detach().cpu().numpy())

    def test_compact_owned_task_rows_match_reference_without_owned_entities(self):
        # Torch stages task inputs for owned rows only. A defeated player has
        # none; alone and padded beside a live player it must match the reference.
        dead = copy.deepcopy(self.obs)
        dead['own_entities'] = []
        dead['player']['dead'] = True
        key = feature_identity(self.policy)
        rows = []
        for obs in (dead, self.obs):
            encoded = self.encode(obs)
            target = self.policy.target(encoded, [])
            encoded['_training_legality'] = build_legality(self.policy, encoded, target, key)
            rows.append({'encoded': encoded, 'target': target, 'scope': 'event'})
        self.assertFalse(rows[0]['encoded']['own'].any())
        learner = EventLearner(self.policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        learner.model.legality_key = key
        for batch in (rows[:1], rows):
            encoded = [row['encoded'] for row in batch]
            output = learner.model.teacher_heads(encoded, [row['target'] for row in batch],
                                                 *learner.model.events(encoded))
            with no_grad():
                expected = [float(self.policy.decide(row['encoded'], None, teacher=row['target'])[4].data) for row in batch]
            np.testing.assert_allclose(output['logp'].detach().cpu().numpy(), expected, rtol=4e-6, atol=3e-5)
        learner.batch(rows[:1], train=True)
        gradient = learner.model.weights['task_target_w'].grad
        self.assertIsNotNone(gradient)
        self.assertEqual(float(gradient.abs().sum().cpu()), 0)


if __name__ == '__main__':
    unittest.main()
