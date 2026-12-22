"""Weapon-set art (user, 21 Dec 2026): GLA salvage level and visible upgrade weapons reach new models (config weapon_art)."""
import os
import unittest

import numpy as np

from generals_policy import NeuralPolicy, WEAPON_ART_FEATURES, derived_features
from nn_numpy import no_grad
from test_fixtures import fixture


class WeaponArtTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.assertIs(self.config['weapon_art'], True)

    def salvaged(self, level, upgrade=False):
        rows = [dict(e) for e in self.obs['own_entities']]
        rows[0].update(salvage_level=level, upgrade_art=upgrade)
        return {**self.obs, 'own_entities': rows}, rows[0]['id']

    def trunk(self, config, obs):
        policy = NeuralPolicy(config, 4)
        encoded = policy.encoder.encode(obs, self.terrain, 0)
        with no_grad():
            trunk = policy._trunk(encoded, None)
        return np.asarray(trunk['core'].data).reshape(-1), encoded

    def test_the_encoder_stores_salvage_and_upgrade_art_in_entity_order(self):
        obs, unit = self.salvaged(2, True)
        _, encoded = self.trunk(self.config, obs)
        art = encoded['weapon_art']
        self.assertEqual(art.shape, (len(encoded['entities']), WEAPON_ART_FEATURES))
        index = encoded['ids'][unit]
        np.testing.assert_array_equal(art[index, :4], [1., 1., 0., 0.])
        self.assertEqual(np.count_nonzero(np.delete(art, index, axis=0)), 0)  # exports without the fields read 0

    def test_an_enemy_scaffold_is_told_from_a_finished_building(self):
        blocks, trunks = [], []
        for drawn in (-1., 0., 40.):
            rows = [dict(e) for e in self.obs['known_nonowned_entities']]
            rows[0]['drawn_construction'] = drawn
            core, encoded = self.trunk(self.config, {**self.obs, 'known_nonowned_entities': rows})
            blocks.append(encoded['weapon_art'][encoded['ids'][rows[0]['id']], 2:4].tolist())
            trunks.append(core)
        self.assertEqual(blocks, [[0., 0.], [1., 0.], [1., .4]])  # just placed is a scaffold at 0%
        self.assertFalse(np.array_equal(trunks[0], trunks[1]))
        self.assertFalse(np.array_equal(trunks[1], trunks[2]))

    def test_add_ons_and_drawn_bonuses_reach_any_seen_unit_and_exact_ones_own_units(self):
        theirs = [dict(e) for e in self.obs['known_nonowned_entities']]
        theirs[0].update(addon=2, morale=1 | 8)  # a propaganda Overlord in a horde
        theirs[1:] = [dict(theirs[0], id=9001, addon=8, morale=0)]  # a terrorist's Combat Bike
        mine = [dict(e) for e in self.obs['own_entities']]
        mine[0].update(addon=1, morale=32, weapon_bonus=[1.25, 1.33, 1.5])
        plain, _ = self.trunk(self.config, self.obs)
        core, encoded = self.trunk(self.config, {**self.obs, 'own_entities': mine, 'known_nonowned_entities': theirs})
        art = encoded['weapon_art']
        np.testing.assert_array_equal(art[encoded['ids'][theirs[0]['id']], 4:], [0, 1]+[0]*8+[1, 0, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(np.flatnonzero(art[encoded['ids'][9001], 4:]), [7])
        np.testing.assert_allclose(art[encoded['ids'][mine[0]['id']], 4:], [1]+[0]*14+[1, .25, .33, .5])
        self.assertFalse(np.array_equal(plain, core))

    def test_new_models_see_it_and_older_configs_keep_their_width(self):
        plain, _ = self.trunk(self.config, self.salvaged(0)[0])
        salvaged, _ = self.trunk(self.config, self.salvaged(2)[0])
        self.assertFalse(np.array_equal(plain, salvaged))
        older = {k: v for k, v in self.config.items() if k != 'weapon_art'}
        self.assertEqual(derived_features(self.config)-derived_features(older), WEAPON_ART_FEATURES)
        a, _ = self.trunk(older, self.salvaged(0)[0])
        b, _ = self.trunk(older, self.salvaged(2)[0])
        np.testing.assert_array_equal(a, b)

    def test_rows_without_it_are_refused(self):
        policy = NeuralPolicy(self.config, 4)
        encoded = policy.encoder.encode(self.obs, self.terrain, 0)
        del encoded['weapon_art']
        with self.assertRaisesRegex(ValueError, 're-export'):
            with no_grad():
                policy._trunk(encoded, None)

    def test_the_torch_training_path_reads_it(self):
        from train_events import EventLearner
        policy = NeuralPolicy(self.config, 4)
        learner = EventLearner(policy, device=os.environ.get('TEST_TORCH_DEVICE', 'cpu'))
        results = []
        for level in (0, 2):
            encoded = policy.encoder.encode(self.salvaged(level)[0], self.terrain, 0)
            target = policy.target(encoded, [])
            output = learner.model.teacher_heads([encoded], [target], *learner.model.events([encoded]))
            results.append(output['logp'].detach().cpu().numpy())
        self.assertFalse(np.array_equal(*results))


if __name__ == '__main__':
    unittest.main()
