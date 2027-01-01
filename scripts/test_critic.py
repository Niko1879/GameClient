"""The win/loss critic (critic.py): widened vocabularies keep the policy's meaning, any faction encodes, the head is
antisymmetric, splits hold whole matches, and exported games read back."""
import copy
import gzip
import json
import os
import tempfile
import unittest

import numpy as np
import torch

import critic as cr
from generals_policy import NeuralPolicy, UNRATED, apm_inputs
from test_fixtures import fixture
from torch_policy_v3 import torch_policy


def widened_fixture():
    """The China fixture plus an American general's science and a Chinook's button (not in China's vocabularies)."""
    config, observation, terrain = fixture()
    config['promotions']['FactionAmerica'] = ['SCIENCE_MOAB', 'SCIENCE_ArtilleryBarrage1']
    config['command_menus']['AmericaVehicleChinook'] = ['Command_ChinookUnload']
    return config, observation, terrain


def finish(row, enemy='FactionAmerica', encoder=None):
    row['enemy_identity'] = encoder.identity.player_identity(enemy)
    row['ratings'], row['apm'] = UNRATED, apm_inputs(None)
    return row


class CriticTests(unittest.TestCase):
    def setUp(self):
        self.config, self.observation, self.terrain = widened_fixture()

    def test_vocabularies_append_after_china(self):
        widened = cr.critic_config(self.config)
        self.assertEqual(widened['sciences'][:len(self.config['sciences'])], self.config['sciences'])
        self.assertEqual(widened['sciences'][len(self.config['sciences']):], ['SCIENCE_MOAB'])
        self.assertEqual(widened['commands'][:len(self.config['commands'])], self.config['commands'])
        self.assertIn('Command_ChinookUnload', widened['commands'][len(self.config['commands']):])

    def test_china_core_unchanged_and_american_science_seen(self):
        policy = NeuralPolicy(copy.deepcopy(self.config), seed=3)
        base = torch_policy(NeuralPolicy(copy.deepcopy(self.config), seed=3), dtype=torch.float64)
        model = cr.critic_from_policy(policy, dtype=torch.float64)
        encoder = cr.any_faction_encoder(model.widened)
        china = finish(encoder.encode(self.observation, self.terrain, 600), encoder=encoder)
        original = finish(base.reference.encoder.encode(self.observation, self.terrain, 600), encoder=encoder)
        with torch.no_grad():
            ours = model.cores(cr.stage_rows(policy, [china], np.float64))
            core, _ = base.events([original])
        self.assertTrue(torch.allclose(ours, core, atol=1e-12, rtol=0))
        american = copy.deepcopy(self.observation)
        american['player'].update(faction='FactionAmerica', sciences=['SCIENCE_MOAB'])
        row = finish(encoder.encode(american, self.terrain, 600), enemy='FactionChina', encoder=encoder)
        flags = row['player_flags']
        upgrades, sciences = len(model.widened['upgrades']), len(model.widened['sciences'])
        self.assertEqual(flags[upgrades+model.widened['sciences'].index('SCIENCE_MOAB')], 1)
        self.assertEqual(len(flags), upgrades+2*sciences)

    def test_head_is_antisymmetric(self):
        policy = NeuralPolicy(copy.deepcopy(self.config), seed=4)
        model = cr.critic_from_policy(policy, dtype=torch.float64)
        torch.nn.init.normal_(model.head[-1].weight)
        torch.nn.init.normal_(model.timed_head[-1].weight)
        encoder = cr.any_faction_encoder(model.widened)
        american = copy.deepcopy(self.observation)
        american['player'].update(faction='FactionAmerica', index=3)
        a = cr.stage_rows(policy, [finish(encoder.encode(self.observation, self.terrain, 600), encoder=encoder)], np.float64)
        b = cr.stage_rows(policy, [finish(encoder.encode(american, self.terrain, 600), 'FactionChina', encoder)], np.float64)
        model.eval()
        with torch.no_grad():
            forward, backward = model(a, b), model(b, a)
            both, swapped = model.outlooks(a, b), model.outlooks(b, a)
        self.assertNotEqual(float(forward), 0.)
        self.assertAlmostEqual(float(forward), -float(backward), places=12)
        self.assertEqual(float(both[0, 0]), float(forward))
        self.assertEqual(tuple(both.shape), (1, 1+len(cr.DECAYS)))
        for rate in range(1, 1+len(cr.DECAYS)):
            self.assertNotEqual(float(both[0, rate]), 0.)
            self.assertAlmostEqual(float(both[0, rate]), -float(swapped[0, rate]), places=12)

    def test_timed_target_prefers_sooner_wins_and_later_losses(self):
        minute = 3600
        now, soon, late = cr.timed_target([1, 1, 1], [0, 5*minute, 25*minute])
        self.assertTrue((now == 1).all())
        self.assertTrue(((now > soon) & (soon > late) & (late > .5)).all())
        for share, decay in zip(late, cr.DECAYS):
            self.assertAlmostEqual(float(share), .5+.5*np.exp(-25*decay), places=6)
        self.assertTrue((np.diff(late) < 0).all())  # a faster decay leaves less of a late win
        lost = cr.timed_target([0, 0], [5*minute, 25*minute])
        np.testing.assert_allclose(lost[0], 1-soon, atol=1e-6)  # zero-sum: both sides' shares sum to 1
        self.assertTrue((lost[0] < lost[1]).all())

    def test_split_holds_whole_matches(self):
        keys = [f'pgo:{i}' for i in range(4000)]
        validation = [k for k in keys if cr.split_of(k) == 'validation']
        self.assertTrue(.03 < len(validation)/len(keys) < .07)
        self.assertEqual(validation, [k for k in keys if cr.split_of(k) == 'validation'])

    def test_a_policy_with_own_state_and_a_memory_gives_the_same_critic_without_them(self):
        from event_policy import with_own_state
        from policy_memory import with_memory
        from test_policy_memory import trained
        config = {**self.config, 'network': 'deep'}
        policy = NeuralPolicy(copy.deepcopy(config), seed=5)
        both = lambda: with_memory(with_own_state(NeuralPolicy(copy.deepcopy(config), seed=5)),
                                   trained(policy.parameters['value_w'].data.shape[0]))
        given, reader = both(), both()  # reader: a data worker's: never made a critic.
        plain, model = (cr.critic_from_policy(p, dtype=torch.float64) for p in (policy, given))
        self.assertFalse([name for name in model.trunk.weights if name.startswith(('own_', 'memory_'))])
        encoder = cr.any_faction_encoder(cr.critic_config(reader.config))
        row = finish(encoder.encode(self.observation, self.terrain, 600), encoder=encoder)
        with torch.no_grad():
            self.assertTrue(torch.equal(plain.cores(cr.stage_rows(policy, [row], np.float64)),
                                        model.cores(cr.stage_rows(reader, [row], np.float64))))

    def test_tallies_start_silent_and_then_count_for_their_own_side(self):
        policy = NeuralPolicy(copy.deepcopy(self.config), seed=5)
        model = cr.critic_from_policy(policy, dtype=torch.float64).eval()
        encoder = cr.any_faction_encoder(model.widened)
        row = finish(encoder.encode(self.observation, self.terrain, 600), encoder=encoder)
        plain = cr.stage_rows(policy, [row], np.float64)
        rich, poor = (cr.stage_rows(policy, [dict(row, tallies=np.full(8, value))], np.float64) for value in (2., 1.))
        with torch.no_grad():
            self.assertTrue(torch.equal(model.cores(plain), model.cores(rich)))
            torch.nn.init.normal_(model.tallies.weight)
            torch.nn.init.normal_(model.head[-1].weight)
            self.assertFalse(torch.equal(model.cores(plain), model.cores(rich)))
            self.assertNotEqual(float(model(rich, poor)), 0.)
            self.assertAlmostEqual(float(model(rich, poor)), -float(model(poor, rich)), places=9)

    def test_read_game_pairs_and_fixed_homes(self):
        later = copy.deepcopy(self.observation)
        later['own_entities'][0]['position'] = [900, 900, 0]
        records = [{'record': 'header'}, {'record': 'map', **self.terrain}]
        for frame, observation in ((0, self.observation), (600, later)):
            for player in (2, 3):
                records.append({'record': 'sample', 'frame': frame, 'player_index': player, 'observation': observation})
        records.append({'record': 'sample', 'frame': 1200, 'player_index': 2, 'observation': later})  # Unpaired.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'game.jsonl.gz')
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                for record in records:
                    stream.write(json.dumps(record, separators=(',', ':'))+'\n')
            terrain, homes, snapshots = cr.read_game(path, lambda frames: frames[1:])
        self.assertEqual(terrain['grid_size'], self.terrain['grid_size'])
        self.assertEqual(sorted(snapshots), [600])
        self.assertEqual(sorted(snapshots[600]), [2, 3])
        self.assertEqual(homes[2], [110.0, 110.0])  # The first snapshot's, not the later one's.

    def test_minute_bands(self):
        self.assertEqual([cr.minute_band(m*3600) for m in (0, 3, 7, 12, 20)], ['0-2', '2-5', '5-10', '10-15', '15+'])


if __name__ == '__main__':
    unittest.main()
