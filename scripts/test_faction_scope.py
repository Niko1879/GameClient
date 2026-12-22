"""The deployed vocabulary: every playable side's choices, once each as the vanilla unit."""
import json
from pathlib import Path
import unittest

import numpy as np

from event_policy import frozen_config
from generals_identity import PLAYER_FACTIONS, SCOPE, policy_factions, production_twin
from generals_policy import NeuralPolicy, KINDS

RUNTIME = Path(__file__).resolve().parents[1]/'replay-runtime'
PLAYABLE = ('America', 'China', 'GLA', 'AirF_', 'Lazr_', 'SupW_', 'Tank_', 'Infa_', 'Nuke_', 'Chem_', 'Demo_', 'Slth_')


class FactionScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((RUNTIME/'action-catalog.json').read_text())
        cls.config = frozen_config(cls.catalog)

    def test_every_menu_of_a_playable_side_is_learned_as_vanilla(self):
        config = self.config
        self.assertEqual(config['production_scope'], SCOPE)
        for key, names in config['menus'].items():
            if key.startswith(PLAYABLE):
                # The Stealth General's script-only second bike shares the real one's choice, listed after it.
                twins = [production_twin(config, name) for name in names if name != 'GLAVehicleCombatBikeTerrorist']
                self.assertLessEqual(set(twins), set(config['templates']), key)
                self.assertEqual(len(twins), len(set(twins)), key)  # one engine unit per choice
        self.assertFalse([name for name in config['templates'] if name.startswith(('Boss_', 'GC_', 'CINE_'))])
        self.assertNotIn('GLAVehicleCombatBikeTerrorist', config['templates'])
        self.assertIn('AirF_AmericaVehicleChinook', config['templates'])  # the armed one; AFG_ is the plain Chinook
        for prefix in ('', 'Chem_', 'Demo_', 'Slth_'):
            self.assertIn(prefix+'FakeGLABarracks', config['menus'][prefix+'GLAInfantryWorker|build'])

    def test_a_vanilla_menu_holds_what_only_a_generals_building_offers(self):
        config = self.config
        for key, names in config['menus'].items():
            owner, operation = key.rsplit('|', 1)
            if key.startswith(PLAYABLE):
                looked_up = config['menus'][production_twin(config, owner)+'|'+operation]
                self.assertLessEqual({production_twin(config, name) for name in names},
                                     {production_twin(config, name) for name in looked_up}, key)
        self.assertIn('AirF_AmericaVehicleChinook', config['menus']['AmericaSupplyCenter|train'])

    def test_a_tunnel_takes_a_rally_point(self):
        policy = NeuralPolicy(self.config, parameters=False)
        entities = [dict(type=name, own=True) for name in ('Demo_GLATunnelNetwork', 'GLABarracks', 'GLABlackMarket')]
        encoded = {'own': np.ones(3, bool)}
        self.assertEqual(policy._actor_mask(encoded, 'rally', list(enumerate(entities))).tolist(), [True, True, False])

    def test_every_players_sciences_are_choices(self):
        policy = NeuralPolicy(self.config, parameters=False)
        kind = KINDS.index('science')
        choices = {self.config['sciences'][o] for k, o in policy.actions if k == kind}
        for side in PLAYER_FACTIONS:
            self.assertLessEqual(set(self.config['promotions'][side]), choices, side)

    def test_a_base_faction_limits_players_not_the_vocabulary(self):
        self.assertEqual(set(policy_factions(self.config)), set(PLAYER_FACTIONS))
        for base in ('China', 'USA', 'GLA'):
            config = frozen_config(self.catalog, base=base)
            self.assertEqual(len(policy_factions(config)), 4)
            self.assertEqual({k: v for k, v in config.items() if k != 'base_faction'}, self.config)

    def test_units_named_by_no_menu_can_move(self):
        policy = NeuralPolicy(self.config, parameters=False)
        for name in ('GLAVehicleTechnicalChassisOne', 'Demo_GLAVehicleTechnicalChassisThree', 'AmericaInfantryPilot'):
            self.assertIn(name, policy.mobile_types)
            self.assertNotIn(name, policy.structure_types)


if __name__ == '__main__':
    unittest.main()
