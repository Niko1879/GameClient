import unittest

import numpy as np

from belief_data import Kinds, SIDE, canonical, vision_planes

INFO = {
    'ChinaTankBattleMaster': {'kindof': ['SELECTABLE', 'CAN_ATTACK', 'VEHICLE', 'SCORE'], 'cost': 800},
    'AmericaJetRaptor': {'kindof': ['CAN_ATTACK', 'VEHICLE', 'AIRCRAFT', 'SCORE'], 'cost': 1400},
    'GLAInfantryWorker': {'kindof': ['INFANTRY', 'DOZER', 'HARVESTER', 'SCORE'], 'cost': 200},
    'AmericaVehicleChinook': {'kindof': ['VEHICLE', 'AIRCRAFT', 'HARVESTER', 'TRANSPORT', 'SCORE'], 'cost': 1200},
    'ChinaCommandCenter': {'kindof': ['STRUCTURE', 'COMMANDCENTER', 'FS_FACTORY'], 'cost': 2000},
    'GLAArmsDealer': {'kindof': ['STRUCTURE', 'FS_FACTORY', 'FS_TECHNOLOGY', 'FS_WARFACTORY'], 'cost': 2500},
    'ChinaNuclearMissileLauncher': {'kindof': ['STRUCTURE', 'FS_TECHNOLOGY', 'FS_SUPERWEAPON'], 'cost': 5000},
    'ChinaGattlingCannon': {'kindof': ['STRUCTURE', 'FS_BASE_DEFENSE'], 'cost': 1200},
    'TechOilDerrick': {'kindof': ['STRUCTURE', 'CAPTURABLE', 'TECH_BUILDING'], 'cost': 0},
}


class KindsTest(unittest.TestCase):
    def test_categories(self):
        k = Kinds(INFO)
        self.assertEqual(k.of('ChinaTankBattleMaster')['unit'], 'vehicle')
        self.assertEqual(k.of('AmericaJetRaptor')['unit'], 'air')
        # Workers and collectors are never army, whatever their movement class.
        self.assertEqual(k.of('GLAInfantryWorker')['unit'], 'dozer')
        self.assertEqual(k.of('AmericaVehicleChinook')['unit'], 'collector')
        cc = k.of('ChinaCommandCenter')
        self.assertTrue(cc['cc'])
        self.assertIsNone(cc['production'])
        self.assertNotEqual(cc['category'], 'production')
        self.assertEqual(k.of('GLAArmsDealer')['production'], 1)
        self.assertEqual(k.of('ChinaNuclearMissileLauncher')['category'], 'superweapon')
        self.assertEqual(k.of('ChinaGattlingCannon')['category'], 'defence')
        self.assertTrue(k.of('TechOilDerrick')['tech_building'])
        self.assertIsNone(k.of('UnknownThing')['unit'])


class GridTest(unittest.TestCase):
    def test_rotation_mirrors_through_centre(self):
        low, high = np.array([0., 0.]), np.array([1600., 800.])
        plain, mirrored = canonical(low, high, False), canonical(low, high, True)
        self.assertEqual(plain([10., 10., 0.]), 0)
        self.assertEqual(mirrored([10., 10., 0.]), SIDE*SIDE-1)
        self.assertEqual(plain([1599., 799., 0.]), SIDE*SIDE-1)
        # Flat index is y*16+x.
        self.assertEqual(plain([1599., 10., 0.]), SIDE-1)

    def test_vision_shares(self):
        grid = np.zeros((128, 128), dtype=np.uint8)
        grid[:8, :8] = 2          # top-left coarse cell unseen
        grid[:8, 8:16] = 1        # its right neighbour fogged
        planes = vision_planes(grid.reshape(-1), False)
        self.assertEqual(planes.shape, (3, SIDE*SIDE))
        self.assertEqual(planes[2, 0], 64)
        self.assertEqual(planes[1, 1], 64)
        self.assertEqual(planes[0, 2], 64)
        rotated = vision_planes(grid.reshape(-1), True)
        self.assertEqual(rotated[2, SIDE*SIDE-1], 64)


if __name__ == '__main__':
    unittest.main()
