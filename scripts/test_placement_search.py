"""TODO #6: fast placement's fallback ranks sites by the model's own location probabilities."""
import unittest

import numpy as np

from event_policy import default_config, placement_config
import math

from generals_policy import (MAX_PLACEMENT_CANDIDATES, NeuralPolicy, candidate_sites, canonical_points,
                             placement_candidates, site_nucleus, world_angle)
from nn_numpy import Tensor
from test_fixtures import SMALL, fixture, observation_fixture


class PlacementCandidateTests(unittest.TestCase):
    def setUp(self):
        self.config, self.obs, self.terrain = fixture()
        self.policy = NeuralPolicy(self.config, 5)
        self.encoded = self.policy.encoder.encode(self.obs, self.terrain, 0)
        bins, n = self.config['position_bins'], self.config['map_side']
        self.fine = bins//n

    def logits(self, peaks):
        """(cell, offset) logits with the given grid squares (gx, gy): value."""
        bins, n, fine = self.config['position_bins'], self.config['map_side'], self.fine
        values = np.full((n*n, fine*fine), -10.)
        for (gx, gy), v in peaks.items():
            values[(gy//fine)*n+gx//fine, (gy % fine)*fine+gx % fine] = v
        return values

    def search(self, config, encoded, logits, x, y):
        """The site order alone: a certain angle (bin 0) puts every same-angle pair first, ranked by site."""
        points, logp = candidate_sites(config, encoded, logits, x, y)
        angles = np.full((len(points), config['angle_bins']), -1e3)
        angles[:, 0] = 0
        ranked = placement_candidates(config, encoded, points, logp, angles, 0)
        return [c[:2] for c in ranked if abs(c[2]-world_angle(config, encoded, 0)) < 1e-5]

    def world(self, gx, gy, encoded=None):
        e = self.encoded if encoded is None else encoded
        normalized = (np.asarray([gx, gy])+.5)/self.config['position_bins']
        return e['low']+e['span']*(1-normalized if e['rotated'] else normalized)

    def test_the_sample_first_then_the_models_next_choices(self):
        candidates = self.search(dict(self.config, build_search_radius=1e9), self.encoded, self.logits({(3, 3): 5., (12, 9): 4., (1, 14): 3.}), 3, 3)
        np.testing.assert_allclose(candidates[0], self.world(3, 3), atol=1e-3)
        self.assertEqual(sum(np.allclose(c, self.world(3, 3)) for c in candidates), 1)  # the sample once
        # Lattice points in the sample's own (likeliest) square, then the model's next sites, then the rest.
        far, other = (next(i for i, c in enumerate(candidates) if np.allclose(c, self.world(*square), atol=1e-3))
                      for square in ((12, 9), (1, 14)))
        square = lambda c: tuple(np.floor((np.asarray(c)-self.encoded['low'])/self.encoded['span']*16).astype(int))
        self.assertTrue(all(square(c) == (3, 3) for c in candidates[1:far]))
        self.assertEqual(other, far+1)
        self.assertLessEqual(len(candidates), MAX_PLACEMENT_CANDIDATES)
        low, high = self.encoded['low'], self.encoded['low']+self.encoded['span']
        self.assertTrue(all(low[0] <= x <= high[0] and low[1] <= y <= high[1] for x, y in candidates))

    def test_the_lattice_follows_the_model_not_distance(self):
        # Flat logits except one neighbouring square: lattice points inside it come right after the sample.
        step = self.config['build_snap_step']
        span = self.encoded['span']/self.config['position_bins']
        right = (3+int(np.ceil(2*step/span[0])), 3)
        candidates = self.search(dict(self.config, build_search_radius=0.), self.encoded,
                                          self.logits({right: 2.}), 3, 3)
        first = np.asarray(candidates[1])
        normalized = (first-self.encoded['low'])/self.encoded['span']
        grid = np.floor((1-normalized if self.encoded['rotated'] else normalized)*self.config['position_bins'])
        self.assertEqual(tuple(grid.astype(int)), right)

    def test_rotated_rows_map_squares_to_the_same_world_points_as_the_draw(self):
        encoded = dict(self.encoded, rotated=True)
        candidates = self.search(dict(self.config, build_search_radius=1e9), encoded,
                                          self.logits({(10, 2): 5.}), 4, 4)
        np.testing.assert_allclose(candidates[0], self.world(4, 4, encoded), atol=1e-3)
        np.testing.assert_allclose(candidates[1], self.world(10, 2, encoded), atol=1e-3)

    def test_the_search_stays_within_its_radius(self):
        # The model's favourite square far away is not a fallback; one near the sample is (21 Dec A/B: mean move 812).
        square = self.encoded['span']/self.config['position_bins']
        radius = 3*float(square.max())
        config = dict(self.config, build_search_radius=radius)
        candidates = self.search(config, self.encoded, self.logits({(14, 14): 9., (4, 3): 5.}), 3, 3)
        sample = np.asarray(candidates[0])
        self.assertTrue(all(np.hypot(*(np.asarray(c)-sample)) <= radius+1e-6 for c in candidates))
        self.assertFalse(any(np.allclose(c, self.world(14, 14), atol=1e-3) for c in candidates))
        normalized = (np.asarray(candidates[1])-self.encoded['low'])/self.encoded['span']
        grid = np.floor((1-normalized if self.encoded['rotated'] else normalized)*self.config['position_bins'])
        self.assertEqual(tuple(grid.astype(int)), (4, 3))  # the likeliest nearby square comes next

    def test_turning_in_place_and_moving_are_traded_by_the_models_odds(self):
        points = np.asarray([[100., 100.], [130., 100.]])
        site_logp = np.log([.5, .2])
        bins = self.config['angle_bins']
        def ranked(drawn, other):
            angles = np.full((2, bins), -50.)
            angles[:, 0], angles[:, 4] = math.log(drawn), math.log(other)
            pairs = placement_candidates(self.config, self.encoded, points, site_logp, angles, 0)
            return [(c[:2] == [130., 100.], round(c[2]/math.tau*bins) % bins) for c in pairs[:3]]
        unrotated = (0+(8 if self.encoded['rotated'] else 0)) % bins
        turned = (4+(8 if self.encoded['rotated'] else 0)) % bins
        # Unsure of the angle: turn in place (.5 x .45) before moving (.2 x .55).
        self.assertEqual(ranked(.55, .45), [(False, unrotated), (False, turned), (True, unrotated)])
        # Sure of it (a first Power Plant facing its dozer): move; the 1% turn is outside the angle nucleus, never tried.
        self.assertEqual(ranked(.99, .01), [(False, unrotated), (True, unrotated)])
        # Just inside the nucleus: move (.2 x .85) before turning (.5 x .15).
        self.assertEqual(ranked(.85, .15), [(False, unrotated), (True, unrotated), (False, turned)])

    def test_an_unlikely_drawn_angle_is_still_tried_at_every_site(self):
        points = np.asarray([[100., 100.], [130., 100.], [160., 100.]])
        angles = np.full((3, self.config['angle_bins']), -50.)
        angles[:, 4] = 0.  # the head's favourite; the sample drew bin 0, outside its nucleus
        pairs = placement_candidates(self.config, self.encoded, points, np.log([.5, .3, .2]), angles, 0)
        drawn = world_angle(self.config, self.encoded, 0)
        self.assertEqual(sum(abs(c[2]-drawn) < 1e-9 for c in pairs), 3)

    def test_engine_angles_turn_with_rotated_rows(self):
        for rotated in (False, True):
            encoded = dict(self.encoded, rotated=rotated)
            self.assertAlmostEqual(world_angle(self.config, encoded, 4), (math.pi/2+(math.pi if rotated else 0)) % math.tau)
        np.testing.assert_allclose(canonical_points(dict(self.encoded, rotated=True), [self.world(3, 3, dict(self.encoded, rotated=True))]),
                                   [[3.5/self.config['position_bins']]*2])

    def test_site_first_models_score_the_angle_at_every_candidate_from_its_bearings(self):
        from construction_bearings import bearings
        policy, seen = self.policy, {}
        policy.config['search_angles'] = True  # turning to fit is off by default (21 Dec A/B)
        many = policy._angle_logits_many
        policy._angle_logits_many = lambda trunk, action, b: (seen.setdefault('b', b), many(trunk, action, b))[1]
        rng = np.random.default_rng(3)
        for _ in range(60):
            actions, trace = policy.decide(self.encoded, None, rng=rng)[:2]
            build = next((a for a in actions if a['kind'] == 'build'), None)
            if build:
                break
        else:
            self.skipTest('no build sampled')
        sites = {tuple(c[:2]) for c in build['candidates']}
        b = seen['b']
        self.assertGreaterEqual(len(b), len(sites))
        # Each candidate's world point has its own bearings row: the site's own geometry, not the sample's.
        points = np.asarray([c[:2] for c in build['candidates']])
        builder = [i for i in range(len(self.encoded['numeric']))]
        own = [bearings(self.encoded, p, None)[4:] for p in canonical_points(self.encoded, points[:5])]
        rows = {tuple(np.round(r[4:], 4)) for r in b}
        self.assertTrue(all(tuple(np.round(o, 4)) in rows for o in own))

    def test_the_nucleus_is_the_smallest_set_holding_top_p(self):
        values = self.logits({(3, 3): 5., (12, 9): 4., (1, 14): 3.})
        keep = site_nucleus(values, .5, temperature=1.)
        self.assertEqual(keep.sum(), 1)
        p = np.exp(values-values.max()); p /= p.sum()
        for top_p in (.6, .9, .99):
            keep = site_nucleus(values, top_p, temperature=1.)
            self.assertGreaterEqual(p[keep].sum(), top_p)
            self.assertLess(p[keep].sum()-p[keep].min(), top_p)  # dropping its least likely square falls short
        self.assertTrue(site_nucleus(values, 1.).all())

    def test_live_builds_sample_inside_the_nucleus(self):
        peaks = {(3, 3): 5., (12, 9): 4.5}
        fixed = Tensor(self.logits(peaks))
        self.policy._location = lambda *args: fixed
        policy_config = self.policy.config
        rng, seen = np.random.default_rng(1), set()
        for top_p in (.3, 1.):
            policy_config['site_top_p'] = top_p
            for _ in range(200):
                actions, trace = self.policy.decide(self.encoded, None, rng=rng)[:2]
                if any(a['kind'] == 'build' for a in actions):
                    seen.add((top_p, (trace['x'], trace['y'])))
        inside = {site for top_p, site in seen if top_p == .3}
        if not inside:
            self.skipTest('no build sampled')
        self.assertEqual(inside, {(3, 3)})  # the nucleus at 0.3 is the single likeliest square
        self.assertGreater(len({site for top_p, site in seen if top_p == 1.}), 1)  # the full distribution varies

    def test_only_fast_new_configs_search_and_live_builds_carry_the_list(self):
        self.assertEqual(self.config.get('placement_search'), 'model')
        self.assertEqual(self.config.get('site_top_p'), .9)
        for key in ('placement_search', 'build_search_radius', 'site_top_p'):
            self.assertNotIn(key, placement_config(self.config, 'full_mask'))
        rng = np.random.default_rng(0)
        for _ in range(40):
            actions, trace = self.policy.decide(self.encoded, None, rng=rng)[:2]
            for action in actions:
                if action['kind'] == 'build':
                    self.assertEqual(action['candidates'][0][:2], [round(v, 3) for v in action['position'][:2]])
                    self.assertAlmostEqual(action['candidates'][0][2], action['angle'], places=5)
                    self.assertTrue(all(len(c) == 3 for c in action['candidates']))
                    # search_angles off (the default): every candidate keeps the drawn angle.
                    self.assertTrue(all(abs(c[2]-action['angle']) < 1e-9 for c in action['candidates']))
                    return
        self.skipTest('no build sampled')


if __name__ == '__main__':
    unittest.main()
