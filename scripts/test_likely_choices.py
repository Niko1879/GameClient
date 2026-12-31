"""Live play's limits on unlikely choices (NeuralPolicy.choice_floor, place_top_p)."""
import copy
import unittest

import numpy as np

import test_critic
from generals_policy import NeuralPolicy, likely


class LikelyChoicesTests(unittest.TestCase):
    def test_the_floor_is_relative_to_the_likeliest_choice_allowed(self):
        logits = np.log([.5, .3, .15, .04, .01])
        self.assertEqual(likely(logits, np.ones(5, bool), 1/10).tolist(), [True, True, True, False, False])
        self.assertEqual(likely(logits, np.array([False, False, False, True, True]), 1/10).tolist(), [False, False, False, True, True])
        self.assertEqual(likely(logits, np.zeros(5, bool), 1/10).tolist(), [False]*5)

    def test_a_floor_of_one_leaves_only_the_likeliest_and_the_default_changes_nothing(self):
        fixture = test_critic.CriticTests('setUp') if hasattr(test_critic, 'CriticTests') else None
        fixture.setUp()
        policy = NeuralPolicy(copy.deepcopy(fixture.config), seed=3)
        from generals_policy import Encoder
        encoded = test_critic.finish(Encoder(policy.config).encode(fixture.observation, fixture.terrain, 600), encoder=Encoder(policy.config))

        def orders(times=40):
            found = []
            for seed in range(times):
                actions, trace, *_ = policy.decide(encoded, None, rng=np.random.default_rng(seed))
                found.append(repr((actions, {k: v for k, v in trace.items() if k != 'act_probability'})))
            return found
        free = orders()
        self.assertGreater(len(set(free)), 3)
        self.assertEqual(free, orders())
        policy.choice_floor, policy.place_top_p = 1., 1e-9
        self.assertLessEqual(len(set(orders())), 2)  # To wait, or the one likeliest order.


if __name__ == '__main__':
    unittest.main()
