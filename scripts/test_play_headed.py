"""The Neural AI worker behind the skirmish menu: which sides it plays, and what each is told."""
from collections import Counter
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import play_headed


class Actor:
    made = []

    def __init__(self, policy, seed):
        self.seed, self.seen, self.next_deadline_native = seed, [], 12
        self.policy = SimpleNamespace(config=dict(event_observation_ms=100, build_snap_radius=0, build_snap_step=0))
        self.counters = Counter()
        Actor.made.append(self)

    def configure_apm(self, apm): self.apm = apm
    def configure_look(self, ms, longest=None): self.look = ms, longest
    def configure_delay(self, longest, steadiness=None): self.delay = longest
    def configure_clock(self, rate): self.rate = rate
    def configure_ratings(self, own, other): self.ratings = own, other
    def configure_enemy(self, faction): self.enemy = faction
    def feedback(self, feedback): self.heard = feedback

    def act(self, observation, terrain, frame):
        self.seen.append(observation)
        return [{'kind': observation}]


def play(controlled, kind, opponent):
    """One step of the worker against a pretend engine; (its actors, its messages)."""
    Actor.made = []
    ready = dict(event='ready', protocol_version=1, ticks_per_second=60,
                 observation_policy=dict(version=play_headed.OBSERVATION_VERSION))
    state = dict(event='state', terminated=False, truncated=False, controlled_players=controlled, frame=1, map={},
                 setup=dict(opponent_kind=kind, opponent_faction=opponent,
                            resolved_factions=['FactionAmericaAirForceGeneral', 'FactionGLA']),
                 observations={str(p): f'view{p}' for p in controlled},
                 action_feedback=[dict(player=p, accepted=True) for p in controlled])
    lines = ''.join('GAI '+json.dumps(m)+'\n' for m in (ready, state, dict(event='state', terminated=True, truncated=False)))
    policy = SimpleNamespace(config=dict(placement_mode='fast'))
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as folder, \
            mock.patch.dict(os.environ, {play_headed.PROFILE_ENV: folder}), \
            mock.patch('sys.stdin', io.StringIO(lines)), mock.patch('sys.stdout', out), \
            mock.patch.object(play_headed, 'check_live_rules'), \
            mock.patch('policy_checkpoints.load_policy', return_value=(policy, None, dict(metadata=dict(deployment={})))), \
            mock.patch('policy_checkpoints.live_policy', return_value=SimpleNamespace(warm_up=lambda *a: None)), \
            mock.patch('policy_checkpoints.actor_class', return_value=Actor):
        try:
            play_headed.skirmish_worker(Path(folder)/'best.npz', 2000, 'cpu', None, 200, 0., 1000, 1500)
        finally:
            import gc
            gc.collect()  # the trace file closes before its folder goes
    return Actor.made, [json.loads(line) for line in out.getvalue().splitlines()]


class SkirmishWorkerTests(unittest.TestCase):
    def test_both_sides(self):
        actors, sent = play([2, 3], 'policy', 'random')
        self.assertEqual([(a.apm, a.enemy, a.look, a.seen) for a in actors],
                         [(75, 'FactionGLA', (200, 1000), ['view2']),
                          (69, 'FactionAmericaAirForceGeneral', (200, 1000), ['view3'])])
        self.assertEqual([a.delay for a in actors], [1500, 1500])
        self.assertNotEqual(actors[0].seed, actors[1].seed)
        self.assertEqual([[f['player'] for f in a.heard] for a in actors], [[2], [3]])
        self.assertEqual([m['command'] for m in sent], ['start', 'step'])
        self.assertEqual(sent[1]['actions'], {'2': [{'kind': 'view2'}], '3': [{'kind': 'view3'}]})

    def test_one_side_is_not_told_a_random_pick(self):
        actors, sent = play([2], 'human', 'random')
        self.assertEqual([(a.apm, a.enemy) for a in actors], [(75, 'random')])
        self.assertEqual(sent[1]['actions'], {'2': [{'kind': 'view2'}]})


if __name__ == '__main__':
    unittest.main()
