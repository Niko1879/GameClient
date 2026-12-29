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


class OwnMapsTests(unittest.TestCase):
    def test_new_maps_are_copied_once_and_a_folder_without_its_map_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            mine, profile = Path(folder)/'Maps', Path(folder)/'profile'
            for name, file in (('New', 'New.map'), ('Had', 'Had.map'), ('Nested', 'readme.txt')):
                (mine/name).mkdir(parents=True)
                (mine/name/file).write_text('mine')
            (profile/'Maps/Had').mkdir(parents=True)
            self.assertEqual(play_headed.own_maps(profile, [mine, Path(folder)/'absent']), ['New'])
            self.assertEqual((profile/'Maps/New/New.map').read_text(), 'mine')
            self.assertEqual(list((profile/'Maps/Had').iterdir()), [])
            self.assertEqual(play_headed.own_maps(profile, [mine]), [])


class KeepReplaysTests(unittest.TestCase):
    def test_each_game_is_kept_whole_and_an_old_one_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            replays, kept = Path(folder)/'Replays', Path(folder)/'kept'
            replays.mkdir()
            last = replays/'00000000.rep'
            last.write_bytes(b'old'*900)
            game = lambda name, size: bytes(96)+name*600+b'x'*size
            # Each poll finds the next state of the file: game 1 growing, then game 2 over it.
            states, stamp = [game(b'1', 0), game(b'1', 500), game(b'2', 0), game(b'2', 900)], [10**18]

            def poll():
                if not states:
                    return 0
                last.write_bytes(states.pop(0))
                stamp[0] += 10**10
                os.utime(last, ns=(stamp[0], stamp[0]))

            class Clock:
                tick = 0

                @classmethod
                def now(cls):
                    cls.tick += 1
                    return cls

                @classmethod
                def strftime(cls, form):
                    return f'AI {cls.tick}.rep'
            with mock.patch.object(play_headed.time, 'sleep'), mock.patch.object(play_headed, 'datetime', Clock):
                names = play_headed.keep_replays(SimpleNamespace(poll=poll), replays, kept)
            self.assertEqual(len(names), 2)
            self.assertEqual(sorted((kept/n).read_bytes() for n in names), [game(b'1', 500), game(b'2', 900)])


if __name__ == '__main__':
    unittest.main()
