"""An older checkpoint on its own code (foreign_player.py): the pipe, with a stand-in for the older checkout."""
from pathlib import Path
import tempfile
import unittest

from event_schedule import step_ticks
from foreign_player import ForeignActor, scouted

CHECKPOINTS = '''
from types import SimpleNamespace


def load_policy(path, *, optimizer=True):
    print('printing must not reach the pipe')
    assert not optimizer
    return SimpleNamespace(config={'placement_mode': 'fast', 'event_observation_ms': 100, 'path': path}), None, None


def live_policy(policy, device):
    policy.device = device
    return policy


def actor_class(policy):
    from event_policy import EventActor
    return EventActor
'''
POLICY = '''
from collections import Counter


def science_buyer(faction):
    return 'buys for '+faction


class EventActor:
    def __init__(self, policy, seed=1, deterministic=False, science=None):
        self.policy, self.seed, self.science = policy, seed, science
        self.reset()

    def reset(self):
        self.counters, self.next_deadline_native, self.accepted = Counter(), 0, 0

    def configure_ratings(self, own, opponent):
        self.ratings = own, opponent

    def act(self, observation, terrain, frame):
        if observation.get('broken'):
            raise ValueError('a broken look')
        self.counters['decisions'] += 1
        self.next_deadline_native = frame+12
        return [{'known': [e['id'] for e in observation['known_nonowned_entities']], 'terrain': terrain, 'seed': self.seed,
                 'science': self.science, 'ratings': self.ratings, 'accepted': self.accepted, 'device': self.policy.device,
                 'pace_bias': self.policy.pace_bias, 'rating_input': self.policy.rating_input}]

    def feedback(self, feedback):
        self.accepted += sum(f['accepted'] for f in feedback)
'''


def entity(identity, owner, visible):
    return {'id': identity, 'owner': owner, 'visible': visible}


class ForeignPlayerTests(unittest.TestCase):
    def actor(self, folder, **options):
        scripts = Path(folder)/'scripts'
        scripts.mkdir()
        (scripts/'policy_checkpoints.py').write_text(CHECKPOINTS)
        (scripts/'event_policy.py').write_text(POLICY)
        actor = ForeignActor(scripts, Path(folder)/'old.npz', seed=7, faction='FactionChina', **options)
        self.addCleanup(actor.process.kill)
        return actor

    def test_the_older_code_decides_and_keeps_its_own_state(self):
        with tempfile.TemporaryDirectory() as folder:
            actor = self.actor(folder, pace_bias=.85, rating_input=True)
            self.assertEqual(actor.policy.config['path'], str((Path(folder)/'old.npz').resolve()))
            actor.reset()
            actor.configure_ratings(2500, 2500)
            terrain, look = {'height': [1, 2]}, {'known_nonowned_entities': [entity(5, 0, False), entity(6, 3, False)]}
            order, = actor.act(look, terrain, 0)
            self.assertEqual(order, {'known': [6], 'terrain': terrain, 'seed': 7, 'science': 'buys for FactionChina',
                                     'ratings': (2500, 2500), 'accepted': 0, 'device': 'cpu', 'pace_bias': .85,
                                     'rating_input': True})
            # Its deadline sets the game's steps, and nothing is sent before it.
            self.assertEqual(step_ticks([actor], 11, 6), 1)
            self.assertEqual(actor.act({'broken': True, 'known_nonowned_entities': []}, terrain, 6), [])
            self.assertEqual(dict(actor.counters), {'decisions': 1, 'skipped_inferences': 1})
            actor.feedback([{'accepted': True}, {'accepted': False}])
            # The terrain went over once; the child still has it.
            order, = actor.act({'known_nonowned_entities': [entity(5, 0, True)]}, terrain, 12)
            self.assertEqual((order['terrain'], order['accepted'], order['known']), (terrain, 1, [5]))
            self.assertEqual(dict(actor.counters), {'decisions': 2, 'skipped_inferences': 1})
            actor.close()
            self.assertEqual(actor.process.returncode, 0)

    def test_an_error_in_the_older_code_ends_the_game_with_its_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            actor = self.actor(folder)
            actor.reset()
            with self.assertRaisesRegex(RuntimeError, 'a broken look'):
                actor.act({'broken': True, 'known_nonowned_entities': []}, {}, 0)
            actor.process.wait(30)
            actor.process.stdin.close(), actor.process.stdout.close()

    def test_neutral_objects_are_known_from_their_first_sight(self):
        seen, supply, derrick, enemy = set(), 1, 2, 3
        look = lambda supply_visible: {'frame': 0, 'known_nonowned_entities': [
            entity(supply, 0, supply_visible), entity(derrick, 1, False), entity(enemy, 3, False)]}
        ids = lambda observation: [e['id'] for e in observation['known_nonowned_entities']]
        self.assertEqual(ids(scouted(look(False), seen)), [enemy])
        self.assertEqual(ids(scouted(look(True), seen)), [supply, enemy])
        self.assertEqual(ids(scouted(look(False), seen)), [supply, enemy])  # Remembered from then on.


if __name__ == '__main__':
    unittest.main()
