"""The stored games' format key. A source it hashes changed for a helper (31 Dec 2026): newer games got another key and packing would
have left them out. If the format really changes, change the key here with it."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from event_store import feature_identity

KEY = '3ea25326092d84cf2ce62862e47e9a0fa4fe8717bfa56eff7cd30b7dfbd7400d'
POLICY = Path(__file__).resolve().parents[1]/'replay-runtime/policy.json'


@unittest.skipUnless(POLICY.exists(), "needs the converter's policy.json")
class FeatureKeyTest(unittest.TestCase):
    def test_stored_games_keep_their_key(self):
        self.assertEqual(feature_identity(SimpleNamespace(config=json.loads(POLICY.read_text()))), KEY)


if __name__ == '__main__':
    unittest.main()
