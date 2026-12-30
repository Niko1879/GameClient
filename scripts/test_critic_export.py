"""critic_export.snapshots reads its file back and writes it again when memory damaged it."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import critic_export
import replay_training

RECORDS = [dict(record='header', ticks_per_second=60, interval_ms=2000), dict(record='map', name='Tournament "Desert"')]+[
    dict(record='sample', frame=frame, player_index=player, observation={'type': 'AmericaBarracks'})
    for frame in (120, 240) for player in (2, 3)]


class SnapshotsTest(unittest.TestCase):
    def run_snapshots(self, damage):
        """damage: how many of the first writes flip one bit of a line after its checksum was taken."""
        real, left = critic_export.write_snapshots, [damage]

        def write(trajectory, destination, exe_crc):
            result = real(trajectory, destination, exe_crc)
            if left[0]:
                left[0] -= 1
                text = gzip.decompress(destination.read_bytes()).replace(b'AmericaBarracks"', b'AmericaBarracks&', 1)
                destination.write_bytes(gzip.compress(text))
            return result
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(critic_export, 'write_snapshots', write), \
                mock.patch.object(replay_training, 'records', lambda *a, **k: iter(RECORDS)), mock.patch('builtins.print'):
            path = Path(folder)/'game.jsonl.gz'
            kept = critic_export.snapshots('trajectory', path, 'CRC')
            return kept, [json.loads(line) for line in gzip.open(path, 'rt')]

    def test_whole(self):
        kept, lines = self.run_snapshots(0)
        self.assertEqual((kept['snapshots'], lines), ({2: 2, 3: 2}, RECORDS))

    def test_damaged_once_is_written_again(self):
        self.assertEqual(self.run_snapshots(1)[1], RECORDS)

    def test_damaged_every_time(self):
        with self.assertRaises(ValueError):
            self.run_snapshots(3)


if __name__ == '__main__':
    unittest.main()
