"""The maps a training dataset holds, with games per map: replay-runtime/training-maps.json.

From the dataset's match keys and the cleaning scan (replay_cleaning METRICS: each recording's map), no replay is read.
Also lists the game's official 2-player maps with no training game (an unfamiliar map for a play test).

  python -B scripts/training_maps.py DATASET.json [--output FILE]
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct

import replay_cleaning

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT/'replay-runtime/game'


def official_maps(folders=(GAME, GAME/'ZH_Generals')):
    """{map: (player slots, (width, height))} of the game's MapCache.ini files (its Maps folder and archives), multiplayer
    maps only."""
    found, texts = {}, [p.read_text(encoding='latin1') for p in (f/'Maps/MapCache.ini' for f in folders) if p.is_file()]
    for archive in (p for folder in folders for p in sorted(folder.glob('*.big'))):
        with archive.open('rb') as stream:
            if stream.read(4) not in (b'BIGF', b'BIG4'):
                continue
            stream.seek(8)
            count, first = struct.unpack('>II', stream.read(8))
            directory, position, wanted = stream.read(first), 0, []
            for _ in range(count):
                offset, size = struct.unpack_from('>II', directory, position)
                end = directory.index(b'\0', position+8)
                if directory[position+8:end].lower().endswith(b'mapcache.ini'):
                    wanted.append((offset, size))
                position = end+1
            for offset, size in wanted:
                stream.seek(offset)
                texts.append(stream.read(size).decode('latin1'))
    for text in texts:
        for name, body in re.findall(r'(?ms)^MapCache\s+(\S+)(.*?)^END', text):
            name = re.sub(r'_([0-9A-Fa-f]{2})', lambda m: chr(int(m[1], 16)), name).replace('\\', '/').lower()
            if not re.search(r'(?i)isMultiplayer\s*=\s*yes', body) or not name.startswith('maps/'):
                continue
            extent = re.search(r'extentMax\s*=\s*X:([\d.]+) Y:([\d.]+)', body)
            found[name.rsplit('/', 1)[0]] = (int(re.search(r'numPlayers\s*=\s*(\d+)', body)[1]),
                                             tuple(round(float(v)) for v in extent.groups()))
    return found


def games_by_map(keys, rows):
    """(Counter of games per map, how many of the keys no scanned row covers)."""
    counts, seen = Counter(), set()
    for row in rows:
        key = row.get('match_key')
        if key in keys and key not in seen and 'map' in row:
            seen.add(key)
            path = row['map'].replace('\\', '/').lower()
            counts[path.split('userdata/')[-1] if path.startswith('userdata/') else 'official:'+path] += 1
    return counts, len(keys)-len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'replay-runtime/training-maps.json')
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    keys = {e['match_key'] for e in dataset['entries'] if e.get('split') == 'train'}
    with Path(replay_cleaning.METRICS).open(encoding='utf-8') as stream:
        counts, missing = games_by_map(keys, map(json.loads, stream))
    official = official_maps()
    unseen = sorted(k.split('/')[-1] for k, (slots, _) in official.items() if slots == 2 and not counts['official:'+k])
    args.output.write_text(json.dumps(dict(
        dataset=str(args.dataset), games=len(keys), games_without_a_scan=missing,
        official_two_player_maps_never_trained=unseen,
        official_two_player_maps={k.split('/')[-1]: dict(games=counts['official:'+k], size=size)
                                  for k, (slots, size) in sorted(official.items()) if slots == 2},
        maps=dict(counts.most_common())), indent=1)+'\n', encoding='utf-8')
    print(f'{len(keys)} games, {missing} without a scan, {len(counts)} maps -> {args.output}')
    print('Official 2-player maps never trained on:', ', '.join(unseen) or 'none')


if __name__ == '__main__':
    main()
