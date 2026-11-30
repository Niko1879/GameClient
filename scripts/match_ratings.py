"""Every player's rating in every catalogued match, from all sources (user, 30 Nov 2026).

replay_cleaning.player_ratings reads only rating-estimates.jsonl, which misses Generals Online matches scanned after
the estimates were made (their ladder rating is in the cleaning metrics) and the special folders (their own
estimates file plus the experts' confirmed ladder ratings): 28% of a full bundle's players had no rating, so the
rating input read 'unrated' and no per-player floor could apply. Same rules as scripts/top_matches.py:

1. rating-estimates.jsonl: replay_cleaning.rating_of (ladder rating, else the GO name's, else the style estimate);
2. a GO match not in it: the ladder Overall before the match from cleaning-metrics.jsonl (not estimated);
3. a special match not rated by another source: the folder expert's confirmed rating (expert-accounts.csv
   use_rating) when the player is that expert, else the style estimate from rating-estimates-special.jsonl.

player_ratings() -> (ratings, experts): ratings = match key -> {player index (str): {'rating': value,
'estimated': bool}}, keyed like replay_cleaning.player_ratings (header slot order); experts = {(match key, player
index)} of special folder experts on their own recordings, who stay in whatever their rating (user, 23 Nov)."""
import csv
import json
import re
from pathlib import Path

import replay_cleaning as rcl

SPECIAL_ESTIMATES = rcl.ROOT/'replays/catalog/rating-estimates-special.jsonl'
EXPERT_ACCOUNTS = rcl.ROOT/'replays/special/expert-accounts.csv'


def _special_folder(path):
    """replays/special/<download>/<player>/x.rep -> <player>."""
    return Path(path.replace('\\', '/')).parts[3]


def player_ratings(estimates=rcl.ESTIMATES, metrics=rcl.METRICS, special=SPECIAL_ESTIMATES, accounts=EXPERT_ACCOUNTS):
    ratings = rcl.player_ratings(estimates)
    folders = {}
    with Path(metrics).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if 'error' in row:
                continue
            if row.get('archive') == 'special':
                folders[row['match_key']] = _special_folder(row['path'])
            elif row.get('archive') is None and row['match_key'] not in ratings:
                ratings[row['match_key']] = {
                    str(p['player_index']): {'rating': p['rating']['overall'], 'estimated': False}
                    for p in row['players'] if (p.get('rating') or {}).get('overall') is not None}
    recorded, confirmed = {}, {}
    with Path(accounts).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            names = {re.sub(r'\s*\(\d+\)$', '', n.strip()) for n in row['recorded_as'].split(';')}
            recorded[row['folder']] = names
            if row['use_rating']:
                confirmed[row['folder']] = float(row['use_rating'])
    experts, from_special = set(), set()
    with Path(special).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key, player = row['match_key'], str(row['player_index'])
            if key in ratings and key not in from_special:
                continue  # the same match from another source keeps that source's ratings
            from_special.add(key)
            folder = folders.get(key)
            value, estimated = row['style_estimate'], True
            if row['name'] in recorded.get(folder, ()):
                experts.add((key, player))
                if folder in confirmed:
                    value, estimated = confirmed[folder], False
            ratings.setdefault(key, {})[player] = {'rating': value, 'estimated': estimated}
    return ratings, experts
