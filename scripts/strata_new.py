"""List and download the Generals Online 1v1s with a 1500+ player since a given time (25 Dec 2026).

The Strata API's min_elo needs both players to reach it, so a game with one 1500+ player is a game with both at 1000+
that is not in the list of games with both at 1000-1499 (max_elo limits both as well). Games with a China side go to
replays/strata-1500, USA/GLA-only ones to replays/strata-usa-gla, both through strata_fetch.py (2 s between requests).
A game already held is not fetched again, so an earlier --since costs only its listing.

  python -B scripts/strata_new.py --since 2026-12-25T00:00:00Z          # list, then fetch
  python -B scripts/strata_new.py --since 2026-12-25T00:00:00Z --list   # only list

Then: replay_cleaning.py scan (a selection refuses games without metrics), and with the main converter stopped
genonline_conversion.py inventory, then run (every game since 6 Dec 2026 is in the newer clients' format).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT/'.cache/strata-counts'
# The API's side numbers.
CHINA, USA_GLA = (3, 8, 9, 10), (2, 4, 5, 6, 7, 11, 12, 13)
FLOOR, STRONG = 1000, 1500


def listed(request, sides, start, end, delay=.6, **limits):
    """{match id: replay link} of the 1v1s with one of these sides."""
    found, cursor = {}, None
    while True:
        page = request({'match_types[]': ['1v1'], 'sides[]': list(sides), 'side_operator': 'or', 'per_page': 500,
                        'from': start, 'to': end, **limits, **({'cursor': cursor} if cursor else {})})
        found.update((str(item['match_id']), item['replay_url']) for item in page['data'] or [])
        cursor = page['next_cursor']
        if not cursor:
            return found
        time.sleep(delay)


def new_games(request, start, end, delay=.6):
    """(games with a China side, USA/GLA-only games) with at least one 1500+ player."""
    both = {name: listed(request, sides, start, end, delay, min_elo=FLOOR)
            for name, sides in (('china', CHINA), ('usa-gla', USA_GLA))}
    weak = {name: listed(request, sides, start, end, delay, min_elo=FLOOR, max_elo=STRONG-1)
            for name, sides in (('china', CHINA), ('usa-gla', USA_GLA))}
    china = {match: link for match, link in both['china'].items() if match not in weak['china']}
    others = {match: link for match, link in both['usa-gla'].items()
              if match not in weak['usa-gla'] and match not in both['china']}
    return china, others


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--since', required=True, help='Start, UTC, e.g. 2026-12-25T00:00:00Z')
    parser.add_argument('--list', action='store_true', help='Only list')
    args = parser.parse_args()
    from strata_api import request
    end = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    tag = end[:10]
    games = dict(zip(('china', 'usa-gla'), new_games(request, args.since, end)))
    LISTS.mkdir(parents=True, exist_ok=True)
    for sides, found in games.items():
        listing = LISTS/f'{sides}-new-{tag}.json'
        listing.write_text(json.dumps(found))
        print(f'{sides}: {len(found)} games with a {STRONG}+ player from {args.since} to {end} -> {listing}', flush=True)
        if not args.list:
            subprocess.run([sys.executable, '-u', '-B', str(ROOT/'scripts/strata_fetch.py'), '--listing', str(listing),
                            '--sides', sides, '--min-rating', str(STRONG)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
