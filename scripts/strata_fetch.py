"""Fetch Generals Online matches the crawler never collected, by match ID (28 Nov 2026).

The Strata API (strata_api.py) lists match IDs and replay links with server-side filters (side, min_elo), but no
players, ratings or results. Each match page has them all. For every listed ID that no archive holds, this reads the
match page, rebuilds the Matches-listing row the crawler would have stored (factions in page order, and the listing
text with each side's Seasonal/Overall ratings, which replay_cleaning.listing_ratings parses), and hands it to the
crawler's own Archive.harvest: download (page link, then the API link), header checks, sidecar, status. So the
catalogue imports it like any crawled match (replay_conversion.ARCHIVES).

  python -B scripts/strata_fetch.py --listing .cache/strata-counts/missing-1500.json --output replays/strata-1500
  python -B scripts/strata_fetch.py ... --check 20   # rebuild 20 held matches' rows and compare with the crawler's

Sides: any China side, Infantry General included (the crawler took vanilla China, and Tank/Nuke in a second pass).
--sides usa-gla (21 Dec 2026, the USA/GLA base models): USA/GLA-only 1v1s (USA vs GLA and mirrors), China games
skipped, into replays/strata-usa-gla; listing .cache/strata-counts/missing-usa-gla-1500.json.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sqlite3
import sys
from pathlib import Path

from harvest_china_replays import FACTIONS, Archive, ArchiveLock, Client

ROOT = Path(__file__).resolve().parents[1]
CHINA_SIDES = ('China', 'China Tank', 'China Infantry', 'China Nuke')
USA_GLA_SIDES = ('USA', 'USA Super Weapon', 'USA Laser', 'USA Airforce', 'GLA', 'GLA Toxin', 'GLA Demo', 'GLA Stealth')
# --sides: the listing factions that make a match a candidate, and those that rule it out.
SIDE_SETS = {'china': (CHINA_SIDES, ()), 'usa-gla': (USA_GLA_SIDES, CHINA_SIDES)}
# One player's block on a match page, after stripping tags: name, army (twice: icon and label), result, the
# overall delta, then the ladder figures when rated.
# An unrated match's table has no ELO column.
PLAYER = re.compile(r'Player Army Result (?:ELO )?Replay (?P<rest>.*?)(?= Units Created | Player Army Result |$)')
FIGURES = re.compile(r'(?:Seasonal|Overall|World Series): \d+ → \d+ [+-]\d+')


def page_text(markup):
    text = re.sub(r'<(script|style)\b.*?</\1>', ' ', markup, flags=re.S)
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', text))).strip()


def players(markup):
    """[(name, faction, figures text)] in page order, or None when the page does not read as a 1v1."""
    found = []
    armies = sorted(FACTIONS, key=len, reverse=True)
    for block in PLAYER.finditer(page_text(markup)):
        rest = block.group('rest')
        army = next((a for a in armies if re.search(rf' {re.escape(a)} {re.escape(a)} ', ' '+rest+' ')), None)
        if not army:
            return None
        name = rest[:rest.index(f' {army} {army} ')] if f' {army} {army} ' in rest else None
        if not name:
            return None
        after = rest[rest.index(f' {army} {army} ')+2*len(army)+2:]
        delta = re.match(r'(?:Won|Lost|Draw|\S+) ([+-]\d+)', after)
        figures = ' '.join(FIGURES.findall(after))
        found.append((name.strip(), army, (delta.group(1)+' ' if delta else '')+figures))
    return found if len(found) == 2 else None


def listing_row(match_id, markup, api_url):
    """The crawler's listing row for this match: factions and listing-format text ('<n> <faction> <name> <delta>
    Seasonal: a -> b ... VS <faction> <name> ...'), or None."""
    sides = players(markup)
    if not sides:
        return None
    text = '0 '+' VS '.join(f'{army} {name} {figures}'.strip() for name, army, figures in sides)
    return {'factions': [army for _, army, _ in sides], 'text': text, 'match_id': match_id,
            'url': f'https://strata.gamereplays.org/zh/match/{match_id}', 'replay_url': None, 'api_replay_url': api_url}


class PageCache:
    """The client, remembering the last match page so Archive.harvest reads it without a second request."""
    def __init__(self, client):
        self.client, self.last = client, (None, None)

    def request(self, url, *args, **kwargs):
        if url == self.last[0]:
            return self.last[1]
        data = self.client.request(url, *args, **kwargs)
        if '/zh/match/' in url:
            self.last = (url, data)
        return data


def best_rating(row):
    """The higher pre-match Overall rating of the two players, or None (unrated or unreadable)."""
    from replay_cleaning import listing_ratings
    ratings = listing_ratings(row['text'], row['factions']) or []
    return max((side['overall'] for side in ratings if side.get('overall') is not None), default=None)


def reopen(archive, floor):
    """Match IDs an earlier run left out on ratings (China side only, until 22 Dec 2026) that reach this floor."""
    rows = archive.db.execute("SELECT id, candidate FROM matches WHERE status='excluded' AND error LIKE '%rating%below%'")
    return {m for m, candidate in rows if (best_rating(json.loads(candidate)) or 0) >= floor}


class PlainClient(Client):
    """The crawler's client with a generic User-Agent (its module is pinned while the converter runs)."""
    def __init__(self, delay):
        super().__init__(delay)
        send = self.opener.open

        def plain(request, *args, **kwargs):
            request.add_header('User-Agent', 'Mozilla/5.0')
            return send(request, *args, **kwargs)
        self.opener.open = plain


def check(args, client):
    """Rebuild held matches' rows from their pages and compare factions (order) and parsed ratings with the
    crawler's stored listing rows."""
    from replay_cleaning import listing_ratings
    listing = dict(json.loads(Path(args.listing).read_text()))
    db = sqlite3.connect(f'file:{ROOT}/replays/vanilla-china/harvest.sqlite3?mode=ro', uri=True)
    held = db.execute("SELECT id, candidate FROM matches WHERE status='downloaded' ORDER BY id DESC LIMIT ?",
                      (args.check,)).fetchall()
    same = 0
    for match_id, candidate in held:
        stored = json.loads(candidate)
        row = listing_row(match_id, client.request(stored['url']).decode('utf-8'), listing.get(match_id))
        ours = row and (row['factions'], listing_ratings(row['text'], row['factions']))
        theirs = (stored['factions'], listing_ratings(stored['text'], stored['factions']))
        same += ours == theirs
        if ours != theirs:
            print('DIFFERS', match_id, '\n  page   ', ours, '\n  listing', theirs, flush=True)
    print(f'{same} of {len(held)} rebuilt rows match the crawler\'s (factions in order, ratings)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--listing', required=True, help='JSON object {match_id: replay_url} (the IDs to fetch)')
    parser.add_argument('--output', type=Path, help='Default replays/strata-1500 (china), replays/strata-usa-gla')
    parser.add_argument('--sides', choices=sorted(SIDE_SETS), default='china')
    parser.add_argument('--delay', type=float, default=2, help='Minimum seconds between requests (the crawler\'s)')
    parser.add_argument('--min-rating', type=int,
                        help='Download only when either player\'s pre-match Overall rating reaches this (the API\'s '
                             'min_elo needs both players to reach it); others are recorded as excluded')
    parser.add_argument('--check', type=int, help='Only rebuild this many held matches\' rows and compare')
    args = parser.parse_args()
    from engine_runtime import disable_power_throttling
    disable_power_throttling()  # windowless background run: keep it off Windows EcoQoS
    client = PageCache(PlainClient(args.delay))
    if args.check:
        return check(args, client)
    args.output = args.output or ROOT/('replays/strata-1500' if args.sides == 'china' else 'replays/strata-usa-gla')
    listing = {int(k): v for k, v in json.loads(Path(args.listing).read_text()).items()}
    with ArchiveLock(args.output):
        sides, skip_sides = SIDE_SETS[args.sides]
        archive = Archive(args.output, sides=sides, skip_sides=skip_sides)
        done = {m for (m,) in archive.db.execute("SELECT id FROM matches WHERE status IN ('downloaded','excluded','rejected')")}
        if args.min_rating:
            done -= reopen(archive, args.min_rating)
        counts = {}
        for number, (match_id, api_url) in enumerate(sorted(listing.items(), reverse=True), 1):
            if match_id in done:
                continue
            url = f'https://strata.gamereplays.org/zh/match/{match_id}'
            try:
                row = listing_row(match_id, client.request(url).decode('utf-8'), api_url)
                if row is None:
                    raise ValueError('Match page does not read as a 1v1 with two players')
                archive.discover(row)
                best = best_rating(row) if args.min_rating else None
                if not archive.wanted(row['factions']):  # e.g. a China side in a USA/GLA run: final, not an error
                    archive.finish(match_id, 'excluded', error=f"Sides {row['factions']} outside --sides {args.sides}")
                    status = 'other sides'
                elif args.min_rating and (best is None or best < args.min_rating):
                    # Recorded with its listing row (ratings kept for a lower floor later), never downloaded.
                    archive.finish(match_id, 'excluded', error=f'Best rating {best} below {args.min_rating}')
                    status = 'below rating'
                else:
                    status = archive.harvest(client, row)
            except Exception as error:  # Recorded and retried on the next run, as the crawler does.
                status = 'error'
                if archive.db.execute('SELECT 1 FROM matches WHERE id=?', (match_id,)).fetchone():
                    archive.defer(match_id, error)
                print(f'ERROR match {match_id}: {error}', file=sys.stderr, flush=True)
            counts[status] = counts.get(status, 0)+1
            if number % 100 == 0:
                print(json.dumps({'done': number, 'of': len(listing), **counts}), flush=True)
        print(json.dumps({'finished': len(listing), **counts}), flush=True)


if __name__ == '__main__':
    main()
