"""Which players of each game are exported: those rated 1500+, or estimated at 1400+ (user, 22 Dec 2026: per player,
not per game; an estimate gets 100 points of allowance for its error).

    python -B scripts/export_players.py          # rebuild the table after new estimates or cleaning metrics

One row per game: the positions of its qualifying players, by lobby slot (rated in match_ratings: ladder rating, else
the player's own rating by name, else the style estimate; a special folder's expert on their own recordings always
qualifies) or, for a game newer than those files, by the side order of its site listing (pre-match Overall).
A player without any rating does not qualify.
"""
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT/'replays/catalog/export-players.sqlite3'
MIN_RATING = 1500
MIN_ESTIMATE = 1400
NONE_QUALIFY = f'No player rated {MIN_RATING}+ or estimated at {MIN_ESTIMATE}+'


def connect(path=None):
    path = Path(path or TABLE)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=600)
    db.execute('CREATE TABLE IF NOT EXISTS players (match_key TEXT PRIMARY KEY, basis TEXT NOT NULL, '
               'positions TEXT NOT NULL) WITHOUT ROWID')
    return db


def listed(listing):
    """Qualifying sides of a site listing ({'text', 'factions'}), in side (= lobby) order."""
    from replay_cleaning import listing_ratings
    ratings = listing_ratings(listing.get('text'), listing.get('factions') or []) or []
    return [side for side, r in enumerate(ratings) if (r.get('overall') or 0) >= MIN_RATING]


def qualifies(rating):
    """rating: match_ratings' {'rating', 'estimated'}."""
    return (rating['rating'] or 0) >= (MIN_ESTIMATE if rating['estimated'] else MIN_RATING)


def build(path=None):
    """Every rated game, replacing the table's contents."""
    from match_ratings import player_ratings
    ratings, experts = player_ratings()
    rows = [(key, 'slot', json.dumps(sorted(int(p)-2 for p, r in players.items()
                                            if (key, p) in experts or qualifies(r))))
            for key, players in ratings.items()]
    db = connect(path)
    with db:
        db.execute('DELETE FROM players')
        db.executemany('INSERT INTO players VALUES (?,?,?)', rows)
    db.close()
    return len(rows)


def qualifying(listings, path=None):
    """{match key: (basis, positions)} for {match key: listing JSON or None}; unseen games are added from theirs."""
    db = connect(path)
    try:
        known = {key: (basis, json.loads(positions)) for key, basis, positions in db.execute('SELECT * FROM players')}
        new = {key: ('side', listed(json.loads(text) if text else {})) for key, text in listings.items() if key not in known}
        with db:
            db.executemany('INSERT OR IGNORE INTO players VALUES (?,?,?)',
                           [(key, basis, json.dumps(positions)) for key, (basis, positions) in new.items()])
        return {key: known.get(key) or new[key] for key in listings}
    finally:
        db.close()


def slots(match_key, header, path=None):
    """The lobby slots of this replay's players to export; [] when none qualifies."""
    db = connect(path)
    try:
        row = db.execute('SELECT basis, positions FROM players WHERE match_key=?', (match_key,)).fetchone()
    finally:
        db.close()
    if row is None:
        raise ValueError('Game missing from the export-player table: '+match_key)
    playing, positions = [p['slot'] for p in header['players']], json.loads(row[1])
    if row[0] == 'side':
        return [playing[side] for side in positions if side < len(playing)]
    return [slot for slot in playing if slot in positions]


if __name__ == '__main__':
    print(json.dumps({'games': build()}))
