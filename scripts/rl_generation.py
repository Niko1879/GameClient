"""An RL generation's finished games as training entries (28 Dec 2026; all twelve armies, against the script AI and in
self-play). rl_vs_ai.build_update did this for vanilla China against the AI only.

entries_of(run, identity) gives a play_vs_hard_ai run's games as dataset entries (event_dataset), as the policy played them:
- faction_identities: both armies ('own' and 'faction' of the game);
- apm_input: each controlled player's own army input (play_head_to_head.game_apm), by player;
- ratings: the inputs the run was played with;
- drawn_waits: every wait the policy drew, by player (delays.json), the delay head's actions.
Self-play games hold both sides' rows. Which games are trained on, and each side's advantages, are the caller's.
"""
from __future__ import annotations

import json
from pathlib import Path


def army_apm(faction, meta):
    """The APM input that army was played with (the run's meta.json)."""
    from play_head_to_head import game_apm
    return float(game_apm(faction, None if meta.get('faction_apm') else meta['apm'], bool(meta.get('faction_apm'))))


def entries_of(run, identity, names=None):
    """[(result, entry, manifest path)] of the run's exported games (names: only these), in name order."""
    from play_vs_hard_ai import our_player
    run = Path(run)
    load = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
    meta, out = load(run/'meta.json'), []
    for result in sorted(load(run/'results.json'), key=lambda r: r['game']['name']):
        game = result['game']
        if names is not None and game['name'] not in names:
            continue
        folder = run/'games'/game['name']
        summary, post = load(folder/'summary.json'), load(folder/'post.json')
        us = our_player(game, summary)
        them = int(post['ai_player'])
        armies = {us: game['own'], them: game['faction']}
        manifest = run/'shards'/Path(post['manifest']).name  # relative: a run folder may move
        entry, = load(manifest)['entries']
        if entry['match_key'] != post['match_key']:
            raise ValueError(f"{game['name']}: its manifest is of {entry['match_key']}")
        waits, controlled = load(folder/'delays.json'), summary['controlled_players']
        if set(waits) != {str(player) for player in controlled}:
            raise ValueError(f"{game['name']}: waits of players {sorted(waits)}, controlled {controlled}")
        ratings = {us: meta['rating'], them: meta['opponent_rating']}
        out.append((result, dict(
            entry, split='train', drawn_waits=waits,
            apm_input={str(player): army_apm(armies[player], meta) for player in controlled},
            ratings={str(player): {'rating': rating, 'estimated': False} for player, rating in ratings.items()},
            faction_identities=[list(identity.player_identity(armies[player])) for player in (us, them)]), manifest))
    return out
