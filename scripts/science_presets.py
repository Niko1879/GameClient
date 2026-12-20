"""Science purchase orders of top-rated players of one base faction (--base China|USA|GLA; China by default), per own
general and matchup (scripted science buyer presets).

The policy has no science action (re-export fix 2, user 11 Nov 2026): in live play a script buys
sciences from a fixed priority list per matchup. This derives candidate lists from raw replays.

Purchases come from MSG_PURCHASE_SCIENCE in the replay stream. Its argument is the engine's
ScienceType, a NameKey (Science.cpp), so the number depends on name-key order, not on the science
alone. SCIENCE_IDS below was calibrated 12 Nov 2026 against v6 shards (owned-science flags in
player_flags, first row after each purchase): Generals Online and retail 1.04 builds agree. The ID is the
science's position in Science.ini + 1 (all 18 calibrated IDs fit, 3 Dec 2026), which gives the Tank, Infantry and
Nuke General trees; other factions' sciences (14 SpyDrone, 54 TechnicalTraining, 75 BlackMarketNuke: players
misread as China) are counted and skipped.

Most games end before rank 5, so an order is a priority list that is cut wherever a game ends.
Orders are ranked by a prefix tree: a prefix's support is the number of players whose purchases
start with it. The top orders are the most supported prefixes at a depth most players still reach
(`--depth`), each extended by its most common continuation while at least `--min-support` players
continue it. Repeated purchases of an owned science (rejected spam) are dropped.

  python -B scripts/science_presets.py --min-rating 1574 --output .cache/science-presets/top10.json
  python -B scripts/science_presets.py --base USA --output .cache/science-presets/usa-top10.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import replay_cleaning as rc

# Every purchasable science (SciencePurchasePointCost 1), ID = its position in Science.ini + 1: generated 20 Dec 2026
# from INI/Science.ini (96 entries, 78 purchasable), which agrees with all 21 IDs calibrated 12 Nov - 3 Dec.
SCIENCE_IDS = {
    12: 'SCIENCE_PaladinTank', 13: 'SCIENCE_StealthFighter', 14: 'SCIENCE_SpyDrone', 15: 'SCIENCE_Pathfinder',
    16: 'SCIENCE_Paradrop1', 17: 'SCIENCE_Paradrop2', 18: 'SCIENCE_Paradrop3',
    19: 'SCIENCE_A10ThunderboltMissileStrike1', 20: 'SCIENCE_A10ThunderboltMissileStrike2',
    21: 'SCIENCE_A10ThunderboltMissileStrike3', 22: 'SCIENCE_SpectreGunshipSolo', 23: 'SCIENCE_SpectreGunship1',
    24: 'SCIENCE_SpectreGunship2', 25: 'SCIENCE_SpectreGunship3', 26: 'SCIENCE_AirF_CarpetBomb',
    27: 'SCIENCE_DaisyCutter', 28: 'SCIENCE_LeafletDrop', 29: 'Early_SCIENCE_LeafletDrop',
    31: 'SCIENCE_RedGuardTraining', 32: 'SCIENCE_BattlemasterTraining', 33: 'SCIENCE_ClusterMines',
    34: 'SCIENCE_ArtilleryTraining', 35: 'SCIENCE_NukeLauncher', 36: 'SCIENCE_ArtilleryBarrage1',
    37: 'SCIENCE_ArtilleryBarrage2', 38: 'SCIENCE_ArtilleryBarrage3', 39: 'SCIENCE_Frenzy1', 40: 'SCIENCE_Frenzy2',
    41: 'SCIENCE_Frenzy3', 42: 'Early_SCIENCE_Frenzy1', 43: 'Early_SCIENCE_Frenzy2', 44: 'Early_SCIENCE_Frenzy3',
    45: 'SCIENCE_CashHack1', 46: 'SCIENCE_CashHack2', 47: 'SCIENCE_CashHack3', 48: 'SCIENCE_EMPPulse',
    49: 'SCIENCE_ChinaCarpetBomb', 50: 'Early_SCIENCE_ChinaCarpetBomb', 51: 'Nuke_SCIENCE_ChinaCarpetBomb',
    52: 'SCIENCE_ScudLauncher', 53: 'SCIENCE_MarauderTank', 54: 'SCIENCE_TechnicalTraining',
    55: 'SCIENCE_Hijacker', 56: 'SCIENCE_RebelAmbush1', 57: 'SCIENCE_RebelAmbush2', 58: 'SCIENCE_RebelAmbush3',
    59: 'Chem_SCIENCE_RebelAmbush1', 60: 'Chem_SCIENCE_RebelAmbush2', 61: 'Chem_SCIENCE_RebelAmbush3',
    62: 'SCIENCE_CashBounty1', 63: 'SCIENCE_CashBounty2', 64: 'SCIENCE_CashBounty3', 65: 'SCIENCE_AnthraxBomb',
    66: 'SCIENCE_SneakAttack', 67: 'SCIENCE_GPSScrambler', 68: 'Slth_SCIENCE_GPSScrambler',
    69: 'SCIENCE_EmergencyRepair1', 70: 'SCIENCE_EmergencyRepair2', 71: 'SCIENCE_EmergencyRepair3',
    72: 'Early_SCIENCE_EmergencyRepair1', 73: 'Early_SCIENCE_EmergencyRepair2',
    74: 'Early_SCIENCE_EmergencyRepair3', 81: 'SCIENCE_OverlordTraining', 82: 'SCIENCE_GattlingTankTraining',
    83: 'SCIENCE_TankParadrop1', 84: 'SCIENCE_TankParadrop2', 85: 'SCIENCE_TankParadrop3',
    86: 'Infa_SCIENCE_RedGuardTraining', 87: 'SCIENCE_InfantryParadrop1', 88: 'SCIENCE_InfantryParadrop2',
    89: 'SCIENCE_InfantryParadrop3', 90: 'Infa_SCIENCE_InfantryParadrop1', 91: 'Infa_SCIENCE_InfantryParadrop2',
    92: 'Infa_SCIENCE_InfantryParadrop3', 93: 'Nuke_SCIENCE_NukeDrop',
    94: 'AirF_SCIENCE_A10ThunderboltMissileStrike1', 95: 'AirF_SCIENCE_A10ThunderboltMissileStrike2',
    96: 'AirF_SCIENCE_A10ThunderboltMissileStrike3',
}

# Promotion rules (Rank.ini and Science.ini, identical in retail 1.04 and the Generals Online patch; read
# 12 Nov 2026): ranks at 0/800/1500/2500/5000 skill points grant 1/1/1/1/3 purchase points (7 in all).
# Every China science (all four generals; Science.ini, 3 Dec 2026) costs 1 point. Rank 2 and rank 4 unlock nothing new.
POINTS_BY_RANK = {1: 1, 2: 1, 3: 1, 4: 1, 5: 3}
SCIENCE_RULES = {  # science: (minimum rank, prerequisite science or None); Science.ini, generated 20 Dec 2026
    'SCIENCE_PaladinTank': (1, None), 'SCIENCE_StealthFighter': (1, None), 'SCIENCE_SpyDrone': (1, None),
    'SCIENCE_Pathfinder': (3, None), 'SCIENCE_Paradrop1': (3, None), 'SCIENCE_Paradrop2': (3, 'SCIENCE_Paradrop1'),
    'SCIENCE_Paradrop3': (3, 'SCIENCE_Paradrop2'), 'SCIENCE_A10ThunderboltMissileStrike1': (3, None),
    'SCIENCE_A10ThunderboltMissileStrike2': (3, 'SCIENCE_A10ThunderboltMissileStrike1'),
    'SCIENCE_A10ThunderboltMissileStrike3': (3, 'SCIENCE_A10ThunderboltMissileStrike2'),
    'SCIENCE_SpectreGunshipSolo': (5, None), 'SCIENCE_SpectreGunship1': (3, None),
    'SCIENCE_SpectreGunship2': (3, 'SCIENCE_SpectreGunship1'),
    'SCIENCE_SpectreGunship3': (5, 'SCIENCE_SpectreGunship2'), 'SCIENCE_AirF_CarpetBomb': (1, None),
    'SCIENCE_DaisyCutter': (5, None), 'SCIENCE_LeafletDrop': (5, None), 'Early_SCIENCE_LeafletDrop': (3, None),
    'SCIENCE_RedGuardTraining': (1, None), 'SCIENCE_BattlemasterTraining': (1, None),
    'SCIENCE_ClusterMines': (3, None), 'SCIENCE_ArtilleryTraining': (1, None), 'SCIENCE_NukeLauncher': (1, None),
    'SCIENCE_ArtilleryBarrage1': (3, None), 'SCIENCE_ArtilleryBarrage2': (3, 'SCIENCE_ArtilleryBarrage1'),
    'SCIENCE_ArtilleryBarrage3': (3, 'SCIENCE_ArtilleryBarrage2'), 'SCIENCE_Frenzy1': (3, None),
    'SCIENCE_Frenzy2': (3, 'SCIENCE_Frenzy1'), 'SCIENCE_Frenzy3': (3, 'SCIENCE_Frenzy2'),
    'Early_SCIENCE_Frenzy1': (1, None), 'Early_SCIENCE_Frenzy2': (3, 'Early_SCIENCE_Frenzy1'),
    'Early_SCIENCE_Frenzy3': (3, 'Early_SCIENCE_Frenzy2'), 'SCIENCE_CashHack1': (3, None),
    'SCIENCE_CashHack2': (3, 'SCIENCE_CashHack1'), 'SCIENCE_CashHack3': (3, 'SCIENCE_CashHack2'),
    'SCIENCE_EMPPulse': (5, None), 'SCIENCE_ChinaCarpetBomb': (5, None),
    'Early_SCIENCE_ChinaCarpetBomb': (3, None), 'Nuke_SCIENCE_ChinaCarpetBomb': (3, None),
    'SCIENCE_ScudLauncher': (1, None), 'SCIENCE_MarauderTank': (1, None), 'SCIENCE_TechnicalTraining': (1, None),
    'SCIENCE_Hijacker': (3, None), 'SCIENCE_RebelAmbush1': (3, None),
    'SCIENCE_RebelAmbush2': (3, 'SCIENCE_RebelAmbush1'), 'SCIENCE_RebelAmbush3': (3, 'SCIENCE_RebelAmbush2'),
    'Chem_SCIENCE_RebelAmbush1': (3, None), 'Chem_SCIENCE_RebelAmbush2': (3, 'Chem_SCIENCE_RebelAmbush1'),
    'Chem_SCIENCE_RebelAmbush3': (3, 'Chem_SCIENCE_RebelAmbush2'), 'SCIENCE_CashBounty1': (3, None),
    'SCIENCE_CashBounty2': (3, 'SCIENCE_CashBounty1'), 'SCIENCE_CashBounty3': (3, 'SCIENCE_CashBounty2'),
    'SCIENCE_AnthraxBomb': (5, None), 'SCIENCE_SneakAttack': (5, None), 'SCIENCE_GPSScrambler': (5, None),
    'Slth_SCIENCE_GPSScrambler': (3, None), 'SCIENCE_EmergencyRepair1': (3, None),
    'SCIENCE_EmergencyRepair2': (3, 'SCIENCE_EmergencyRepair1'),
    'SCIENCE_EmergencyRepair3': (3, 'SCIENCE_EmergencyRepair2'), 'Early_SCIENCE_EmergencyRepair1': (1, None),
    'Early_SCIENCE_EmergencyRepair2': (3, 'Early_SCIENCE_EmergencyRepair1'),
    'Early_SCIENCE_EmergencyRepair3': (3, 'Early_SCIENCE_EmergencyRepair2'), 'SCIENCE_OverlordTraining': (1, None),
    'SCIENCE_GattlingTankTraining': (1, None), 'SCIENCE_TankParadrop1': (3, None),
    'SCIENCE_TankParadrop2': (3, 'SCIENCE_TankParadrop1'), 'SCIENCE_TankParadrop3': (3, 'SCIENCE_TankParadrop2'),
    'Infa_SCIENCE_RedGuardTraining': (1, None), 'SCIENCE_InfantryParadrop1': (3, None),
    'SCIENCE_InfantryParadrop2': (3, 'SCIENCE_InfantryParadrop1'),
    'SCIENCE_InfantryParadrop3': (3, 'SCIENCE_InfantryParadrop2'), 'Infa_SCIENCE_InfantryParadrop1': (3, None),
    'Infa_SCIENCE_InfantryParadrop2': (3, 'Infa_SCIENCE_InfantryParadrop1'),
    'Infa_SCIENCE_InfantryParadrop3': (3, 'Infa_SCIENCE_InfantryParadrop2'), 'Nuke_SCIENCE_NukeDrop': (3, None),
    'AirF_SCIENCE_A10ThunderboltMissileStrike1': (1, None),
    'AirF_SCIENCE_A10ThunderboltMissileStrike2': (3, 'AirF_SCIENCE_A10ThunderboltMissileStrike1'),
    'AirF_SCIENCE_A10ThunderboltMissileStrike3': (3, 'AirF_SCIENCE_A10ThunderboltMissileStrike2'),
}


# Replay faction labels of each base faction's four sides (enemy_side.NATIVE).
BASE_SIDES = {'China': rc.CHINA_SIDES, 'USA': ('USA', 'USA Airforce', 'USA Laser', 'USA Super Weapon'),
              'GLA': ('GLA', 'GLA Toxin', 'GLA Demo', 'GLA Stealth')}


def schedule(order):
    """Rank at which a buyer that waits for the next item (never skips) buys each pick; None if never."""
    owned, ranks, points, i = set(), [], 0, 0
    for rank in range(1, 6):
        points += POINTS_BY_RANK[rank]
        while i < len(order) and points:
            need, prerequisite = SCIENCE_RULES[order[i]]
            if rank < need or (prerequisite and prerequisite not in owned):
                break
            owned.add(order[i]); ranks.append(rank); points -= 1; i += 1
    return ranks + [None]*(len(order)-len(ranks))


def purchases(metrics_row, names, sides=rc.CHINA_SIDES):
    """{player index: [(seconds, science name)]} for the row's players of these sides; unknown IDs counted apart."""
    from harvest_china_replays import parse_replay
    data = (rc.ROOT/metrics_row['path']).read_bytes()
    header = parse_replay(data)
    china = {p['player_index'] for p in metrics_row['players'] if p['faction'] in sides}
    bought, unknown = {p: [] for p in china}, collections.Counter()
    for frame, name, index, args in rc.messages(data, header['commands_offset'], names):
        if name != 'MSG_PURCHASE_SCIENCE' or index not in china:
            continue
        science = SCIENCE_IDS.get(args[0])
        if science is None:
            unknown[args[0]] += 1
        elif science not in {s for _, s in bought[index]}:
            bought[index].append((frame/metrics_row['rate'], science))
    return bought, unknown


def prefix_support(sequences):
    support = collections.Counter()
    for seq in sequences:
        for d in range(1, len(seq)+1):
            support[tuple(seq[:d])] += 1
    return support


def set_next(sequences):
    """frozenset of the first k purchases -> Counter of purchase k+1 (order within the set ignored)."""
    table = collections.defaultdict(collections.Counter)
    for seq in sequences:
        for k in range(len(seq)):
            table[frozenset(seq[:k])][seq[k]] += 1
    return table


def orders(sequences, pools, depth, min_support, tail_support, top=3):
    """The `top` most supported orders, each completed to the end of the science tree where data allows.

    Heads: the most supported prefixes at `depth`; if fewer than `top` reach min_support there,
    shorter prefixes not already covered fill in. Each step after the head is taken from, in turn:
    'exact' (this matchup's players with this exact order so far, >= min_support), 'matchup', 'side'
    or 'all' (players owning the same set, any order; matchup >= min_support, pools >= tail_support).
    """
    support = prefix_support(sequences)
    heads = []
    for d in range(depth, 0, -1):
        for p, n in support.most_common():
            if len(heads) < top and len(p) == d and n >= min_support and not any(h[:d] == p for h in heads):
                heads.append(p)
    tables = [('matchup', set_next(sequences), min_support)] + [(name, set_next(seqs), tail_support) for name, seqs in pools]
    result = []
    for head in heads:
        order, steps = list(head), [{'science': s, 'source': 'exact', 'support': support[tuple(head[:i+1])]}
                                    for i, s in enumerate(head)]
        while True:
            nxt = [(n, p[-1]) for p, n in support.items() if len(p) == len(order)+1 and list(p[:-1]) == order]
            if nxt and max(nxt)[0] >= min_support:
                n, science = max(nxt); source = 'exact'
            else:
                for source, table, floor in tables:
                    counts = table.get(frozenset(order), collections.Counter())
                    counts = [(c, s) for s, c in counts.items() if s not in order]
                    if counts and max(counts)[0] >= floor:
                        n, science = max(counts)
                        break
                else:
                    break
            order.append(science)
            steps.append({'science': science, 'source': source, 'support': n})
        for step, rank in zip(steps, schedule(order)):
            step['bought_at_rank'] = rank
        result.append({'order': order, 'steps': steps})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', choices=sorted(BASE_SIDES), default='China', help='Whose purchases (base faction)')
    parser.add_argument('--min-rating', type=float, default=1574,
                        help="The player's own rating (estimates count); 1574 = top 10%% of all replays")
    parser.add_argument('--depth', type=int, default=3, help='Prefix length the top orders are ranked at')
    parser.add_argument('--min-support', type=int, default=10, help='Players needed for a step from this matchup')
    parser.add_argument('--tail-support', type=int, default=5, help='Players needed for a step from a pooled side/all table')
    parser.add_argument('--output', required=True)
    parser.add_argument('--write-orders', help='Also write the live buyer file (#1 order per native opponent faction), '
                        'e.g. replay-runtime/science-orders.json')
    args = parser.parse_args()
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    from audit_replay_commands import message_names
    names = message_names()
    ratings = rc.player_ratings()
    dropped, _, _ = rc.selection_filter()
    # own general -> opponent faction -> purchase sequences
    by_matchup = collections.defaultdict(lambda: collections.defaultdict(list))
    unknown, players, minutes = collections.Counter(), collections.Counter(), []
    first_times = collections.defaultdict(list)
    for line in Path(rc.METRICS).open(encoding='utf-8'):
        row = json.loads(line)
        if 'error' in row or row['match_key'] in dropped or len(row['players']) != 2:
            continue
        own = {p['player_index']: (ratings.get(row['match_key'], {}).get(str(p['player_index'])) or {}).get('rating')
               for p in row['players'] if p['faction'] in BASE_SIDES[args.base]}
        if not any(r is not None and r >= args.min_rating for r in own.values()):
            continue
        bought, missing = purchases(row, names, BASE_SIDES[args.base])
        unknown.update(missing)
        for player in row['players']:
            index = player['player_index']
            if index not in bought or own[index] is None or own[index] < args.min_rating:
                continue
            opponent = next(p for p in row['players'] if p is not player)['faction']
            seq = [s for _, s in bought[index]]
            by_matchup[player['faction']][opponent].append(seq)
            for t, s in bought[index]:
                first_times[s].append(t)
            players[player['faction']] += 1
            minutes.append(max(row['frames'], row['last_command_frame'])/row['rate']/60)
    report = {'base': args.base, 'min_rating': args.min_rating, 'players': dict(players), 'unknown_ids': dict(unknown),
              'median_game_minutes': sorted(minutes)[len(minutes)//2] if minutes else None,
              'median_purchase_seconds': {s: round(sorted(t)[len(t)//2]) for s, t in sorted(first_times.items())},
              'generals': {}}
    side = lambda faction: faction.split()[0]
    for general, matchups in sorted(by_matchup.items(), key=lambda kv: -players[kv[0]]):
        by_side = collections.defaultdict(list)
        for opponent, seqs in matchups.items():
            by_side[side(opponent)] += seqs
        everyone = [s for seqs in matchups.values() for s in seqs]
        entry = {'players': players[general], 'matchups': {}}
        for opponent, seqs in sorted(matchups.items(), key=lambda kv: -len(kv[1])):
            if opponent == 'Random':
                continue  # opponent side never resolved
            lengths = collections.Counter(min(len(s), 6) for s in seqs)
            found = orders(seqs, [('side', by_side[side(opponent)]), ('all', everyone)],
                           args.depth, args.min_support, args.tail_support)
            if not found:
                continue  # too few players for even a first step: the general's default applies
            entry['matchups'][opponent] = {
                'players': len(seqs),
                'purchases_made': {('6+' if k == 6 else str(k)): v for k, v in sorted(lengths.items())},
                'first_purchase': collections.Counter(s[0] for s in seqs if s).most_common(5),
                'orders': found}
        # An opponent of unknown faction (random lobby pick) gets the #1 order of all this general's players pooled.
        entry['default'] = (orders(everyone, [], args.depth, args.min_support, args.tail_support, top=1)
                            or [{'order': [], 'steps': []}])[0]
        report['generals'][general] = entry
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.write_orders:
        from enemy_side import NATIVE
        live = {'schema': 2, 'kind': 'generals_science_orders', 'source': 'scripts/science_presets.py',
                'min_rating': args.min_rating, 'players': dict(players),
                'note': f'Fixed priority list per own {args.base} general and opponent faction; the buyer waits for the next '
                        'science, never skips (user sign-off 12 Nov 2026: #1 order per matchup; generals 3 Dec 2026)',
                'generals': {NATIVE[general]: {
                    'default': entry['default']['order'],
                    'orders': {NATIVE[name]: m['orders'][0]['order'] for name, m in entry['matchups'].items()}}
                    for general, entry in report['generals'].items()}}
        # One buyer file for every base faction: keep the other bases' generals (and their player counts).
        target = Path(args.write_orders)
        if target.exists():
            kept = json.loads(target.read_text(encoding='utf-8'))
            live['generals'] = {**{g: v for g, v in kept.get('generals', {}).items() if g not in live['generals']},
                                **live['generals']}
            live['players'] = {**kept.get('players', {}), **live['players']}
        target.write_text(json.dumps(live, indent=1)+chr(10), encoding='utf-8')
    Path(args.output).write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
