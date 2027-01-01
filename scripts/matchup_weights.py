"""How often each of the 144 matchups is played (user, 1 Jan 2027): more where the result is open, so where the side that learns
still loses, and fewer where it nearly always wins. A matchup alone has ~30 games a generation (+-9 points, mostly noise), so its
odds are smoothed: side against side, then army, then a little of the matchup itself, newer generations counting more.

    matchup_weights.py OUT.json RESULTS.json[:AGE] ... [--gap GAIN] [--both] [--human FILE]
        RESULTS: self-play results.json files, AGE generations old (each halves its say).
        --gap: how much better the learning model is than this opponent, as its win rate in an even game (0.5: itself).
        --both: self-play, where both sides learn.
        --human: matchups of strong players ({'1500': {'USA v GLA': [games, wins, losses]}}, Strata's page): more of the
        matchups where we do worse than they do, so none are spent on closing a gap the game itself has.
    matchup_weights.py even RESULTS.json   the win rate as if every matchup had been played equally often"""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

LOW, HIGH = .5, 2.
PEOPLE = {'USA': 'America', 'China': 'China', 'GLA': 'GLA', 'USA Super Weapon': 'AmericaSuperWeaponGeneral',
          'USA Laser': 'AmericaLaserGeneral', 'USA Airforce': 'AmericaAirForceGeneral', 'China Tank': 'ChinaTankGeneral',
          'China Infantry': 'ChinaInfantryGeneral', 'China Nuke': 'ChinaNukeGeneral', 'GLA Toxin': 'GLAToxinGeneral',
          'GLA Demo': 'GLADemolitionGeneral', 'GLA Stealth': 'GLAStealthGeneral'}


def side(army):
    return 'USA' if 'America' in army else 'China' if 'China' in army else 'GLA'


def decided(path):
    for r in json.loads(Path(path).read_text(encoding='utf-8')):
        if r['outcome'] in ('win', 'loss'):
            yield r['game']['own'], r['game']['faction'], r['outcome'] == 'win'


def matchup_odds(games, armies):
    """{(a, b): log-odds that a beats b, both played by the same model} from (a, b, a won, weight): a ridge logistic fit that
    pulls an army towards its side and a matchup towards its two armies."""
    index, penalty, entries, kept = {}, [], [], []

    def column(key, strength):
        if key not in index:
            index[key] = len(penalty)
            penalty.append(strength)
        return index[key]

    def terms(a, b):
        out = [(column(('army', a), 2.), 1), (column(('army', b), 2.), -1)]
        if side(a) != side(b):
            out.append((column(('side', *sorted((side(a), side(b)))), 1e-2), 1 if side(a) < side(b) else -1))
        out.append((column(('pair', *sorted((a, b))), 8.), 1 if a < b else -1))
        return out
    for a, b, won, weight in games:
        if a != b:
            kept.append((won, weight))
            entries.append(terms(a, b))
    wanted = {(a, b): terms(a, b) for a in armies for b in armies if a != b}
    x = np.zeros((len(kept), len(penalty)))
    for row, found in enumerate(entries):
        for j, v in found:
            x[row, j] += v
    y, w, penalty = np.array([k[0] for k in kept], float), np.array([k[1] for k in kept], float), np.array(penalty)
    theta = np.zeros(len(penalty))
    for _ in range(30):
        p = 1/(1+np.exp(-x @ theta))
        step = np.linalg.solve(x.T @ (x*(w*p*(1-p))[:, None])+np.diag(penalty), x.T @ (w*(y-p))-penalty*theta)
        theta += step
        if abs(step).max() < 1e-8:
            break
    return {(a, b): sum(theta[j]*v for j, v in wanted[a, b]) if a != b else 0. for a in armies for b in armies}


def human_odds(rows):
    """{(a, b): log-odds that a beats b} between strong players, both ways round; mirrors 0."""
    out = {('Faction'+a, 'Faction'+a): 0. for a in PEOPLE.values()}
    for pair, (_, won, lost) in rows.items():
        a, b = ('Faction'+PEOPLE[name] for name in pair.split(' v '))
        if a != b:
            out[a, b] = math.log((won+1)/(lost+1))
            out[b, a] = -out[a, b]
    return out


def weights(odds, gap=.5, both=False, human=None):
    """{(own, foe): weight}, mean 1, LOW to HIGH. What a game teaches goes with p(1-p), largest at an even game. One side
    learning: squared, which leans further towards the matchups it loses; with human odds instead times
    sqrt(their odds / ours), which leans to the matchups it plays worse than people do. Both learning: mirrors count half."""
    lead = math.log(gap/(1-gap))
    raw = {}
    for (a, b), z in odds.items():
        p = 1/(1+math.exp(-z-lead))
        raw[a, b] = 4*p*(1-p)*(.5 if both and a == b else 1)
        if not both:
            raw[a, b] *= 4*p*(1-p) if human is None else math.exp((human[a, b]-z)/2)
    low, high = 1e-3, 1e3
    for _ in range(60):  # the scale at which the clipped weights average 1
        scale = math.sqrt(low*high)
        mean = sum(min(HIGH, max(LOW, scale*v)) for v in raw.values())/len(raw)
        low, high = (scale, high) if mean < 1 else (low, scale)
    return {k: min(HIGH, max(LOW, scale*v)) for k, v in raw.items()}


def even_rate(results):
    """(win rate, its error) with every matchup counting the same however often it was played."""
    found = collections.defaultdict(list)
    for a, b, won in results:
        found[a, b].append(won)
    total = sum(map(sum, found.values()))/sum(map(len, found.values()))
    spread = total*(1-total)
    return (sum(sum(v)/len(v) for v in found.values())/len(found),
            math.sqrt(sum(spread/len(v) for v in found.values()))/len(found))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out')
    parser.add_argument('results', nargs='+')
    parser.add_argument('--gap', type=float, default=.5)
    parser.add_argument('--both', action='store_true')
    parser.add_argument('--human', metavar='JSON')
    parser.add_argument('--human-rating', default='1500')
    args = parser.parse_args()
    if args.out == 'even':
        rate, error = even_rate(r for path in args.results for r in decided(path))
        print(f'{100*rate:.1f}% +-{100*error:.1f} as if every matchup were played equally often')
        return
    from play_vs_hard_ai import FACTIONS
    games = []
    for item in args.results:
        path, _, age = item.rpartition(':') if item.rpartition(':')[2].isdigit() else (item, '', '0')
        games += [(a, b, won, .5**int(age)) for a, b, won in decided(path)]
    human = human_odds(json.loads(Path(args.human).read_text(encoding='utf-8'))[args.human_rating]) if args.human else None
    found = weights(matchup_odds(games, FACTIONS), args.gap, args.both, human)
    Path(args.out).write_text(json.dumps({f'{a} v {b}': round(w, 4) for (a, b), w in found.items()}, indent=1)+'\n', encoding='utf-8')
    groups = collections.defaultdict(list)
    for (a, b), w in found.items():
        groups[side(a), side(b)].append(w)
    for pair, w in sorted(found.items(), key=lambda item: -item[1])[:6]+sorted(found.items(), key=lambda item: item[1])[:3]:
        print(f'  {pair[0][7:]} v {pair[1][7:]}: {w:.2f}')
    print('ours v theirs:', '  '.join(f'{a} v {b} {sum(v)/len(v):.2f}' for (a, b), v in sorted(groups.items())))


if __name__ == '__main__':
    main()
