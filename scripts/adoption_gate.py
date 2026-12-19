"""Adoption gate (18 Dec 2026): is a candidate checkpoint clearly better than the best?

Metric: the balanced win rate (mean over the AI's generals of win/decided; hunted counts as lost, time limits are
left out), the milestone's measure. The candidate's games and the best's pooled games are compared general by general;
the difference's standard error comes from the per-general binomial variances. Adopt when P(candidate > best) >= 0.9
(one-sided normal), reset the chain when P(candidate < best) >= 0.9.

    py -B scripts/adoption_gate.py RUN --best c74 c79 --candidate c82
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def per_general(run, collections):
    by = defaultdict(Counter)
    for name in collections:
        for result in json.loads((run/name/'results.json').read_text(encoding='utf-8')):
            by[result['game']['faction'][7:]][result['verdict']] += 1
    return by


def balanced(by, generals):
    rates, variance = [], 0.0
    for general in generals:
        counts = by[general]
        decided = counts['win']+counts['loss']+counts['hunted']
        # Laplace-smoothed rate so a general with few games has a finite, wide variance.
        p = (counts['win']+1)/(decided+2)
        rates.append(p)
        variance += p*(1-p)/(decided+2)
    return sum(rates)/len(rates), math.sqrt(variance)/len(generals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--best', nargs='+', required=True)
    parser.add_argument('--candidate', nargs='+', required=True)
    args = parser.parse_args()
    best, candidate = per_general(args.run, args.best), per_general(args.run, args.candidate)
    generals = sorted(set(best) | set(candidate))
    b, b_se = balanced(best, generals)
    c, c_se = balanced(candidate, generals)
    se = math.hypot(b_se, c_se)
    z = (c-b)/se
    p_better = 0.5*(1+math.erf(z/math.sqrt(2)))
    verdict = 'adopt' if p_better >= 0.9 else 'reset' if p_better <= 0.1 else 'continue'
    print(json.dumps(dict(best=args.best, candidate=args.candidate,
                          best_games=sum(sum(v.values()) for v in best.values()),
                          candidate_games=sum(sum(v.values()) for v in candidate.values()),
                          best_balanced=round(b, 4), candidate_balanced=round(c, 4), difference=round(c-b, 4),
                          se=round(se, 4), p_better=round(p_better, 3), verdict=verdict)))


if __name__ == '__main__':
    main()
