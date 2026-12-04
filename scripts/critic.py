"""The full-state critic (notes/model.md, "Critic"; designed 4 Dec 2026): P(the acting player wins | this state).

AlphaStar's route (user, 4 Dec 2026): the critic reads both players' observations. Ours goes through the policy's
encoder once and is shared (the critic reads it detached, without the encoder's scalar branch, where ratings and APM
enter); the enemy's own observation (the exporter's -trainingPrivileged block, generals_policy.Encoder.opponent: its
objects in full, its player block, what it sees now) goes through the same encoder, frozen (no gradient), for the
critic only. No critic gradient reaches a policy weight; the policy's losses are the same with the critic on or off.

Config `critic` (model-only) = {'heads': [...], 'width': trunk width, 'blocks': trunk blocks}. Heads, each an
independent critic of the same shape: 'weighted' (each episode counts once), 'unweighted' (every row counts once),
'fogged' (as 'weighted', without the enemy's observation: the control that shows what it adds). Each critic has two
outputs: the win logit and log(1 + seconds to the game's end), so the warm start converts to any RL discount.

Pieces: labels (winners: the ladder listing and match_outcomes.py's replay rules per match; event_dataset adds the
engine's decided outcome from the shard), CPU preparation (plan), parameters, the torch forward, and metrics.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LISTING = ROOT/'replays/catalog/match-results.jsonl'
RULES = ROOT/'replays/catalog/match-outcomes.jsonl'
HEADS = ('weighted', 'unweighted', 'fogged')
# The remaining-time output's loss weight (Huber on log(1 + seconds left), delta 1) next to the win log-loss; its start
# bias, log(1 + 300 s).
REMAINING_WEIGHT, REMAINING_START = .25, math.log1p(300)
# Default trunk (model-only config 'width', 'blocks'; sized for RL, user 4 Dec), scalar and spatial widths.
WIDTH, BLOCKS, EXPANSION, SCALAR, SPATIAL = 1024, 4, 2, 256, 64
# Metrics: game-minute bands (as the hand-metric baseline, results.md 2 Dec), rating-gap bands, histogram bins.
MINUTE_BANDS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, None))
GAP_BANDS = (100, 300)
BINS = 50


def enabled(config):
    return bool(config.get('critic'))


def heads(config):
    names = tuple(config['critic'].get('heads', HEADS)) if enabled(config) else ()
    if any(name not in HEADS for name in names) or len(set(names)) != len(names):
        raise ValueError('Critic heads are some of weighted, unweighted and fogged')
    return names


# Labels -------------------------------------------------------------------------------------------------------

def winners(keys=None):
    """match key -> {'listing': winner's player index or None, 'rule': winner's player index or None}.

    The listing's slots map to player indices through match_outcomes.py's rows (from the cleaning metrics)."""
    rules = {}
    with RULES.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if keys is None or row['match_key'] in keys:
                rules[row['match_key']] = row
    result = {key: {'listing': None, 'rule': row.get('winner_player_index')} for key, row in rules.items()}
    with LISTING.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            rule = rules.get(row['match_key'])
            if rule is None:
                continue
            won = [p['slot'] for p in row['players'] if p.get('result') == 'won']
            lost = [p['slot'] for p in row['players'] if p.get('result') == 'lost']
            index = {p['slot']: p['player_index'] for p in rule['players']}
            if len(won) == 1 and len(lost) == 1 and won[0] in index:
                result[row['match_key']]['listing'] = index[won[0]]
    return result


def label(outcome, engine_won, player):
    """True/False/None for this player: the listing, else the engine's decided outcome, else the replay rule."""
    outcome = outcome or {}
    if outcome.get('listing') is not None:
        return outcome['listing'] == player
    if engine_won is not None:
        return bool(engine_won)
    if outcome.get('rule') is not None:
        return outcome['rule'] == player
    return None


# CPU preparation -----------------------------------------------------------------------------------------------

def plan(spec, plan_, rows):
    """Add the critic's labels and, for its labelled rows, the enemy's observation staged as an observation is
    (training_preparation.encode_values, 'opponent:' names) to plan_['values']."""
    from generals_policy import KINDS, OPPONENT_FIELDS
    from training_preparation import encode_values
    labelled = [i for i, row in enumerate(rows) if row.get('won') is not None]
    won = np.asarray([float(rows[i]['won']) for i in labelled], dtype=np.float32)
    weight = np.asarray([rows[i]['critic_weight'] for i in labelled], dtype=np.float32)
    remaining = np.asarray([remaining_label(rows[i]) for i in labelled], dtype=np.float32)
    plan_['values'].update(critic_rows=(np.asarray(labelled, dtype=np.int64), 'int64'), critic_won=(won, 'float'),
                           critic_weight=(weight, 'float'), critic_remaining=(remaining, 'float'))
    if not labelled:
        return
    views = []
    for i in labelled:
        encoded = rows[i]['encoded']
        if 'opponent_numeric' not in encoded:
            raise ValueError("The critic needs shards with the enemy's observation (v14 export or later)")
        view = {name: encoded['opponent_'+name] for name in OPPONENT_FIELDS}
        view.update(map_static=encoded['map_static'], entity_count=int(encoded['opponent_entity_count'][0]),
                    # Its player is the enemy; its enemy is us. The policy-only parts of its scalar inputs (legal
                    # verbs, ratings, APM) stay neutral: the critic reads the encoder without its scalar branch.
                    enemy_identity=encoded['player_identity'],
                    _training_legality={'key': spec.legality_key, 'verb': np.zeros(len(KINDS)),
                                        'owners': encoded['opponent_owners'], 'visible': encoded['opponent_visible']})
        views.append(view)
    values, _ = encode_values(spec, views)
    plan_['values'].update({'opponent:'+name: value for name, value in values.items()})


def remaining_label(row):
    """log(1 + seconds from this row to the game's last frame); frames are canonical 60 Hz."""
    return math.log1p(max(row['end_frame']-(row['frame'] or 0), 0)/60)


# Parameters ----------------------------------------------------------------------------------------------------

def sizes(config):
    settings = config['critic']
    return settings.get('width', WIDTH), settings.get('blocks', BLOCKS)


def own_widths(config, W):
    """(rating-free encoder features, scalar inputs) per side. The encoder's core input is [scalar branch | pooled
    groups | map embedding]; ratings and APM enter only the scalar branch, so the critic takes the rest, and of the
    scalar inputs only the game state: scalars, player flags and both sides' faction identities."""
    from generals_policy import GROUPS, SCALAR_FEATURES, scalar_input_slices
    inner = W['heads']*W['head_width']
    flags = scalar_input_slices(config)['player_flags']
    return (len(GROUPS)*W['pool_queries']*inner+W['map_embedding'],
            SCALAR_FEATURES+(flags.stop-flags.start)+2*config['embedding'])


def add_parameters(policy, config, W, seed):
    """critic_<head>_* weights on their own random stream (the policy's initialisation is the same without them)."""
    from generals_policy import Tensor
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    width, blocks = sizes(config)

    def w(name, shape, gain=1.):
        policy.parameters[name] = Tensor(rng.normal(0, gain/math.sqrt(shape[0]), shape), requires_grad=True)
        policy.decayed.add(name)

    def b(name, count, value=0.):
        policy.parameters[name] = Tensor(np.full(count, value), requires_grad=True)

    def conv(name, outputs, inputs, size):
        policy.parameters[name] = Tensor(rng.normal(0, math.sqrt(2/(inputs*size*size)), (outputs, inputs, size, size)),
                                         requires_grad=True)
        policy.decayed.add(name)
        b(name+'_b', outputs)

    features, scalars = own_widths(config, W)
    trunk_in = 2*features+2*SCALAR+2*SPATIAL
    for head in heads(config):
        p = f'critic_{head}_'
        for side in ('own', 'enemy'):
            b(p+side+'_norm_g', features, 1.); b(p+side+'_norm_b', features)
            w(p+side+'_scalar_w', (scalars, SCALAR), math.sqrt(2)); b(p+side+'_scalar_b', SCALAR)
        conv(p+'spatial0', SPATIAL, 2*W['map_out'], 3); conv(p+'spatial1', SPATIAL, SPATIAL, 3)
        w(p+'trunk_w', (trunk_in, width), math.sqrt(2)); b(p+'trunk_b', width)
        for k in range(blocks):
            b(p+f'trunk{k}_norm_g', width, 1.); b(p+f'trunk{k}_norm_b', width)
            w(p+f'trunk{k}_a', (width, EXPANSION*width), math.sqrt(2)); b(p+f'trunk{k}_a_b', EXPANSION*width)
            w(p+f'trunk{k}_b', (EXPANSION*width, width), .1/math.sqrt(blocks)); b(p+f'trunk{k}_b_b', width)
        b(p+'out_norm_g', width, 1.); b(p+'out_norm_b', width)
        w(p+'out_w', (width, 1), .1); b(p+'out_b', 1)
        w(p+'remaining_w', (width, 1), .1); b(p+'remaining_b', 1, REMAINING_START)


# Network (torch) -----------------------------------------------------------------------------------------------

SIDE_INPUTS = ('scalars', 'player_flags', 'identities', 'enemy_identities')


def side_features(model, encoded, inputs):
    """(rating-free encoder features, game-state scalar inputs, 16x16 map) of one side, detached, in fp32."""
    import torch
    p = model.weights
    identity = lambda ids: (p['base_faction_embedding'][ids[:, 0]]+p['general_embedding'][ids[:, 1]]).detach().float()
    features = encoded['core_input'].detach().float()[:, model.widths['scalar_out']:]
    scalars = torch.cat([inputs['scalars'].float(), inputs['player_flags'].float(), identity(inputs['identities']),
                         identity(inputs['enemy_identities'])], dim=1)
    return features, scalars, encoded['map'].detach().float()[:, :model.widths['map_out']]


def opponent_encoding(model, staged):
    """The policy encoder over the enemy's observations (staged 'opponent:' values), frozen: no gradient."""
    import torch
    inputs = {name[len('opponent:'):]: value for name, value in staged.items() if name.startswith('opponent:')}
    with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
        return model.encode_inputs(inputs), inputs


def logits(model, head, own, enemy):
    """One critic's (win logits (rows,), predicted log(1 + seconds left) (rows,)). own / enemy: side_features of the
    two players' observations for the same rows. 'fogged' sees no enemy observation (zeros)."""
    import torch
    from torch.nn import functional as F
    p, pre = model.weights, f'critic_{head}_'
    norm = lambda x, name: F.layer_norm(x, (x.shape[-1],), p[name+'_g'], p[name+'_b'], eps=1e-5)
    if head == 'fogged':
        enemy = tuple(torch.zeros_like(value) for value in enemy)
    with torch.autocast(model.device.type, enabled=False):
        parts, maps = [], []
        for side, (features, scalars, image) in (('own', own), ('enemy', enemy)):
            parts += [norm(features, pre+side+'_norm'), F.relu(scalars @ p[pre+side+'_scalar_w']+p[pre+side+'_scalar_b'])]
            maps.append(image)
        y = F.relu(F.conv2d(torch.cat(maps, dim=1), p[pre+'spatial0'], p[pre+'spatial0_b'], padding=1))
        y = F.relu(F.conv2d(y, p[pre+'spatial1'], p[pre+'spatial1_b'], padding=1))
        h = F.relu(torch.cat(parts+[y.mean(dim=(2, 3)), y.amax(dim=(2, 3))], dim=1) @ p[pre+'trunk_w']+p[pre+'trunk_b'])
        for k in range(sizes(model.config)[1]):
            name = pre+f'trunk{k}'
            h = h+F.relu(norm(h, name+'_norm') @ p[name+'_a']+p[name+'_a_b']) @ p[name+'_b']+p[name+'_b_b']
        h = norm(h, pre+'out_norm')
        return (h @ p[pre+'out_w']+p[pre+'out_b'])[:, 0], (h @ p[pre+'remaining_w']+p[pre+'remaining_b'])[:, 0]


def losses(model, encoded, policy_inputs, staged, norms):
    """(summed critic loss for backward, {head: (win probabilities, predicted log(1 + seconds left)) of the labelled
    rows}) for one microbatch. encoded: the policy encoder's outputs for the microbatch (core_input, map);
    policy_inputs: its staged inputs; staged: the critic's plan values.

    Each head's loss: sum over its labelled rows of weight x (log-loss + REMAINING_WEIGHT x Huber(remaining)) /
    norms[head] (the update's total weight for 'weighted' and 'fogged', its labelled row count for 'unweighted')."""
    import torch
    from torch.nn import functional as F
    rows = staged['critic_rows']
    if not rows.numel():
        return None, {}
    own = side_features(model, {name: encoded[name][rows] for name in ('core_input', 'map')},
                        {name: policy_inputs[name][rows] for name in SIDE_INPUTS})
    opponent, inputs = opponent_encoding(model, staged)
    enemy = side_features(model, opponent, inputs)
    total, probabilities = None, {}
    for head in heads(model.config):
        z, remaining = logits(model, head, own, enemy)
        loss = (F.binary_cross_entropy_with_logits(z, staged['critic_won'], reduction='none')
                + REMAINING_WEIGHT*F.huber_loss(remaining, staged['critic_remaining'], reduction='none', delta=1.))
        weight = torch.ones_like(loss) if head == 'unweighted' else staged['critic_weight']
        term = (loss*weight).sum()/norms[head]
        total = term if total is None else total+term
        probabilities[head] = (torch.sigmoid(z).detach(), remaining.detach())
    return total, probabilities


def norms(parts):
    """The update's normalisers per head: total weight of its labelled rows ('weighted', 'fogged'), their count
    ('unweighted'); at least a tiny positive number."""
    weight = sum(float(part['plan']['values']['critic_weight'][0].sum()) for part in parts)
    count = sum(len(part['plan']['values']['critic_rows'][0]) for part in parts)
    return {'weighted': max(weight, 1e-12), 'fogged': max(weight, 1e-12), 'unweighted': max(count, 1)}


# Metrics -------------------------------------------------------------------------------------------------------

def matchup(config, identities, own):
    """'mirror', 'vs USA', 'vs GLA' or None, from the match's two (base faction, general) identities and this row's."""
    names = config['identity_hierarchy']['base_factions']
    if len(identities) != 2 or own not in identities:
        return None
    enemy = identities[1] if own == identities[0] else identities[0]
    base = names[enemy[0]]
    return 'mirror' if base == 'China' else 'vs '+base


def minute_band(minutes):
    for low, high in MINUTE_BANDS:
        if high is None or minutes < high:
            return f'{low:02d}-{high:02d}' if high is not None else f'{low:02d}+'


def gap_band(gap):
    if gap is None:
        return 'unknown'
    gap = abs(gap)
    low = 0
    for high in GAP_BANDS:
        if gap < high:
            return f'{low}-{high}'
        low = high
    return f'{low}+'


def count(totals, rows, labelled, probabilities):
    """Add one microbatch's critic statistics to totals: per head, per minute, rating-gap and matchup band and 'all',
    row-weighted and game-weighted log-loss/Brier sums, a BINS-bin histogram per label (AUC, calibration) and the
    remaining-time error (log and seconds)."""
    if not len(labelled):
        return
    chosen = [rows[i] for i in labelled]
    won = np.asarray([float(row['won']) for row in chosen])
    weight = np.asarray([row['critic_weight'] for row in chosen], dtype=float)
    bands = [np.asarray(['all']*len(chosen)),
             np.asarray(['minute:'+minute_band((row['frame'] or 0)/3600) for row in chosen]),
             np.asarray(['gap:'+gap_band(row.get('rating_gap')) for row in chosen]),
             np.asarray(['matchup:'+(row.get('matchup') or 'unknown') for row in chosen])]
    target = np.asarray([remaining_label(row) for row in chosen])
    for head, (values, remaining) in probabilities.items():
        prob = np.clip(values.cpu().numpy().astype(np.float64), 1e-7, 1-1e-7)
        guess = remaining.cpu().numpy().astype(np.float64)
        log_error, seconds_error = np.abs(guess-target), np.abs(np.expm1(np.clip(guess, 0, 12))-np.expm1(target))
        loss = -(won*np.log(prob)+(1-won)*np.log(1-prob))
        brier = (prob-won)**2
        bins = np.minimum((prob*BINS).astype(np.int64), BINS-1)
        for names in bands:
            for band in np.unique(names):
                m = names == band
                key = f'critic:{head}:{band}:'
                totals[key+'rows'] += int(m.sum())
                totals[key+'loss_sum'] += float(loss[m].sum())
                totals[key+'brier_sum'] += float(brier[m].sum())
                totals[key+'weight'] += float(weight[m].sum())
                totals[key+'weighted_loss_sum'] += float((weight[m]*loss[m]).sum())
                totals[key+'remaining_log_error_sum'] += float(log_error[m].sum())
                totals[key+'remaining_seconds_error_sum'] += float(seconds_error[m].sum())
                for label_ in (0, 1):
                    hits = np.bincount(bins[m & (won == label_)], minlength=BINS)
                    for b in np.flatnonzero(hits):
                        totals[key+f'bin{b}:{label_}'] += int(hits[b])
                sums = np.bincount(bins[m], weights=prob[m], minlength=BINS)
                for b in np.flatnonzero(sums):
                    totals[key+f'bin{b}:prob_sum'] += float(sums[b])


def summary(counts):
    """{head: {band: log-loss, game-weighted log-loss, Brier, AUC, ECE, rows}} from count()'s totals."""
    result = {}
    keys = {tuple(k.split(':')[1:-1]) for k in counts if k.startswith('critic:') and k.endswith(':rows')}
    for head, *band in sorted(keys):
        band = ':'.join(band)
        key = f'critic:{head}:{band}:'
        rows = counts[key+'rows']
        if not rows:
            continue
        positives = np.asarray([counts[key+f'bin{b}:1'] for b in range(BINS)], dtype=float)
        negatives = np.asarray([counts[key+f'bin{b}:0'] for b in range(BINS)], dtype=float)
        # AUC from the histogram: a positive beats every negative in a lower bin and ties half within its own.
        below = np.concatenate([[0.], np.cumsum(negatives)[:-1]])
        pairs = positives.sum()*negatives.sum()
        auc = float((positives*(below+negatives/2)).sum()/pairs) if pairs else None
        # Expected calibration error: |mean prediction - win share| per bin, weighted by rows.
        total = positives+negatives
        ece = float(sum(abs(counts[key+f'bin{b}:prob_sum']-positives[b]) for b in range(BINS) if total[b])/rows)
        result.setdefault(head, {})[band] = {
            'rows': rows, 'log_loss': counts[key+'loss_sum']/rows,
            'game_weighted_log_loss': counts[key+'weighted_loss_sum']/max(counts[key+'weight'], 1e-12),
            'brier': counts[key+'brier_sum']/rows, 'auc': auc, 'ece': ece, 'win_share': positives.sum()/rows,
            'remaining_mae_log': counts[key+'remaining_log_error_sum']/rows,
            'remaining_mae_seconds': counts[key+'remaining_seconds_error_sum']/rows}
    return result
