"""Production and control (user, 1 Jan 2027): four updates of RL made our China stop building Helixes instead of learning to use them. So
the original model decides everything except unit control, and RL learns to control what it makes.

Production is GROUPS: what is trained, built, upgraded and bought with a general's points, and what buildings are told about it (management).
Unit control is the rest: moving, attacking, guarding, stopping, loading and evacuating, gathering, repairing, capturing, and every ability,
general's powers, superweapons and battle plans included: buying them is production, using them is not.

Here: which orders those are, and a live mix of two models (inference_server.remote_policy's `production`). In training, train_events.RowWeights:
"merge" teaches one model to play as that mix; production_weight and ppo_control_only then keep RL to unit control."""
from __future__ import annotations

import numpy as np

from event_policy import EARLIER
from generals_policy import KINDS, SAMPLING_TEMPERATURE
from nn_numpy import Tensor

# The kinds of order of each group, and single buttons by name.
GROUPS = {'units': ('train',), 'buildings': ('build',), 'upgrades': ('upgrade',), 'sciences': ('science',),
          'management': ('sell', 'cancel_production', 'cancel_construction', 'resume_construction', 'rally', 'Command_Overcharge')}


def production_groups(policy, names=tuple(GROUPS)):
    """Per order of the policy's vocabulary: 1, 2, ... for the groups in `names`, 0 for unit control and groups left out."""
    if unknown := set(names)-set(GROUPS):
        raise ValueError(f'No production groups {sorted(unknown)}: {", ".join(GROUPS)}')
    numbers = {order: number for number, name in enumerate(names, 1) for order in GROUPS[name]}
    button = lambda kind, which: policy.config['commands'][which] if kind == 'ability' else None
    return np.asarray([numbers.get(KINDS[kind], numbers.get(button(KINDS[kind], which), 0)) for kind, which in policy.actions], dtype=np.int64)


def comparable(config, other):
    """Whether two models differ only in what they know of earlier moments: the same orders, and the same inputs for the rest."""
    plain = lambda c: {name: value for name, value in c.items() if name not in EARLIER}
    return plain(config) == plain(other)


def mix_orders(production, control, legal, produces):
    """Order logits for live play, drawn at SAMPLING_TEMPERATURE: every production order as likely as `production` has it, the others
    sharing what is left as `control` does. Both capped logits over the same legal orders; produces: which are production."""
    def log_odds(logits):
        odds = np.where(legal, logits/SAMPLING_TEMPERATURE, -np.inf)
        return odds-np.logaddexp.reduce(odds)
    made, rest = legal & produces, legal & ~produces
    first, second, mixed = log_odds(production), log_odds(control), np.full(len(legal), -1e9)
    mixed[made] = first[made]
    if rest.any():
        mixed[rest] = second[rest]-np.logaddexp.reduce(second[rest])+np.logaddexp.reduce(first[rest])
    return Tensor(mixed*SAMPLING_TEMPERATURE)
