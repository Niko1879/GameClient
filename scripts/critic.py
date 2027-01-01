"""The win/loss critic (notes/README.md, "Critic export"; user decisions 7 Dec 2026): a separate model, the policy's
encoder and core copied whole, reading both players' own observations at the same moment and predicting who wins.

- Input: our observation and the opponent's, each encoded in its own player's canonical frame by the policy encoder
  with vocabularies widened to every faction (critic_config: sciences and command buttons appended after China's, so
  every copied weight keeps its meaning; new rows start at zero). Both pass through the same copied trunk
  (TorchPolicyV3.encode_inputs, then the memory-free core) to one core vector each.
- Head: logit = g(us, them) - g(them, us), so P(we win) + P(they win) = 1 by construction (one prediction per
  snapshot, whichever side asks); g is a small MLP with dropout.
- A second head of the same form (29 Dec 2026) predicts the time-discounted result: win 1, loss -1, shrunk per minute
  still to play at each rate of DECAYS (one output a rate), so a win counts for more the sooner it comes and a loss for less the longer it is held off.
  Both are trained together; which one RL uses is RL's choice, and the win chance stays what it was.
- Optional (critic_train --tallies): each side's army, losses and earnings in dollars (critic_tallies.py), added to its core
  vector like who plays it.
- No ratings and no APM in the input (UNRATED, unknown pace): the critic judges the board, not the ladder, and
  against the skirmish AI neither exists.

Data: .cache/critic-export/games/<sha>.jsonl.gz (critic_export.py) and labels.jsonl (critic_labels.py).
Training: critic_train.py.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import re

import numpy as np

from generals_identity import PLAYER_FACTIONS
from generals_policy import UNRATED, apm_inputs, scalar_input_slices

COMMAND_EMBEDDINGS = ('entity_command_ready_embedding', 'entity_command_charging_embedding',
                      'entity_command_progress_embedding')
HEAD_HIDDEN, HEAD_DROPOUT = 512, 0.1
DECAYS = (.005, .01, .02, .04)  # Per minute (29 Dec 2026): RL picks one; at .02 a win 10 minutes later costs ~9 points.
_SAMPLE = re.compile(r'"record":"sample","frame":(\d+),"player_index":(\d+)')


# Who plays a side: 0 not told, 1 the newest model, 2 the one before, 3 older ones, 4 the script AI (critic_crossfit.players_of).
WHO = 5


# What a policy knows of earlier moments (own_state.py, policy_memory.py) and its weights' prefix: the critic judges single moments without.
EARLIER = {'own_state': 'own_', 'memory': 'memory_'}


def critic_config(config):
    """The policy config with sciences and commands widened to every faction, appended after China's own."""
    sciences = sorted({name for faction in PLAYER_FACTIONS for name in config['promotions'].get(faction, ())}
                      - set(config['sciences']))
    offered = set()
    for names in list(config['command_menus'].values())+list(config['command_shortcuts'].values()):
        offered.update(names)
    commands = sorted(offered-set(config['commands']))
    widened = copy.deepcopy(config)
    widened['sciences'] = list(config['sciences'])+sciences
    widened['commands'] = list(config['commands'])+commands
    for name in EARLIER:
        widened.pop(name, None)
    return widened


def widen_parameters(parameters, config, widened):
    """{name: array} for the widened vocabularies: player-flag rows of scalar_in_w re-placed (owned and purchasable
    sciences each gain rows after China's), command embedding rows appended; new rows are zero."""
    result = dict(parameters)
    upgrades, old, new = len(config['upgrades']), len(config['sciences']), len(widened['sciences'])
    start = scalar_input_slices(config)['player_flags'].start
    w = parameters['scalar_in_w']
    gap = np.zeros((new-old, w.shape[1]), dtype=w.dtype)
    owned_end = start+upgrades+old
    result['scalar_in_w'] = np.concatenate([w[:owned_end], gap, w[owned_end:owned_end+old], gap, w[owned_end+old:]])
    if len(result['scalar_in_w']) != scalar_input_slices(widened)['available_actions'].stop:
        raise ValueError('Widened scalar input does not match the widened config')
    extra = len(widened['commands'])-len(config['commands'])
    for name in COMMAND_EMBEDDINGS:
        table = parameters[name]
        result[name] = np.concatenate([table, np.zeros((extra, table.shape[1]), dtype=table.dtype)])
    return result


def read_game(path, frames=None):
    """(terrain, homes, {frame: {player_index: observation}}) from an exported game. frames: a set of frame numbers,
    or a function from the game's two-player frames (sorted) to such a set; None: all. Only chosen samples (and each
    player's first) are parsed. homes: each player's start (generals_policy.initial_home of its first snapshot),
    fixed for the game as in play (event_policy.home_position)."""
    from generals_policy import initial_home
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        lines = stream.readlines()
    terrain, samples, counts = None, [], {}
    for line in lines:
        match = _SAMPLE.match(line, 1)
        if match is None:
            record = json.loads(line)
            if record['record'] == 'map':
                terrain = record
            continue
        frame, player = int(match.group(1)), int(match.group(2))
        samples.append((frame, player, line))
        counts[frame] = counts.get(frame, 0)+1
    paired = sorted(frame for frame, count in counts.items() if count == 2)
    if callable(frames):
        frames = set(frames(paired))
    elif frames is None:
        frames = set(paired)
    snapshots, homes = {}, {}
    for frame, player, line in samples:
        first = player not in homes
        if first or frame in frames:
            observation = json.loads(line)['observation']
            if first:
                homes[player] = initial_home(observation)
            if frame in frames:
                snapshots.setdefault(frame, {})[player] = observation
    return terrain, homes, {frame: views for frame, views in snapshots.items() if len(views) == 2}


def encode_pair(encoder, terrain, homes, frame, views, us, who=None, tallies=None):
    """Encoded rows (ours, theirs) for one snapshot: each in its own frame, the other's general as enemy identity,
    unrated, unknown pace. who: {str(player): WHO code}, who plays each side; None: not told.
    tallies: critic_tallies.read of the game, for a critic that takes them."""
    them = next(index for index in views if index != us)
    rows = []
    for me, other in ((us, them), (them, us)):
        row = encoder.encode(views[me], terrain, frame, home_position=homes[me])
        row['enemy_identity'] = encoder.identity.player_identity(views[other]['player']['faction'])
        row['ratings'], row['apm'] = UNRATED, apm_inputs(None)
        row['who'] = (who or {}).get(str(me), 0)
        if tallies is not None:
            row['tallies'] = tallies[me][frame]
        rows.append(row)
    return rows


def any_faction_encoder(config):
    """generals_policy.Encoder over the widened config, accepting every faction (the critic reads both sides)."""
    import generals_policy
    encoder = generals_policy.Encoder(config)
    encoder.factions = frozenset(PLAYER_FACTIONS)
    return encoder


def build_critic(checkpoint, *, device='cpu', dtype=None, parameters=True):
    """(critic module, reference policy, widened config) from a policy checkpoint (weights.npz)."""
    import torch
    from generals_policy import NeuralPolicy
    from policy_checkpoints import read_document
    document = read_document(checkpoint)
    config = document['config']
    widened = critic_config(config)
    reference = NeuralPolicy(config, parameters=False)
    if not parameters:
        return None, reference, widened
    reference, _, _ = NeuralPolicy.load(checkpoint, optimizer=False)
    return critic_from_policy(reference, device=device, dtype=dtype or torch.float32), reference, widened


def critic_from_policy(reference, *, device='cpu', dtype=None):
    """The critic module over a loaded policy: its parameters widened in place (critic_config), then copied."""
    import torch
    config = reference.config
    for setting, prefix in EARLIER.items():
        if config.pop(setting, None):
            for name in [name for name in reference.parameters if name.startswith(prefix)]:
                del reference.parameters[name]
    widened = critic_config(config)
    arrays = widen_parameters({name: p.data for name, p in reference.parameters.items()}, config, widened)
    for name, value in arrays.items():
        reference.parameters[name].data = value
    return _module()(reference, widened, device=device, dtype=dtype or torch.float32)


def load_critic(path, *, device='cpu', init=None):
    """(critic in eval mode, reference policy, metadata) from critic_train's critic.npz / critic-best.npz. init: the
    policy checkpoint it was copied from, when the recorded one (metadata 'init') is not at that path here."""
    import torch
    arrays = np.load(path)
    metadata = json.loads(arrays['metadata'].item())
    model, reference, _ = build_critic(init or metadata['init'], device=device)
    with torch.no_grad():
        for name, parameter in model.trunk.weights.items():
            parameter.copy_(torch.as_tensor(arrays['p_'+name]))
    for head, prefix in ((model.head, 'h_'), (model.timed_head, 't_')):
        head.load_state_dict({key[2:]: torch.as_tensor(arrays[key]) for key in arrays.files if key.startswith(prefix)})
    if 'w_weight' in arrays.files:  # Critics trained before 30 Dec 2026 were not told who plays: zeros, as built.
        model.who.load_state_dict({'weight': torch.as_tensor(arrays['w_weight'])})
    if metadata.get('settings', {}).get('tallies'):
        model.tallies.load_state_dict({key[2:]: torch.as_tensor(arrays[key]) for key in arrays.files if key.startswith('y_')})
    return model.eval(), reference, metadata


class _Spec:
    """What training_preparation.encode_values needs of a model, without one (data-loader workers)."""
    def __init__(self, reference, dtype):
        self.config = {name: value for name, value in reference.config.items() if name not in EARLIER}  # As critic_config.
        self.reference, self.float_dtype, self.legality_key = reference, dtype, None


def stage_rows(reference, rows, dtype=np.float32):
    """encode_values for a list of encoded rows (CPU, picklable output)."""
    from training_preparation import encode_values
    values, _ = encode_values(_Spec(reference, dtype), rows)
    values = dict(values, who=np.asarray([row.get('who', 0) for row in rows]))
    if 'tallies' in rows[0]:
        values['tallies'] = np.asarray([row['tallies'] for row in rows], np.float32)
    return values


def _module():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from critic_tallies import NAMES
    from torch_policy_v3 import torch_policy

    class Critic(nn.Module):
        def __init__(self, reference, widened, *, device='cpu', dtype=torch.float32):
            super().__init__()
            self.trunk = torch_policy(reference, device=device, dtype=dtype)
            self.widened = widened
            core = self.trunk.widths['core']
            def head(outputs):
                return nn.Sequential(nn.Linear(2*core, HEAD_HIDDEN), nn.ReLU(), nn.Dropout(HEAD_DROPOUT),
                                     nn.Linear(HEAD_HIDDEN, HEAD_HIDDEN//2), nn.ReLU(),
                                     nn.Linear(HEAD_HIDDEN//2, outputs)).to(device=device, dtype=dtype)
            self.head, self.timed_head = head(1), head(len(DECAYS))
            self.who = nn.Embedding(WHO, core).to(device=device, dtype=dtype)
            nn.init.zeros_(self.who.weight)
            self.tallies = nn.Linear(len(NAMES), core).to(device=device, dtype=dtype)
            nn.init.zeros_(self.tallies.weight)
            nn.init.zeros_(self.tallies.bias)

        def cores(self, values):
            """Core vectors (rows, core) of staged rows (stage_rows output)."""
            trunk, values = self.trunk, dict(values)
            who = torch.as_tensor(values.pop('who'), device=trunk.device)
            tallies = values.pop('tallies', None)
            out = trunk.encode_inputs(trunk.stager.stage(values))
            rows = out['core_input'].shape[0]
            core, _ = trunk.core(out['core_input'][:, None],
                                 torch.zeros((rows, 1), dtype=torch.bool, device=trunk.device), trunk.initial_state(rows))
            core = core[:, 0]+self.who(who).to(core.dtype)
            if tallies is not None:
                core = core+self.tallies(torch.as_tensor(tallies, device=trunk.device, dtype=self.tallies.weight.dtype)).to(core.dtype)
            return core

        def outlooks(self, ours, theirs):
            """(rows, 1+len(DECAYS)) logits for us, each g(us, them) - g(them, us): the win, then the time-discounted
            result as a share at each rate (timed_target)."""
            a, b = self.cores(ours), self.cores(theirs)
            a, b = a.to(self.head[0].weight.dtype), b.to(self.head[0].weight.dtype)
            ab, ba = torch.cat([a, b], dim=1), torch.cat([b, a], dim=1)
            return torch.cat([head(ab)-head(ba) for head in (self.head, self.timed_head)], dim=1)

        def forward(self, ours, theirs):
            """Win logit for us."""
            return self.outlooks(ours, theirs)[:, 0]

    return Critic


def __getattr__(name):
    if name == 'Critic':
        return _module()
    raise AttributeError(name)


def minute_band(frame, ticks_per_second=60):
    """Validation bands by game time: 0-2, 2-5, 5-10, 10-15, 15+ minutes."""
    minutes = frame/ticks_per_second/60
    for edge, band in ((2, '0-2'), (5, '2-5'), (10, '5-10'), (15, '10-15')):
        if minutes < edge:
            return band
    return '15+'


def split_of(match_key, validation_share=0.05):
    """'validation' for a fixed hash share of whole matches, else 'train' (never by snapshot)."""
    import hashlib
    bucket = int(hashlib.sha256(('critic:'+match_key).encode()).hexdigest()[:8], 16)/2**32
    return 'validation' if bucket < validation_share else 'train'


def timed_target(won, frames_left, ticks_per_second=60):
    """(rows, len(DECAYS)): the time-discounted result as a share in (0, 1), 1/2 + (won - 1/2) e^(-decay minutes left)."""
    minutes = np.asarray(frames_left, dtype=np.float32)[:, None]/ticks_per_second/60
    sign = np.asarray(won, dtype=np.float32)[:, None]-.5
    return (.5+sign*np.exp(-np.asarray(DECAYS, dtype=np.float32)*minutes)).astype(np.float32)


def bce(logits, targets):
    import torch.nn.functional as F
    return F.binary_cross_entropy_with_logits(logits, targets, reduction='none')


LOG2 = math.log(2)
