"""Train the AlphaGenerals event policy on prepared event shards, one episode per lane (notes/plan.md §2)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import random
import signal
import sys
import shutil
import time
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

from event_dataset import EventDataset
from event_store import feature_identity
from event_resources import snapshot, within_budget
from event_training_batches import PreparedReader, prepared as prepared_batches
from generals_policy import ARCHITECTURE, NeuralPolicy
from nn_numpy import Adam
from prepared_io import _digest, _write_json
from production import GROUPS, comparable, production_groups
from training_preparation import PreparationSpec, head_factor, prepare_update


PRECISIONS = ('fp32', 'tf32', 'bf16', 'fp16')
# Share of VRAM the caching allocator may reserve on Windows/HIP (see EventLearner); CUDA needs no cap.
WINDOWS_HIP_MEMORY_FRACTION = 0.76

# Game-time buckets (minutes) for validation by phase: late-game coverage is thin.
PHASES = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, None))
# Validation distance-to-click (position_report): order-length bands in pixels from the
# selected units' centre, for the movement kinds; hit radii for the predicted mode.
ORDER_LENGTH_BANDS = (15, 40, 80)
MOVEMENT_KINDS = ('move', 'attack_move', 'add_waypoint')
CLICK_RADII = (3, 10)
# AdamW's decoupled weight decay on weight matrices and conv kernels (user, 28 Nov: the usual 0.1). At the pilot's
# cosine from 1e-3 a weight the data stops holding shrinks to ~e^-0.9 over a 47k-match run.
WEIGHT_DECAY = .1


# Validation scores that early stopping, LR decay and best.npz can follow: every
# decision, or only decisions by players rated 1400+ (by_rating bands).
SELECT_ON = {'all': None, '1400+': ('by_rating', ('1400-1700', '1700+'))}


class RowWeights:
    """--advantages (RL, 6 Dec 2026): each training row's loss weight. A game row's weight is its advantage at the
    latest critic snapshot at or before the row's frame; with every head's term in the row's loss, that is a policy
    gradient with a baseline on the whole action. Any other row (human data, the anchor) weighs human_weight.
    The file: {"human_weight": w, "gae_lambda": l, "games": {match_key: {player: {"reward": R, "frames": [...],
    "values": [p, ...]}}}}. Validation is unweighted.

    Advantages are GAE over the critic's snapshots (7 Dec: credit where the value moves, e.g. at the loss of the
    last dozer): with v_k = 2p_k-1, v_-1 = 0 before the first snapshot and v_K = R at the end, the residual
    d_k = v_(k+1)-v_k and A_k = d_k + l*A_(k+1) (no discount: games are short). l = 1 (the default) gives R-v_k,
    the pilot's REINFORCE with a baseline. A side with "advantages" (rl_generation.credit: one a snapshot, time-discounted)
    brings its own instead of "values".

    "weighting": "awr" (7 Dec: the signed weights' LR band was too narrow for this model: 3e-5 barely moved it,
    6e-5 drifted human validation NLL +11% in 37 steps) gives each game row min(exp(A/awr_beta), awr_max)
    instead: advantage-weighted regression, never pushing probability away from an action.

    Controls (7 Dec, does the critic's credit beat none?): "outcome" weighs every row of a game
    min(exp(R/awr_beta), awr_max), the game's result alone (won rows up, lost rows down, no critic); "uniform"
    weighs every game row 1 (training on the games with no signal at all).

    "kl_weight" k > 0 with "kl_reference" (a checkpoint; 10 Dec, ai4 collapsed over 9 small updates): every game row
    also adds k x KL(current || reference) on its own state, the trust region the human anchor rows cannot give (they
    never see the RL games' states). Estimated from the row's action, as RLHF does: with r = log p_ref(a) - log p(a)
    over every head's teacher-forced log-probability, Huber(r, 4): r^2/2 (Schulman's k2, whose gradient is the KL's
    for small r) up to 4 nats, then linear, so no row's gradient passes 4. Not k3 = exp(r) - 1 - r: a row whose
    multi-unit selection drifts (its unit head sums ~10-40 nats; ai5 u1 moved 14 of 118k rows over 5 nats) had a
    gradient near exp(20) under the clamp, and with the norm clip that one row was the whole step. Human rows add
    none.

    "weighting": "ppo" (11 Dec, ai6: AWR's all-positive weights only down-weighted a hunted game's actions and the
    hunt rate never moved; signed weights unclipped drifted, 7 Dec) with "ppo_old" (the checkpoint that played the
    games, the update's start): PPO's clipped surrogate per head, against the frozen old policy's teacher-forced
    log-probability, the head terms weighted as the NLL weighs them (decision 1, an argument head 1/its tokens), so
    at ratio 1 its gradient is the signed policy gradient at the imitation loss's scale. rho_h = p_h/p_old_h, A the
    row's advantage normalised over the update's snapshots ((A-mean)/std); term min(rho A, clip(rho, 1-e, 1+e) A),
    and for A < 0 at least ppo_dual x A (dual-clip PPO, Ye et al. 2020: a negative advantage on an action already
    far more likely than before cannot drive an unbounded step). Human rows keep their weighted NLL; the KL term is
    unchanged.

    Waits (28 Dec 2026; dataset entries with 'drawn_waits'): the delay head is one more head, on the bins the policy
    drew. "delay_into_core" true lets its gradient shape the shared core. "rate_weight" w > 0 (needs kl_reference) holds
    the order rate: per microbatch, w x its orders x log(mean expected wait / the reference's mean on the same
    orders)^2. The mean over many orders is held, not each wait: quicker in a fight is paid for in a quiet moment.

    "production_weight" w > 0 with "production_reference" (a checkpoint without a memory: the original, never the update before, whose
    drift would add up; 1 Jan 2027, China had stopped building Helixes): every game row also adds w x the exact
    KL(reference || current) of the order head, every order of production.GROUPS by itself and all others as one lump, and where the
    row's order is one of production the exact KL of its argument heads (place, angle, builder, building, queue slot).
    So what is made, how often and where stays near the reference's; which order controls the units, and with what arguments, is free.
    In this direction an order the reference gives cannot be dropped. The KL term then holds unit control alone: the order among the
    control orders and their arguments, and every order's wait. "production_groups": only these of the groups; the others join the lump.
    "ppo_control_only" true: PPO too learns from those alone (production.py: the games were played by a model whose production is being
    undone): no term for a production order and its arguments, a control order's ratio taken among the control orders.

    "weighting": "merge": no advantages, no human loss: one model is taught to play as the live mix of two (production.mix_orders),
    on any games ("games": {}, every row counts). production_weight x the production term above + kl_weight x the exact KL from
    "kl_reference" of unit control: the order among the control orders, times their share in production_reference, a control order's
    arguments, and the wait after any order. Both weights 1: the KL from the mix itself. Validation reports both distances."""

    KL_HUBER = 4.0

    def __init__(self, path):
        document = json.loads(Path(path).read_text(encoding='utf-8'))
        self.human = float(document['human_weight'])
        self.gae_lambda = float(document.get('gae_lambda', 1.0))
        self.weighting = document.get('weighting', 'pg')
        if self.weighting not in ('pg', 'awr', 'outcome', 'uniform', 'ppo', 'merge'):
            raise ValueError(f'Unknown weighting {self.weighting}')
        self.awr_beta = float(document.get('awr_beta', 0.25))
        self.awr_max = float(document.get('awr_max', 3.0))
        self.kl_weight = float(document.get('kl_weight', 0.))
        self.kl_reference = document.get('kl_reference')
        if self.kl_weight > 0 and not self.kl_reference:
            raise ValueError('kl_weight needs kl_reference')
        self.ppo_clip = float(document.get('ppo_clip', 0.2))
        self.ppo_dual = float(document.get('ppo_dual', 3.0))
        self.ppo_old = document.get('ppo_old')
        self.delay_into_core = bool(document.get('delay_into_core', False))
        self.rate_weight = float(document.get('rate_weight', 0.))
        if self.rate_weight > 0 and not (self.kl_weight > 0 and self.weighting == 'ppo'):
            raise ValueError('rate_weight needs ppo and kl_weight')
        self.production_weight = float(document.get('production_weight', 0.))
        self.production_reference = document.get('production_reference')
        if self.production_weight < 0 or self.production_weight > 0 and not self.production_reference:
            raise ValueError('production_weight needs production_reference')
        self.production_groups = tuple(document.get('production_groups', GROUPS))
        if unknown := set(self.production_groups)-set(GROUPS):
            raise ValueError(f'Unknown production groups {sorted(unknown)}')
        self.merge = self.weighting == 'merge'
        if self.merge and not (self.production_weight > 0 and self.kl_weight > 0):
            raise ValueError('merge needs production_weight and kl_weight')
        self.ppo_control_only = bool(document.get('ppo_control_only', False))
        if self.ppo_control_only and not (self.weighting == 'ppo' and self.production_weight > 0):
            raise ValueError('ppo_control_only needs ppo and production_weight')
        if self.weighting == 'ppo' and not self.ppo_old:
            raise ValueError('ppo needs ppo_old')
        self.games = {key: {str(player): (np.asarray(side['frames'], dtype=np.int64),
                                          np.asarray([0.]+side['advantages'])) if 'advantages' in side else
                            self.advantages(float(side['reward']), side['frames'], side['values'], side.get('shaping', ()))
                            for player, side in players.items()}
                      for key, players in document['games'].items()}
        self.rewards = {key: {str(player): float(side['reward']) for player, side in players.items()}
                        for key, players in document['games'].items()}
        self.mean, self.scale = 0., 1.
        if self.weighting == 'ppo':  # normalised over every snapshot interval of the update's games
            every = np.concatenate([a[1:] if 'advantages' in document['games'][key][player] else a
                                    for key, players in self.games.items() for player, (_, a) in players.items()] or [np.zeros(1)])
            self.mean, self.scale = float(every.mean()), 1/max(float(every.std()), 1e-6)

    def advantages(self, reward, frames, values, shaping=()):
        """(frames, A): A[0] applies before the first snapshot, A[k+1] from snapshot k's frame on.

        shaping: [[frame, amount], ...] in value units (potential-based: rl_vs_ai.dozer_shaping), each added to the
        TD error of the snapshot interval holding its frame, so GAE blames the decisions just before it."""
        v = np.concatenate([[0.], 2*np.asarray(values, dtype=np.float64)-1, [reward]])
        delta = v[1:]-v[:-1]
        for frame, amount in shaping:
            delta[np.searchsorted(frames, frame, side='right')] += amount
        a = np.zeros(len(delta))
        running = 0.
        for k in range(len(delta)-1, -1, -1):
            running = delta[k]+self.gae_lambda*running
            a[k] = running
        return np.asarray(frames, dtype=np.int64), a

    def game_rows(self, rows):
        """1 for a row of an RL game, 0 for a human row: the rows the KL terms cover. In a merge every row."""
        if self.merge:
            return np.ones(len(rows), dtype=np.float32)
        return np.array([row.get('match_key') in self.games for row in rows], dtype=np.float32)

    def __call__(self, rows):
        weights = np.full(len(rows), self.human, dtype=np.float32)
        for i, row in enumerate(rows):
            game = self.games.get(row.get('match_key'))
            if game is None:
                continue
            if self.weighting == 'uniform':
                weights[i] = 1.
                continue
            if self.weighting == 'outcome':
                weights[i] = min(np.exp(self.rewards[row['match_key']][str(row['player'])]/self.awr_beta), self.awr_max)
                continue
            frames, a = game[str(row['player'])]
            advantage = a[int(np.searchsorted(frames, row['frame'], side='right'))]
            if self.weighting == 'awr':
                weights[i] = min(np.exp(advantage/self.awr_beta), self.awr_max)
            elif self.weighting == 'ppo':
                weights[i] = (advantage-self.mean)*self.scale
            else:
                weights[i] = advantage
        return weights


def selection_score(validation, select_on='all'):
    """Mean validation NLL over the selected decisions; None when there are none."""
    if SELECT_ON[select_on] is None:
        return validation['mean_nll'] if validation.get('decisions') else None
    table, bands = SELECT_ON[select_on]
    parts = [validation[table][name] for name in bands if name in validation.get(table, {})]
    decisions = sum(part['decisions'] for part in parts)
    return sum(part['mean_nll']*part['decisions'] for part in parts)/decisions if decisions else None


def rating_band(rating):
    """The acting player's pre-match Overall rating in run_prepared_training's validation bands."""
    from run_prepared_training import RATING_BANDS, band
    return 'unrated' if rating is None else band(rating, RATING_BANDS)


def stride_order_with_shape_env():
    """Work around a torch 2.14 Inductor bug that kills --compile on real data.

    graph.py's run_node sorts a lowered view's strides with ir.get_stride_order
    but no shape env, so plain sympy compares them. A one-row microbatch saves
    masks such as (slots > 0)[..., None] as [1, s1, 4, 1] with strides
    (4*s1, 4, 1, 1), and sympy cannot decide 1 < s1 ("cannot determine truth
    value of Relational"). lowering.py already passes V.graph.sizevars.shape_env;
    this supplies it at the call sites that omit it, which guards on the
    comparison like every other symbolic stride decision.
    """
    import torch._inductor.ir as ir
    from torch._inductor.virtualized import V
    if getattr(ir.get_stride_order, 'with_shape_env', False):
        return
    original = ir.get_stride_order
    def get_stride_order(seq, shape_env=None):
        if shape_env is None:
            try:
                shape_env = V.graph.sizevars.shape_env
            except (AttributeError, AssertionError):
                pass
        return original(seq, shape_env)
    get_stride_order.with_shape_env = True
    ir.get_stride_order = get_stride_order


# Per-update counters every rank records identically (one optimizer step, one
# norm): a merge keeps rank 0's, and sums the per-row counters of all ranks.
RANK_INVARIANT = ('updates', 'gradient_norm', 'skipped_updates')


class SingleProcess:
    """The collective operations of a one-process run: all of them are identities."""
    rank, world, share = 0, 1, None

    def any(self, *flags):
        return [bool(flag) for flag in flags]

    def merge(self, counts):
        return Counter(counts)

    def same(self, value):
        return value

    def gather(self, value):
        return [value]

    def reduce_gradients(self, parameters):
        pass

    def barrier(self):
        pass

    def close(self):
        pass


class DistributedRanks(SingleProcess):
    """Data-parallel ranks on one host (scripts/train_events.py --world-size).

    Every rank follows the same lane schedule and prepares every world-th part
    of each update (event_training_batches.lane_parts), so its LSTM holds its own
    lanes; losses are divided by the whole update's rows and gradients summed, so
    N ranks compute the single-process update up to floating-point summation order. Control
    decisions (stop, resources, checkpoints) and counters go through a CPU
    gloo group, so they never wait for the GPU.
    """
    def __init__(self, rank, world, address, device_type, backend=None):
        import torch
        import torch.distributed as dist
        self.torch, self.dist = torch, dist
        self.rank, self.world, self.share = rank, world, (rank, world)
        options = {}
        if device_type == 'cuda':
            options['device_id'] = torch.device('cuda', torch.cuda.current_device())
        backend = backend or ('nccl' if device_type == 'cuda' else 'gloo')
        if backend == 'gloo':
            options = {}
        dist.init_process_group(backend, init_method=address, rank=rank, world_size=world, **options)
        self.control = dist.new_group(backend='gloo')

    def any(self, *flags):
        values = self.torch.tensor([int(bool(flag)) for flag in flags], dtype=self.torch.int64)
        self.dist.all_reduce(values, op=self.dist.ReduceOp.MAX, group=self.control)
        return [bool(value) for value in values.tolist()]

    def gather(self, value):
        values = [None]*self.world
        self.dist.all_gather_object(values, value, group=self.control)
        return values

    def merge(self, counts):
        merged = Counter()
        for rank, part in enumerate(self.gather(dict(counts))):
            for key, value in part.items():
                if key not in RANK_INVARIANT:
                    merged[key] += value
                elif rank == 0:
                    merged[key] = value
        return merged

    def same(self, value):
        values = self.gather(value)
        if any(item != values[0] for item in values):
            raise RuntimeError(f'Ranks disagree: {values}')
        return value

    def reduce_gradients(self, parameters):
        """Sum gradients; a parameter no rank used keeps no gradient, as in one process.

        Adam counts steps per parameter, so a zero gradient would not be the same.
        """
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
        used = self.any(*(parameter.grad is not None for parameter in parameters))
        gradients = []
        for parameter, needed in zip(parameters, used):
            if needed:
                if parameter.grad is None:
                    parameter.grad = self.torch.zeros_like(parameter)
                gradients.append(parameter.grad)
        if gradients:
            flat = _flatten_dense_tensors(gradients)
            self.dist.all_reduce(flat)
            for gradient, total in zip(gradients, _unflatten_dense_tensors(flat, gradients)):
                gradient.copy_(total)

    def barrier(self):
        self.dist.barrier(group=self.control)

    def close(self):
        if self.dist.is_initialized():
            self.dist.destroy_process_group()


def phase(row):
    minutes = row['frame']/3600  # Stored frames are canonical 60 Hz.
    low, high = next(bounds for bounds in PHASES if bounds[1] is None or minutes < bounds[1])
    return f'{low:02d}-{high:02d}' if high is not None else f'{low:02d}+'


# Decisions whose loss exceeds this are written to the run's outliers.jsonl with
# their match, frame and per-head loss terms (reporting only; training is unchanged).
OUTLIER_NLL = 30.0


def _plain(value, limit=16):
    """A JSON-safe, size-bounded copy of a teacher target for outlier reports."""
    if isinstance(value, dict):
        return {str(key): _plain(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
        return [_plain(item, limit) for item in items[:limit]]+(['...%d more' % (len(items)-limit)] if len(items) > limit else [])
    if isinstance(value, np.generic):
        return value.item()
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


def loss_terms(config, target, by_head, counts):
    """One row's per-head loss terms, as event_losses weights them: {head: term}."""
    weights = config.get('argument_loss_weights', {})
    terms = {}
    for name, logp in by_head.items():
        if name == 'decision':
            factor = 1
        else:
            factor = float(head_factor(name, weights, int(counts[name])))
        if factor and float(logp):
            terms[name] = -float(logp)*factor
    return terms


def event_losses(model, rows, output):
    """Equal decision examples; argument heads by head_factor (the unit head a constant per token)."""
    weights = model.config.get('argument_loss_weights', {})
    factors = {}
    for name in output['by_head']:
        if name != 'decision':
            factors[name] = head_factor(name, weights, output['head_counts'][name])
    # One staged upload: a pageable copy per head waits for the GPU each time.
    staged = model.stager.stage({name: (value, 'float') for name, value in factors.items()}) if factors else {}
    loss = -output['by_head']['decision']
    for name, logp in output['by_head'].items():
        if name != 'decision':
            loss = loss-logp*staged[name]
    return loss


class EventLearner:
    def __init__(self, reference, optimizer=None, *, device='cpu', threads=1, pair_budget=8_000_000,
                 precision='fp32', compile_encoder=False, ranks=None, only=None, lr_factors=None):
        # fp32: strict IEEE matmul/convolution. tf32: NVIDIA TensorFloat-32 for
        # FP32 matmul/convolution. fp16/bf16: autocast of the encoder with FP32
        # master weights; fp16 adds dynamic loss scaling. The core LSTM and the heads stay FP32.
        import torch
        from torch_policy_v3 import torch_policy
        if (reference.config.get('architecture') != ARCHITECTURE or threads < 1 or pair_budget < 1
                or precision not in PRECISIONS or (precision != 'fp32' and device != 'cuda')):
            raise ValueError('Invalid event learner configuration')
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision('high' if precision == 'tf32' else 'highest')
        if device == 'cuda':
            torch.backends.cudnn.conv.fp32_precision = 'tf32' if precision == 'tf32' else 'ieee'
            # The unit head's fused LSTM runs through cuDNN, whose RNN default is TF32.
            torch.backends.cudnn.rnn.fp32_precision = 'tf32' if precision == 'tf32' else 'ieee'
            if os.name == 'nt' and torch.version.hip is not None:
                # Windows/HIP grants allocations past VRAM from system RAM instead of failing, so the caching
                # allocator never frees and retries as it does on CUDA: on the 12 GB Radeon it spilled up to 11 GB
                # (16 Nov 2026) while tensors peaked at 9.3 GB. A cap restores CUDA's free-and-retry behaviour.
                # 0.76 (25 Dec 2026): Windows leaves one process ~9.9 of the 12 GB. At 0.95 the cached blocks outgrew
                # that within half an hour, 2.4 GB spilled and training fell from 200 to 70 decisions/s.
                torch.cuda.set_per_process_memory_fraction(WINDOWS_HIP_MEMORY_FRACTION)
        self.torch, self.reference = torch, reference
        self.ranks = ranks or SingleProcess()
        self.outliers = []  # Extreme-loss decisions since train() last wrote them.
        self.row_weights = None  # RowWeights (--advantages): RL's per-row loss weights.
        self.kl_model = None  # set_kl_reference: the frozen policy the game rows' KL term is measured against.
        self.old_model = None  # set_old_policy: PPO's frozen behaviour policy (the update's start).
        self.production_model = None  # set_production_reference: the frozen policy whose choice of what to make is kept.
        self.frozen_states = {}  # (which, split): a frozen policy's carried LSTM state, as self.states for the model.
        self.model = torch_policy(reference, device=device, dtype=torch.float32)
        if only:  # A part added to a trained model learns alone first: everything else stays as it is.
            for name, parameter in self.model.weights.items():
                parameter.requires_grad_(name.startswith(only))
            if not any(parameter.requires_grad for parameter in self.model.parameters()):
                raise ValueError(f'No weights start with {only}')
        self.parameter_list = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if compile_encoder:
            # Fuses the encoder, where most launched ops are; the core and heads stay eager.
            # Dynamic shapes: every microbatch has its own row and entity counts.
            import importlib.util
            if device != 'cuda' or torch.version.hip is not None or importlib.util.find_spec('triton') is None:
                raise ValueError('--compile needs an NVIDIA CUDA device with Triton')
            stride_order_with_shape_env()
            self.model.encode_inputs = torch.compile(self.model.encode_inputs, dynamic=True)
        self.pair_budget = pair_budget
        # FP16 autocast keeps FP32 master weights and Adam state; dynamic loss
        # scaling skips updates whose scaled gradients overflow.
        self.fp16 = precision == 'fp16'
        self.autocast = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(precision)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.fp16)
        self.mirror = optimizer or Adam(reference.parameters, 3e-4)
        # foreach, not fused: fused Adam broke bitwise checkpoint continuation on
        # Radeon (3 of 12 runs), for ~0.5 ms of a 150 ms update.
        # AdamW (user, 28 Nov): decoupled WEIGHT_DECAY on the reference's weight matrices and conv kernels only
        # (NeuralPolicy.decayed). Adam's state is unchanged, so checkpoints are too.
        decayed = getattr(reference, 'decayed', set())
        # lr_factors {weight: factor}: weights that start at zero in a trained model learn faster than the rest (1 Jan 2027: at RL's
        # 3e-5 own_state's were still 15-33 times smaller after two updates than trained on people's games).
        factors = dict(lr_factors or {})
        if unknown := set(factors)-{name for name, p in self.model.weights.items() if p.requires_grad}:
            raise ValueError(f'No trained weights {sorted(unknown)}')
        groups = {}
        for name, p in self.model.weights.items():
            if p.requires_grad:
                groups.setdefault((factors.get(name, 1.), name not in decayed), []).append(p)
        self.optimizer = torch.optim.AdamW(
            [{'params': params, 'lr': factor*self.mirror.lr, 'factor': factor, 'weight_decay': 0. if plain else WEIGHT_DECAY}
             for (factor, plain), params in sorted(groups.items(), key=lambda item: item[0])], lr=self.mirror.lr, foreach=True)
        self.delay_weights = [p for name, p in self.model.weights.items() if name.startswith('delay_')]
        self.other_weights = [p for name, p in self.model.weights.items() if not name.startswith('delay_')]
        self.step_count = self.mirror.step_count
        # The core LSTM state each lane carries into its next unroll, per split (plan Â§2).
        self.states = {}
        if self.step_count:
            steps = getattr(self.mirror, 'parameter_steps', None)
            if steps is None or set(steps) != set(self.model.weights):
                raise ValueError('Event continuation needs per-parameter Adam counters')
            for name, parameter in self.model.weights.items():
                if not steps[name]:
                    continue
                self.optimizer.state[parameter] = {
                    'step': torch.tensor(float(steps[name])),
                    'exp_avg': torch.tensor(self.mirror.m[name], device=self.model.device, dtype=self.model.dtype),
                    'exp_avg_sq': torch.tensor(self.mirror.v[name], device=self.model.device, dtype=self.model.dtype)}

    def staged(self, stream):
        """`stream`'s updates with their inputs uploaded one update ahead, off the main thread."""
        from torch_training_inputs import StagedUpdates
        return StagedUpdates(stream, self.model)

    def batch(self, rows, *, train):
        """One update (or validation pass) over independent decisions: each row is a one-step lane
        at its episode's start (tests and tools; training reads whole episodes)."""
        cached = rows[0]['encoded'].get('_training_legality')
        self.model.legality_key = cached['key'] if cached else None
        update = prepare_update(self.model, [{**row, 'lane': i, 'step': 0} for i, row in enumerate(rows)], self.pair_budget)
        update.update(lanes=len(rows), steps=1, resets=np.ones((len(rows), 1), dtype=bool),
                      present=np.ones((len(rows), 1), dtype=bool))
        return self.run(update, train=train, split=None)

    def reset_lanes(self, split):
        self.states.pop(split, None)
        for key in [key for key in self.frozen_states if key[1] == split]:
            del self.frozen_states[key]

    def frozen(self, path, same=operator.eq):
        """A checkpoint loaded frozen beside the model, for RowWeights' terms. same: whether its config will do beside the model's."""
        from torch_policy_v3 import torch_policy
        reference, _, _ = NeuralPolicy.load(path)
        if not same(reference.config, self.reference.config):
            raise ValueError(f'{path} has a different model or feature configuration')
        reference.snapshot_rate = self.reference.snapshot_rate
        model = torch_policy(reference, device=self.model.device, dtype=self.torch.float32)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model

    def set_kl_reference(self, path):
        """RowWeights' kl_reference."""
        self.kl_model = self.frozen(path)

    def set_old_policy(self, path):
        """RowWeights' ppo_old: the policy that played the games."""
        self.old_model = self.frozen(path)

    def set_production_reference(self, path, groups=tuple(GROUPS)):
        """RowWeights' production_reference: it may know less of earlier moments than the model (own_state, memory), and has no memory."""
        self.production_model = self.frozen(path, comparable)
        if not self.production_model.memory_free:
            raise ValueError(f'{path} has a memory')
        self.production_groups = self.torch.as_tensor(production_groups(self.reference, groups), device=self.model.device)
        self.production_names = ('control', *groups, 'arguments')

    def _encode_frozen(self, reference, staged, selection):
        torch = self.torch
        with torch.autocast('cuda', dtype=self.autocast or torch.float16, enabled=self.autocast is not None):
            return reference.encode_inputs(staged, selection)

    def production_loss(self, rows, plan, output, original, sums):
        """Per row: a game row's production KL from `original`, the reference's outputs (RowWeights production_weight), 0 elsewhere."""
        from torch_training_inputs import argument_kl, production_kl
        inputs, logits = plan['staged'], output['action_logits']
        order = inputs['order_rows']
        mask = (inputs['decision_mask'] & (self.model.action_kinds != 0)[None])[order]
        games = self.model.stager.stage({'g': (self.row_weights.game_rows(rows), 'float')})['g']
        orders = production_kl(original['action_logits'][order], logits[order], mask, self.production_groups, len(self.production_names)-2)*games[order, None]
        made = games*(self.production_groups[inputs['actions']] > 0)
        arguments = argument_kl(original['distributions'], output['distributions'], self.torch.zeros_like(games))*made
        sums.append(self.torch.cat([orders.detach().sum(dim=0), arguments.detach().sum()[None], games[order].sum()[None]]))
        return arguments.index_add(0, order, orders.sum(dim=1))

    def control_loss(self, rows, plan, output, reference, original, sums):
        """Per row of a merge: the KL of unit control from `reference`, the kl_reference's outputs (RowWeights 'merge')."""
        from torch_training_inputs import argument_kl, control_kl, wait_kl
        inputs = plan['staged']
        order = inputs['order_rows']
        mask = (inputs['decision_mask'] & (self.model.action_kinds != 0)[None])[order]
        nothing = self.torch.zeros(len(rows), device=self.model.device)
        orders = nothing.index_add(0, order, control_kl(reference['action_logits'][order], original['action_logits'][order],
                                                        output['action_logits'][order], mask, self.production_groups))
        arguments = argument_kl(reference['distributions'], output['distributions'], nothing)*(self.production_groups[inputs['actions']] == 0)
        waits = wait_kl(reference['distributions'], output['distributions'], nothing)
        sums.append(self.torch.cat([self.torch.stack([orders, arguments, waits]).detach().sum(dim=1), nothing.new_tensor([float(plan['order_count'])])]))
        return orders+arguments+waits

    def control_heads(self, output, plan):
        """The log-probabilities of a policy's outputs by head, of unit control alone (torch_training_inputs.control_heads)."""
        from torch_training_inputs import control_heads
        return control_heads(output['by_head'], output['action_logits'], plan['staged'], self.model.action_kinds, self.production_groups)

    def reference_outputs(self, parts, staged_parts, selections, positions, prepared, reference, state_key=None, distributions=False):
        """Per microbatch: a frozen policy's teacher-forced outputs (teacher_heads), 'by_head' {head: log-probability} among them.
        Its LSTM state is carried under state_key (name, split) as the model's is, so a frozen copy of the model's own
        weights gives the model's own log-probabilities (PPO's ratio starts at 1)."""
        torch = self.torch
        from torch_training_inputs import teacher_heads

        def score(core, out, part, position):
            output = teacher_heads(reference, core, {'keys': out['keys'], 'summary': out['summary'], 'map': out['map'],
                                                      **position}, part['plan'], loss_only=True, distributions=distributions)
            output['by_head'] = {name: value.float() for name, value in output['by_head'].items()}
            return output
        with torch.no_grad():
            if reference.memory_free:
                result = []
                for part, staged, selection, position in zip(parts, staged_parts, selections, positions):
                    out = self._encode_frozen(reference, staged, selection)
                    result.append(score(reference.rows_core(out['core_input']), out, part, position))
                return result
            encoded, places = [], []
            for part, staged, selection in zip(parts, staged_parts, selections):
                encoded.append(self._encode_frozen(reference, staged, selection))
                places.append((reference.indices(part['lanes']), reference.indices(part['steps'])))
            lane_index, step_index = (torch.cat(values) for values in zip(*places))
            inputs = torch.cat([out['core_input'] for out in encoded]).to(reference.dtype)
            grid = inputs.new_zeros((prepared['lanes'], prepared['steps'], inputs.shape[-1])).index_put(
                (lane_index, step_index), inputs)
            state = self.frozen_states.get(state_key) if state_key is not None else None
            if state is None or state[0][0].shape[0] != prepared['lanes']:
                state = reference.initial_state(prepared['lanes'])
            core, state = reference.core(grid, reference.indices(prepared['resets']).bool(), state)
            if state_key is not None:
                self.frozen_states[state_key] = state
            return [score(core[lane, step], out, part, position)
                    for part, (lane, step), out, position in zip(parts, places, encoded, positions)]

    def ppo_loss(self, rows, losses, by_head, old, factors, sums):
        """Per row: a game row's negated clipped surrogate (RowWeights 'ppo'), a human row its weighted NLL."""
        torch, weights = self.torch, self.row_weights
        staged = self.model.stager.stage({'a': (weights(rows), 'float'), 'g': (weights.game_rows(rows), 'float')})
        advantage, games = staged['a'], staged['g']
        low, high = 1-weights.ppo_clip, 1+weights.ppo_clip
        objective, outside = torch.zeros_like(advantage), torch.zeros_like(advantage, dtype=torch.bool)
        for name, logp in by_head.items():
            log_ratio = (logp.float()-old[name]).clamp(-20, 20)
            ratio = log_ratio.exp()
            term = torch.minimum(ratio*advantage, ratio.clamp(low, high)*advantage)
            term = torch.where(advantage < 0, torch.maximum(term, weights.ppo_dual*advantage), term)
            objective = objective+term*(1 if name == 'decision' else factors[name])
            outside = outside | (ratio < low) | (ratio > high)
            if name == 'decision':
                drift = (log_ratio.detach().abs()*games).sum()
        clipped = (outside.float()*games).sum()  # rows with any head outside the clip
        sums.append(torch.stack([games.sum(), clipped.detach(), drift, (objective.detach()*games).sum()]))
        return losses*(1-games)*weights.human-objective*games

    def run(self, prepared, *, train, split='train'):
        """One update from event_training_batches.assemble's lanes (training_preparation arrays).

        A memory-free core reads each row alone, so every microbatch is one forward and one backward pass, its graph
        freed before the next (24 Dec 2026; until then it took the LSTM's stages and ran the encoder twice).
        With an LSTM, stages, so that it runs every lane at once within bounded memory: the encoder without autograd;
        the core over (lanes, steps); the heads, each microbatch backpropagated at once into gradients of its inputs;
        the core's backward; then each encoder microbatch again, with autograd, driven by the gradients its outputs
        received. Either way the gradients of one backward pass over the whole update.
        split names the carried lane state (None: start every lane from zero, carry nothing)."""
        torch, model = self.torch, self.model
        from torch_training_inputs import head_losses, loss_factors, teacher_heads
        from training_preparation import head_counts
        if 'lanes' not in prepared:  # A plain prepare_update: every row an independent one-step lane.
            prepared, offset = dict(prepared), 0
            for part in prepared['microbatches']:
                part['lanes'] = np.arange(offset, offset+len(part['rows'])); part['steps'] = np.zeros(len(part['rows']), dtype=np.int64)
                offset += len(part['rows'])
            prepared.update(lanes=offset, steps=1, resets=np.ones((offset, 1), dtype=bool), present=np.ones((offset, 1), dtype=bool))
            split = None
        totals = Counter()
        lanes, steps = prepared['lanes'], prepared['steps']
        # A rank's share of a global update is divided by the whole update's rows.
        rows_total = prepared.get('global_rows', prepared['rows'])
        if train:
            self.optimizer.zero_grad(set_to_none=True)
        memory_free = model.memory_free
        parts = prepared['microbatches']
        decisions, losses_by_part, heads_by_part, counts_by_part, factors_by_part = [], [], [], [], []
        position_errors, wait_sums = [], []  # Validation only.
        norm = None
        with torch.set_grad_enabled(train):
            encoded, places, encoders, pieces, positions = [], [], [], [], []
            staged_parts, selections = [], []  # For the KL reference's own pass.
            for part in parts:
                if 'ready' in part:  # Uploaded by StagedUpdates: a GPU-side wait, not a CPU one.
                    torch.cuda.current_stream(model.device).wait_event(part['ready'])
                staged = part['staged_values'] if 'staged_values' in part else model.stager.stage(part['values'])
                plan = part['plan']
                if 'staged' not in plan:
                    plan['staged'] = model.stager.stage(plan['values'])
                selection = tuple(plan['staged'][name] for name in ('command_rows', 'selected_indices', 'selected_lengths'))
                staged_parts.append(staged); selections.append(selection)

                def encode(staged=staged, selection=selection):
                    with torch.autocast('cuda', dtype=self.autocast or torch.float16, enabled=self.autocast is not None):
                        out = model.encode_inputs(staged, selection)
                    return out['core_input'], out['keys'], out['summary'], out['map']
                encoders.append(encode)
                # Entity positions, read by the movement network's location head (network_alphastar.movement_context).
                positions.append({'pixels': staged['scatter_pixels'], 'real': staged['real']})
                if memory_free:
                    continue
                with torch.no_grad():
                    out = encode()
                if train:  # Leaves: the heads and the core leave their gradients here.
                    out = tuple(value.requires_grad_() for value in out)
                encoded.append(out)
                places.append((model.indices(part['lanes']), model.indices(part['steps'])))
            if not memory_free:
                state = self.states.get(split) if split is not None else None
                if state is None or state[0][0].shape[0] != lanes:
                    state = model.initial_state(lanes)
            if parts and not memory_free:
                lane_index, step_index = (torch.cat(values) for values in zip(*places))
                inputs = torch.cat([item[0] for item in encoded]).to(model.dtype)
                grid = inputs.new_zeros((lanes, steps, inputs.shape[-1])).index_put((lane_index, step_index), inputs)
                core, state = model.core(grid, model.indices(prepared['resets']).bool(),
                                         [(h.detach(), c.detach()) for h, c in state])
                core_values = core.detach()
            if split is not None and not memory_free:
                self.states[split] = [(h.detach(), c.detach()) for h, c in state]
            merge = bool(parts) and self.row_weights is not None and self.row_weights.merge  # In validation too.
            kl = train and parts and self.kl_model is not None and self.row_weights is not None and not merge
            frozen = lambda which, reference, **options: self.reference_outputs(
                parts, staged_parts, selections, positions, prepared, reference, None if split is None else (which, split), **options)
            references = frozen('kl', self.kl_model, distributions=merge) if kl or merge else None
            ppo = train and parts and self.old_model is not None and self.row_weights is not None
            # An update from its own anchor: one frozen policy, one pass.
            olds = None if not ppo else references if kl and self.old_model is self.kl_model else frozen('old', self.old_model)
            production = merge or train and parts and self.production_model is not None and self.row_weights is not None
            originals = frozen('production', self.production_model, distributions=True) if production else None
            kl_sums, ppo_sums, kl_rows_by_part, rate_sums, production_sums, control_sums = [], [], [], [], [], []
            for index, (part, position) in enumerate(zip(parts, positions)):
                rows, plan = part['rows'], part['plan']
                if memory_free:
                    core_input, keys, summary, spatial = encoders[index]()
                    rows_core = model.rows_core(core_input)
                else:
                    (lane, step), (_, keys, summary, spatial) = places[index], encoded[index]
                    rows_core = core_values[lane, step]
                    if train:
                        rows_core.requires_grad_()
                counts = head_counts(plan)
                names = ['decision']+[name for name in ('unit', 'slot', 'target', 'angle', 'cell', 'offset', 'pace', 'delay')
                                      if name in plan['categories']]
                factors = model.stager.stage(loss_factors(model.config, rows, counts, names))
                if train:
                    output = teacher_heads(model, rows_core, {'keys': keys, 'summary': summary, 'map': spatial, **position}, plan,
                                           loss_only=True, distributions=production)
                    losses = head_losses(model, rows, output['by_head'], None, factors)
                    decision = output['predictions'][0][2]
                    by_head = {name: output['by_head'][name] for name in names}
                    weighted = losses
                    if merge:
                        weighted = self.row_weights.kl_weight*self.control_loss(rows, plan, output, references[index], originals[index], control_sums)
                    elif ppo:
                        policies = output, olds[index]
                        mine, old = ((self.control_heads(policy, plan) for policy in policies) if self.row_weights.ppo_control_only
                                     else (policy['by_head'] for policy in policies))
                        weighted = self.ppo_loss(rows, losses, mine, old, factors, ppo_sums)
                    elif self.row_weights is not None:
                        row_weights = self.row_weights(rows)
                        totals['weighted_rows'] += int((row_weights != self.row_weights.human).sum())
                        totals['row_weight_sum'] += float(row_weights.sum())
                        weighted = losses*model.stager.stage({'w': (row_weights, 'float')})['w']
                    if kl:
                        games = model.stager.stage({'g': (self.row_weights.game_rows(rows), 'float')})['g']
                        # What is made is held by the production term alone, not to the update before.
                        policies = output, references[index]
                        mine, reference = ((self.control_heads(policy, plan) for policy in policies) if production
                                           else (policy['by_head'] for policy in policies))
                        logp = sum(mine.values()).float()
                        r = sum(reference.values())-logp
                        penalty = torch.nn.functional.huber_loss(r, torch.zeros_like(r), reduction='none',
                                                                 delta=RowWeights.KL_HUBER)*games
                        weighted = weighted+self.row_weights.kl_weight*penalty
                        kl_sums.append(torch.stack([penalty.detach().sum(), games.sum()]))
                        # Diagnostic only (16 Dec): where the anchor's distance sits, by head, command kind and
                        # minute. Per row: the penalty, then each head's log ratio (reference - current).
                        heads = [name for name in mine if name in reference]
                        kl_rows_by_part.append((rows, heads, torch.stack(
                            [penalty.detach(), games]+[(reference[name]-mine[name].detach().float())*games
                                                       for name in heads])))
                    if production:
                        weighted = weighted+self.row_weights.production_weight*self.production_loss(
                            rows, plan, output, originals[index], production_sums)
                    objective = weighted.sum()
                    if kl and output.get('expected_waits') is not None:
                        waits, usual = output['expected_waits'], references[index]['expected_waits']
                        drift = (waits.mean()/usual.mean()).log()
                        objective = objective+self.row_weights.rate_weight*len(waits)*drift**2
                        rate_sums.append(torch.stack([waits.detach().sum(), usual.sum()]))
                    self.scaler.scale(objective/rows_total).backward()
                    if not memory_free:
                        pieces.append(rows_core.grad)
                else:
                    output = teacher_heads(model, rows_core, {'keys': keys, 'summary': summary, 'map': spatial, **position}, plan,
                                           loss_only=True, position_metrics=True, distributions=merge)
                    by_head = output['by_head']
                    if merge:  # The held-out distances from the mix.
                        self.production_loss(rows, plan, output, originals[index], production_sums)
                        self.control_loss(rows, plan, output, references[index], originals[index], control_sums)
                    losses = head_losses(model, rows, by_head, None, factors)
                    decision = output['predictions'][0][2]
                    if 'position_errors' in output:
                        position_errors.append((part, *output['position_errors']))
                    wait_sums.append(output['wait_probability'].sum())
                decisions.append(decision.detach())
                losses_by_part.append(losses.detach())
                heads_by_part.append({name: value.detach() for name, value in by_head.items()})
                counts_by_part.append(counts)
                factors_by_part.append(factors)
            if train:
                if parts and not memory_free:
                    core.backward(torch.zeros_like(core).index_put_((lane_index, step_index), torch.cat(pieces)))
                    for encode, leaves in zip(encoders, encoded):
                        driven = [(out, leaf.grad) for out, leaf in zip(encode(), leaves) if leaf.grad is not None]
                        torch.autograd.backward(*zip(*driven))
                if self.ranks.rank == 0:  # Once per update, not once per rank.
                    regularization = model.regularization_loss()
                    if regularization.requires_grad:
                        self.scaler.scale(regularization).backward()
                self.ranks.reduce_gradients(self.parameter_list)
                self.scaler.unscale_(self.optimizer)
                # Under loss scaling an overflow is expected occasionally: the
                # scaler skips that step and lowers its scale instead.
                # The delay head is clipped by itself: its gradient never changes the other weights' step.
                torch.nn.utils.clip_grad_norm_(self.delay_weights, 5, error_if_nonfinite=not self.fp16, foreach=True)
                norm = torch.nn.utils.clip_grad_norm_(self.other_weights, 5, error_if_nonfinite=not self.fp16,
                                                      foreach=True)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.step_count += 1
                totals['updates'] = 1
        if losses_by_part:
            guesses = torch.cat(decisions).cpu().numpy()
            # After the rows: the gradient norm.
            values = torch.cat(losses_by_part+([norm.reshape(1).to(losses_by_part[0].dtype)] if norm is not None else []))
        else:  # This rank's share of a small final update was empty; it still joined the update.
            guesses = np.zeros(0, dtype=np.int64)
            values = norm.reshape(1).float() if norm is not None else torch.zeros(0)
        values = values.cpu().numpy()
        start = 0
        for index, (part, row_losses) in enumerate(zip(parts, np.split(values, np.cumsum([len(p['rows']) for p in parts])))):
            rows = part['rows']
            self._count(totals, rows, guesses[start:start+len(rows)], row_losses)
            self._outliers(totals, part, row_losses, (heads_by_part[index], counts_by_part[index]), train, split)
            start += len(rows)
            totals['microbatches'] += 1
            totals['entity_pair_work'] += len(rows)*part['entity_count']**2
        self._count_heads(totals, heads_by_part, factors_by_part, counts_by_part)
        if wait_sums:
            totals['expected_defers'] += float(torch.stack(wait_sums).sum())
        if train and kl_sums:  # One transfer: KL summed over the game rows, and their count.
            kl_total, kl_rows = torch.stack(kl_sums).sum(dim=0).cpu().tolist()
            totals['kl_sum'] += kl_total
            totals['kl_rows'] += int(kl_rows)
        if train and kl_rows_by_part:
            self._kl_breakdown(totals, kl_rows_by_part)
        # One transfer each: the production KL (unweighted) summed over the game rows, by part, and their count; a merge's KL of control.
        for term, names, sums in (('production', getattr(self, 'production_names', ()), production_sums),
                                  ('control', ('orders', 'arguments', 'waits'), control_sums)):
            if sums:
                *by_part, rows_ = torch.stack(sums).sum(dim=0).cpu().tolist()
                totals[term+'_rows'] += int(rows_)
                totals[term+'_kl'] += sum(by_part)
                for name, value in zip(names, by_part):
                    totals[term+'_kl:'+name] += value
        if train and rate_sums:  # Mean expected wait, here and the reference's: their ratio is the order rate's drift.
            totals['expected_wait'], totals['reference_wait'] = torch.stack(rate_sums).sum(dim=0).cpu().tolist()
        if train and ppo_sums:  # One transfer: game rows, rows any head clipped, decision |log ratio|, objective.
            rows_, clipped, drift, objective = torch.stack(ppo_sums).sum(dim=0).cpu().tolist()
            totals['ppo_rows'] += int(rows_)
            totals['ppo_clipped'] += int(clipped)
            totals['ppo_abs_log_ratio'] += drift
            totals['ppo_objective'] += objective
        if position_errors:  # One transfer for the whole update.
            sizes = [len(expected) for _, expected, _ in position_errors]
            errors = torch.stack([torch.cat([e for _, e, _ in position_errors]),
                                  torch.cat([m for _, _, m in position_errors])]).cpu().numpy()
            for (part, _, _), expected, mode in zip(position_errors, *(np.split(e, np.cumsum(sizes)[:-1]) for e in errors)):
                position_report(totals, part, expected, mode)
        if norm is not None:
            norm = float(values[-1])
            if math.isfinite(norm):
                totals['gradient_norm'] = norm
            else:
                totals['skipped_updates'] = 1
        return totals

    def _outliers(self, totals, part, row_losses, heads, train, split=None):
        """Record decisions above OUTLIER_NLL with their per-head terms."""
        rows = part['rows']
        extreme = np.flatnonzero(~(row_losses[:len(rows)] <= OUTLIER_NLL))  # NaN counts as extreme
        if not len(extreme):
            return
        by_head, counts = heads
        values = {name: value[extreme].float().cpu().numpy() for name, value in by_head.items()}
        for slot, row in enumerate(extreme):
            source = rows[row]
            frame = source.get('frame')
            terms = loss_terms(self.model.config, source['target'], {name: value[slot] for name, value in values.items()},
                               {name: count[row] for name, count in counts.items()})
            self.outliers.append({'split': 'train' if train else split or 'validation', 'update': self.step_count,
                                  'match_key': source.get('match_key'), 'player': source.get('player'), 'frame': frame,
                                  'minute': None if frame is None else frame/3600,
                                  'rating': source.get('rating'), 'nll': float(row_losses[row]),
                                  'terms': terms, 'target': _plain(source['target']), 'after_update': bool(train)})
            totals['outliers'] += 1
            totals['outlier_loss_sum'] += float(row_losses[row])

    def _count_heads(self, totals, heads, factors, counts):
        """Each head's part of loss_sum, and the rows that train it (head:<name>:loss_sum, :rows). One transfer."""
        torch, sums = self.torch, {}
        for name in dict.fromkeys(name for part in heads for name in part):
            sums[name] = -sum((part[name].float()*(1. if name == 'decision' else factor[name])).sum()
                              for part, factor in zip(heads, factors) if name in part)
            totals['head:'+name+':rows'] += sum(int(np.count_nonzero(part[name])) for part in counts if name in part)
        if sums:
            for name, value in zip(sums, torch.stack(list(sums.values())).cpu().tolist()):
                totals['head:'+name+':loss_sum'] += value

    def _kl_breakdown(self, totals, kl_rows_by_part):
        """Diagnostic: the game rows' anchor penalty by command kind and minute band (kl_kind:<kind>:sum/rows,
        kl_minute:<band>:sum/rows), and per head the summed log ratio and its square/2 (kl_head:<head>:sum, :sq;
        the Huber penalty applies to the heads' total, so the heads' squares need not add up to it)."""
        names = [f'{low:02d}-{high:02d}' if high is not None else f'{low:02d}+' for low, high in PHASES]
        for rows, heads, values in kl_rows_by_part:
            values = values.cpu().numpy().astype(np.float64)
            penalty, games = values[0], values[1] > 0
            if not games.any():
                continue
            for name, ratio in zip(heads, values[2:]):
                totals['kl_head:'+name+':sum'] += float(ratio[games].sum())
                totals['kl_head:'+name+':sq'] += float((ratio[games]**2).sum()/2)
                totals['kl_head:'+name+':rows'] += int((ratio[games] != 0).sum())
            for row, value, game in zip(rows, penalty, games):
                if not game:
                    continue
                kind = row['target']['kind']
                totals['kl_kind:'+kind+':sum'] += float(value)
                totals['kl_kind:'+kind+':rows'] += 1
                if row.get('frame') is not None:
                    band = names[int(np.searchsorted([bounds[1] for bounds in PHASES[:-1]], row['frame']/3600,
                                                     side='right'))]
                    totals['kl_minute:'+band+':sum'] += float(value)
                    totals['kl_minute:'+band+':rows'] += 1

    def _count(self, totals, rows, predicted, row_losses):
        """Per-row decision statistics of one microbatch, vectorised; same sums and order."""
        kinds = self.model.reference.kinds
        targets = [row['target'] for row in rows]
        labels = np.fromiter((kinds.index(t['kind']) for t in targets), dtype=np.int64, count=len(rows))
        hits = predicted == labels
        totals['loss_sum'] += float(row_losses.sum())
        totals['decisions'] += len(rows)
        totals['correct'] += int(hits.sum())
        # Per rating band: whether the scarce high-rated players' decisions improve, not just the average.
        for band, loss, hit in zip((rating_band(row.get('rating')) for row in rows), row_losses, hits):
            totals['rating:'+band+':decisions'] += 1
            totals['rating:'+band+':loss_sum'] += float(loss)
            totals['rating:'+band+':correct'] += int(hit)
        # Per acting general: in mixed China matches both players are supervised.
        for general, loss, hit in zip((row.get('general', '<unknown>') for row in rows), row_losses, hits):
            totals['general:'+general+':decisions'] += 1
            totals['general:'+general+':loss_sum'] += float(loss)
            totals['general:'+general+':correct'] += int(hit)
        timed = np.fromiter((row['frame'] is not None for row in rows), dtype=bool, count=len(rows))
        if timed.any():  # prepared shards record each event's source frame
            minutes = np.array([row['frame']/3600 for row, keep in zip(rows, timed) if keep])
            buckets = np.searchsorted([bounds[1] for bounds in PHASES[:-1]], minutes, side='right')
            names = [f'{low:02d}-{high:02d}' if high is not None else f'{low:02d}+' for low, high in PHASES]
            # bincount adds in row order, as the per-row loop did.
            loss_sums = np.bincount(buckets, weights=row_losses[timed].astype(np.float64), minlength=len(PHASES))
            counts = np.bincount(buckets, minlength=len(PHASES))
            correct = np.bincount(buckets, weights=hits[timed], minlength=len(PHASES))
            for index in np.flatnonzero(counts):
                bucket = 'minute:'+names[index]+':'
                totals[bucket+'decisions'] += int(counts[index])
                totals[bucket+'loss_sum'] += float(loss_sums[index])
                totals[bucket+'correct'] += int(correct[index])
        for category, members in (('defers', labels == 0), ('commands', labels != 0)):
            if members.any():  # A category's counters exist once it has a row.
                totals[category] += int(members.sum())
                totals[category+'_correct'] += int(hits[members].sum())
        totals.update('kind:'+t['kind'] for t in targets)

    @property
    def lr(self):
        return self.mirror.lr

    def set_lr(self, lr):
        # The mirror's rate is what checkpoints save and resumes restore.
        self.mirror.lr = lr
        for group in self.optimizer.param_groups:
            group['lr'] = group['factor']*lr

    def lane_arrays(self):
        """This process's training lanes' LSTM state: {'lane_h0': (lanes, W), 'lane_c0': ..., ...}."""
        return {f'lane_{kind}{layer}': value.detach().cpu().numpy() for layer, pair in enumerate(self.states.get('train', ()))
                for kind, value in zip('hc', pair)}

    def save(self, path, metadata, lanes=None):
        """lanes: every training lane's state (global_lanes); this process's own by default."""
        def host(tensor):
            return tensor.detach().cpu().numpy()
        weights, first, second, steps = {}, {}, {}, {}
        for name, parameter in self.model.weights.items():
            weights[name] = host(parameter)
            state = self.optimizer.state.get(parameter)
            steps[name] = int(state['step'].item()) if state else 0
            # A parameter Adam has not stepped has no state yet: its moments are zero.
            first[name] = host(state['exp_avg']) if state else np.zeros_like(weights[name])
            second[name] = host(state['exp_avg_sq']) if state else np.zeros_like(weights[name])
        rng = {'torch': self.torch.get_rng_state().tolist(),
               'cuda': [state.tolist() for state in self.torch.cuda.get_rng_state_all()] if self.torch.cuda.is_available() else [],
               'python': random.getstate(),
               'numpy': [item.tolist() if isinstance(item, np.ndarray) else item for item in np.random.get_state()]}
        if self.fp16:
            metadata = {**metadata, 'event_grad_scaler': self.scaler.state_dict()}
        document = {'config': self.reference.config, 'optimizer_step': self.step_count, 'optimizer_lr': self.lr,
                    'metadata': {**metadata, 'event_rng': rng, 'event_optimizer_steps': steps}}
        write_checkpoint(path, document, weights, first, second, self.lane_arrays() if lanes is None else lanes)

    def restore_lanes(self, path, part_lanes=1):
        """This rank's training lanes' LSTM state from a checkpoint (none saved: lanes start from zero)."""
        torch = self.torch
        with np.load(path, allow_pickle=False) as archive:
            if 'lane_h0' not in archive:
                return
            arrays = {name: archive[name] for name in archive.files if name.startswith('lane_')}
        rank, world = self.ranks.share or (0, 1)
        arrays = rank_lanes(arrays, part_lanes, rank, world)
        self.states['train'] = [tuple(torch.tensor(arrays[f'lane_{kind}{layer}'], dtype=self.model.dtype,
                                                   device=self.model.device) for kind in 'hc')
                                for layer in range(len(arrays)//2)]

    def restore_scaler(self, metadata):
        if self.fp16:
            self.scaler.load_state_dict(metadata['event_grad_scaler'])

    def restore_rng(self, metadata):
        rng = metadata['event_rng']
        def tuples(value):
            return tuple(tuples(item) for item in value) if isinstance(value, list) else value
        random.setstate(tuples(rng['python']))
        state = rng['numpy']
        np.random.set_state((state[0], np.array(state[1], dtype=np.uint32), *state[2:]))
        self.torch.set_rng_state(self.torch.tensor(rng['torch'], dtype=self.torch.uint8))
        if rng['cuda'] and self.model.device.type == 'cuda':
            self.torch.cuda.set_rng_state_all([self.torch.tensor(state, dtype=self.torch.uint8) for state in rng['cuda']])


def order_length_band(distance):
    if distance is None:
        return 'no_units'
    low = 0
    for high in ORDER_LENGTH_BANDS:
        if distance < high:
            return f'{low}-{high}'
        low = high
    return f'{low}+'


def position_report(totals, part, expected, mode):
    """Distance-to-click counters for one microbatch's position rows (pixels; ~10 world units each).

    expected: the predicted distribution's mean distance to the human's pixel; mode: the
    most likely pixel's distance. Teacher-forced: the kind, units and earlier arguments are
    the human's, so this scores where the model would click for the same order.
    """
    plan, rows = part['plan'], part['rows']
    kinds = [rows[plan['command_rows'][i]]['target']['kind'] for i in plan['spatial_rows']]
    for kind, length, e, m in zip(kinds, plan['order_distances'], expected, mode):
        groups = ['position:'+kind+':']
        if kind in MOVEMENT_KINDS:
            groups.append('position_length:'+order_length_band(length)+':')
        for group in groups:
            totals[group+'orders'] += 1
            totals[group+'expected_sum'] += float(e)
            totals[group+'mode_sum'] += float(m)
            for radius in CLICK_RADII:
                totals[group+f'mode_within_{radius}'] += int(m <= radius)


def position_summary(counts, prefix):
    names = sorted({key.split(':')[1] for key in counts if key.startswith(prefix+':')})
    result = {}
    for name in names:
        key = prefix+':'+name+':'
        orders = max(1, counts[key+'orders'])
        result[name] = {'orders': counts[key+'orders'], 'mean_expected_pixels': counts[key+'expected_sum']/orders,
                        'mean_mode_pixels': counts[key+'mode_sum']/orders,
                        **{f'mode_within_{radius}': counts[key+f'mode_within_{radius}']/orders for radius in CLICK_RADII}}
    return result


def memorised(validation, probe):
    """How much higher the loss is on validation matches than on the probe's training matches, in all and by base faction.

    The two sets are different games, so the level means little: what has grown since the first pass is memorised."""
    def loss(summary, base):
        groups = [group for name, group in summary['by_general'].items() if name.split()[0] == base]
        decisions = sum(group['decisions'] for group in groups)
        return sum(group['mean_nll']*group['decisions'] for group in groups)/decisions if decisions else None
    result = {'all': validation['mean_nll']-probe['mean_nll']}
    for base in sorted({name.split()[0] for name in (*validation['by_general'], *probe['by_general'])}):
        held, met = loss(validation, base), loss(probe, base)
        if held is not None and met is not None:
            result[base] = held-met
    return {name: round(value, 4) for name, value in result.items()}


def summarize(counts):
    phases = sorted({key.split(':')[1] for key in counts if key.startswith('minute:')})
    by_minute = {name: {'decisions': counts['minute:'+name+':decisions'],
                        'mean_nll': counts['minute:'+name+':loss_sum']/max(1, counts['minute:'+name+':decisions']),
                        'decision_accuracy': counts['minute:'+name+':correct']/max(1, counts['minute:'+name+':decisions'])}
                 for name in phases}
    bands = sorted({key.split(':')[1] for key in counts if key.startswith('rating:')})
    by_rating = {name: {'decisions': counts['rating:'+name+':decisions'],
                        'mean_nll': counts['rating:'+name+':loss_sum']/max(1, counts['rating:'+name+':decisions']),
                        'decision_accuracy': counts['rating:'+name+':correct']/max(1, counts['rating:'+name+':decisions'])}
                 for name in bands}
    generals = sorted({key.split(':')[1] for key in counts if key.startswith('general:')})
    by_general = {name: {'decisions': counts['general:'+name+':decisions'],
                         'mean_nll': counts['general:'+name+':loss_sum']/max(1, counts['general:'+name+':decisions']),
                         'decision_accuracy': counts['general:'+name+':correct']/max(1, counts['general:'+name+':decisions'])}
                  for name in generals}
    # Where the loss is: per_decision adds up to mean_nll, mean_nll is over the rows that train the head.
    heads = sorted({key.split(':')[1] for key in counts if key.startswith('head:')})
    by_head = {name: {'rows': counts['head:'+name+':rows'],
                      'mean_nll': counts['head:'+name+':loss_sum']/max(1, counts['head:'+name+':rows']),
                      'per_decision': counts['head:'+name+':loss_sum']/max(1, counts['decisions'])} for name in heads}
    positions = {}
    if any(key.startswith('position:') for key in counts):
        positions = {'position_error': {'by_kind': position_summary(counts, 'position'),
                                        'movement_by_order_length': position_summary(counts, 'position_length')}}
    return {**{k: v for k, v in counts.items() if not k.startswith(('minute:', 'rating:', 'general:', 'head:', 'position:', 'position_length:'))},
            'by_minute': by_minute, 'by_rating': by_rating, 'by_general': by_general, 'by_head': by_head, **positions,
            'mean_nll': counts['loss_sum']/max(1, counts['decisions']),
            'decision_accuracy': counts['correct']/max(1, counts['decisions']),
            # Validation: the model's expected wait share next to the humans' (calibration of acting vs waiting).
            **({'wait_share': counts['defers']/max(1, counts['decisions']),
                'expected_wait_share': counts['expected_defers']/max(1, counts['decisions'])}
               if 'expected_defers' in counts else {}),
            **({'distances': distances(counts)} if 'production_rows' in counts else {}),
            'command_accuracy': counts['commands_correct']/max(1, counts['commands'])}


def distances(counts):
    """RowWeights' production KL and a merge's KL of control, unweighted: a game row's mean, and its parts."""
    return {name: value/max(1, counts[name.split('_')[0]+'_rows']) for name, value in counts.items()
            if name.startswith(('production_kl', 'control_kl'))}


class Progress:
    """One line a minute while training, printed and appended to <run>/progress.jsonl: means since the line before.

    Validation reports are hours apart on a full pass; a run that blows up shows here within minutes (25 Dec 2026)."""
    def __init__(self, path, *, seconds=60, clock=time.monotonic):
        self.path, self.seconds, self.clock = path, seconds, clock
        self.start()

    def start(self):
        self.totals, self.norms, self.began = Counter(), [], self.clock()

    def add(self, update, step, rate):
        self.totals.update({name: update.get(name, 0) for name in ('loss_sum', 'decisions', 'updates', 'skipped_updates')})
        self.totals.update({name: value for name, value in update.items() if name.startswith(('production_', 'control_'))})
        if 'gradient_norm' in update:
            self.norms.append(update['gradient_norm'])
        seconds = self.clock()-self.began
        if seconds < self.seconds or not self.totals['decisions']:
            return
        line = {'update': step, 'lr': rate, 'loss': self.totals['loss_sum']/self.totals['decisions'],
                'gradient_norm': sum(self.norms)/len(self.norms) if self.norms else None,
                'gradient_norm_max': max(self.norms, default=None), 'skipped_updates': self.totals['skipped_updates'],
                'decisions_per_second': self.totals['decisions']/seconds, 'updates': self.totals['updates'],
                **distances(self.totals)}
        line = json.dumps({k: float(f'{v:.5g}') if isinstance(v, float) else v for k, v in line.items()})
        print(line, flush=True)
        with open(self.path, 'a') as stream:
            stream.write(line+'\n')
        self.start()


class EarlyStopping:
    def __init__(self,patience=0,min_delta=0.0,state=None):
        if type(patience) is not int or patience<0 or not math.isfinite(min_delta) or min_delta<0:
            raise ValueError('Invalid early-stopping settings')
        self.patience,self.min_delta=patience,min_delta
        self.best_score,self.best_epoch,self.bad_epochs=None,0,0
        if state:
            if state['patience']!=patience or state['min_delta']!=min_delta:
                raise ValueError('Early-stopping settings changed during resume')
            self.best_score,self.best_epoch,self.bad_epochs=(state[k] for k in ('best_score','best_epoch','bad_epochs'))

    def observe(self,epoch,score):
        if not math.isfinite(score):raise ValueError('Nonfinite validation loss')
        improved=self.best_score is None or score<self.best_score-self.min_delta
        if improved:self.best_score,self.best_epoch,self.bad_epochs=score,epoch,0
        else:self.bad_epochs+=1
        return improved

    @property
    def stopped(self):return bool(self.patience and self.bad_epochs>=self.patience)

    def state(self):
        return dict(patience=self.patience,min_delta=self.min_delta,best_score=self.best_score,
                    best_epoch=self.best_epoch,bad_epochs=self.bad_epochs)


class LearningRate:
    """The learner's rate at every update.

    Three independent parts, multiplied:
    - warmup: a linear ramp over the first `warmup` updates (Adam's second moments are
      empty then, and the clipped first steps are the least reliable of the run);
    - schedule: 'constant'; 'cosine' from the peak to min_lr over `horizon` updates,
      for runs with a planned length; or 'step': x step_factor from update `horizon` on
      (SCC's recipe: 1e-3, then 1e-4, notes/plan.md §3);
    - plateau: `decay` each time `patience` consecutive validation rounds fail to improve
      on the best score, then `cooldown` rounds that are not counted. One bad round is
      usually a loss spike, not a plateau (v10 round 3, 11 Nov 2026), so patience
      defaults to 2; an improving round clears the count.
    min_lr floors the decayed rate, not the warmup ramp. The rate is a pure function of
    the update count and state(), so a resume continues it exactly.
    """
    SCHEDULES=('constant','cosine','step')

    def __init__(self,peak,*,warmup=0,schedule='constant',horizon=0,min_lr=0.0,decay=1.0,patience=2,cooldown=0,
                 step_factor=0.1,state=None):
        if (not math.isfinite(peak) or peak<=0 or schedule not in self.SCHEDULES or not 0<=min_lr<=peak or not 0<decay<=1
                or any(type(v) is not int or v<0 for v in (warmup,horizon,cooldown)) or type(patience) is not int or patience<1
                or (schedule in ('cosine','step') and horizon<1) or not 0<step_factor<=1):
            raise ValueError('Invalid learning-rate schedule')
        self.peak,self.warmup,self.schedule,self.horizon,self.step_factor=peak,warmup,schedule,horizon,step_factor
        self.min_lr,self.decay,self.patience,self.cooldown=min_lr,decay,patience,cooldown
        self.scale,self.bad_rounds,self.cooling=1.0,0,0
        if state:
            self.scale,self.bad_rounds,self.cooling=(state[k] for k in ('scale','bad_rounds','cooling'))

    def settings(self):
        """Everything that fixes the rate; None for a plain constant rate."""
        parts={}
        if self.warmup:parts['warmup']=self.warmup
        if self.schedule!='constant':parts.update(schedule=self.schedule,horizon=self.horizon)
        if self.schedule=='step':parts['step_factor']=self.step_factor
        if self.decay!=1.0:parts.update(decay=self.decay,patience=self.patience,cooldown=self.cooldown)
        if parts:parts['min_lr']=self.min_lr
        return parts or None

    def at(self,step):
        """The rate of the update after `step` completed ones."""
        rate=self.peak
        if self.schedule=='cosine':
            rate=self.min_lr+(self.peak-self.min_lr)*.5*(1+math.cos(math.pi*min(1.0,step/self.horizon)))
        elif self.schedule=='step' and step>=self.horizon:
            rate=self.peak*self.step_factor
        rate=max(self.min_lr,rate*self.scale)
        return rate*min(1.0,(step+1)/self.warmup) if self.warmup else rate

    def observe(self,improved):
        """One validation round; True when the plateau multiplier dropped."""
        if self.decay==1.0:return False
        if improved:
            self.bad_rounds=0
            self.cooling=max(0,self.cooling-1)
            return False
        if self.cooling:
            self.cooling-=1
            return False
        self.bad_rounds+=1
        if self.bad_rounds<self.patience:return False
        self.scale*=self.decay
        self.bad_rounds,self.cooling=0,self.cooldown
        return True

    def state(self):
        return dict(scale=self.scale,bad_rounds=self.bad_rounds,cooling=self.cooling)


def global_lanes(shares, part_lanes):
    """Every lane's state in global lane order from each rank's own (event_training_batches.lane_parts:
    rank r holds parts r, r+world, ... in order)."""
    world = len(shares)
    if not shares[0]:
        return {}
    result = {}
    for name in shares[0]:
        parts = sum(len(share[name]) for share in shares)//part_lanes
        result[name] = np.concatenate([shares[part % world][name][(part//world)*part_lanes:(part//world+1)*part_lanes]
                                       for part in range(parts)])
    return result


def rank_lanes(arrays, part_lanes, rank, world):
    """One rank's lanes (its parts, in order) from global_lanes' arrays."""
    result = {}
    for name, value in arrays.items():
        parts = len(value)//part_lanes
        result[name] = np.concatenate([value[part*part_lanes:(part+1)*part_lanes] for part in range(rank, parts, world)])
    return result


def updates_per_epoch(dataset,seed,lanes,steps,epoch=0):
    """Training updates in an epoch: the lane schedule's length (index only, no decoding)."""
    return sum(1 for _ in dataset.lane_schedule('train',seed=seed,epoch=epoch,lanes=lanes,steps=steps))


# Settings that only change a run's speed. The rest must be the same to resume; these may follow the machine, so that a
# run whose rented host dies can go on with another number of cores or GPUs. How an update's rows are grouped (parts,
# pair budget, ranks) changes no more than the order of a sum: the loss is a sum over the whole update's rows.
SPEED_SETTINGS = ('cache_bytes', 'prefetch_batches', 'reader_processes', 'part_lanes', 'pair_budget', 'world_size')


def computed(settings):
    """The settings that decide what a run computes."""
    return {name: value for name, value in settings.items() if name not in SPEED_SETTINGS}


def write_checkpoint(path, document, weights, first, second, extra=None):
    """Write learner state as NeuralPolicy.load reads it: float32 as trained, uncompressed.

    The hashes are NeuralPolicy.weight_hash/identity_hash, which load verifies
    over the float64 values it widens these to. At 53M parameters this takes
    0.6 s, against 25 s for float64 with zlib; a writer thread was measured and
    cost the training thread more than the write it took over.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode()); digest.update(np.ascontiguousarray(weights[name], dtype=np.float64))
    identity = hashlib.sha256(json.dumps(document['config'], sort_keys=True, separators=(',', ':')).encode())
    identity.update(digest.hexdigest().encode())
    document = {**document, 'weight_hash': digest.hexdigest(), 'policy_identity_hash': identity.hexdigest()}
    arrays = {'metadata': np.asarray(json.dumps(document, allow_nan=False))}
    for prefix, values in (('p_', weights), ('m_', first), ('v_', second)):
        arrays.update({prefix+name: value for name, value in values.items()})
    arrays.update(extra or {})
    temporary = path.with_name(path.name+'.part')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def copy_checkpoint(source,target):
    temporary=target.with_name(target.name+'.part')
    shutil.copyfile(source,temporary)
    os.replace(temporary,target)


def restore_best_checkpoint(resume,best,stopper,metadata):
    if not stopper.best_epoch:return
    if best.exists():
        with np.load(best,allow_pickle=False) as archive:
            saved=json.loads(str(archive['metadata']))['metadata']
        state=saved.get('event_early_stopping',{})
        if (saved.get('event_dataset_sha256')==metadata['event_dataset_sha256']
                and state.get('best_epoch')==stopper.best_epoch and state.get('best_score')==stopper.best_score):return
    # Recover a crash between publishing latest.npz and its best.npz copy:
    # latest is still the checkpoint written right after the best round.
    rounds=metadata.get('event_history',[])
    if len(rounds)==stopper.best_epoch and rounds[-1].get('cursor')==metadata['event_cursor']:
        copy_checkpoint(Path(resume),best)
    else:raise ValueError('Best checkpoint is missing/stale and cannot be recovered from this resume point')


def validation_marks(dataset,seed,epoch,lanes,steps,validations):
    """Updates before which the epoch's mid-epoch validations run."""
    if validations==1:return []
    count=updates_per_epoch(dataset,seed,lanes,steps,epoch)
    return sorted({math.ceil(k*count/validations) for k in range(1,validations)}-{0,count})


def train(args, ranks=None):
    """One run, or one rank of a data-parallel run (ranks: DistributedRanks; rank 0 writes every file)."""
    invocation_start = time.monotonic()
    ranks = ranks or SingleProcess()
    leader = ranks.rank == 0
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    guard = {'minimum_ram': args.min_free_ram_mib*1024**2, 'maximum_private': args.max_private_mib*1024**2,
             'minimum_disk': getattr(args, 'min_free_disk_gib', 80)*1024**3,
             'maximum_gpu': getattr(args, 'max_gpu_mib', 9216)*1024**2}
    if min(guard.values()) < 1:
        raise ValueError('Positive resource budgets required')
    if not within_budget(snapshot(output), **guard):
        raise RuntimeError('Event training is waiting for its RAM/disk resource reserve; rerun to resume')
    import torch
    dataset = EventDataset(args.dataset)
    latest = output/'latest.npz'
    pending = output/'latest.npz.next'
    best = output/'best.npz'
    if (latest.exists() or best.exists()) and not args.resume:
        raise ValueError('Output already has a checkpoint; use --resume explicitly')
    settings = {'seed': args.seed, 'lanes': args.lanes, 'unroll': args.unroll, 'part_lanes': args.part_lanes,
                'cache_bytes': args.cache_mib*1024*1024,
                'pair_budget': args.pair_budget, 'device': args.device, 'threads': args.threads, 'lr': args.lr,
                'prefetch_batches': getattr(args, 'prefetch_batches', 1),
                'reader_processes': getattr(args, 'reader_processes', 1),
                'precision': getattr(args, 'precision', 'fp32'), 'compile': getattr(args, 'compile', False),
                'world_size': ranks.world}
    # Validation rounds per epoch: the last at the epoch's end, the others at
    # evenly spaced shuffle-window boundaries. Early stopping and the learning
    # rate schedule count rounds, so patience is in rounds, not epochs.
    validations = getattr(args, 'validations_per_epoch', 1)
    settings['validations_per_epoch'] = validations
    patience,min_delta=getattr(args,'early_stopping_patience',0),getattr(args,'min_delta',0.0)
    if patience:settings['early_stopping']=dict(patience=patience,min_delta=min_delta)
    # The rate at every update (LearningRate): warmup, an optional cosine over the planned
    # run, and a plateau decay counted in validation rounds.
    lr_decay,min_lr=getattr(args,'lr_decay',1.0),getattr(args,'min_lr',0.0)
    lr_schedule,lr_horizon=getattr(args,'lr_schedule','constant'),getattr(args,'lr_horizon_updates',0)
    if lr_schedule=='cosine' and not lr_horizon:
        # The planned run: every epoch of the ceiling, or the update limit when that is sooner.
        if not args.epochs and not args.max_updates:
            raise ValueError('A cosine schedule needs --epochs, --max-updates or --lr-horizon-updates')
        lr_horizon=(args.epochs*updates_per_epoch(dataset,args.seed,args.lanes,args.unroll)
                    if args.epochs else args.max_updates)
        if args.max_updates:lr_horizon=min(lr_horizon,args.max_updates)
    if lr_schedule=='step':
        # SCC's decay point, given in decisions (154M in plan §3), as whole updates of lanes x unroll.
        if not getattr(args,'lr_step_decisions',0):raise ValueError('A step schedule needs --lr-step-decisions')
        lr_horizon=max(1,round(args.lr_step_decisions/(args.lanes*args.unroll)))
    rate_options=dict(warmup=getattr(args,'lr_warmup_updates',0),schedule=lr_schedule,
                      horizon=lr_horizon if lr_schedule in ('cosine','step') else 0,min_lr=min_lr,decay=lr_decay,
                      patience=getattr(args,'lr_patience',2),cooldown=getattr(args,'lr_cooldown',0),
                      step_factor=getattr(args,'lr_step_factor',0.1))
    rates=LearningRate(args.lr,**rate_options)
    if rates.settings():settings['lr_schedule']=rates.settings()
    # Early stopping, LR decay and best.npz follow this validation score (SELECT_ON).
    select_on=getattr(args,'select_on','all')
    if select_on not in SELECT_ON:raise ValueError('Unknown validation selection '+str(select_on))
    if select_on!='all':settings['select_on']=select_on
    # Fine-tuning: weights from this checkpoint, fresh optimizer and schedule.
    init=getattr(args,'init',None)
    validate_only=getattr(args,'validate_only',False)
    if validate_only and not init:raise ValueError('--validate-only scores an --init checkpoint')
    if init:settings['init_sha256']=_digest(Path(init))
    if getattr(args,'only',None):settings['only']=args.only
    lr_factors={name:float(factor) for name,_,factor in (item.partition('=') for item in getattr(args,'lr_factor',None) or ())}
    if any(not 0<factor<=100 for factor in lr_factors.values()):raise ValueError('Invalid --lr-factor')
    if lr_factors:settings['lr_factors']=lr_factors
    stopper=EarlyStopping(patience,min_delta)
    if (args.epochs<0 or (args.epochs==0 and patience==0)
            or min(args.checkpoint_seconds, args.cache_mib, args.lanes, args.unroll, args.part_lanes, args.threads,
                   args.pair_budget) <= 0
            or not math.isfinite(args.checkpoint_seconds) or args.max_updates < 0 or args.seed < 0
            or not 0 <= settings['prefetch_batches'] <= 2 or settings['reader_processes'] < 1
            or type(validations) is not int or validations < 1 or args.lanes % (args.part_lanes*ranks.world)):
        raise ValueError('Invalid run budget')
    if (not math.isfinite(args.lr) or args.lr <= 0 or args.min_free_ram_mib < 1
            or args.max_private_mib < 1 or not 0 < lr_decay <= 1 or not 0 <= min_lr <= args.lr
            or (lr_decay != 1.0 and not patience)):
        raise ValueError('Invalid optimizer/model/resource configuration')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    # validations_done: this epoch's mid-epoch rounds already run.
    epoch, cursor, validations_done, previous = 0, 0, 0, {}
    if args.resume:
        reference, optimizer, document = NeuralPolicy.load(args.resume)
        previous = document['metadata']
        if previous['event_dataset_sha256'] != dataset.digest or computed(previous['event_settings']) != computed(settings):
            raise ValueError('Resume requires identical data, sampler, optimizer and runtime settings')
        epoch = previous['event_cursor']['epoch']
        cursor = previous['event_cursor']['position']
        validations_done = previous['event_cursor']['validations']
        stopper=EarlyStopping(patience,min_delta,previous.get('event_early_stopping'))
        rates=LearningRate(args.lr,**rate_options,state=previous.get('event_lr_state'))
        if leader:
            restore_best_checkpoint(args.resume,best,stopper,previous)
        ranks.barrier()
    elif init:
        reference, _, _ = NeuralPolicy.load(init)
        added = dataset.config.get('delay_bins')
        if added and 'delay_bins' not in reference.config and {**reference.config, 'delay_bins': added} == dataset.config:
            # The delay head joins a model that has none: everything else is the checkpoint's.
            trained, reference = reference, NeuralPolicy(dataset.config, args.seed)
            for name, parameter in trained.parameters.items():
                reference.parameters[name].data[:] = parameter.data
            reference.snapshot_rate = trained.snapshot_rate
        if dataset.config.get('own_state') and 'own_state' not in reference.config:
            from event_policy import with_own_state
            reference = with_own_state(reference, args.seed)
        if reference.config != dataset.config:
            raise ValueError('--init checkpoint has a different model or feature configuration than the dataset')
        optimizer = Adam(reference.parameters, args.lr)
    else:
        reference, optimizer = NeuralPolicy(dataset.config, args.seed), None
        optimizer = Adam(reference.parameters, args.lr)
    if feature_identity(reference) != dataset.key:
        raise ValueError('Event data use a different feature/label implementation')
    # The no-op rows' rate after thinning, as live play reads it from the checkpoint (the pace report needs it).
    reference.snapshot_rate = dataset.snapshot_rate
    learner = EventLearner(reference, optimizer, device=args.device, threads=args.threads, pair_budget=args.pair_budget,
                           precision=settings['precision'], compile_encoder=settings['compile'], ranks=ranks, only=getattr(args, 'only', None),
                           lr_factors=lr_factors)
    if getattr(args, 'advantages', None):
        learner.row_weights = RowWeights(args.advantages)
        if learner.row_weights.kl_weight > 0:
            learner.set_kl_reference(learner.row_weights.kl_reference)
        if learner.row_weights.weighting == 'ppo':
            if learner.kl_model is not None and learner.row_weights.ppo_old == learner.row_weights.kl_reference:
                learner.old_model = learner.kl_model
            else:
                learner.set_old_policy(learner.row_weights.ppo_old)
        if learner.row_weights.production_weight > 0:
            learner.set_production_reference(learner.row_weights.production_reference, learner.row_weights.production_groups)
        learner.model.delay_shapes_core = learner.row_weights.delay_into_core
    if ranks.world > 1:  # Same seed or checkpoint: every rank must start from identical weights.
        weights = hashlib.sha256()
        for name in sorted(reference.parameters):
            weights.update(name.encode()); weights.update(np.ascontiguousarray(reference.parameters[name].data).tobytes())
        ranks.same(weights.hexdigest())
    # Inline and reader-process preparation use this same specification.
    spec = PreparationSpec(dataset.config, dataset.key, float_dtype=learner.model.float_dtype,
                           device_type=learner.model.device_type)
    if not within_budget(snapshot(output, learner.model), **guard):
        raise RuntimeError('Event model allocation reached its resource boundary; rerun to resume')
    if previous:
        learner.restore_rng(previous)
        learner.restore_scaler(previous)
        learner.restore_lanes(args.resume, args.part_lanes)
    sources = Path(__file__).parent
    names = ('train_events.py', 'event_resources.py', 'event_training_batches.py', 'own_state.py', 'event_policy.py',
             'event_schedule.py', 'build_placement.py', 'unit_tasks.py', 'event_store.py', 'event_dataset.py', 'replay_events.py',
             'generals_policy.py', 'torch_policy_v3.py', 'torch_training_inputs.py', 'generals_identity.py',
             'network_alphastar.py', 'relative_positions.py', 'ground_distance.py', 'construction_bearings.py', 'order_cleaning.py',
             'nn_numpy.py', 'production.py', 'training_legality.py', 'training_preparation.py', 'tensor_replay_store.py', 'prepared_io.py',
             'replay_sequences.py', 'replay_actions.py')
    code_hashes = {name: _digest(sources/name) for name in names}
    if previous:
        before = previous.get('event_code') or {}
        changed = {name for name in {*before, *code_hashes} if before.get(name) != code_hashes.get(name)}
        if changed-set(getattr(args, 'accept_code_change', None) or ()):
            raise ValueError(f'Event training implementation changed ({", ".join(sorted(changed))}); start a separately '
                             'identified run, or name the files whose change computes the same with --accept-code-change')
    # The games themselves are named by the dataset's hash: listing each one's source here was 56% of v16's checkpoints.
    metadata = {'event_dataset_sha256': dataset.digest, 'event_settings': settings,
                'event_code': code_hashes,
                # Live play needs the rate after thinning (NeuralPolicy.load).
                'event_snapshot_rate': dataset.snapshot_rate,
                'deployment': dataset.document.get('deployment'), 'event_cursor': {}}
    metadata['event_match_partitions'] = {e['match_key']: e['split'] for e in dataset.entries}
    metadata['event_resource_limits'] = guard
    if not previous and leader:
        metadata['event_cursor'] = {'epoch': 0, 'position': 0, 'validations': 0}
        learner.save(output/'initial.npz', metadata)
        with zipfile.ZipFile(output/'sources.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(sources/name, name)
    history = list(previous.get('event_history', []))
    # Training counts since the last validation round. Saved counts are already
    # merged across ranks, so only rank 0 carries them on.
    round_counts = Counter(previous.get('event_round_counts', {}) if leader else {})
    share = {'share': ranks.share} if ranks.share else {}
    counts, start, checkpoint_time = Counter(), time.monotonic(), time.monotonic()
    setup_seconds = start-invocation_start
    stop_requested = False
    stop_file = Path(args.stop_file) if getattr(args, 'stop_file', None) else None

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    original_handler = signal.signal(signal.SIGINT, request_stop)

    def checkpoint():
        """Every rank calls this at the same update; rank 0 writes."""
        metadata['event_cursor'] = {'epoch': epoch, 'position': cursor, 'validations': validations_done}
        metadata['event_history'] = history
        metadata['event_round_counts'] = dict(ranks.merge(round_counts))
        metadata['event_early_stopping'] = stopper.state()
        metadata['event_lr_state'] = rates.state()
        if getattr(learner, 'outliers', None):  # Each rank its own file: outliers are reports, not run state.
            name = 'outliers.jsonl' if ranks.world == 1 else f'outliers-rank{ranks.rank}.jsonl'
            with open(output/name, 'a') as stream:
                stream.writelines(json.dumps(record)+'\n' for record in learner.outliers)
            learner.outliers.clear()
        lanes = global_lanes(ranks.gather(learner.lane_arrays()), args.part_lanes)
        if not leader:
            return
        # latest.npz stays in place until its successor is complete.
        learner.save(pending, metadata, lanes)
        if latest.exists():
            os.replace(latest, output/'previous.npz')
        os.replace(pending, latest)
        if learner.model.device.type == 'cuda':
            # GPU headroom since the last checkpoint (17 Nov 2026: v11 big at batch 512 ran out twice).
            torch = learner.torch
            print(json.dumps({'checkpoint_update': learner.step_count,
                              'gpu_peak_mib': round(torch.cuda.max_memory_allocated()/2**20),
                              'gpu_total_mib': round(torch.cuda.get_device_properties(learner.model.device).total_memory/2**20)}),
                  flush=True)
            torch.cuda.reset_peak_memory_stats()

    def stopping():
        return stop_requested or (stop_file and stop_file.exists())

    def train_segment(mark):
        """Train from the cursor until update `mark` (None: the epoch's end).

        True when the epoch's data ran out; otherwise stopped at the mark, or
        with the reason in status. The update at the mark is left for the
        stream reopened after validation, as a resume would leave it.
        """
        nonlocal cursor, status, checkpoint_time
        progress = Progress(output/'progress.jsonl') if leader else None  # A rank's own share with several.
        stream = learner.staged(prepared_batches(dataset, 'train', spec=spec, pair_budget=args.pair_budget,
                reader=reader, seed=args.seed, epoch=epoch, lanes=args.lanes, steps=args.unroll, part_lanes=args.part_lanes,
                cache_bytes=settings['cache_bytes'], cursor=cursor, **share))
        try:
            for update_inputs, following in stream:
                # following is the update after this one.
                if mark is not None and following-1 >= mark:
                    return False
                resources = snapshot(output, learner.model)
                interrupted, short = ranks.any(stopping(), not within_budget(resources, **guard))
                if interrupted:
                    status = 'interrupted'
                    return False
                if not resource_log or time.monotonic()-start-resource_log[-1]['seconds'] >= 10 or short:
                    resource_log.append({'seconds': time.monotonic()-start, **resources})
                if short:
                    status = 'resource_limit'
                    return False
                rate = rates.at(learner.step_count)
                learner.set_lr(rate)
                try:
                    update = learner.run(update_inputs, train=True)
                except learner.torch.OutOfMemoryError:
                    update = None  # Retried outside the handler, so the traceback's tensors are freed first.
                if update is None:
                    # Under the Windows/HIP cap a fragmented cache can refuse an allocation that fits once the
                    # cached blocks are handed back (16 Nov 2026: 9.0 GB allocated + 2.0 GB cached-but-free, 1.07
                    # GB asked). One flush and retry; a second refusal is a real shortage and raises.
                    learner.optimizer.zero_grad(set_to_none=True)
                    learner.torch.cuda.empty_cache()
                    print('out of memory: flushed the allocator cache and retried the update', file=sys.stderr, flush=True)
                    update = learner.run(update_inputs, train=True)
                counts.update(update); round_counts.update(update)
                if progress:
                    progress.add(update, learner.step_count, rate)
                cursor = following
                interrupted, due = ranks.any(stop_requested, time.monotonic()-checkpoint_time >= args.checkpoint_seconds)
                if interrupted:
                    status = 'interrupted'
                    return False
                if due:
                    checkpoint(); checkpoint_time = time.monotonic()
                if args.max_updates and learner.step_count >= args.max_updates:
                    status = 'update_limit'
                    return False
            return True
        finally:
            stream.close()

    def scored(split):
        """Merged counts of a split's whole episodes in order, every lane from a zero state (plan §2); None when interrupted."""
        nonlocal status
        cuda, totals = learner.model.device.type == 'cuda', Counter()
        learner.reset_lanes(split)
        stream = learner.staged(prepared_batches(dataset, split, spec=spec, pair_budget=args.pair_budget,
                reader=reader, seed=args.seed, epoch=0, lanes=args.lanes, steps=args.unroll, part_lanes=args.part_lanes,
                cache_bytes=settings['cache_bytes'], shuffle=False, **share))
        try:
            for update_inputs, _ in stream:
                resources = snapshot(output, learner.model)
                interrupted, short = ranks.any(stopping(), not within_budget(resources, **guard))
                if interrupted or short:
                    status = 'interrupted' if interrupted else 'resource_limit'
                    resource_log.append({'seconds': time.monotonic()-start, **resources})
                    return None
                totals.update(learner.run(update_inputs, train=False, split=split))
        finally:
            stream.close()
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        return ranks.merge(totals)

    def validation_round(fraction):
        """Validate, record the round and adjust the schedule; None when interrupted, else improved."""
        nonlocal round_counts, resumed_round
        if learner.model.device.type == 'cuda':
            torch.cuda.synchronize()
            # Hand training's cached blocks back before validation's differently shaped batches, and validation's
            # back after it. Windows/HIP never fails an allocation past VRAM: it spills to system RAM (up to 11 GB
            # on the 12 GB Radeon, 16 Nov 2026), so the caching allocator never frees on its own.
            torch.cuda.empty_cache()
        train_seconds = time.monotonic()-round_start
        validation_start = time.monotonic()
        validation = scored('validation')
        if validation is None:
            return None
        # The round's training loss is no yardstick for memorising: an average while the weights changed, over other games.
        probe = scored('probe') if getattr(args, 'probe', False) else {}
        if probe is None:
            return None
        if not validation['decisions'] and patience:
            raise ValueError('Validation split contains no supervised decisions')
        history.append({'epoch': epoch+1, 'round': len(history)+1, 'epoch_fraction': fraction,
                        'train': summarize(ranks.merge(round_counts)), 'validation': summarize(validation),
                        **({'probe': summarize(probe)} if probe else {}),
                        'seconds': time.monotonic()-round_start, 'train_seconds': train_seconds,
                        'validation_seconds': time.monotonic()-validation_start,
                        'timing_scope': 'remaining_round_after_resume' if resumed_round else 'full_round',
                        'lr': learner.lr})
        if probe:
            history[-1]['memorised'] = memorised(history[-1]['validation'], history[-1]['probe'])
        score = selection_score(history[-1]['validation'], select_on)
        if select_on != 'all':
            history[-1]['selection_score'] = score
        improved = stopper.observe(len(history), score) if score is not None else False
        if not stopper.stopped and rates.observe(improved):
            history[-1]['next_lr'] = rates.at(learner.step_count)
        if rates.settings():history[-1]['lr_state'] = rates.state()
        round_counts, resumed_round = Counter(), False
        return improved

    def publish(improved):
        """Checkpoint right after a round; that cursor identifies the round for best-copy recovery."""
        nonlocal checkpoint_time, round_start
        history[-1]['cursor'] = {'epoch': epoch, 'position': cursor, 'validations': validations_done}
        saving = time.monotonic()
        checkpoint(); checkpoint_time = time.monotonic()
        if improved and leader:copy_checkpoint(latest,best)
        history[-1]['checkpoint_seconds'] = time.monotonic()-saving
        if leader:
            print(json.dumps(history[-1]), flush=True)
        round_start = time.monotonic()

    status = 'completed'
    resource_log = []
    round_start, resumed_round = time.monotonic(), bool(round_counts)
    reader = (PreparedReader(dataset, spec, args.pair_budget, settings['prefetch_batches'], settings['reader_processes'],
                             ranks.share) if settings['prefetch_batches'] else None)
    try:
        if validate_only:  # Score --init on this dataset's validation split; no updates.
            if validation_round(0.0) is not None:
                status = 'validated'
        while not validate_only and (not args.epochs or epoch < args.epochs):
            if stopper.stopped:
                status='early_stopped'
                break
            if args.max_updates and learner.step_count >= args.max_updates:
                status = 'update_limit'
                break
            marks = validation_marks(dataset, args.seed, epoch, args.lanes, args.unroll, validations)
            exhausted = False
            # Mid-epoch rounds: train to each mark, then validate there.
            while status == 'completed' and not exhausted and not stopper.stopped:
                mark = marks[validations_done] if validations_done < len(marks) else None
                exhausted = train_segment(mark)
                if status == 'completed' and not exhausted:
                    improved = validation_round((validations_done+1)/validations)
                    if improved is not None:
                        validations_done += 1
                        publish(improved)
            if status != 'completed' or not exhausted:
                break
            improved = validation_round(1.0)
            if improved is None:
                break
            epoch += 1; cursor = 0; validations_done = 0
            publish(improved)
            if leader:  # One kept checkpoint per epoch: later screens compare at equal budgets.
                copy_checkpoint(latest, output/f'epoch{epoch}.npz')
    finally:
        if reader is not None:
            reader.close()
        signal.signal(signal.SIGINT, original_handler)
    if status=='completed' and stopper.stopped:status='early_stopped'
    checkpoint()
    counts = ranks.merge(counts)
    if not leader:
        return None
    report = {'status': status, 'seconds': time.monotonic()-invocation_start, 'setup_seconds': setup_seconds,
              'optimizer_updates': learner.step_count,
              'this_invocation': summarize(counts), 'history': history, 'settings': settings,
              'cursor': metadata['event_cursor'], 'dataset_sha256': dataset.digest,
              'training_matches': sum(e['split'] == 'train' for e in dataset.entries),
              'validation_matches': sum(e['split'] == 'validation' for e in dataset.entries),
              'checkpoint': str(latest), 'checkpoint_sha256': _digest(latest),
              'early_stopping': stopper.state(),
              'best_checkpoint': str(best) if best.exists() else None,
              'best_checkpoint_sha256': _digest(best) if best.exists() else None,
              'staging': learner.model.stager.stats, 'grad_scale': learner.scaler.get_scale() if learner.fp16 else None, 'resources': resource_log,
              'final_resources': snapshot(output, learner.model),
              'torch_version': torch.__version__, 'hip_version': torch.version.hip,
              'gpu': torch.cuda.get_device_name(learner.model.device) if learner.model.device.type == 'cuda' else None}
    report['resource_limits'] = guard
    _write_json(output/'report.json', report)
    print(json.dumps(report), flush=True)
    return report


def _rank_main(function, args, rank, world, address, ranks_per_gpu):
    from engine_runtime import disable_power_throttling
    disable_power_throttling()  # Spawned ranks are windowless; the opt-out is not inherited.
    backend = None
    if args.device == 'cuda':
        import torch
        # 'cuda' then means this rank's device in all model and staging code.
        torch.cuda.set_device(rank//ranks_per_gpu)
        if ranks_per_gpu > 1:
            backend = 'gloo'  # NCCL refuses two ranks on one device.
    ranks = DistributedRanks(rank, world, address, args.device, backend)
    try:
        return function(args, ranks)
    finally:
        ranks.close()


def spawn_ranks(function, args, world, ranks_per_gpu=1):
    """Run function(args, ranks) in `world` data-parallel processes on this host.

    Any rank failing stops the rest, so none waits forever in a collective.
    function must be importable by name (spawn pickles a reference).
    """
    import multiprocessing
    import socket
    if world < 2 or ranks_per_gpu < 1 or world % ranks_per_gpu:
        raise ValueError('Distributed runs need two or more ranks, a whole number per GPU')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    # libuv is missing from Windows builds; the plain TCP store works on both.
    address = f'tcp://127.0.0.1:{port}?use_libuv=0'
    context = multiprocessing.get_context('spawn')
    processes = [context.Process(target=_rank_main, args=(function, args, rank, world, address, ranks_per_gpu),
                                 name=f'event-rank-{rank}') for rank in range(world)]
    # Ctrl+C reaches every rank, which checkpoint and stop together; the launcher just waits.
    original = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            failed = [p for p in processes if p.exitcode not in (None, 0)]
            if failed:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    process.join()
                raise RuntimeError(f'{failed[0].name} exited with code {failed[0].exitcode}; all ranks stopped')
            time.sleep(.2)
        codes = [process.exitcode for process in processes]
        if any(codes):
            raise RuntimeError(f'Ranks exited with codes {codes}')
    finally:
        signal.signal(signal.SIGINT, original)


def launch(args, world):
    """Train with `world` ranks, one GPU each; returns rank 0's report."""
    spawn_ranks(train, args, world)
    report = Path(args.output)/'report.json'
    return json.loads(report.read_text()) if report.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('train')
    run.add_argument('--dataset', required=True)
    run.add_argument('--output', required=True)
    run.add_argument('--resume')
    run.add_argument('--accept-code-change', nargs='+', metavar='FILE',
                     help='With --resume: source files that may differ from the checkpoint\'s, because their change computes the same')
    run.add_argument('--init', help='Start from this checkpoint\'s weights (fine-tuning): fresh optimizer, --lr and schedule')
    run.add_argument('--lr-factor', nargs='+', metavar='WEIGHT=F', help='These weights learn at F times the rate (new ones that start at zero)')
    run.add_argument('--only', metavar='PREFIX', help='Train only the weights whose names start so (own_: own_state.py); the rest stay')
    run.add_argument('--advantages', help='RL: per-row loss weights (RowWeights), e.g. self-play advantages with a '
                                          'human-data anchor weight')
    run.add_argument('--select-on', choices=tuple(SELECT_ON), default='all',
                     help='Validation score for early stopping, LR decay and best.npz: all decisions, or players rated 1400+ only')
    run.add_argument('--validate-only', action='store_true',
                     help='Score the --init checkpoint on the validation split (report.json history[0]) without training')
    run.add_argument('--probe', action='store_true',
                     help='At every validation round also score as many training matches, always the same: "memorised" in the '
                          'report is how much higher the validation loss is')
    run.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    run.add_argument('--epochs', type=int, default=1,help='Epoch ceiling; 0 requires early stopping and runs until plateau')
    run.add_argument('--early-stopping-patience', type=int, default=0,
                     help='Stop after this many epochs without lower validation NLL; 0 disables')
    run.add_argument('--min-delta', type=float, default=0.0)
    run.add_argument('--validations-per-epoch', type=int, default=1,
                     help='Validation rounds per epoch, evenly spaced; patience and LR decay count rounds')
    run.add_argument('--max-updates', type=int, default=0)
    run.add_argument('--seed', type=int, default=123)
    run.add_argument('--lr', type=float, default=3e-4)
    run.add_argument('--lr-decay', type=float, default=1.0,
                     help='Plateau factor: multiply the rate by this after --lr-patience validation rounds in a row '
                          'without improvement (1 disables)')
    run.add_argument('--lr-patience', type=int, default=2,
                     help='Consecutive non-improving validation rounds before a plateau decay; 1 reacts to a single round')
    run.add_argument('--lr-cooldown', type=int, default=0, help='Validation rounds not counted after a plateau decay')
    run.add_argument('--lr-warmup-updates', type=int, default=0, help='Linear ramp to --lr over this many updates')
    run.add_argument('--lr-schedule', choices=LearningRate.SCHEDULES, default='constant',
                     help='cosine: from --lr to --min-lr over the planned run (--epochs, or --lr-horizon-updates); '
                          'step: x --lr-step-factor after --lr-step-decisions')
    run.add_argument('--lr-step-decisions', type=int, default=0, help='Step schedule: decisions trained before the decay')
    run.add_argument('--lr-step-factor', type=float, default=0.1, help='Step schedule: the rate\'s factor after the step')
    run.add_argument('--lr-horizon-updates', type=int, default=0, help='Cosine length in updates; 0 takes it from --epochs')
    run.add_argument('--min-lr', type=float, default=0.0, help='Floor of the cosine and of plateau decays')
    run.add_argument('--prefetch-batches', type=int, default=1,
                     help='Prepared updates queued by the reader process (0 prepares inline; maximum 2)')
    run.add_argument('--precision', choices=PRECISIONS, default='fp32',
                     help='fp32 strict; tf32 (NVIDIA) fast FP32 matmuls; bf16/fp16 autocast trunk, FP32 master weights')
    run.add_argument('--compile', action='store_true',
                     help='torch.compile the encoder (NVIDIA CUDA with Triton); speed only')
    run.add_argument('--reader-processes', type=int, default=1,
                     help='Parallel shuffle-window readers; batches and order are unchanged')
    run.add_argument('--min-free-disk-gib', type=int, default=80)
    run.add_argument('--max-gpu-mib', type=int, default=9216, help='Stop and checkpoint above this allocation')
    run.add_argument('--threads', type=int, default=1)
    run.add_argument('--lanes', type=int, default=240,
                     help='Episodes trained side by side; an update is lanes x unroll decisions (global, split between ranks)')
    run.add_argument('--unroll', type=int, default=64, help='Consecutive decisions per lane and update (truncated BPTT)')
    run.add_argument('--part-lanes', type=int, default=8, help='Lanes per reader part (preparation and transfer unit)')
    run.add_argument('--world-size', type=int, default=1,
                     help='Data-parallel ranks on this host, one GPU each (gloo on CPU for testing)')
    run.add_argument('--pair-budget', type=int, default=8_000_000)
    run.add_argument('--cache-mib', type=int, default=256,
                     help='Decoded chunks each reader keeps, so a lane reads each chunk of its episode once')
    run.add_argument('--checkpoint-seconds', type=float, default=600)
    run.add_argument('--stop-file', help='Checkpoint and exit at an update boundary when this file exists')
    run.add_argument('--min-free-ram-mib', type=int, default=4096)
    run.add_argument('--max-private-mib', type=int, default=8192)
    args = parser.parse_args()
    if args.world_size < 1:
        parser.error('--world-size must be positive')
    if args.world_size == 1:
        train(args)
    else:
        if args.device == 'cuda':
            import torch
            if torch.cuda.device_count() < args.world_size:
                parser.error(f'--world-size {args.world_size} needs that many GPUs; found {torch.cuda.device_count()}')
        launch(args, args.world_size)


if __name__ == '__main__':
    main()
