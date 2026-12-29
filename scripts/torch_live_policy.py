"""PyTorch inference with the reference policy's masks, sampling and carried LSTM state."""
from __future__ import annotations

from copy import deepcopy

import math
import numpy as np
import torch

from generals_policy import NeuralPolicy
from nn_numpy import Tensor
from torch_policy_v3 import torch_policy


class TorchLivePolicy(NeuralPolicy):
    """NeuralPolicy.decide with every network step on PyTorch (batch 1), via TorchPolicyV3's
    batched functions: the training equations, so live play and the learner cannot drift apart."""
    mask_cache_rows = 32  # An inference server's batch.

    def __init__(self, reference, *, device='cuda', dtype=torch.float32):
        if torch.device(device).type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('GPU inference requires a PyTorch installation with a working ROCm or CUDA device')
        super().__init__(reference.config, parameters=False)
        self.model = torch_policy(reference, device=device, dtype=dtype).eval()
        # Play never reads the reference's NumPy weights again: keep a weightless one, so a game holds a single
        # (torch) copy of the model (28 Nov: the float64 copy was ~0.75 GB of a deep game's RAM).
        self.model.reference = NeuralPolicy(reference.config, parameters=False)
        self.model.reference.snapshot_rate = reference.snapshot_rate
        self.model.reference.mask_cache_rows = self.mask_cache_rows
        # The live actor applies the checkpoint's rating switch when it prepares the row.
        self.model.config = {**self.config, 'rating_input': True}
        self.parameters = self.model.weights
        self.rating_input = getattr(reference, 'rating_input', False)
        self.snapshot_rate = reference.snapshot_rate

    def _sampling_logits(self, logits):
        # Transfer just the current head. Sharing the NumPy draw preserves temperature,
        # masks, seeded sampling and the reference probability calculation.
        return Tensor(logits.float().cpu().numpy())

    def initial_state(self):
        return self.model.initial_state(1)

    def _trunk(self, encoded, state=None):
        model = self.model
        out = model.encode_batch([encoded])
        core, state = model.core(out['core_input'][:, None], torch.zeros((1, 1), dtype=torch.bool, device=model.device),
                                 self.initial_state() if state is None else state)
        return {'core': core[:, 0], 'state': state, **self.first_heads(core[:, 0])[0],
                'keys': out['keys'], 'features': out['features'], 'map': out['map'],
                'pixels': out['pixels'], 'real': out['real']}

    def first_heads(self, core):
        """Per row of a batch of core outputs, what every look needs before it acts or not: the value, the action
        logits and the raw pace (paced networks), on the CPU with one transfer for the whole batch."""
        from generals_policy import paced_network
        model = self.model
        logits = model.action_logits(core).float().cpu()
        values = model.values(core).float().cpu()
        pace = model.pace(core).float().cpu().reshape(len(core)) if paced_network(self.config) else None
        # The delay head's share before the action is known; decide_steps does the rest on the CPU.
        delay = (core @ model.weights['delay_hidden_w']+model.weights['delay_hidden_b']).float().cpu() \
            if self.config.get('delay_bins') else None
        return [{'value': Tensor(float(values[i])), 'action_logits': logits[i],
                 'delay': None if delay is None else delay[i],
                 'pace': None if pace is None else float(pace[i])} for i in range(len(core))]

    def _delay_odds(self, hidden, action):
        """The delay head's odds over network_alphastar.delay_edges' bins, after this order."""
        if getattr(self, '_delay_weights', None) is None:
            self._delay_weights = [self.model.weights[name].detach().float().cpu()
                                   for name in ('delay_action_embedding', 'delay_w', 'delay_b')]
        embedding, weight, bias = self._delay_weights
        return (torch.relu(hidden+embedding[action]) @ weight+bias).softmax(dim=0).tolist()

    def _action(self, action):
        return self.model.indices([action])

    def _pace(self, trunk):
        self._look_delay = trunk.get('delay')
        # constant_pace (evaluate_events --constant-pace): act at the APM input's own rate whatever the state, no-op
        # never drawn: pace switched off for network='paced', a forced constant rate for any other policy.
        if getattr(self, 'constant_pace', False):
            self._look_pace = 0.
            return 0.
        if trunk['pace'] is None:  # not a paced network
            return None
        # pace_bias (evaluate_events --pace-bias): a play-time shift of log(orders/s); multiplies the order rate by
        # exp(bias) in every state, keeping the pace head's rises and falls (user, 2 Dec 2026: the APM input is a
        # weak pace control and an out-of-range input changes what the model does).
        self._look_pace = trunk['pace']+getattr(self, 'pace_bias', 0.)
        return self._look_pace

    def _action_logits(self, trunk):
        return trunk['action_logits']

    def _unit_begin(self, trunk, action):
        model = self.model
        zeros = trunk['core'].new_zeros((1, model.widths['unit_query']))
        return {'context': model.unit_context(trunk['core'], self._action(action)), 'state': (zeros, zeros),
                'action': self._action(action), 'keys': model.unit_keys(trunk['keys'])}

    def _unit_scores(self, trunk, unit):
        model = self.model
        state = model.unit_step(model.unit_query(unit['context']), unit['state'])
        return model.unit_logits(state[0], unit['keys'], unit['action'])[0], {**unit, 'state': state}

    def _unit_add(self, trunk, unit, index):
        return {**unit, 'context': self.model.unit_add(unit['context'], trunk['keys'][:, index])}

    def _selection_summary(self, trunk, selected):
        model = self.model
        return model.selection_summary(trunk['features'], model.indices([0]), model.indices([selected or [0]]),
                                       model.indices([len(selected)]))

    def _slot_logits(self, trunk, action, summary):
        return self.model.slot_logits(trunk['core'], self._action(action), summary)[0]

    def _target_logits(self, trunk, action, summary):
        return self.model.target_logits(trunk['core'], self._action(action), summary, trunk['keys'])[0]

    def _angle_logits_many(self, trunk, action, bearings):
        rows = len(bearings)
        return self.model.angle_logits(trunk['core'].expand(rows, -1), self._action(action).expand(rows),
                                       self.model.array(np.asarray(bearings, dtype=np.float32)))

    def _angle_logits(self, trunk, action, bearings=None):
        extra = None if bearings is None else self.model.array(np.asarray(bearings, dtype=np.float32)[None])
        return self.model.angle_logits(trunk['core'], self._action(action), extra)[0]

    def _location(self, trunk, action, summary, build_features=None):
        build = None if build_features is None else (
            self.model.indices([0]), self.model.array(build_features[None]))
        if self.config.get('network') != 'movement':
            return self.model.location(trunk['map'], trunk['core'], self._action(action), summary, build)[0]
        from network_alphastar import movement_context
        selected = trunk.get('selected') or []
        context = movement_context(self.model, trunk, self.model.indices([0]), trunk['keys'],
                                   self.model.indices([selected or [0]]), self.model.indices([len(selected)]))
        return self.model.location(trunk['map'], trunk['core'], self._action(action), summary, build, context)[0]

    def decide_steps(self, *args, **kwargs):
        """NeuralPolicy.decide_steps, with the look's pace (bias included) in the trace: action delay draws from it. After an
        order also the delay head's odds, and exp(pace) without the bias, to turn its waits into mean delays here."""
        def annotated(result):
            if pace is not None:
                result[1]['pace'] = pace
            if delay is not None and result[0]:
                result[1]['delay_odds'] = self._delay_odds(delay, self.action_choice(result[1]))
                result[1]['delay_scale'] = math.exp(pace-look_bias)
            return result
        self._look_pace = pace = self._look_delay = delay = None
        look_bias = 0. if getattr(self, 'constant_pace', False) else getattr(self, 'pace_bias', 0.)
        steps = super().decide_steps(*args, **kwargs)
        try:
            request = next(steps)
        except StopIteration as done:
            pace, delay = self._look_pace, self._look_delay
            return annotated(done.value)
        pace, delay = self._look_pace, self._look_delay  # Read at the first yield: after it the server interleaves other looks.
        while True:
            answer = yield request
            try:
                request = steps.send(answer)
            except StopIteration as done:
                return annotated(done.value)

    @torch.inference_mode()
    def decide(self, *args, **kwargs):
        return super().decide(*args, **kwargs)

    @torch.inference_mode()
    def warm_up(self, actor, observation, terrain, frame):
        """Run the first observation's GPU work once and discard it, leaving the actor unchanged.

        The first inference (~2 s on the Radeon) and the first map-location call (~0.2 s) compile
        kernels. A headed engine holds the game until the first step, so they cost no game time."""
        state, rng = dict(vars(actor)), actor.rng.bit_generator.state
        counters = actor.counters.copy()
        try:
            actor.next_decision_frame = 0
            actor.on_the_way = []  # a list of its own: the discarded order must not stay in the real one
            actor.act(deepcopy(observation), terrain, frame)
            trunk = self._trunk(actor.last['encoded'])
            self._location(trunk, 0, self._selection_summary(trunk, [])).cpu()
        finally:
            vars(actor).clear()
            vars(actor).update(state)
            actor.counters = counters
            actor.rng.bit_generator.state = rng
