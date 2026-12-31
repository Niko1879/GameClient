"""Per-player game statistics accumulated step by step, so a head-to-head needs no trajectory file.

play_head_to_head reports them per side: dozers, Command Center, income, production, and every order kind.
"""
from __future__ import annotations

from collections import Counter

FPS = 60  # Stored frames are canonical 60 Hz.


class SideStats:
    """One player's running totals over transitions (observation before and after a step). A step may be seconds long
    (event_schedule.coast_ticks): income_proxy misses what was spent within one, and times are the step's end."""

    def __init__(self, player):
        self.player = str(player)
        self.dozers, self.max_dozers, self.last_dozer, self.cc_gone = set(), 0, None, None
        self.income, self.units, self.seen, self.orders = 0, 0, set(), Counter()
        # [frame, dozers alive] at every change: the RL dozer shaping's events (rl_vs_ai).
        self.dozer_timeline, self.locked_out, self.dozerless, self.alive_dozers = [], False, False, 0
        # Accepted dozer train orders and the dozers seen at the first step: the curriculum's dozer cap.
        self.dozer_orders, self.first_dozers, self.cc_built, self.cc_built_rank = 0, None, None, None

    def update(self, observations, next_observations, next_frame, feedback, actions=None):
        player = self.player
        # A lazy live observation (binary_replay.LiveObservation) is read field by field, never built here.
        before, after = (getattr(o[player], 'view', o[player]) for o in (observations, next_observations))
        actions = actions or {}
        # Live steps key actions by the engine's player number; a trajectory read back from JSON, by its string.
        for action in actions.get(int(player)) or actions.get(player) or ():
            if isinstance(action, dict):
                self.orders[action.get('kind')] += 1
        sold = any(f['accepted'] and f['action']['kind'] == 'sell' for f in feedback if str(f['player']) == player)
        self.dozer_orders += sum(1 for f in feedback if str(f['player']) == player and f['accepted']
                                 and f['action']['kind'] == 'train'
                                 and str(f['action'].get('template', '')).endswith('VehicleDozer'))
        if not sold:
            self.income += max(0, after['player']['cash']-before['player']['cash'])
        entities = after['own_entities']
        alive = [e['id'] for e in entities if e['type'].endswith('VehicleDozer')]
        if self.first_dozers is None:
            self.first_dozers = len(alive)
        self.dozers.update(alive)
        self.dozerless, self.alive_dozers = not alive, len(alive)
        self.max_dozers = max(self.max_dozers, len(alive))
        minute = next_frame/FPS/60
        if not self.dozer_timeline or self.dozer_timeline[-1][1] != len(alive):
            self.dozer_timeline.append([int(next_frame), len(alive)])
        if alive:
            self.last_dozer = None
        elif self.last_dozer is None:
            self.last_dozer = minute
        if self.cc_gone is None and not any(e['type'].endswith('CommandCenter') for e in entities):
            self.cc_gone = minute
        elif self.cc_gone is not None and self.cc_built is None and any(e['type'].endswith('CommandCenter')
                                                                        for e in entities):
            self.cc_built = minute  # a Command Center again after the first was gone
            # Rank level then (rank + progress to the next): rebuilt well before rank 3 (promotions) is the habit to watch
            self.cc_built_rank = round(after['player']['rank']+after['player'].get('rank_progress', 0), 2)
        # No dozer and no Command Center: nothing can be built again (a dozer hunt's end).
        self.locked_out = not alive and self.cc_gone is not None and not any(
            e['type'].endswith('CommandCenter') for e in entities)
        for e in entities:
            if e['id'] not in self.seen:
                self.seen.add(e['id'])
                if e.get('producer_id') and not e['type'].endswith(('Mine', 'ListeningOutpost')):
                    self.units += 1

    def result(self):
        return dict(dozers_ever=len(self.dozers), max_dozers=self.max_dozers, no_dozer_from_min=self.last_dozer,
                    no_cc_from_min=self.cc_gone, income_proxy=self.income, units_produced=self.units,
                    orders=dict(self.orders), dozer_timeline=self.dozer_timeline, first_dozers=self.first_dozers,
                    dozer_orders=self.dozer_orders, cc_rebuilt_from_min=self.cc_built,
                    cc_rebuilt_rank=self.cc_built_rank)

    def dozers_committed(self):
        """Dozers alive now plus those on order (accepted train orders not yet out): the curriculum's cap counts
        dozers at once, so a rebuilt Command Center may still replace lost ones."""
        pending = max(0, (self.first_dozers or 0)+self.dozer_orders-len(self.dozers))
        return self.alive_dozers+pending
