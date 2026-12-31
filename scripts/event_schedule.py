"""Clocks shared by event labels and deployed actors."""
from __future__ import annotations

import math


def grid_ticks(config):
    """Canonical ticks between the exporter's quiet samples (event_observation_ms)."""
    return round(60*config['event_observation_ms']/1000)


def canonical_frame(frame, rate):
    if rate not in (30, 60) or type(frame) is not int or frame < 0:
        raise ValueError('Expected a nonnegative native frame at 30/60 Hz')
    return frame * (60 // rate)


def native_deadline(frame, rate):
    if rate not in (30, 60) or frame < 0:
        raise ValueError('Invalid event deadline')
    return math.ceil(frame * rate / 60)


MOST_TICKS = 600  # GeneralsEnv.step's limit


def coast_ticks(policies, frame):
    """Straight to the next actor's deadline: nobody reads an observation before it (3,536 engine steps became 665 in
    five minutes of play, 31 Dec 2026; replay exports byte for byte the same)."""
    return max(1, min(MOST_TICKS, *[actor.next_deadline_native-frame for actor in policies]))


def step_ticks(policies, frame, ordinary_ticks, rate=60):
    """Observe at the normal cadence or an earlier actor deadline."""
    if ordinary_ticks < 1:
        raise ValueError('Positive observation cadence required')
    scheduled = [p for p in policies if hasattr(p, 'next_deadline_native')]
    if not scheduled:
        return ordinary_ticks
    cadence = min(ordinary_ticks, *[max(1, math.ceil(rate*p.policy.config['event_observation_ms']/1000))
                                   for p in scheduled])
    result = cadence - frame % cadence
    for actor in scheduled:
        remaining = actor.next_deadline_native - frame
        if remaining > 0:
            result = min(result, remaining)
    return max(1, result)
