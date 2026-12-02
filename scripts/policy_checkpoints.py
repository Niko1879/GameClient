"""Load a policy checkpoint for play: the reference policy, its PyTorch live policy and its actor."""
from __future__ import annotations

import numpy as np


def read_document(path):
    """A checkpoint's metadata document alone (no weights are read)."""
    import json
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive['metadata']))


def load_policy(path, *, optimizer=True):
    """(policy, optimizer, document) as NeuralPolicy.load returns them; optimizer=False (play) skips the Adam moments."""
    from generals_policy import NeuralPolicy
    return NeuralPolicy.load(path, optimizer=optimizer)


def actor_class(policy):
    """The deployed actor for a loaded or live policy."""
    from event_policy import EventActor
    return EventActor


def live_policy(reference, **options):
    """The PyTorch live policy for a loaded reference policy."""
    from torch_live_policy import TorchLivePolicy
    return TorchLivePolicy(reference, **options)
