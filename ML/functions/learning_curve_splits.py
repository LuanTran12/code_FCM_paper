"""Nested training sets for the learning curves of ML/16, ML/19 and ML/20."""
from __future__ import annotations

import numpy as np


def learning_curve_splits(runs, held_out, n_permutations, seed, k_values=None):
    """Nested training sets for one held-out run.

    Returns a list of (permutation, k, train_runs) with train_runs = the first k runs of a random order of the runs
    other than ``held_out``. Orders are drawn with numpy default_rng(seed); the held-out run never enters training.
    """
    pool = sorted(r for r in runs if r != held_out)
    k_values = range(1, len(pool) + 1) if k_values is None else k_values
    rng = np.random.default_rng(seed)
    splits = []
    for permutation in range(n_permutations):
        order = list(rng.permutation(pool))
        for k in k_values:
            splits.append((permutation, int(k), tuple(order[:k])))
    return splits
