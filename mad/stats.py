"""Small helpers: majority vote with tie credit, bootstrap CI, number formatting."""
from collections import Counter

import numpy as np


def vote_credit(answers, label):
    """Majority vote over valid answers; returns the credit `label` gets (1/k if tied among k)."""
    c = Counter(a for a in answers if a is not None)
    if not c:
        return 0.0
    top = max(c.values())
    winners = [a for a, v in c.items() if v == top]
    return 1.0 / len(winners) if label in winners else 0.0


def boot_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def f3(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
