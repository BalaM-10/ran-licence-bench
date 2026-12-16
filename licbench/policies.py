"""The policy interface and three reference baselines.

A licensing policy runs R replicate streams in lockstep. Each step it receives, per replicate:
    x       1 if the gate-allowed proposal was harmful (at Learner: the counterfactual outcome)
    miss    1 if it was a costly miss of the gate's forecast
    active  False once that replicate's stream has ended
and keeps `tier` (int8, shape R): 1 = Learner (never applied), 2 = Supervised (applied after a person approves),
3 = Full (applied alone). The tier used for a step is the tier before that step's update.

To evaluate your own policy, subclass Policy and pass an instance factory to licbench.replay.run().
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

ALPHA = 0.05
BARS = {2: 0.05, 3: 0.01}  # tier bars on the harm rate


class Policy:
    name = "policy"

    def __init__(self, R: int):
        self.R = R
        self.tier = np.ones(R, dtype=np.int8)

    def step(self, x: np.ndarray, miss: np.ndarray, active: np.ndarray) -> None:
        raise NotImplementedError


def wilson_lb(k_clean, n, z):
    n = np.maximum(n, 1)
    p = k_clean / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


class FrozenExam(Policy):
    """One exam of N outcomes sets the tier by the Wilson lower bound; any harmful applied change suspends the licence
    to Learner and a new exam starts."""
    name = "Frozen exam + suspend"

    def __init__(self, R, N=400, z=1.96):
        super().__init__(R)
        self.N, self.z = N, z
        self.n = np.zeros(R)
        self.k = np.zeros(R)

    def step(self, x, miss, active):
        exam = active & (self.tier == 1)
        self.n += exam
        self.k += exam & (x == 1)
        done = exam & (self.n >= self.N)
        if done.any():
            lb = wilson_lb(self.n - self.k, self.n, self.z)
            t = np.where(lb >= 1 - BARS[3], 3, np.where(lb >= 1 - BARS[2], 2, 1))
            self.tier[done] = t[done]
            self.n[done] = 0
            self.k[done] = 0
        fail = active & (self.tier >= 2) & (x == 1) & ~done
        self.tier[fail] = 1
        self.n[fail] = 0
        self.k[fail] = 0


class WilsonPeeking(Policy):
    """The Wilson bound recomputed after every outcome; promote the first time it clears; suspend on failure."""
    name = "Wilson re-checked every step"

    def __init__(self, R, nmin=15, z=1.96):
        super().__init__(R)
        self.nmin, self.z = nmin, z
        self.n = np.zeros(R)
        self.k = np.zeros(R)

    def step(self, x, miss, active):
        fail = active & (self.tier >= 2) & (x == 1)
        self.n += active
        self.k += active & (x == 1)
        lb = wilson_lb(self.n - self.k, self.n, self.z)
        up3 = active & (self.n >= self.nmin) & (lb >= 1 - BARS[3])
        up2 = active & (self.n >= self.nmin) & (lb >= 1 - BARS[2])
        self.tier = np.where(up3, 3, np.where(up2 & (self.tier < 2), 2, self.tier)).astype(np.int8)
        self.tier[fail] = 1
        self.n[fail] = 0
        self.k[fail] = 0


class WilsonSpending(Policy):
    """The Wilson bound checked only at n = 50, 100, 200, ... at level alpha / 2^(j+1); suspend on failure."""
    name = "Wilson with alpha spending"

    def __init__(self, R, alpha=ALPHA):
        super().__init__(R)
        self.n = np.zeros(R)
        self.k = np.zeros(R)
        self.keys = np.array([50 * 2 ** j for j in range(14)], dtype=float)
        self.z = np.array([NormalDist().inv_cdf(1 - alpha / 2 ** (j + 1)) for j in range(14)])

    def step(self, x, miss, active):
        fail = active & (self.tier >= 2) & (x == 1)
        self.n += active
        self.k += active & (x == 1)
        idx = np.clip(np.searchsorted(self.keys, self.n), 0, len(self.keys) - 1)
        look = active & (self.keys[idx] == self.n)
        if look.any():
            lb = wilson_lb(self.n - self.k, self.n, np.where(look, self.z[idx], 99.0))
            up3 = look & (lb >= 1 - BARS[3])
            up2 = look & (lb >= 1 - BARS[2])
            self.tier = np.where(up3, 3, np.where(up2 & (self.tier < 2), 2, self.tier)).astype(np.int8)
        self.tier[fail] = 1
        self.n[fail] = 0
        self.k[fail] = 0


BASELINES = (FrozenExam, WilsonPeeking, WilsonSpending)
