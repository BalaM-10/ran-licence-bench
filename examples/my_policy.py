"""Plug in your own licensing policy.

A policy keeps a tier per replicate (1 = Learner, 2 = Supervised, 3 = Full) and updates it after each outcome.
This example promotes after a fixed number of clean outcomes in a row and drops to Learner on any harmful change.
It is deliberately naive: run it on the "null" scenario to see it promote an agent that is not good enough.

    python examples/my_policy.py
"""
import json

import numpy as np

from licbench import policies as P
from licbench import replay, synthetic


class CleanStreak(P.Policy):
    name = "Clean streak (naive)"

    def __init__(self, R, need_sup=100, need_full=300):
        super().__init__(R)
        self.need = {2: need_sup, 3: need_full}
        self.streak = np.zeros(R)

    def step(self, x, miss, active):
        self.streak = np.where(active & (x == 1), 0, self.streak + active)
        up = active & (self.tier < 3) & (self.streak >= np.where(self.tier == 1, self.need[2], self.need[3]))
        self.tier[up] += 1
        self.streak[up] = 0
        self.tier[active & (x == 1)] = 1


if __name__ == "__main__":
    makers = (P.FrozenExam, CleanStreak)
    print("Synthetic, agent exactly at the 1% bar (should rarely reach Full):")
    print(json.dumps(synthetic.run("iid", 0.01, R=200, N=20_000, policies=makers), indent=1))
    print("Replay, null agent at 1.7% harm:")
    print(json.dumps(replay.run("null", R=50, policies=makers), indent=1))
    print("Replay, careful agent at 0.34% harm:")
    print(json.dumps(replay.run("careful", R=50, policies=makers), indent=1))
