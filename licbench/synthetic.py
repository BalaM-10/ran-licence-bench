"""Synthetic outcome streams with known truth, for checking a policy's false-promotion rate.

Models: "iid" Bernoulli(p); "bursty" (two-state Markov rate between 0.3p and 1.7p, switching with probability 0.002 per
outcome); "daily" (each block of 60 outcomes shares a Gamma multiplier with mean one).

Usage:
    python -m licbench.synthetic --model iid --p 0.01 --replicates 400 --steps 40000
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Iterable

import numpy as np

from . import policies as P


def generate(model: str, p: float, R: int, N: int, rng: np.random.Generator) -> np.ndarray:
    if model == "iid":
        return (rng.random((R, N)) < p).astype(np.int8)
    if model == "bursty":
        state = rng.random(R) < 0.5
        out = np.empty((R, N), np.int8)
        for t in range(N):
            state ^= rng.random(R) < 0.002
            out[:, t] = rng.random(R) < np.where(state, 1.7 * p, 0.3 * p)
        return out
    if model == "daily":
        mult = rng.gamma(2.0, 0.5, size=(R, N // 60 + 1))
        rate = np.repeat(mult, 60, axis=1)[:, :N] * p
        return (rng.random((R, N)) < np.minimum(rate, 1)).astype(np.int8)
    raise ValueError(model)


def run(model: str, p: float, R: int = 400, N: int = 40_000, miss_rate: float = 0.0, seed: int = 11,
        policies: Iterable[Callable[[int], P.Policy]] = P.BASELINES) -> dict:
    rng = np.random.default_rng(seed)
    X = generate(model, p, R, N, rng)
    MISS = (rng.random((R, N)) < miss_rate).astype(np.int8) if miss_rate else np.zeros((R, N), np.int8)
    pols = [make(R) for make in policies]
    first3 = {q.name: np.full(R, -1) for q in pols}
    ever2 = {q.name: np.zeros(R, bool) for q in pols}
    act = np.ones(R, bool)
    for t in range(N):
        for q in pols:
            q.step(X[:, t], MISS[:, t], act)
            first3[q.name][(q.tier == 3) & (first3[q.name] < 0)] = t
            ever2[q.name] |= q.tier >= 2
    out = {}
    for q in pols:
        f = first3[q.name]
        out[q.name] = {"P_full": float((f >= 0).mean()), "P_supervised": float(ever2[q.name].mean()),
                       "median_steps_to_full": float(np.median(f[f >= 0])) if (f >= 0).any() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("iid", "bursty", "daily"), default="iid")
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--replicates", type=int, default=400)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--miss-rate", type=float, default=0.0)
    a = ap.parse_args()
    print(json.dumps(run(a.model, a.p, a.replicates, a.steps, a.miss_rate), indent=1))


if __name__ == "__main__":
    main()
