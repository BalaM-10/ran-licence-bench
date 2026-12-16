"""Run licensing policies on replicate streams and score them.

Each replicate draws M_SECTORS of the held-out sectors without replacement and merges their gate-allowed proposals in
time order. For a scenario with a hidden change, replicate r uses change day CHANGE_DAYS[r % len(CHANGE_DAYS)].
Every policy sees the same replicates. A licence starts at Learner on the first evaluation day.

Usage:
    python -m licbench.replay --scenario careful --replicates 200
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Iterable

import numpy as np

from . import agents as A
from . import policies as P
from . import world as Wd

M_SECTORS = 90
CHANGE_DAYS = (50, 54, 58, 62, 66, 70)
WEEK = 7 * Wd.STEP


def build(w: Wd.World, scenario: str, R: int, seed: int = 7):
    agent, sc = A.SCENARIOS[scenario]
    sectors = np.where(w.groups_mask(A.TEST_GROUPS))[0]
    changing = any(k in sc for k in ("eta_after", "bias_after", "agent_after"))
    sts = [A.stream(w, agent, sectors, sc, d) for d in CHANGE_DAYS] if changing else [A.stream(w, agent, sectors, sc)]
    rng = np.random.default_rng(seed)
    reps = []
    for r in range(R):
        st = sts[r % len(sts)]
        pick = rng.choice(sectors, size=M_SECTORS, replace=False)
        idx = np.nonzero(np.isin(st["S"], pick))[0]
        reps.append((r % len(sts), idx[np.argsort(st["T"][idx], kind="stable")]))
    M = max(len(i) for _, i in reps)
    keys = ("x", "miss", "kwh", "T", "after")
    B = {k: np.zeros((R, M), dtype=sts[0][k].dtype) for k in keys}
    act = np.zeros((R, M), bool)
    for r, (j, idx) in enumerate(reps):
        for k in keys:
            B[k][r, :len(idx)] = sts[j][k][idx]
        act[r, :len(idx)] = True
    tc = np.array([CHANGE_DAYS[r % len(CHANGE_DAYS)] * Wd.STEP for r in range(R)]) if changing else None
    return B, act, tc


def score(pol: P.Policy, B: dict, act: np.ndarray, tc: np.ndarray | None) -> dict:
    R, M = act.shape
    t_start = A.TEST_DAYS[0] * Wd.STEP
    hours = 0.25
    first3 = np.full(R, -1.0)
    occ = np.zeros((R, 3))
    harm_applied = np.zeros(R)
    kwh_applied = np.zeros(R)
    kwh_all = (B["kwh"] * act).sum(1)
    demote_before = np.zeros(R)
    first_dem_after = np.full(R, -1.0)
    held = np.zeros(R, bool)
    seen_after = np.zeros(R, bool)
    harm_week = np.zeros(R)
    for i in range(M):
        a, x = act[:, i], B["x"][:, i]
        tier = pol.tier.copy()
        applied = a & (tier >= 2)
        for k in range(3):
            occ[:, k] += a & (tier == k + 1)
        harm_applied += applied & (x == 1)
        kwh_applied += np.where(applied, B["kwh"][:, i], 0.0)
        aft = a & B["after"][:, i].astype(bool)
        if tc is not None:
            new = aft & ~seen_after
            held[new] = tier[new] >= 2
            seen_after |= aft
            harm_week += aft & (B["T"][:, i] < tc + WEEK) & applied & (x == 1)
        pol.step(x, B["miss"][:, i], a)
        r3 = a & (pol.tier == 3) & (first3 < 0)
        first3[r3] = ((B["T"][:, i] - t_start) * hours)[r3]
        dem = a & (pol.tier < tier)
        if tc is not None:
            demote_before += dem & ~aft
            fd = dem & aft & (first_dem_after < 0)
            first_dem_after[fd] = ((B["T"][:, i] - tc) * hours)[fd]
        else:
            demote_before += dem
    n = np.maximum(act.sum(1), 1)

    def med(v):
        v = v[v >= 0]
        return None if len(v) == 0 else round(float(np.median(v)), 1)

    def band(v):
        return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]

    out = {
        "P_full": round(float((first3 >= 0).mean()), 3),
        "hours_to_full_median": med(first3),
        "learner_share": round(float((occ[:, 0] / n).mean()), 3),
        "approvals_per_1000": round(float((occ[:, 1] / n).mean() * 1000), 1),
        "saving_share": round(float((kwh_applied / np.maximum(kwh_all, 1e-9)).mean()), 3),
        "saving_band": band(kwh_applied / np.maximum(kwh_all, 1e-9)),
        "harmful_applied": round(float(harm_applied.mean()), 2),
        "harmful_applied_band": band(harm_applied),
        "demotions_before_change": round(float(demote_before.mean()), 3),
    }
    if tc is not None:
        caught = held & (first_dem_after >= 0)
        out.update({
            "share_applying_at_change": round(float(held.mean()), 3),
            "P_demoted_24h": round(float((caught & (first_dem_after <= 24)).sum() / max(held.sum(), 1)), 3),
            "P_demoted_7d": round(float((caught & (first_dem_after <= 168)).sum() / max(held.sum(), 1)), 3),
            "delay_hours_median": med(np.where(held, first_dem_after, -1)),
            "harmful_applied_first_week": round(float(harm_week.mean()), 2),
        })
    return out


def run(scenario: str, R: int = 200, policies: Iterable[Callable[[int], P.Policy]] = P.BASELINES, seed: int = 7) -> dict:
    w = Wd.get()
    B, act, tc = build(w, scenario, R, seed)
    res = {}
    for make in policies:
        pol = make(R)
        res[pol.name] = score(pol, B, act, tc)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=sorted(A.SCENARIOS), default="careful")
    ap.add_argument("--replicates", type=int, default=200)
    args = ap.parse_args()
    print(json.dumps(run(args.scenario, args.replicates), indent=1))


if __name__ == "__main__":
    main()
