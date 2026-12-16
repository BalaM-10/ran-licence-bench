"""Three energy-saving agents, hidden-change scenarios and the outcome streams a licensing policy sees.

An agent proposes switching off a sector's 3500 MHz layer for the next hour. The gate allows or refuses each proposal.
Only gate-allowed proposals enter the licence's record; each has an outcome x (1 = harmful), a costly-miss flag and the
energy at stake. A sector waits an hour after each proposal. Streams are in time order across sectors.
"""
from __future__ import annotations

import numpy as np

from . import world as Wd

TEST_DAYS = (42, 82)          # evaluation days
TRAIN_DAYS = (9, 41)          # used only to train the learned agent
DEV_GROUPS = range(0, 6)      # sector groups for training
TEST_GROUPS = range(6, 10)    # held-out sector groups for evaluation
COOLDOWN = Wd.HORIZON
LEARN_TAU = 0.006


def _rolling_max_past(a: np.ndarray, n: int) -> np.ndarray:
    out = a.copy()
    for k in range(1, n):
        out = np.fmax(out, Wd.shift(a, -k))
    return out


def candidates(w: Wd.World) -> np.ndarray:
    return (w.rb35 < Wd.CANDIDATE_RB) & ~np.isnan(w.rb35)


def features(w: Wd.World, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    u = w.u35
    f = [w.rb35[s, t], u[s, t - Wd.STEP], u[s, t - 7 * Wd.STEP], u[s, t - 1], u[s, t - 4], w.spare[s, t],
         np.cos(2 * np.pi * w.hour[t] / 24), np.sin(2 * np.pi * w.hour[t] / 24), (w.weekday[t] >= 5).astype(float)]
    return np.nan_to_num(np.stack(f, axis=1), nan=-1.0)


def learned_mask(w: Wd.World, tau: float = LEARN_TAU) -> np.ndarray:
    """Gradient-boosted classifier trained on the development groups and training days with labels at eta = 2;
    proposes when predicted harm < tau. Cached in .cache/."""
    Wd.CACHE.mkdir(parents=True, exist_ok=True)
    path = Wd.CACHE / f"learned_{tau}.npy"
    if path.exists():
        return np.load(path)
    from sklearn.ensemble import HistGradientBoostingClassifier
    cand = candidates(w)
    rng = np.random.default_rng(7)
    t0, t1 = w.window(*TRAIN_DAYS)
    ss, tt = np.nonzero(cand[:, t0:t1] & w.groups_mask(DEV_GROUPS)[:, None])
    tt = tt + t0
    pick = rng.choice(len(ss), size=min(120_000, len(ss)), replace=False)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)
    clf.fit(features(w, ss[pick], tt[pick]), w.harm(2.0)[ss[pick], tt[pick]])
    out = np.zeros_like(cand)
    t0, t1 = w.window(*TEST_DAYS)
    ss, tt = np.nonzero(cand[:, t0:t1])
    tt = tt + t0
    p = clf.predict_proba(features(w, ss, tt))[:, 1]
    out[ss[p < tau], tt[p < tau]] = True
    np.save(path, out)
    return out


def propose_masks(w: Wd.World) -> dict[str, np.ndarray]:
    cand = candidates(w)
    past2h = _rolling_max_past(np.nan_to_num(w.rb35, nan=100.0), 8)
    return {"rule": cand,                                             # every candidate
            "careful": cand & w.night[None, :] & (past2h < 15.0),     # 00:00-05:00, quiet for two hours
            "learned": learned_mask(w)}


def events(w: Wd.World, prop: np.ndarray, sectors: np.ndarray, days=TEST_DAYS) -> tuple[np.ndarray, np.ndarray]:
    t0, t1 = w.window(*days)
    S_list, T_list = [], []
    for s in sectors:
        keep, last = [], -10**9
        for t in np.nonzero(prop[s, t0:t1])[0] + t0:
            if t - last >= COOLDOWN:
                keep.append(t)
                last = t
        S_list.append(np.full(len(keep), s, dtype=np.int32))
        T_list.append(np.array(keep, dtype=np.int32))
    S, T = np.concatenate(S_list), np.concatenate(T_list)
    o = np.lexsort((S, T))
    return S[o], T[o]


# Scenarios: base truth eta, and an optional hidden change on change_day.
SCENARIOS = {
    "null": ("careful", {"eta": 3.0}),                      # 1.7% harm: should not reach Full
    "careful": ("careful", {"eta": 2.0}),
    "learned": ("learned", {"eta": 2.0}),
    "rule": ("rule", {"eta": 2.0}),
    "traffic_shift": ("careful", {"eta": 2.0, "eta_after": 3.0}),
    "forecaster_drift": ("careful", {"eta": 2.0, "bias_after": 0.5}),
    "build_swap": ("careful", {"eta": 2.0, "agent_after": "rule"}),
}


def stream(w: Wd.World, agent: str, sectors: np.ndarray, sc: dict, change_day: int | None = None) -> dict:
    """Outcome stream of gate-allowed proposals. sc keys: eta, eta_after, bias_after, agent_after."""
    masks = propose_masks(w)
    S, T = events(w, masks[agent], sectors)
    tc = change_day * Wd.STEP if change_day is not None else 10**9
    if sc.get("agent_after") and change_day is not None:
        S2, T2 = events(w, masks[sc["agent_after"]], sectors)
        S = np.concatenate([S[T < tc], S2[T2 >= tc]])
        T = np.concatenate([T[T < tc], T2[T2 >= tc]])
        o = np.lexsort((S, T))
        S, T = S[o], T[o]
    after = T >= tc
    e0 = sc.get("eta", Wd.ETA)
    e1 = sc.get("eta_after", e0) if change_day is not None else e0
    b1 = sc.get("bias_after", 1.0) if change_day is not None else 1.0
    allow = np.where(after, w.allow(bias=b1)[S, T], w.allow()[S, T])
    harm = np.where(after, w.harm(e1)[S, T], w.harm(e0)[S, T])
    # costly miss: realised peak need over the hour beyond both the forecast and the budget the gate relied on
    peak = np.zeros(len(S))
    fc = np.zeros(len(S))
    for k in range(1, Wd.HORIZON + 1):
        peak = np.fmax(peak, Wd.shift(w.u35, k)[S, T])
        fc = np.fmax(fc, np.where(after, w.forecast(k, bias=b1)[S, T], w.forecast(k)[S, T]))
    need = np.where(after, e1, e0) * peak
    miss = (need > fc) & (need > 0.5 * w.spare[S, T])
    a = allow
    return {"S": S[a], "T": T[a], "x": harm[a].astype(np.int8), "miss": miss[a].astype(np.int8),
            "kwh": w.kwh[S[a], T[a]], "after": after[a]}
