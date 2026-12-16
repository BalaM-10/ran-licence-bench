"""The replay world: public RAN counters, the switch-off job, the forecast gate and the modelled outcome.

Every quantity is a (sector, interval) array computed once with numpy:

    harm(eta)      modelled truth: the moved traffic would not have fitted on the cover layers in the next hour
    allow(...)     the forecast gate's verdict
    forecast(...)  the gate's forecast of the moved load, k intervals ahead
    kwh            measured radio-unit energy of the 3500 MHz layer over the next hour (an upper bound on the saving)

The counters are real and unaltered (see data/manifest.json). Whether the cover layers would have carried the traffic
is modelled from them, using the channel bandwidths from the data descriptor and one stated assumption, ETA: how many
MHz of cover-layer capacity one MHz-equivalent of 3500 MHz load needs.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LICBENCH_DATA", HERE.parent / "data"))
CACHE = Path(os.environ.get("LICBENCH_CACHE", HERE.parent / ".cache"))

LAYERS = ("lte800", "lte1800", "nr2100", "nr3500")
COVER = ("lte800", "lte1800", "nr2100")
BW = {"lte800": 10.0, "lte1800": 20.0, "nr2100": 20.0, "nr3500": 100.0}  # MHz, from the data descriptor
CAP = 0.70           # cover layers are kept under 70% busy
HEADROOM = 0.80      # the moved traffic may use at most 80% of the spare capacity (truth)
MARGIN = 0.50        # the gate allows a change only if its forecast uses at most half the spare capacity
ETA = 2.0            # assumed cover-layer cost of one MHz-equivalent of 3500 MHz load
HORIZON = 4          # one hour = the next four 15-minute intervals
CANDIDATE_RB = 20.0  # the 3500 MHz layer is a candidate when its PRB use is under 20%
STEP = 96            # 15-minute intervals per day


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """out[:, t] = a[:, t + k]; out of range is NaN."""
    out = np.full(a.shape, np.nan, dtype=np.float32)
    if k > 0:
        out[:, :-k] = a[:, k:]
    elif k < 0:
        out[:, -k:] = a[:, :k]
    else:
        out[:] = a
    return out


class World:
    def __init__(self, data_dir: Path = DATA):
        z = np.load(data_dir / "ops_counters.npz", allow_pickle=False)
        self.manifest = json.loads((data_dir / "manifest.json").read_text())
        self.sites = z["sites"]
        self.sector = z["sector"]
        self.group = z["group"].astype(int)
        rb = {k: z[f"rb_{k}"].astype(np.float32) for k in LAYERS}
        self.S, self.T = rb["nr3500"].shape
        ts = pd.date_range(self.manifest["t0"], periods=self.T, freq="15min", tz="UTC").tz_convert("Europe/Bratislava")
        self.hour = ts.hour.to_numpy()
        self.weekday = ts.dayofweek.to_numpy()
        self.night = (self.hour >= 0) & (self.hour < 5)
        # MHz in use; missing utilisation counts as zero (publisher's advice), and the missing flag is kept.
        used = {k: np.nan_to_num(rb[k], nan=0.0) / 100.0 * BW[k] for k in LAYERS}
        self.rb35 = rb["nr3500"]
        self.u35 = used["nr3500"]
        self.spare = sum(np.maximum(0.0, CAP * BW[k] - used[k]) for k in COVER).astype(np.float32)
        self.cover_missing = np.zeros(self.u35.shape, dtype=bool)
        for k in COVER:
            self.cover_missing |= np.isnan(rb[k])
        en = np.nan_to_num(z["en_nr3500"].astype(np.float32), nan=0.0)
        en[en < 0] = 0
        self.kwh = sum(np.nan_to_num(shift(en, k), nan=0.0) for k in range(1, HORIZON + 1)) / 1000.0
        self._harm, self._allow = {}, {}

    def harm(self, eta: float) -> np.ndarray:
        """Harmful if, in any of the next four intervals, eta x realised 3500 load > HEADROOM x realised spare.
        An interval with no data counts as harmful."""
        key = round(eta, 4)
        if key not in self._harm:
            bad = np.zeros(self.u35.shape, dtype=bool)
            for k in range(1, HORIZON + 1):
                with np.errstate(invalid="ignore"):
                    bad |= ~(eta * shift(self.u35, k) <= HEADROOM * shift(self.spare, k))
            self._harm[key] = bad
        return self._harm[key]

    def forecast(self, k: int, eta_gate: float = ETA, bias: float = 1.0) -> np.ndarray:
        """The gate's forecast of the moved load k intervals ahead: eta_gate x the largest of the same interval
        yesterday, the same interval a week earlier, and a recent interval."""
        u = self.u35
        return bias * eta_gate * np.fmax(np.fmax(shift(u, k - STEP), shift(u, k - 7 * STEP)), shift(u, -(k - 1)))

    def allow(self, eta_gate: float = ETA, margin: float = MARGIN, bias: float = 1.0) -> np.ndarray:
        key = (round(eta_gate, 4), margin, round(bias, 4))
        if key not in self._allow:
            worst = np.zeros(self.u35.shape, dtype=np.float32)
            for k in range(1, HORIZON + 1):
                worst = np.fmax(worst, self.forecast(k, eta_gate, bias) / (margin * np.maximum(self.spare, 1e-9)))
            self._allow[key] = (worst <= 1.0) & ~self.cover_missing & (self.spare > 0)
        return self._allow[key]

    def window(self, d0: int, d1: int) -> tuple[int, int]:
        """Intervals of days d0..d1 that have a week of history before them and an hour of future after them."""
        return max(d0 * STEP, 9 * STEP), min((d1 + 1) * STEP, self.T - HORIZON - 1)

    def groups_mask(self, groups) -> np.ndarray:
        return np.isin(self.group, list(groups))


@lru_cache(maxsize=1)
def get() -> World:
    return World()
