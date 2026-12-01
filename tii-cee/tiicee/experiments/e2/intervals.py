"""Every interval of E2, from tiicee.stats and from nowhere else: a 95% percentile bootstrap that resamples patients.

A patient's entries (its three renderings, both selectors, every step) stay together: they are
averaged within the patient before patients are resampled (tiicee.stats.paired_interval). Each
interval draws from its own stream of the analysis seed, found from the name of what it estimates,
so an interval does not depend on which others were computed, and every reader is resampled with
the same patients.
"""
from __future__ import annotations

import zlib

import numpy as np

from tiicee import stats
from tiicee.twin.env import stream


def mean(values, units, cfg, name: str, minus=None) -> dict:
    """The mean over patients of each patient's mean of values (or of values - minus), with its interval.

    Entries that are not finite (a projection that did not converge has no KL_inc) are left out, in
    pairs, and counted. With nothing left the estimate is None.
    """
    values, units = np.asarray(values, dtype=float), np.asarray(units)
    keep = np.isfinite(values)
    if minus is not None:
        minus = np.asarray(minus, dtype=float)
        keep &= np.isfinite(minus)
    left_out = int((~keep).sum())
    if not keep.any():
        return {"estimate": None, "lo": None, "hi": None, "units": 0, "n": 0, "left_out": left_out}
    rng = stream(cfg.analysis_seed, "montecarlo", cfg.split, zlib.crc32(name.encode()))
    found = stats.paired_interval(values[keep], None if minus is None else minus[keep], units[keep], n_boot=cfg.n_boot, rng=rng)
    return {"estimate": found["estimate"], "lo": found["ci"][0], "hi": found["ci"][1],
            "units": found["n_units"], "n": found["n_rows"], "left_out": left_out}
