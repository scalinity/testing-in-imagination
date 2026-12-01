"""E7's cells, baselines and decision rule, from the stored patient records. CPU only; no reader is called.

A cell is one reader, one pairing and one dataset (36 on the card). The patient is the unit: a
cell's value is the mean over its patients of each patient's mean over its rows, a row being one
remaining test at one step, and rows whose projection did not converge are left out and counted
(specification 5.3: the raw reader is used there). Every interval, the rank correlation and its
hierarchical bootstrap come from tiicee.stats.

Fitted on labels, always on the four folds of the scored patients that exclude the patient:
- the prior and world-model terms of the gain identity, by test: the secondary predicted gain is
  KL_inc plus the two means
- CEE-Gate's thresholds, by test: the sum of the upper 90% bootstrap bounds of the absolute value
  of each term's mean, resampling patients. A fold whose fitting patients have a mean realized gain
  that is not positive has CEE-Read disabled (specification 5.8)
- the labeled evidence temperature, by test: the tau on a grid from 1/8 to 16 (steps of 2 ** (1/8))
  that minimizes the log loss of b x (q_real / b) ** (1 / tau) over the fitting rows

Final beliefs, after the horizon's tests along the patient's order (ARMS below):

    raw            the reader's own belief: raw simulate-and-re-query with no layer (ACTMED-style)
    repaired       CEE-Read on the stateful track with the pairing's weights. Under the W4 pairing the
                   weights are the reader's own, which is arbitrage-style patching with
                   reader-supplied outcome weights (after Paleka et al.); `arbitrage` repeats that
                   value in the empirical cell
    gated          the same, each step's correction applied only where CEE-Gate allows it
    uniform        the uniform-weight projection: every proposed outcome weighted equally
    content_free   content-free calibration: the raw belief divided by the reader's belief at the
                   empty history, renormalized
    temperature    the labeled evidence temperature, cross-fitted; label-tuned
    bed            prior times likelihood under the empirical model (BED-LLM-style), no re-query

Each baseline is an approximation of the cited idea at this study's budget, not a reproduction of
the cited paper, and the verdict carries each one's name as such (BASELINES). Tests used come from
the rollouts of measure.py: `raw` is the ACTMED-style score with the confidence-threshold commit,
`cee` is CEE-Select with CEE-Commit, `bed` the BED-LLM-style information gain with the
confidence-threshold commit.

Decision rule (the card; specification 13), on the primary predicted gain, mean KL_inc:
- the Spearman correlation of predicted with realized gain across cells, with its 95% hierarchical
  bootstrap interval (datasets, then patients): tiicee.stats.cell_spearman_interval
- sign agreement: among cells whose predicted-gain interval excludes 0, the share whose realized
  gain has the predicted sign
- transfers: the interval lies above 0 and agreement is at least 80%. killed (amendment A3): the
  interval does not lie wholly above 0, whether it includes 0 or lies wholly below it, or agreement
  is below 50%; either kills, whether or not the other check could be made. neither: both checks
  were made and neither of those holds. unassessable: a check could not be made (a resample without
  a rank correlation, or no cell whose predicted-gain interval excludes 0) and the one that could
  does not kill. The interval's two flags say what the interval shows, whatever the signs say.
The rank correlation is also reported for the secondary predicted gain and decides nothing; its
cells carry their own intervals.
"""
from __future__ import annotations

import numpy as np

from tiicee import cee, stats
from tiicee.cee import floor_norm
from tiicee.experiments.e7 import measure
from tiicee.experiments.e7.config import PAIRINGS, Config, stream
from tiicee.experiments.e7.data import Dataset, Patients

ARMS = ("raw", "repaired", "gated", "uniform", "content_free", "temperature", "bed")
# The card: each baseline is named as an approximation of the cited idea (specification 6.3). A baseline is keyed as
# a cell keys it; threshold_commit is the commit rule of a cell's tests_used under raw and bed.
BASELINES = {
    "raw": "approximation_of_actmed_style_simulate_and_requery_scoring",
    "arbitrage": "approximation_of_arbitrage_style_patching_after_paleka_et_al",
    "bed": "approximation_of_bed_llm_style_prior_times_likelihood_information_gain",
    "threshold_commit": "approximation_of_mediq_style_confidence_threshold_commit",
    "content_free": "approximation_of_content_free_calibration",
    "uniform": "approximation_of_uniform_weight_projection",
    "temperature": "approximation_of_labeled_evidence_temperature_cross_fitted",
}
TAU_GRID = np.exp(np.linspace(np.log(0.125), np.log(16.0), 57))         # the two-sided bounds; index 24 is 1
TERMS = ("prior_term", "wm_term")


def _rng(cfg: Config, *key: int) -> np.random.Generator:
    return stream(cfg.analysis_seed, "montecarlo", *key)


def interval(values, units, cfg: Config, key: tuple, other=None) -> dict:
    """Mean over units (of a minus other, paired, when other is given) with its 95% bootstrap interval."""
    found = stats.paired_interval(values, other, units, n_boot=cfg.n_boot, rng=_rng(cfg, *key))
    return {"estimate": found["estimate"], "lo": found["ci"][0], "hi": found["ci"][1], "n": found["n_units"]}


def rows_of(records: list, patients: Patients, pairing: str) -> dict:
    """Every row of a cell as flat arrays: the patient's position and fold, the test, the step, and the row's fields."""
    count = [len(r["row_test"]) for r in records]
    out = {"unit": np.repeat(np.arange(len(records)), count), "fold": np.repeat(np.array(patients.folds), count),
           "test": np.concatenate([r["row_test"] for r in records]), "step": np.concatenate([r["row_step"] for r in records])}
    out.update({name: np.concatenate([r[f"{pairing}_{name}"] for r in records]) for name in measure.ROW_FIELDS})
    return out


def unit_means(values: np.ndarray, unit: np.ndarray, n: int) -> np.ndarray:
    """Each unit's mean over its rows; NaN for a unit with none."""
    with np.errstate(invalid="ignore"):
        return np.bincount(unit, weights=values, minlength=n) / np.bincount(unit, minlength=n)


def cross_fit(rows: dict, n_tests: int, cfg: Config, key: tuple) -> tuple:
    """Per fold and test, from the rows of the other folds: (mean prior term, mean world-model term, gate threshold).

    A test with no fitting row has zero terms and a gate that never opens; so has every test of a
    fold whose fitting patients' mean realized gain is not positive.
    """
    terms = {name: np.zeros((cfg.folds, n_tests)) for name in TERMS}
    threshold = np.full((cfg.folds, n_tests), np.inf)
    for fold in range(cfg.folds):
        fit = rows["converged"] & (rows["fold"] != fold)
        gains = unit_means(rows["gain"][fit], rows["unit"][fit], int(rows["unit"].max()) + 1)
        enabled = np.isfinite(gains).any() and np.nanmean(gains) > 0
        for test in np.unique(rows["test"][fit]):
            here = fit & (rows["test"] == test)
            rng = _rng(cfg, *key, fold, int(test))
            bound = 0.0
            for name in TERMS:
                terms[name][fold, test] = rows[name][here].mean()
                bound += cee.bootstrap_upper_bound(rows[name][here], rows["unit"][here], rng, level=cfg.gate_level,
                                                   n_boot=cfg.n_boot, absolute=True)
            if enabled:
                threshold[fold, test] = bound
    return terms["prior_term"], terms["wm_term"], threshold


def temperatures(records: list, patients: Patients, n_tests: int, cfg: Config) -> np.ndarray:
    """Per fold and test, the labeled evidence temperature fitted on the rows of the other folds; 1 with no fitting row."""
    loss = np.zeros((cfg.folds, n_tests, len(TAU_GRID)))
    for record, fold in zip(records, patients.folds):
        log_b = np.log(floor_norm(record["beliefs_raw"][record["row_step"]]))
        tempered = log_b[:, None, :] + (np.log(floor_norm(record["row_q_real"])) - log_b)[:, None, :] / TAU_GRID[None, :, None]
        top = tempered.max(2, keepdims=True)
        log_p = tempered[:, :, int(record["y"])] - top[:, :, 0] - np.log(np.exp(tempered - top).sum(2))
        np.add.at(loss[fold], record["row_test"], -log_p)
    others = loss.sum(0, keepdims=True) - loss
    return np.where(others.any(2), TAU_GRID[np.argmin(others, axis=2)], 1.0)


def final_beliefs(record: dict, pairing: str, threshold: np.ndarray, tau: np.ndarray, content_free: np.ndarray) -> dict:
    """The belief of each arm of ARMS after the horizon's tests, for one patient; threshold and tau are per test."""
    order, raw = record["order"], floor_norm(record["beliefs_raw"][-1])
    calibrated = raw / floor_norm(content_free)
    return {"raw": raw, "repaired": record[f"{pairing}_repaired"][-1],
            "gated": measure.track(record, pairing, threshold=threshold[order])[-1],
            "uniform": measure.track(record, pairing, uniform=True)[-1],
            "content_free": calibrated / calibrated.sum(),
            "temperature": measure.track(record, pairing, tau=tau[order])[-1], "bed": record["bed"][-1]}


def cell(dataset: Dataset, patients: Patients, records: list, content_free: np.ndarray, pairing: str, cfg: Config, key: tuple) -> tuple:
    """One cell: (its row of aggregates, {"unit", "predicted", "secondary", "realized"} for the decision rule)."""
    n, n_tests = len(records), len(dataset.tests)
    units, folds = np.arange(n), np.array(patients.folds)
    rows = rows_of(records, patients, pairing)
    prior_hat, wm_hat, threshold = cross_fit(rows, n_tests, cfg, key)
    tau = temperatures(records, patients, n_tests, cfg)
    ok = rows["converged"]
    unit, fold, test = rows["unit"][ok], rows["fold"][ok], rows["test"][ok]
    kl_inc, gain = rows["kl_inc"][ok], rows["gain"][ok]
    per_unit = {"predicted": unit_means(kl_inc, unit, n), "realized": unit_means(gain, unit, n),
                "secondary": unit_means(kl_inc + prior_hat[fold, test] + wm_hat[fold, test], unit, n)}
    scored = np.isfinite(per_unit["predicted"])                 # patients with at least one converged row
    if not scored.any():                                        # no predicted gain to rank: said here, with the cell's name
        raise ValueError(f"no projection converged in the {pairing} cell of {dataset.name}")
    out = {"dataset": dataset.name, "pairing": pairing, "n_units": int(scored.sum()), "n_points": int(ok.sum()),
           "converged": float(ok.mean())}
    for j, name in enumerate(("predicted", "secondary", "realized")):
        out[name] = interval(per_unit[name][scored], units[scored], cfg, (*key, 100 + j))
    for name in TERMS:
        out[name] = float(unit_means(rows[name][ok], unit, n)[scored].mean())
    out["qualifies"] = bool(out["predicted"]["lo"] > 0 or out["predicted"]["hi"] < 0)
    out["sign_agrees"] = bool(np.sign(out["realized"]["estimate"]) == np.sign(out["predicted"]["estimate"]))

    allowed = kl_inc > threshold[fold, test]
    out["gate"] = {"allowed": float(allowed.mean()), "beneficial": int((allowed & (gain > 0)).sum()),
                   "harmful": int((allowed & (gain < 0)).sum()), "ungated_beneficial": int((gain > 0).sum()),
                   "ungated_harmful": int((gain < 0).sum()), "disabled_folds": int(np.isinf(threshold).all(1).sum())}

    # amendment A2: the first decision point of each patient's order, described; the per-step profile beside it
    log_tau = np.log(np.array([r[f"{pairing}_tau_b"] for r in records]))
    at_tau = np.array([r[f"{pairing}_kl_inc_at_tau"] for r in records])         # [patient, step]; NaN where no tau_B was found
    clipped = np.array([r[f"{pairing}_tau_clipped"] for r in records])
    mean = lambda column: float(np.nanmean(column)) if np.isfinite(column).any() else None
    first = (rows["step"] == 0) & (rows["test"] == np.array([r["order"][0] for r in records])[rows["unit"]]) & ok
    found = interval(log_tau[:, 0], units, cfg, (*key, 110))
    out["first_point"] = {
        "tau_b": float(np.exp(found["estimate"])), "tau_b_lo": float(np.exp(found["lo"])), "tau_b_hi": float(np.exp(found["hi"])),
        "clipped": float(clipped[:, 0].mean()),
        "search_converged": float(np.mean([r[f"{pairing}_tau_search"][0] for r in records])),
        "kl_inc": float(rows["kl_inc"][first].mean()) if first.any() else None,
        "kl_inc_at_tau_b": mean(at_tau[:, 0]),
        "budget": float(np.mean([r["budget"][0] for r in records])),
        "tau_b_by_step": [float(v) for v in np.exp(log_tau.mean(0))],
        "kl_inc_at_tau_b_by_step": [mean(column) for column in at_tau.T],
        "clipped_by_step": [float(v) for v in clipped.mean(0)],
        "scale_call": "none_public_data_has_no_r0", "limit": "cannot_see_a_distortion_that_depends_on_the_history"}

    y = np.array([int(r["y"]) for r in records])
    beliefs = [final_beliefs(r, pairing, threshold[f], tau[f], content_free) for r, f in zip(records, folds)]
    found = {arm: np.array([measure.scores(b[arm], label) for b, label in zip(beliefs, y)]) for arm in ARMS}
    out["beliefs"] = {arm: {"log_loss": float(v[:, 0].mean()), "accuracy": float(v[:, 1].mean()), "brier": float(v[:, 2].mean())}
                      for arm, v in found.items()}
    for j, arm in enumerate(ARMS[1:]):                          # paired with the raw reader: positive means the arm helps
        out["beliefs"][arm]["log_loss_gain"] = interval(found["raw"][:, 0], units, cfg, (*key, 120 + j), other=found[arm][:, 0])
    out["tests_used"] = {}
    for j, arm in enumerate(("raw", "cee", "bed")):
        values = np.array([r["arm_bed" if arm == "bed" else f"arm_{arm}_{pairing}"] for r in records])
        out["tests_used"][arm] = {"tests_used": interval(values[:, 0], units, cfg, (*key, 140 + j)),
                                  **{name: float(values[:, k].mean()) for k, name in enumerate(measure.ARM_FIELDS) if k}}
    return out, {"unit": np.array(patients.ids)[scored], **{name: values[scored] for name, values in per_unit.items()}}


def rule(table: list, cfg: Config, n_expected: int) -> dict:
    """The card's decision rule over the cells of `table`: one entry per cell, {"dataset", "cell", "unit", "predicted",
    "secondary", "realized", "qualifies", "sign_agrees"}, the last two from the primary predicted gain. With no
    cell there is nothing to correlate, and no verdict."""
    flat = lambda field: np.concatenate([np.broadcast_to(c[field], len(c["unit"])) for c in table])

    def rank(name: str, key: int) -> dict:
        if not table:
            return {"estimate": None, "lo": None, "hi": None, "status": "unassessable", "n_cells": 0}
        found = stats.cell_spearman_interval(flat(name), flat("realized"), flat("cell"), flat("dataset"), flat("unit"),
                                             n_boot=cfg.n_boot, rng=_rng(cfg, key))
        ci = found["ci"] or [None, None]
        return {"estimate": found["estimate"], "lo": ci[0], "hi": ci[1], "status": found["status"], "n_cells": found["n_cells"]}

    primary = rank("predicted", 1)
    qualifying = [c for c in table if c["qualifies"]]
    agreeing = sum(c["sign_agrees"] for c in qualifying)
    agreement = agreeing / len(qualifying) if qualifying else None
    ranked, signed = primary["status"] == "assessed", agreement is not None        # each check, where it could be made
    above = ranked and primary["lo"] > 0
    includes = ranked and primary["lo"] <= 0 <= primary["hi"]
    transfers = bool(above and signed and agreement >= cfg.sign_transfers)
    killed = bool((ranked and not above) or (signed and agreement < cfg.sign_kills))     # A3; either kills, whatever the other says
    secondary = rank("secondary", 2)
    return {"experiment": "E7", "n_cells": len(table), "n_expected_cells": n_expected, "complete": len(table) == n_expected,
            "rank_correlation": primary,
            "sign": {"qualifying_cells": len(qualifying), "agreeing_cells": int(agreeing), "agreement": agreement},
            "interval_above_zero": bool(above), "interval_includes_zero": bool(includes),
            "transfers": transfers, "killed": killed,
            "verdict": "transfers" if transfers else "killed" if killed else "neither" if ranked and signed else "unassessable",
            "secondary": {"rank_correlation": secondary, "decides": False},
            "track": "stateful", "scale_layer": "skipped_g2c_not_met", "baselines": dict(BASELINES)}


def run(cfg: Config, datasets: dict, records: dict, content_free: dict) -> tuple:
    """(the cells' rows, the verdict).

    datasets maps a dataset name to (Dataset, scored Patients); records maps (reader, dataset) to the
    list of that reader's patient records in the patients' order; content_free maps the same key to
    the reader's belief at the empty history. A reader or dataset with no records is left out, and
    the verdict says how many cells it rests on.
    """
    cells, table = [], []
    for d, name in enumerate(cfg.datasets):
        for r, reader in enumerate(cfg.readers):
            if (reader, name) not in records:
                continue
            dataset, patients = datasets[name]
            for p, pairing in enumerate(PAIRINGS):
                row, per_unit = cell(dataset, patients, records[reader, name], content_free[reader, name], pairing, cfg, (10 + d, r, p))
                cells.append({"reader": reader, **row})
                table.append({"dataset": name, "cell": f"{reader}|{pairing}", "qualifies": row["qualifies"],
                              "sign_agrees": row["sign_agrees"], **per_unit})
            w4, own = cells[-2]["beliefs"], cells[-1]["beliefs"]
            w4["arbitrage"] = own["arbitrage"] = dict(w4["repaired"])
    return cells, rule(table, cfg, len(cfg.datasets) * len(cfg.readers) * len(PAIRINGS))
