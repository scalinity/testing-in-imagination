"""E7's cells, cross-fitted quantities, baselines and decision rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from test_e7_support import run_readers, tiny_world
from tiicee import cee, stats
from tiicee.experiments.e7 import analysis, config, measure
from tiicee.experiments.e7.config import PAIRINGS, stream
from tiicee.pipeline import export_guard

CFG = config.tiny()
READERS = {"fake_a": dict(power=1.5, delta=0.3), "fake_b": dict(power=0.6, delta=-0.2, salt="b")}
RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def finished():
    prepared = tiny_world()
    records, content_free = run_readers(prepared, CFG, READERS)
    datasets = {name: (dataset, scored) for name, (dataset, scored, _) in prepared.items()}
    cells, verdict = analysis.run(CFG, datasets, records, content_free)
    return datasets, records, content_free, cells, verdict


def cell_of(cells, reader, dataset, pairing):
    return next(c for c in cells if (c["reader"], c["dataset"], c["pairing"]) == (reader, dataset, pairing))


# ---- cross-fitted quantities ------------------------------------------------------------------
def rows(unit, fold, test, prior, wm, gain=None, converged=None):
    n = len(unit)
    return {"unit": np.array(unit), "fold": np.array(fold), "test": np.array(test), "step": np.zeros(n, dtype=int),
            "kl_inc": np.zeros(n), "gain": np.ones(n) if gain is None else np.array(gain, dtype=float),
            "prior_term": np.array(prior, dtype=float), "wm_term": np.array(wm, dtype=float),
            "converged": np.ones(n, dtype=bool) if converged is None else np.array(converged)}


def test_terms_and_gate_bounds_come_from_the_other_folds():
    cfg = config.tiny(folds=2, n_boot=300)
    table = rows(unit=[0, 0, 1, 1, 2, 3, 3], fold=[0, 0, 0, 0, 1, 1, 1], test=[0, 1, 0, 1, 0, 0, 0],
                 prior=[0.1, 0.5, 0.3, 0.7, -0.2, 0.4, 0.6], wm=[1, 2, 3, 4, 5, 6, 7])
    prior, wm, threshold = analysis.cross_fit(table, 3, cfg, (9,))
    assert prior[0].tolist() == pytest.approx([np.mean([-0.2, 0.4, 0.6]), 0.0, 0.0])     # fold 0 is fitted on fold 1's rows
    assert prior[1].tolist() == pytest.approx([0.2, 0.6, 0.0]) and wm[1].tolist() == pytest.approx([2.0, 3.0, 0.0])
    assert np.isinf(threshold[0, 1:]).all() and np.isinf(threshold[:, 2]).all()          # no fitting row: the gate stays shut
    rng = stream(cfg.analysis_seed, "montecarlo", 9, 1, 0)
    expected = sum(cee.bootstrap_upper_bound(np.array(v), np.array([0, 1]), rng, level=0.90, n_boot=300, absolute=True)
                   for v in ([0.1, 0.3], [1.0, 3.0]))
    assert threshold[1, 0] == pytest.approx(expected)
    assert threshold[1, 0] >= abs(np.mean([0.1, 0.3])) + abs(np.mean([1.0, 3.0])) - 1e-12


def test_unconverged_rows_and_a_reader_that_does_not_gain_are_left_out():
    cfg = config.tiny(folds=2, n_boot=100)
    table = rows(unit=[0, 0, 1, 2], fold=[0, 0, 0, 1], test=[0, 0, 0, 0], prior=[0.1, 99.0, 0.3, 0.0], wm=[0, 0, 0, 0],
                 converged=[True, False, True, True])
    prior, _, threshold = analysis.cross_fit(table, 1, cfg, (9,))
    assert prior[1, 0] == pytest.approx(0.2) and np.isfinite(threshold[1, 0])
    losing = dict(table, gain=np.array([-1.0, 5.0, 0.5, 1.0]))                           # fold 0's patients average -0.25: no gain
    prior, _, threshold = analysis.cross_fit(losing, 1, cfg, (9,))
    assert prior[1, 0] == pytest.approx(0.2) and np.isinf(threshold[1]).all() and np.isfinite(threshold[0, 0])


def test_the_labeled_temperature_is_fitted_on_the_other_folds():
    """Posteriors that over-react by a power of 2 on test 0 and under-react by 0.5 on test 1: tau near 2 and near 0.5."""
    rng = np.random.default_rng(0)
    records, folds = [], []
    for i in range(300):
        b = rng.dirichlet(np.full(3, 4.0), size=2)
        lik = rng.dirichlet(np.full(3, 1.5), size=2)
        calibrated = b * lik / (b * lik).sum(1, keepdims=True)
        y = int(rng.choice(3, p=calibrated[0]))
        power = np.array([2.0, 0.5]) if i % 3 else np.array([1.0, 1.0])                  # fold 0's own rows are calibrated
        q = b * lik ** power[:, None]
        truth = b * lik
        if rng.random() < 0.5:                                                           # row 1's label comes from its own posterior
            y = int(rng.choice(3, p=truth[1] / truth[1].sum()))
            keep = [1]
        else:
            keep = [0]
        records.append({"beliefs_raw": b[keep], "row_step": np.array([0]), "row_test": np.array(keep),
                        "row_q_real": q[keep] / q[keep].sum(1, keepdims=True), "y": np.array(y)})
        folds.append(0 if i % 3 == 0 else 1 + i % 2)

    class Folded:
        pass

    patients = Folded()
    patients.folds = tuple(folds)
    tau = analysis.temperatures(records, patients, 3, config.tiny(folds=3))
    assert tau.shape == (3, 3) and (tau[:, 2] == 1.0).all()                              # a test with no row keeps tau = 1
    assert 1.5 < tau[0, 0] < 2.7 and 0.35 < tau[0, 1] < 0.72                             # fold 0 sees only the distorted folds
    assert tau[1, 0] < tau[0, 0] and tau[1, 1] > tau[0, 1]                               # the others also see fold 0's calibrated rows
    assert analysis.TAU_GRID[24] == pytest.approx(1.0) and analysis.TAU_GRID[[0, -1]].tolist() == pytest.approx([0.125, 16.0])
    assert set(np.unique(tau)) <= set(analysis.TAU_GRID) | {1.0}


def test_final_beliefs_of_every_arm(finished):
    datasets, records, content_free, _, _ = finished
    dataset, patients = datasets["hcv"]
    record, cf = records["fake_a", "hcv"][0], content_free["fake_a", "hcv"]
    n_tests, horizon = len(dataset.tests), dataset.horizon
    shut, ones = np.full(n_tests, np.inf), np.ones(n_tests)
    found = analysis.final_beliefs(record, "w4", shut, ones, cf)
    assert set(found) == set(analysis.ARMS)
    raw = cee.floor_norm(record["beliefs_raw"][-1])
    plain = measure.track(record, "w4", threshold=[np.inf] * horizon)[-1]
    assert found["raw"] == pytest.approx(raw) and found["repaired"] == pytest.approx(record["w4_repaired"][-1])
    assert found["gated"] == pytest.approx(plain) and found["temperature"] == pytest.approx(plain, abs=1e-10)
    assert found["content_free"] == pytest.approx(raw / cee.floor_norm(cf) / (raw / cee.floor_norm(cf)).sum())
    assert found["bed"] == pytest.approx(record["bed"][-1]) and found["uniform"] == pytest.approx(measure.track(record, "w4", uniform=True)[-1])
    opened = analysis.final_beliefs(record, "w4", np.full(n_tests, -np.inf), ones, cf)
    assert opened["gated"] == pytest.approx(record["w4_repaired"][-1])
    per_test = np.full(n_tests, 1.0)
    per_test[record["order"][0]] = 4.0                                                   # the temperature of the test taken first
    assert analysis.final_beliefs(record, "w4", shut, per_test, cf)["temperature"] == pytest.approx(
        measure.track(record, "w4", tau=[4.0] + [1.0] * (horizon - 1))[-1])
    assert all(b.sum() == pytest.approx(1.0) for b in found.values())


# ---- cells ------------------------------------------------------------------------------------
def test_a_cells_gains_are_means_over_patients_of_their_rows(finished):
    datasets, records, _, cells, _ = finished
    for reader in READERS:
        for name, (dataset, patients) in datasets.items():
            for pairing in PAIRINGS:
                found, own = cell_of(cells, reader, name, pairing), records[reader, name]
                per = [(r[f"{pairing}_kl_inc"][r[f"{pairing}_converged"]].mean(), r[f"{pairing}_gain"][r[f"{pairing}_converged"]].mean()) for r in own]
                assert found["predicted"]["estimate"] == pytest.approx(np.mean([p for p, _ in per]))
                assert found["realized"]["estimate"] == pytest.approx(np.mean([g for _, g in per]))
                assert found["predicted"]["lo"] <= found["predicted"]["estimate"] <= found["predicted"]["hi"]
                assert found["n_units"] == len(own) == len(patients.ids) and found["n_points"] == sum(r[f"{pairing}_converged"].sum() for r in own)
                assert found["qualifies"] == (found["predicted"]["lo"] > 0) and found["predicted"]["estimate"] > 0
                assert found["sign_agrees"] == (found["realized"]["estimate"] > 0)
                assert found["secondary"]["estimate"] - found["predicted"]["estimate"] == pytest.approx(
                    found["realized"]["estimate"] - found["predicted"]["estimate"], abs=0.05)   # the terms carry over between folds
                assert found["prior_term"] + found["wm_term"] == pytest.approx(found["realized"]["estimate"] - found["predicted"]["estimate"])


def test_rows_whose_projection_did_not_converge_are_left_out_and_counted(finished):
    datasets, records, content_free, cells, _ = finished
    dataset, patients = datasets["hcv"]
    own = [dict(r) for r in records["fake_a", "hcv"]]
    for i, r in enumerate(own[:3]):
        flags = r["w4_converged"].copy()
        flags[:] = False if i == 0 else flags                                            # one patient loses every row
        flags[::2] = False
        r["w4_converged"] = flags
        r["w4_gain"] = np.where(flags, r["w4_gain"], 1e6)                                # what a failed row holds must not matter
    found, per_unit = analysis.cell(dataset, patients, own, content_free["fake_a", "hcv"], "w4", CFG, (11, 0, 0))
    kept = [r for r in own if r["w4_converged"].any()]
    assert found["n_units"] == len(own) - 1 == len(per_unit["unit"]) and patients.ids[0] not in per_unit["unit"]
    assert found["n_points"] == sum(int(r["w4_converged"].sum()) for r in own)
    assert found["converged"] == pytest.approx(found["n_points"] / sum(len(r["w4_converged"]) for r in own))
    assert found["realized"]["estimate"] == pytest.approx(np.mean([r["w4_gain"][r["w4_converged"]].mean() for r in kept]))
    assert found["predicted"]["estimate"] == pytest.approx(np.mean([r["w4_kl_inc"][r["w4_converged"]].mean() for r in kept]))
    assert found["gate"]["ungated_beneficial"] + found["gate"]["ungated_harmful"] <= found["n_points"]
    before = cell_of(cells, "fake_a", "hcv", "w4")
    assert found["beliefs"]["raw"] == before["beliefs"]["raw"] and found["n_points"] < before["n_points"]
    none = [dict(r, w4_converged=np.zeros_like(r["w4_converged"])) for r in records["fake_a", "hcv"]]
    with pytest.raises(ValueError, match="no projection converged in the w4 cell of hcv"):     # nothing to rank: said, not exported
        analysis.cell(dataset, patients, none, content_free["fake_a", "hcv"], "w4", CFG, (11, 0, 0))


def test_the_secondary_gain_adds_the_other_folds_terms(finished):
    datasets, records, _, cells, _ = finished
    dataset, patients = datasets["ckd"]
    own = records["fake_a", "ckd"]
    table = analysis.rows_of(own, patients, "empirical")
    prior, wm, _ = analysis.cross_fit(table, len(dataset.tests), CFG, (10, 0, 1))
    per = []
    for i, r in enumerate(own):
        ok = r["empirical_converged"]
        fold = patients.folds[i]
        per.append((r["empirical_kl_inc"][ok] + prior[fold, r["row_test"][ok]] + wm[fold, r["row_test"][ok]]).mean())
    assert cell_of(cells, "fake_a", "ckd", "empirical")["secondary"]["estimate"] == pytest.approx(np.mean(per))
    elsewhere = table["fold"] != 0
    assert prior[0, 3] == pytest.approx(table["prior_term"][elsewhere & (table["test"] == 3) & table["converged"]].mean())


def test_first_decision_point_coordinates_and_the_gate_counts(finished):
    datasets, records, _, cells, _ = finished
    for pairing in PAIRINGS:
        found, own = cell_of(cells, "fake_b", "hcv", pairing), records["fake_b", "hcv"]
        first = found["first_point"]
        log_tau = np.log([r[f"{pairing}_tau_b"][0] for r in own])
        assert first["tau_b"] == pytest.approx(np.exp(log_tau.mean())) and first["tau_b_lo"] <= first["tau_b"] <= first["tau_b_hi"]
        assert first["clipped"] == pytest.approx(np.mean([r[f"{pairing}_tau_clipped"][0] for r in own]))
        assert first["search_converged"] == pytest.approx(np.mean([r[f"{pairing}_tau_search"][0] for r in own]))
        taken = [r[f"{pairing}_kl_inc"][(r["row_step"] == 0) & (r["row_test"] == r["order"][0])][0] for r in own]
        assert first["kl_inc"] == pytest.approx(np.mean(taken)) and first["budget"] == pytest.approx(np.mean([r["budget"][0] for r in own]))
        assert first["kl_inc_at_tau_b"] == pytest.approx(np.nanmean([r[f"{pairing}_kl_inc_at_tau"][0] for r in own]))
        assert len(first["tau_b_by_step"]) == datasets["hcv"][0].horizon and first["tau_b_by_step"][0] == pytest.approx(first["tau_b"])
        at_tau = np.array([r[f"{pairing}_kl_inc_at_tau"] for r in own]).T                # the per-step profile of both coordinates
        expected = [np.nanmean(column) if np.isfinite(column).any() else None for column in at_tau]
        assert first["kl_inc_at_tau_b_by_step"] == [None if value is None else pytest.approx(value) for value in expected]
        assert len(expected) == datasets["hcv"][0].horizon and first["kl_inc_at_tau_b_by_step"][0] == first["kl_inc_at_tau_b"]
        assert first["clipped_by_step"] == pytest.approx(np.mean([r[f"{pairing}_tau_clipped"] for r in own], axis=0).tolist())
        assert first["clipped_by_step"][0] == first["clipped"]
        gate = found["gate"]
        gains = np.concatenate([r[f"{pairing}_gain"][r[f"{pairing}_converged"]] for r in own])
        assert gate["ungated_beneficial"] == (gains > 0).sum() and gate["ungated_harmful"] == (gains < 0).sum()
        dataset, patients = datasets["hcv"]
        table = analysis.rows_of(own, patients, pairing)                                 # the gate, by hand: KL_inc above the fold's bound
        _, _, threshold = analysis.cross_fit(table, len(dataset.tests), CFG, (11, 1, PAIRINGS.index(pairing)))
        opened = table["converged"] & (table["kl_inc"] > threshold[table["fold"], table["test"]])
        assert gate["allowed"] == pytest.approx(opened.sum() / table["converged"].sum())
        assert gate["beneficial"] == (opened & (table["gain"] > 0)).sum() and gate["harmful"] == (opened & (table["gain"] < 0)).sum()
        assert gate["disabled_folds"] == np.isinf(threshold).all(1).sum()
    shut = cell_of(cells, "fake_b", "ckd", "empirical")["gate"]                          # this reader loses under the fitted model
    assert shut["disabled_folds"] == CFG.folds and (shut["allowed"], shut["beneficial"], shut["harmful"]) == (0.0, 0, 0)
    assert any(0 < c["gate"]["allowed"] < 1 for c in cells)                              # and somewhere the gate opens for some points only


def test_beliefs_and_tests_used_are_means_over_patients(finished):
    datasets, records, content_free, cells, _ = finished
    for pairing in PAIRINGS:
        found, own = cell_of(cells, "fake_a", "ddxplus", pairing), records["fake_a", "ddxplus"]
        raw = [measure.scores(cee.floor_norm(r["beliefs_raw"][-1]), int(r["y"])) for r in own]
        repaired = [measure.scores(r[f"{pairing}_repaired"][-1], int(r["y"])) for r in own]
        assert found["beliefs"]["raw"] == pytest.approx(dict(zip(("log_loss", "accuracy", "brier"), np.mean(raw, axis=0))))
        assert found["beliefs"]["repaired"]["log_loss"] == pytest.approx(np.mean(repaired, axis=0)[0])
        gain = found["beliefs"]["repaired"]["log_loss_gain"]
        assert gain["estimate"] == pytest.approx(np.mean(raw, axis=0)[0] - np.mean(repaired, axis=0)[0]) and gain["lo"] <= gain["estimate"] <= gain["hi"]
        assert set(found["beliefs"]) == set(analysis.ARMS) | {"arbitrage"}
        for arm, key in (("raw", f"arm_raw_{pairing}"), ("cee", f"arm_cee_{pairing}"), ("bed", "arm_bed")):
            values = np.mean([r[key] for r in own], axis=0)
            used = found["tests_used"][arm]
            assert used["tests_used"]["estimate"] == pytest.approx(values[0]) and 0 <= values[0] <= datasets["ddxplus"][0].horizon
            assert [used[name] for name in measure.ARM_FIELDS[1:]] == pytest.approx(values[1:].tolist())
    w4, own = cell_of(cells, "fake_a", "ddxplus", "w4"), cell_of(cells, "fake_a", "ddxplus", "empirical")
    assert w4["beliefs"]["arbitrage"] == w4["beliefs"]["repaired"] == own["beliefs"]["arbitrage"]      # the reader's own weights
    assert own["beliefs"]["repaired"] != own["beliefs"]["arbitrage"]
    for arm in ("content_free", "bed"):                                                  # these do not depend on the pairing
        assert w4["beliefs"][arm]["log_loss"] == own["beliefs"][arm]["log_loss"]
        assert w4["beliefs"][arm]["log_loss_gain"]["estimate"] == own["beliefs"][arm]["log_loss_gain"]["estimate"]
    assert w4["beliefs"]["raw"] == own["beliefs"]["raw"] and w4["tests_used"]["bed"]["correct"] == own["tests_used"]["bed"]["correct"]


# ---- the decision rule ------------------------------------------------------------------------
def table(predicted, realized, n=40, noise=0.01, qualifies=None, agrees=None, seed=0):
    """Cells over three datasets with the given mean predicted and realized gains, on shared patients."""
    rng, out = np.random.default_rng(seed), []
    for k, (p, g) in enumerate(zip(predicted, realized)):
        out.append({"dataset": "ckd hcv ddxplus".split()[k % 3], "cell": f"r{k // 3}|w4", "unit": np.arange(n),
                    "predicted": p + noise * rng.standard_normal(n), "secondary": g + noise * rng.standard_normal(n),
                    "realized": g + noise * rng.standard_normal(n), "qualifies": True if qualifies is None else qualifies[k],
                    "sign_agrees": (g > 0) if agrees is None else agrees[k]})
    return out


def test_the_rule_is_the_statistics_modules_interval_and_the_cards_thresholds():
    cfg = config.tiny(n_boot=300)
    predicted = np.linspace(0.05, 0.6, 12)
    built = table(predicted, 0.8 * predicted)
    found = analysis.rule(built, cfg, 12)
    direct = stats.cell_spearman_interval(
        np.concatenate([c["predicted"] for c in built]), np.concatenate([c["realized"] for c in built]),
        np.concatenate([np.full(40, c["cell"]) for c in built]), np.concatenate([np.full(40, c["dataset"]) for c in built]),
        np.concatenate([c["unit"] for c in built]), n_boot=300, rng=stream(cfg.analysis_seed, "montecarlo", 1))
    assert found["rank_correlation"] == {"estimate": direct["estimate"], "lo": direct["ci"][0], "hi": direct["ci"][1],
                                         "status": "assessed", "n_cells": 12}
    assert direct["method"].startswith("hierarchical percentile bootstrap: datasets, then patients")
    assert found["rank_correlation"]["lo"] > 0 and found["sign"] == {"qualifying_cells": 12, "agreeing_cells": 12, "agreement": 1.0}
    assert (found["verdict"], found["transfers"], found["killed"], found["complete"]) == ("transfers", True, False, True)
    assert found["secondary"]["decides"] is False and found["secondary"]["rank_correlation"]["estimate"] > 0.9
    assert set(found["secondary"]) == {"rank_correlation", "decides"}                   # the rank correlation, and nothing that decides
    assert (found["track"], found["scale_layer"]) == ("stateful", "skipped_g2c_not_met")


def test_every_baseline_is_named_as_an_approximation_of_the_cited_idea(finished):
    _, _, _, cells, verdict = finished
    assert verdict["baselines"] == analysis.BASELINES and len(analysis.BASELINES) == 7
    assert all(name.startswith("approximation_of_") for name in analysis.BASELINES.values())
    reported = (set(cells[0]["beliefs"]) | set(cells[0]["tests_used"]) | {"threshold_commit"}) - {"repaired", "gated", "cee"}
    assert set(analysis.BASELINES) == reported                                           # every baseline a cell reports, and the commit rule
    export_guard.check_aggregate({"baselines": analysis.BASELINES})


def test_each_way_the_rule_can_come_out():
    cfg = config.tiny(n_boot=300)
    predicted = np.linspace(0.05, 0.6, 12)
    signs = lambda k: [True] * k + [False] * (12 - k)
    assert analysis.rule(table(predicted, 0.8 * predicted, agrees=signs(10)), cfg, 12)["verdict"] == "transfers"     # 10 of 12 is 83%
    middling = analysis.rule(table(predicted, 0.8 * predicted, agrees=signs(9)), cfg, 12)                           # 75%: neither
    assert (middling["verdict"], middling["transfers"], middling["killed"]) == ("neither", False, False)
    assert analysis.rule(table(predicted, 0.8 * predicted, agrees=signs(6)), cfg, 12)["verdict"] == "neither"       # exactly 50% does not kill
    low = analysis.rule(table(predicted, 0.8 * predicted, agrees=signs(5)), cfg, 12)                                # below 50% kills
    assert low["verdict"] == "killed" and low["interval_above_zero"] and not low["interval_includes_zero"]
    shuffled = np.random.default_rng(3).permutation(predicted)
    flat = analysis.rule(table(predicted, shuffled), cfg, 12)                                                       # no rank agreement
    assert flat["verdict"] == "killed" and flat["interval_includes_zero"] and flat["sign"]["agreement"] == 1.0
    partial = analysis.rule(table(predicted, 0.8 * predicted, qualifies=[True] * 4 + [False] * 8, agrees=signs(3)), cfg, 12)
    assert partial["sign"] == {"qualifying_cells": 4, "agreeing_cells": 3, "agreement": 0.75}                       # only qualifying cells count
    edge = analysis.rule(table(predicted, 0.8 * predicted, qualifies=[True] * 5 + [False] * 7, agrees=signs(4)), cfg, 12)
    assert edge["sign"]["agreement"] == 0.8 and edge["verdict"] == "transfers"                                      # at least 80%
    nothing = analysis.rule(table(predicted, 0.8 * predicted, qualifies=[False] * 12), cfg, 12)
    assert nothing["verdict"] == "unassessable" and nothing["sign"]["agreement"] is None and not nothing["killed"]
    assert nothing["interval_above_zero"] and not nothing["transfers"]                  # what the interval shows, whatever the signs say
    fewer = analysis.rule(table(predicted[:6], 0.8 * predicted[:6]), cfg, 12)
    assert (fewer["n_cells"], fewer["n_expected_cells"], fewer["complete"]) == (6, 12, False)


def test_an_interval_wholly_below_zero_kills():
    """Amendment A3: the claim is killed when the interval is not wholly above 0, whether it includes 0 or lies below it."""
    cfg = config.tiny(n_boot=300)
    predicted = np.linspace(0.05, 0.6, 12)
    signs = lambda k: [True] * k + [False] * (12 - k)
    for k in (12, 10, 9, 6):                                                             # whatever the signs say: 100%, 83%, 75%, 50%
        inverted = analysis.rule(table(predicted, -0.8 * predicted, agrees=signs(k)), cfg, 12)
        assert inverted["rank_correlation"]["status"] == "assessed" and inverted["rank_correlation"]["hi"] < 0
        assert (inverted["verdict"], inverted["killed"], inverted["transfers"]) == ("killed", True, False)
        assert not inverted["interval_includes_zero"] and not inverted["interval_above_zero"]      # the flags say what the interval shows
    unsigned = analysis.rule(table(predicted, -0.8 * predicted, qualifies=[False] * 12), cfg, 12)  # and when no cell qualifies
    assert unsigned["sign"]["agreement"] is None and unsigned["verdict"] == "killed"
    above = analysis.rule(table(predicted, 0.8 * predicted, agrees=signs(9)), cfg, 12)             # above 0 at 75% is still neither
    assert above["interval_above_zero"] and (above["verdict"], above["killed"]) == ("neither", False)


def test_either_half_of_the_kill_rule_is_enough_when_the_other_check_cannot_be_made():
    cfg = config.tiny(n_boot=300)
    predicted = np.linspace(0.05, 0.6, 12)
    signs = lambda k: [True] * k + [False] * (12 - k)
    shuffled = np.random.default_rng(3).permutation(predicted)
    unsigned = analysis.rule(table(predicted, shuffled, qualifies=[False] * 12), cfg, 12)       # no cell qualifies; the interval includes 0
    assert unsigned["sign"] == {"qualifying_cells": 0, "agreeing_cells": 0, "agreement": None}
    assert (unsigned["verdict"], unsigned["killed"], unsigned["interval_includes_zero"], unsigned["transfers"]) == ("killed", True, True, False)
    level = np.full(12, 0.3)                                                             # every cell predicts the same gain: no rank correlation
    unranked = analysis.rule(table(level, 0.8 * predicted, noise=0.0, agrees=signs(5)), cfg, 12)
    assert unranked["rank_correlation"] == {"estimate": None, "lo": None, "hi": None, "status": "unassessable", "n_cells": 12}
    assert (unranked["verdict"], unranked["killed"]) == ("killed", True) and unranked["sign"]["agreement"] == pytest.approx(5 / 12)
    assert not unranked["interval_includes_zero"] and not unranked["interval_above_zero"]
    for k in (6, 12):                                                                    # no kill, and a check missing: no verdict
        missing = analysis.rule(table(level, 0.8 * predicted, noise=0.0, agrees=signs(k)), cfg, 12)
        assert (missing["verdict"], missing["transfers"], missing["killed"]) == ("unassessable", False, False)


def test_an_analysis_with_no_cell_has_no_verdict(finished):
    datasets = finished[0]
    cells, verdict = analysis.run(CFG, datasets, {}, {})
    assert cells == [] and (verdict["n_cells"], verdict["complete"], verdict["verdict"]) == (0, False, "unassessable")
    assert verdict["rank_correlation"] == {"estimate": None, "lo": None, "hi": None, "status": "unassessable", "n_cells": 0}
    assert verdict["sign"]["agreement"] is None and not verdict["killed"] and not verdict["transfers"]
    export_guard.check_aggregate(verdict)


def test_the_whole_analysis_is_reproducible_exportable_and_says_what_is_missing(finished):
    datasets, records, content_free, cells, verdict = finished
    again_cells, again = analysis.run(CFG, datasets, records, content_free)
    assert json.dumps(again_cells) == json.dumps(cells) and again == verdict
    assert len(cells) == 12 == verdict["n_cells"] == verdict["n_expected_cells"] and verdict["complete"]
    assert [(c["dataset"], c["reader"], c["pairing"]) for c in cells] == [
        (d, r, p) for d in CFG.datasets for r in CFG.readers for p in PAIRINGS]
    assert verdict["verdict"] in ("transfers", "killed", "neither", "unassessable")
    export_guard.check_aggregate({"cells": cells})                                       # names and numbers only
    export_guard.check_aggregate(verdict)
    part = {key: value for key, value in records.items() if key[0] == "fake_a"}
    cells_a, verdict_a = analysis.run(CFG, datasets, part, content_free)
    assert len(cells_a) == 6 and verdict_a["n_cells"] == 6 and not verdict_a["complete"]
    assert cells_a == [c for c in cells if c["reader"] == "fake_a"]                      # a cell does not depend on the other reader


def test_e7_follows_e1s_decisions():
    """The track and the absence of a scale layer are E1's selected layer (results/E1/verdicts.json)."""
    path = RESULTS / "E1" / "verdicts.json"
    if not path.exists():
        pytest.skip("E1's verdicts are not in this checkout")
    e1 = json.loads(path.read_text())
    assert e1["track_selection"]["verdict"] == "stateful" and e1["selected_layer"]["track"] == "stateful"
    assert e1["usable_outside"]["verdict"] is False and e1["selected_layer"]["scale"] is None      # G2c not met: no CEE-Scale
    assert e1["variant_selection"]["verdict"] == "shrink-only"
    assert measure.SCALE_VARIANT == "two-sided"                                          # tau_B is the diagnostic, not a repair
