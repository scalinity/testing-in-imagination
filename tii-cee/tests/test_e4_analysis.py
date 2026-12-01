"""Stage e4_analysis (tiicee/experiments/e4/analysis.py) on four invented cohorts replayed through the
replay stage's own code: endpoints, cross-fitting, units of resampling, and what is approved."""
import json

import numpy as np
import pytest

from test_clinical_support import approved, context, until_done
from test_e4_support import cohort_stage, study_roles
from tiicee import stats
from tiicee.experiments.e4 import analysis, config, replay
from tiicee.pipeline import export_guard
from tiicee.pipeline.export_guard import Refused

VERIFIED = {"section_8_3_verified": True, "section_8_5_verified": True}


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """The thirteen policies, twelve invented admissions each, every policy replayed by its own stage as
    the graph has it, once for this module."""
    base, roles = tmp_path_factory.mktemp("e4"), {}
    with pytest.MonkeyPatch.context() as patch:
        for policy in config.POLICIES:
            make_ctx, engines, _, cohort_roles = cohort_stage(base / policy.name, patch, cohort=policy.cohort, sizes=12,
                                                              stage_id=f"e4-replay-{policy.name}",
                                                              args=["--cohort", policy.cohort, "--policy", policy.name])
            ctx, processes = until_done(make_ctx, replay.run)
            assert processes == 2 and {call[0] for call in engines.calls} == {policy.name}  # this policy and no other
            roles[policy.role("replay")], roles[policy.role("fit")] = ctx.out_dir, cohort_roles[policy.role("fit")]
    roles.update(study_roles(base / "study"))
    (base / "repairs.json").write_text(json.dumps(VERIFIED))
    roles["repairs"] = base / "repairs.json"
    return base, roles


@pytest.fixture
def stage(replays, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "N_BOOT", 200)
    return context(tmp_path, "e4-analysis", [], replays[1], {"analysis": 11})


@pytest.fixture(scope="module")
def analysed(replays, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "N_BOOT", 200)
        ctx = context(tmp_path_factory.mktemp("analysis"), "e4-analysis", [], replays[1], {"analysis": 11})
        analysis.run(ctx)
        return ctx, approved(ctx)


def world(report, cohort, name="w3"):
    (entry,) = [e for e in report["cohorts"] if e["cohort"] == cohort]
    (found,) = [w for w in entry["worlds"] if w["world"] == name]
    return found


def test_the_report_holds_the_cards_endpoints_for_every_cohort_and_world(analysed):
    ctx, report = analysed
    assert report["stage"] == "e4-analysis" and report["world_models"] == ["w3", "w4"] and report["primary_world_model"] == "w3"
    assert report["arms"] == {"raw": "evaluated", "v1": "evaluated", "a1": "evaluated", "a1s": "SKIPPED BY GATE"}
    assert [e["cohort"] for e in report["cohorts"]] == ["P", "S", "X", "B"] and len(report["policies"]) == 13
    assert report["primary"] == world(report, "X")["log_loss_change"] and report["primary"]["n_units"] == 60
    for cohort, units in (("P", 12), ("S", 12), ("X", 60), ("B", 12)):
        for name in ("w3", "w4"):
            found = world(report, cohort, name)
            assert found["log_loss_change"]["n_units"] == units and len(found["log_loss_change"]["ci"]) == 2
            assert found["admissions"] == units  # admissions, however many policies of the cohort read each
            assert [entry["k"] for entry in found["k_sensitivity"]] == [8, 16]
            assert [entry["lam"] for entry in found["frontier"]] == [0.0, 0.5, 1.0, 2.0]
            assert set(found["t5"]) == {"raw", "v1", "a1"} and 0 <= found["t5_a1_minus_v1"]["p_value"] <= 1
            assert found["curve"][0]["read"] == 0 and found["curve"][0]["n"] >= found["curve"][-1]["n"] > 0
            assert found["curve"][0]["raw_loss"] == pytest.approx(found["curve"][0]["corrected_loss"])  # nothing read yet
            assert found["applications"]["gated"]["applications"] <= found["applications"]["ungated"]["applications"]
            stops = [entry["a1_stop"] for entry in found["frontier"]]
            assert stops == sorted(stops, reverse=True) and stops[0] <= found["stop"]["v1"]  # a prefix of the logged evidence
            assert found["cost"]["a1_minus_v1_normalized"]["estimate"] <= 0
    assert "policies" in world(report, "S")["log_loss_change"] and len(world(report, "B")["log_loss_change"]["policies"]["ids"]) == 3
    assert world(report, "X")["gain"]["n_units"] > 0 and len(world(report, "X")["drift"]) == 4
    assert world(report, "S")["gain"] is None  # steps of policies that share admissions: reported per policy
    for name in ("w3", "w4"):  # amendment A2: the fifth interval, beside the four by diagnosis and over the same steps
        top, by_diagnosis = world(report, "X", name)["drift_top_diagnosis"], world(report, "X", name)["drift"]
        assert len(top["ci"]) == 2 and top["n_units"] == by_diagnosis[0]["n_units"] > 0 and "class" not in top
        assert world(report, "S", name)["drift_top_diagnosis"] is None and world(report, "P", name)["drift_top_diagnosis"]["n_units"] > 0
    assert set(report["holm_t5_a1_minus_v1"]) == {"w3", "w4"} and set(report["holm_t5_a1_minus_v1"]["w3"]) == {"P", "S", "X", "B"}


def test_every_policy_has_its_descriptive_coordinates_and_no_regime_call(analysed):
    _, report = analysed
    for described in report["policies"]:
        assert described["admissions"] == 12 and described["unread"] == 0 and described["calibration"]["temperature"] > 0
        for found in described["worlds"]:
            first = found["first_point"]
            assert first["n"] > 0 and 0.125 <= first["tau_b_ci"][0] <= first["tau_b"] <= first["tau_b_ci"][1] <= 16
            assert 0 <= first["clipped"] <= 1 and [p["read"] for p in first["profile"]] == [0, 1, 2]
            assert found["audit"]["points"] == found["audit"]["projected"] + found["audit"]["fallback"] + found["audit"]["no_predictive"]
            assert len(found["audit"]["drift"]) == 4 and found["audit"]["responsiveness"] >= 0
            assert found["audit"]["unavailable_kl"] >= 0 and found["audit"]["reexposed_kl"] >= 0
    rules = report["rules"]
    assert rules["regime_call"]["status"] == "not_made" and rules["a1s"]["status"] == "SKIPPED BY GATE"
    assert rules["layer"]["layer"] == "projection_only" and rules["g3"]["status"] == "evaluated"
    assert rules["g3"]["section_8_3_verified"] and rules["a4"]["status"] == "evaluated" and rules["kill"]["status"] == "evaluated"
    x = world(report, "X")  # the kill rule read the primary world model's five drift intervals on cohort X
    five = [*x["drift"], x["drift_top_diagnosis"]]
    assert rules["kill"]["violation_measurable"] == any(found["ci"][0] > 0 or found["ci"][1] < 0 for found in five)


def test_only_aggregates_are_approved_and_the_rows_stay_private(analysed):
    ctx, report = analysed
    export_guard.check_aggregate(report)
    text = json.dumps(report)
    tables = sorted(p.name for p in (ctx.out_dir / "tables").iterdir())
    assert len(tables) == 26 and tables[0] == "b269.w3.jsonl"
    rows = [json.loads(line) for line in (ctx.out_dir / "tables" / "f0.w3.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and all(row["fingerprint"] not in text for row in rows)
    assert "method" not in text and "n_rows" not in text and " " not in text.replace('"SKIPPED BY GATE"', "").replace(", ", ",").replace(": ", ":")
    private = json.loads((ctx.out_dir / "analysis.json").read_text())
    assert private["primary"]["method"].startswith("paired percentile bootstrap over units within strata")  # kept privately
    assert list(ctx.paths.approved.iterdir()) == [ctx.paths.approved / "e4-analysis.json"]


def test_a_report_that_carried_an_admissions_row_would_not_be_approved(stage, monkeypatch):
    real = analysis.public
    monkeypatch.setattr(analysis, "analyse", lambda *args: (lambda report, tables: ({**report, "worst": tables[("p", "w3")][0]}, tables))(*analysis_analyse(*args)))
    with pytest.raises(Refused):
        analysis.run(stage)
    assert not stage.paths.approved.exists() or not list(stage.paths.approved.iterdir())
    assert real({"a": {"method": "x y", "kept": 1}, "b": [{"n_rows": 3, "n_units": 2}]}) == {"a": {"kept": 1}, "b": [{"n_units": 2}]}


analysis_analyse = analysis.analyse


def test_cohort_x_is_resampled_within_folds_and_shared_admissions_with_their_policies(stage, monkeypatch):
    seen = []
    paired, policies = stats.paired_interval, stats.paired_interval_policies
    monkeypatch.setattr(stats, "paired_interval", lambda *a, **k: seen.append(("units", len(set(a[2])), k.get("within"))) or paired(*a, **k))
    monkeypatch.setattr(stats, "paired_interval_policies", lambda *a, **k: seen.append(("policies", len(set(a[2])), sorted(set(a[3])))) or policies(*a, **k))
    loaded = {policy: analysis.load(stage, policy) for policy in config.POLICIES}
    parts = {policy: analysis.read_policy(*found, ("w3",)) for policy, found in loaded.items()}

    def loss(row):
        return row["raw_loss"][-1]

    analysis.mean_interval("X", parts, "w3", 32, loss, None, 1, "x")
    analysis.mean_interval("P", parts, "w3", 32, loss, None, 1, "p")
    analysis.mean_interval("S", parts, "w3", 32, loss, None, 1, "s")
    assert seen[0][:2] == ("units", 60) and sorted(set(seen[0][2])) == [0, 1, 2, 3, 4] and len(seen[0][2]) == 60  # the fold of each admission
    assert seen[1] == ("units", 12, None) and seen[2] == ("policies", 12, ["s270", "s271", "s272", "s273"])


def test_each_t5_contrast_is_drawn_once_and_lambda_one_is_the_frontiers_own(stage, monkeypatch):
    policy = config.policies("P")[0]
    parts = {policy: analysis.read_policy(*analysis.load(stage, policy), ("w3",))}
    none = {"applications": 0, "harmful": 0, "beneficial": 0}
    asked, contrast = [], analysis.t5_contrast
    monkeypatch.setattr(analysis, "t5_contrast", lambda cohort, parts, world, lam, seed: asked.append(lam) or contrast(cohort, parts, world, lam, seed))
    found = analysis.cohort_report("P", parts, "w3", {policy: {"w3": {"ungated": none, "gated": none}}}, 11)
    assert asked == list(config.FRONTIER)  # not a fifth time for lambda 1
    (at_one,) = [entry for entry in found["frontier"] if entry["lam"] == config.LAMBDA]
    assert (found["t5_a1_minus_v1"]["delta_t5"], found["t5_a1_minus_v1"]["ci"]) == (at_one["delta_t5"], at_one["ci"])


def test_an_admissions_own_steps_do_not_set_its_gate(stage):
    policy = config.policies("X")[0]
    part = analysis.read_policy(*analysis.load(stage, policy), ("w3",))
    rows, folds = part["rows"][("w3", 32)], part["folds"]
    target = next(n for n, row in enumerate(rows) if any(p["gain"] is not None for p in row["points"]))
    before = analysis.gate(rows, folds, 3, "g")
    for point in rows[target]["points"]:
        if point["gain"] is not None:
            point["prior_term"], point["world_term"], point["gain"] = 50.0, -50.0, -9.0
    after = analysis.gate(rows, folds, 3, "g")
    same_fold = [key for key in before if folds[key[0]] == folds[target]]
    assert same_fold and all(after[key] == before[key] for key in same_fold)  # its fold's bounds come from the other folds
    counts = analysis.applications(rows, after)
    assert counts["ungated"]["applications"] == len(before) and counts["gated"]["applications"] == sum(after.values())
    assert counts["ungated"]["harmful"] + counts["ungated"]["beneficial"] <= counts["ungated"]["applications"]


def test_folds_are_stratified_by_diagnosis_and_assigned_by_content():
    labels = [0] * 10 + [1] * 10 + [2] * 5 + [3] * 3
    prints = [f"{n:03d}" for n in range(28)]
    folds = analysis.inner_folds(labels, prints)
    assert sorted(np.bincount(folds).tolist()) == [5, 5, 6, 6, 6]
    assert all(np.bincount(folds[[i for i, l in enumerate(labels) if l == c]], minlength=5).max() <= 2 for c in range(4))
    shuffled = list(reversed(range(28)))
    again = analysis.inner_folds([labels[i] for i in shuffled], [prints[i] for i in shuffled])
    assert [again[shuffled.index(i)] for i in range(28)] == folds.tolist()  # the order of the records does not enter


def test_an_admission_whose_real_history_was_not_read_is_left_out_and_counted(stage):
    policy = config.policies("P")[0]
    records, recipe, counts = analysis.load(stage, policy)
    records[3]["readings"][0] = None
    part = analysis.read_policy(records, recipe, counts, ("w3",))
    assert part["unread"] == 1 and len(part["rows"][("w3", 32)]) == 11


def test_the_analysis_refuses_what_it_may_not_read(replays, tmp_path, monkeypatch):
    base, roles = replays
    monkeypatch.setattr(config, "N_BOOT", 50)
    met = tmp_path / "verdicts.json"
    met.write_text(json.dumps({**json.loads(roles["e1_verdicts"].read_text()), "usable_outside": {"verdict": True}}))
    with pytest.raises(RuntimeError, match="A1s must be implemented"):
        analysis.run(context(tmp_path / "g2c", "e4-analysis", [], {**roles, "e1_verdicts": met}, {"analysis": 11}))
    (tmp_path / "test.csv").write_text("x")
    with pytest.raises(ValueError, match="test split is never opened"):
        analysis.run(context(tmp_path / "t", "e4-analysis", [], {**roles, "repairs": tmp_path / "test.csv"}, {"analysis": 11}))
    blocked = tmp_path / "DATA_USE_CHECK.md"
    blocked.write_text("F1 is BLOCKED.\n\nF2 PASSES.\n")
    with pytest.raises(ValueError, match="other world models"):
        analysis.run(context(tmp_path / "f1", "e4-analysis", [], {**roles, "data_use_check": blocked}, {"analysis": 11}))
    unverified = tmp_path / "repairs.json"
    unverified.write_text(json.dumps({"section_8_3_verified": True, "section_8_5_verified": False}))
    ctx = context(tmp_path / "r", "e4-analysis", [], {**roles, "repairs": unverified}, {"analysis": 11})
    analysis.run(ctx)
    assert approved(ctx)["rules"]["g3"]["met"] is False and approved(ctx)["rules"]["g3"]["section_8_5_verified"] is False


def test_gate_bounds_are_estimated_on_the_other_folds_only():
    def rows():
        return [{"points": [{"test": "CT", "read": 0, "kl_inc": 0.5, "gain": 0.1, "prior_term": 0.01, "world_term": -0.01}]}
                for _ in range(20)]

    folds = np.arange(20) % 5
    plain = rows()
    assert all(analysis.gate(plain, folds, 3, "g").values())  # incoherence far above both bounds: every step allowed
    moved = rows()
    moved[0]["points"][0]["prior_term"] = 50.0  # admission 0, in fold 0, with an enormous prior term
    allowed = analysis.gate(moved, folds, 3, "g")
    assert all(allowed[(n, 0)] for n in range(20) if folds[n] == 0)      # fold 0's bounds never saw it
    assert not any(allowed[(n, 0)] for n in range(20) if folds[n] != 0)  # every other fold's bounds did
    harmful = rows()
    for n in range(20):
        if folds[n] != 2:
            harmful[n]["points"][0]["gain"] = -0.1  # the reader's mean gain is not positive on fold 2's calibration folds
    allowed = analysis.gate(harmful, folds, 3, "g")
    assert not any(allowed[(n, 0)] for n in range(20) if folds[n] == 2)  # CEE-Read is disabled for fold 2 entirely
    unseen = rows()
    unseen[7]["points"][0]["test"] = "MRI"  # a test no other fold read: no bound, so no application is allowed
    assert analysis.gate(unseen, folds, 3, "g")[(7, 0)] is False
