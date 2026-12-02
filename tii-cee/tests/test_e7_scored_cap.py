"""Amendment A4: of the DDXPlus patients e7-prepare lists, the card scores the first 200. prepare() is as it was.

The card's own numbers are tested on an invented release whose test split is large enough to draw
2,000 patients from, with a fit of two steps (the fit is not what is tested here). What a cap does
to the later steps is tested on the tiny configuration, which scores every patient it prepares,
against the same configuration with a cap of five.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fake_slurm"))
from pipeline_harness import Study, pin  # noqa: E402

from test_e7_pipeline import Model, approved, e7_stage, fakes, local_sources, run_stage  # noqa: E402
from tiicee.experiments.e7 import config, data, measure, stages, synthetic  # noqa: E402
from tiicee.pipeline import stage as runner  # noqa: E402

CFG = config.tiny()                                                 # twelve DDXPlus patients prepared, and all of them scored
CAPPED = config.tiny(n_scored={"ddxplus": 5})                       # the same, scoring the first five
CARD = dataclasses.replace(config.card(), fit_iterations=2)         # the card, with a short fit
READERS = ("fake_a", "fake_b")
PER_PATIENT = ("ids", "y", "context", "tokens", "orders", "folds")
BEFORE_A4 = {       # the card as it stood when e7-prepare ran: every field but n_scored
    "name": "card", "datasets": ("ckd", "hcv", "ddxplus"), "readers": ("m1", "m2", "m4", "m6", "m8", "m9"), "seed": 0,
    "train_fraction": 0.7, "n_eval": {"ddxplus": 2000}, "n_fit": {"ddxplus": 20000}, "horizon": {"ckd": 5, "hcv": 5, "ddxplus": 8},
    "n_bins": 5, "k": 32, "threshold": 0.8, "lam": 1.0, "folds": 5, "masks": {"ckd": 16, "hcv": 16, "ddxplus": 4}, "l2": 0.01,
    "fit_iterations": 300, "gate_level": 0.90, "n_boot": 10_000, "analysis_seed": 20261113, "sign_transfers": 0.80, "sign_kills": 0.50,
}


def listed(prepared, name) -> data.Patients:
    """Every patient prepare() listed for a dataset, in its order."""
    return data.Patients.from_dict(json.loads((Path(prepared) / name / "patients.json").read_text()))


def head(patients, n) -> data.Patients:
    return data.Patients(*(getattr(patients, key)[:n] for key in PER_PATIENT))


def same_arrays(a, b) -> bool:
    with np.load(a) as x, np.load(b) as y:
        return set(x.files) == set(y.files) and all(np.array_equal(x[key], y[key], equal_nan=True) for key in x.files)


def files_under(folder) -> list:
    return sorted(path.relative_to(folder).as_posix() for path in Path(folder).rglob("*") if path.is_file())


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return synthetic.write(tmp_path_factory.mktemp("a4-files"))


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, files):
    out = tmp_path_factory.mktemp("a4-prepared")
    return out, stages.prepare(CFG, files, out)


@pytest.fixture(scope="module")
def card_prepared(tmp_path_factory):
    """The card's prepare() on an invented release with 6,000 patients in its test split."""
    files = synthetic.write(tmp_path_factory.mktemp("a4-card-files"), n_test=6000)
    out = tmp_path_factory.mktemp("a4-card-prepared")
    return files, out, stages.prepare(CARD, files, out)


@pytest.fixture(scope="module")
def whole(tmp_path_factory, prepared):
    """Both fake readers' records of every prepared patient, and the patients in the order they were completed."""
    out, marked = tmp_path_factory.mktemp("a4-records"), {reader: [] for reader in READERS}
    with pytest.MonkeyPatch.context() as patch:
        fakes(patch)
        for reader in READERS:
            assert stages.collect(CFG, prepared[0], out / reader, Model(reader), mark=lambda key, counts: marked[reader].append(key))
    return out, marked


# ---- the card ---------------------------------------------------------------------------------
def test_the_card_scores_the_first_200_of_the_2000_ddxplus_patients_prepare_lists(card_prepared):
    files, out, summary = card_prepared
    card, index = config.card(), config.DATASETS.index("ddxplus")
    assert card.n_eval == {"ddxplus": 2000} and card.n_scored == {"ddxplus": 200}
    everyone = listed(out, "ddxplus")
    assert summary["ddxplus"]["n_scored"] == len(everyone.ids) == len(set(everyone.ids)) == 2000         # prepared, as before A4
    drawn = config.stream(card.seed, "split", index, 1).choice(6000, size=2000, replace=False)
    assert list(everyone.ids) == sorted(drawn.tolist())                                   # the seed-0 sample, by position in the test file
    dataset, patients, _ = stages.load_prepared(out, "ddxplus", CARD)
    assert len(patients.ids) == 200 and patients == head(everyone, 200)                   # the head of the list, each patient as prepared
    assert max(patients.ids) < min(everyone.ids[200:])                                    # which is the 200 earliest in the file
    _, held = data.load("ddxplus", files / "ddxplus", CARD)
    assert everyone == data.scored(dataset, held, CARD)                                   # orders and folds are those of the 2,000
    assert all(patients.orders[i] == tuple(config.stream(card.seed, "behavior", index, i).permutation(len(dataset.tests)))
               for i in range(200))                                                       # a kept patient's order is that of its place in the list
    sizes = np.bincount(patients.folds, minlength=card.folds)
    assert sizes.sum() == 200 and sizes.min() > 0 and np.bincount(everyone.folds).tolist() == [400] * 5   # dealt over the 2,000, not the 200
    other = config.stream(card.seed, "split", index, 1).choice(6000, size=200, replace=False)
    assert set(other.tolist()) != set(patients.ids)                                       # a seed-0 draw of 200 is other patients: n_eval stays


def test_collect_under_the_card_scores_those_200_and_no_other_ddxplus_patient(card_prepared, tmp_path, monkeypatch):
    _, out, summary = card_prepared
    fakes(monkeypatch)
    monkeypatch.setattr(measure, "patient", lambda scene: {"place": np.array(scene.key[1])})   # who is scored, not what a record holds
    marked = []
    assert stages.collect(CARD, out, tmp_path, Model("fake_a"), mark=lambda key, counts: marked.append(key))
    expected = {name: listed(out, name).ids for name in CARD.datasets}
    expected["ddxplus"] = expected["ddxplus"][:200]
    assert marked == [f"{name}-{patient}" for name in CARD.datasets for patient in expected[name]]        # in prepare's order
    for name in CARD.datasets:
        assert files_under(tmp_path / name) == sorted([f"{patient}.npz" for patient in expected[name]] + ["content_free.npz"])
    for place, patient in enumerate(expected["ddxplus"]):                                 # each at its own place in the list of 2,000
        with np.load(tmp_path / "ddxplus" / f"{patient}.npz") as stored:
            assert int(stored["place"]) == place
    total = sum(CARD.scored(name, entry["n_scored"]) for name, entry in summary.items())  # what a main stage reports as its total
    assert len(marked) == total == 200 + summary["hcv"]["n_scored"] + summary["ckd"]["n_scored"]


def test_only_ddxplus_is_capped(card_prepared):
    _, out, summary = card_prepared
    card = config.card()
    assert set(card.n_scored) == {"ddxplus"}
    assert (card.scored("hcv", 184), card.scored("ckd", 120), card.scored("ddxplus", 2000)) == (184, 120, 200)
    assert card.scored("ddxplus", 150) == 150                                             # fewer prepared than the cap: all of them
    for name in ("ckd", "hcv"):
        _, patients, _ = stages.load_prepared(out, name, CARD)
        assert patients == listed(out, name) and len(patients.ids) == summary[name]["n_scored"]


# ---- prepare ----------------------------------------------------------------------------------
def test_prepare_writes_the_same_files_whatever_the_cap(files, prepared, tmp_path):
    out, summary = prepared
    card = config.card().as_dict()
    assert card.pop("n_scored") == {"ddxplus": 200} and card == BEFORE_A4                 # every field prepare() reads is what it was
    capped = config.tiny(n_scored={name: 1 for name in config.DATASETS})                  # a cap on every dataset
    assert stages.prepare(capped, files, tmp_path) == summary and summary["ddxplus"]["n_scored"] == CFG.n_eval["ddxplus"] == 12
    assert files_under(tmp_path) == files_under(out) and len(files_under(out)) == 10      # spec, patients and model per dataset; prepare.json
    for name in files_under(out):
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes()


# ---- the later steps --------------------------------------------------------------------------
def test_the_tiny_configuration_scores_every_patient_it_prepares(prepared, whole):
    out, summary = prepared
    assert CFG.n_scored == config.card().n_scored and CFG.scored("ddxplus", summary["ddxplus"]["n_scored"]) == 12
    for name in CFG.datasets:
        _, patients, _ = stages.load_prepared(out, name, CFG)
        assert patients == listed(out, name) and len(patients.ids) == summary[name]["n_scored"]
    everyone = [f"{name}-{patient}" for name in CFG.datasets for patient in listed(out, name).ids]
    assert whole[1] == {reader: everyone for reader in READERS}


def test_a_kept_patient_has_the_record_it_has_without_the_cap(prepared, whole, tmp_path, monkeypatch):
    out, records = prepared[0], whole[0] / "fake_a"
    fakes(monkeypatch)
    seen = []
    assert stages.collect(CAPPED, out, tmp_path, Model("fake_a"), mark=lambda key, counts: seen.append(key))
    ids = listed(out, "ddxplus").ids
    left_out = {f"ddxplus-{patient}" for patient in ids[5:]}
    assert len(left_out) == 7 and seen == [key for key in whole[1]["fake_a"] if key not in left_out]     # the same order, less the seven
    assert files_under(tmp_path / "ddxplus") == sorted([f"{patient}.npz" for patient in ids[:5]] + ["content_free.npz"])
    for name in ("ckd", "hcv"):
        assert files_under(tmp_path / name) == files_under(records / name)                # every patient of the other datasets
    for name in files_under(tmp_path):                                                    # and every record, to the last number
        assert same_arrays(tmp_path / name, records / name)


def test_the_analysis_reads_the_scored_patients_and_leaves_the_other_datasets_cells_alone(prepared, whole, tmp_path):
    out = prepared[0]
    records = {reader: whole[0] / reader for reader in READERS}
    cells, verdict = stages.analyze(CFG, out, records, tmp_path / "whole")
    capped_cells, capped = stages.analyze(CAPPED, out, records, tmp_path / "capped")      # seven more records are there, and are not read
    units = lambda found, name: {c["tests_used"]["raw"]["tests_used"]["n"] for c in found if c["dataset"] == name}
    assert units(cells, "ddxplus") == {12} and units(capped_cells, "ddxplus") == {5}
    assert all(c["n_units"] <= 5 for c in capped_cells if c["dataset"] == "ddxplus")
    assert [c for c in capped_cells if c["dataset"] != "ddxplus"] == [c for c in cells if c["dataset"] != "ddxplus"]
    assert verdict["n_cells"] == capped["n_cells"] == capped["n_expected_cells"] == 12 and capped["complete"]
    pruned = tmp_path / "pruned"                                                          # what a capped main stage leaves: the five records
    shutil.copytree(whole[0], pruned)
    for reader in READERS:
        for patient in listed(out, "ddxplus").ids[5:]:
            (pruned / reader / "ddxplus" / f"{patient}.npz").unlink()
    alone = {reader: pruned / reader for reader in READERS}
    assert stages.analyze(CAPPED, out, alone, tmp_path / "alone") == (capped_cells, capped)
    _, short = stages.analyze(CFG, out, alone, tmp_path / "short")                        # without the cap those records are a cell short
    assert short["n_cells"] == 8 and not short["complete"]


def test_the_bench_projects_for_the_patients_that_are_scored(prepared, monkeypatch):
    out, summary = prepared
    fakes(monkeypatch)
    ticks = iter(range(10 ** 9))                                                          # a clock that runs out during the first patient
    report = stages.bench(CAPPED, out, Model("fake_a"), minutes=2 / 60, clock=lambda: float(next(ticks)))
    for name in CAPPED.datasets:
        entry, n = report[name], 5 if name == "ddxplus" else summary[name]["n_scored"]
        assert entry["n_scored"] == n and entry["measurement"]["basis"] == "states_bound"
        assert entry["measurement"]["projected_gpu_hours"] == pytest.approx(entry["measurement"]["seconds_per_state"] * CAPPED.horizon[name] * n / 3600)


# ---- stages -----------------------------------------------------------------------------------
def test_a_main_stage_and_the_manifest_count_the_patients_that_are_scored(tmp_path, files, monkeypatch):
    pin(monkeypatch)
    for name in ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS"):
        monkeypatch.delenv(name, raising=False)
    fakes(monkeypatch)
    local_sources(monkeypatch, files)
    monkeypatch.setitem(stages.CONFIGS, "tiny", lambda: CAPPED)
    out = lambda name: f"$TII/private/stages/{name}/out"
    tiny = ["--config", "tiny"]
    s = Study(tmp_path, [
        e7_stage("e7-download", ["e7_download"]),
        e7_stage("e7-prepare", ["e7_prepare", *tiny], ["e7-download"], {"downloads": out("e7-download")}),
        e7_stage("e7-main-fake_a", ["e7_main", "--reader", "fake_a", *tiny], ["e7-prepare"], {"prepared": out("e7-prepare")}, 1),
        e7_stage("e7-analysis", ["e7_analysis", *tiny], ["e7-main-fake_a"],
                 {"prepared": out("e7-prepare"), "records_fake_a": out("e7-main-fake_a")}),
    ])
    s.write_graph(json.loads(s.paths.graph.read_text())["stages"], stage_modules=["tiicee.experiments.e7.stages"])
    for name in ("e7-download", "e7-prepare", "e7-main-fake_a", "e7-analysis"):
        assert run_stage(s, name) == runner.DONE
    summary = approved(s, "prepare.json")
    assert summary["ddxplus"]["n_scored"] == 12                                           # prepare.json counts the patients prepared
    kept = listed(s.paths.stage_out("e7-prepare"), "ddxplus").ids[:5]
    total = 5 + summary["hcv"]["n_scored"] + summary["ckd"]["n_scored"]
    items = s.items("e7-main-fake_a")
    assert len(items) == total and [key for key in items if key.startswith("ddxplus-")] == [f"ddxplus-{patient}" for patient in kept]
    progress = s.progress("e7-main-fake_a")
    assert (progress["done"], progress["total"], progress["unit"]) == (total, total, "patient")
    assert approved(s, "reader_fake_a.json")["n_units"] == total
    assert files_under(s.paths.stage_out("e7-main-fake_a") / "ddxplus") == sorted([f"{patient}.npz" for patient in kept] + ["content_free.npz"])
    written = approved(s, "manifest.json")
    assert written["amendments"] == ["A1", "A2", "A3", "A4"] and written["config"]["n_scored"] == {"ddxplus": 5}
    assert written["n_scored"] == {"ckd": summary["ckd"]["n_scored"], "hcv": summary["hcv"]["n_scored"], "ddxplus": 5}
    assert written["data"]["ddxplus"]["n_scored"] == 12 and written["config"]["n_eval"] == {"ddxplus": 12}
    cells = approved(s, "cells.json")["cells"]
    assert {c["tests_used"]["raw"]["tests_used"]["n"] for c in cells if c["dataset"] == "ddxplus"} == {5}
