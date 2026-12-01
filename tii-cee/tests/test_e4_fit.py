"""Stage e4_fit (tiicee/experiments/e4/fit.py): the retrieval index, R3 and the budget table of a training
split, with the evaluated and monitored admissions kept out."""
import json

import pytest

from test_clinical_support import approved, context, cpu_stack
from test_e4_support import CLASSES, TESTS, Dataset, charts, records_of, split_bytes
from tiicee.clinical import reference, retrieval
from tiicee.experiments.e4 import fit
from tiicee.pipeline import export_guard
from tiicee.pipeline.export_guard import Refused


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(reference, "DIM", 64)
    monkeypatch.setattr(reference, "MAX_ITER", 40)
    monkeypatch.setattr(fit.config, "N_BOOT", 100)


def stage(tmp_path, train, evaluated, monitored, monkeypatch, original=None):
    """A fit stage over invented files; `original` is the original validation split (the evaluated file by default)."""
    by_file = {}
    files = (("train.csv", train), ("heldout.csv", evaluated), ("val.csv", monitored),
             ("original_val.csv", evaluated if original is None else original))
    for name, admissions in files:
        (tmp_path / name).write_bytes(split_bytes(admissions))
        by_file[str(tmp_path / name)] = admissions
    (tmp_path / "lab_test_mapping.csv").write_text("itemid,label,corresponding_ids\n")
    monkeypatch.setattr(fit, "dataset_of", lambda split, mapping: Dataset(by_file[str(split)]))
    roles = {"train_csv": tmp_path / "train.csv", "lab_test_mapping": tmp_path / "lab_test_mapping.csv",
             "excluded_evaluated": tmp_path / "heldout.csv", "excluded_monitored": tmp_path / "val.csv",
             "excluded_original_validation": tmp_path / "original_val.csv"}
    return context(tmp_path, "e4-fit-f0", [], roles, {"fitting": 7})


def test_the_stage_writes_the_index_and_the_reference_and_approves_a_table(tmp_path, monkeypatch):
    train, evaluated, monitored = charts(80, 1000), charts(12, 50000, seed=1), charts(8, 60000, seed=2)
    ctx = stage(tmp_path, train, evaluated, monitored, monkeypatch)
    fit.run(ctx)
    assert sorted(p.name for p in ctx.out_dir.iterdir()) == ["fit.json", "index.json", "index.npz", "records.jsonl",
                                                             "reference.json", "reference.npz"]
    index, fitted = retrieval.Index.load(ctx.out_dir), reference.Reference.load(ctx.out_dir)
    assert index.tests == fitted.tests == TESTS and len(index.fingerprints) == 80
    assert not any(index.holds(r.fingerprint) for r in records_of(evaluated) + records_of(monitored))
    summary = json.loads((ctx.out_dir / "fit.json").read_text())
    assert summary == {"records": 80, "index_records": 80, "excluded": 20, "tests": 6,
                       "class_counts": {label: 20 for label in CLASSES}}
    report = approved(ctx)
    assert report["stage"] == "e4-fit-f0" and report["records"] == 80 and [entry["test"] for entry in report["budget"]] == [
        "complete_blood_count", "basic_metabolic_panel", "comprehensive_metabolic_panel", "ct", "ultrasound", "physical_examination"]
    assert all([c["stratum"] for c in entry["cells"]] == list(range(6)) for entry in report["budget"])
    export_guard.check_aggregate(report)
    text = json.dumps(report)
    assert not any(r.fingerprint in text or r.summary in text for r in records_of(train))


def test_a_training_file_that_holds_an_evaluated_or_monitored_admission_is_refused(tmp_path, monkeypatch):
    train, evaluated, monitored = charts(40, 1000), charts(12, 50000, seed=1), charts(8, 60000, seed=2)
    for leaked in (evaluated[3], monitored[0]):
        ctx = stage(tmp_path / str(leaked["patient_id"]), train + [leaked], evaluated, monitored, monkeypatch) \
            if (tmp_path / str(leaked["patient_id"])).mkdir() is None else None
        with pytest.raises(ValueError, match="evaluated or monitored"):
            fit.run(ctx)
        assert not (ctx.out_dir / "index.npz").exists() and not ctx.paths.approved.exists()


def test_the_test_split_is_refused_under_any_role(tmp_path, monkeypatch):
    train = charts(24, 1000)
    ctx = stage(tmp_path, train, charts(4, 50000), charts(4, 60000), monkeypatch)
    (tmp_path / "test.csv").write_bytes(split_bytes(charts(4, 90000)))
    opened = []
    monkeypatch.setattr(fit, "dataset_of", lambda split, mapping: opened.append(split))
    for role in ("train_csv", "excluded_evaluated", "excluded_monitored", "excluded_original_validation"):
        bound = {r: e["path"] for r, e in ctx.manifest["bound"].items()}
        held = context(tmp_path / role, "e4-fit-f0", [], {**bound, role: tmp_path / "test.csv"}, {"fitting": 7})
        with pytest.raises(ValueError, match="test split is never opened"):
            fit.run(held)
    assert opened == []  # refused before anything was read


def test_a_summary_that_carried_an_admission_would_not_be_approved(tmp_path, monkeypatch):
    train = charts(24, 1000)
    ctx = stage(tmp_path, train, charts(4, 50000), charts(4, 60000), monkeypatch)
    real = fit.fit
    monkeypatch.setattr(fit, "fit", lambda records, *rest, **more: {**real(records, *rest, **more), "nearest": records[0].fingerprint})
    with pytest.raises(Refused, match="admission_identifier"):
        fit.run(ctx)
    assert not ctx.paths.approved.exists() or not list(ctx.paths.approved.iterdir())


def test_a_folds_index_holds_no_original_validation_admission_while_its_tables_count_them(tmp_path, monkeypatch):
    """Cohort X: a fold's training file mixes original training and original validation admissions. W3 may
    read training-split results only (data flow F1; specification 8.4), so the index leaves the latter out;
    R3, the budget table and the class counts keep the whole file, and the fold is not refused."""
    train, evaluated, monitored = charts(80, 1000), charts(12, 50000, seed=1), charts(8, 60000, seed=2)
    original = train[5:25] + evaluated[:6] + monitored[:2] + charts(10, 70000, seed=4)  # 20 of them are in this fold's training file
    ctx = stage(tmp_path, train, evaluated, monitored, monkeypatch, original=original)
    fit.run(ctx)
    records, validation = records_of(train), records_of(original)
    kept = [r for r in records if r.fingerprint not in {v.fingerprint for v in validation}]
    index = retrieval.Index.load(ctx.out_dir)
    assert len(index.fingerprints) == len(kept) == 60 and not any(index.holds(v.fingerprint) for v in validation)
    assert all(index.holds(r.fingerprint) for r in kept)
    saved = (ctx.out_dir / "records.jsonl").read_text()
    assert not any(v.fingerprint in saved or v.results["Physical Examination"] in saved for v in validation)
    panels = __import__("tiicee.clinical.results", fromlist=["Panels"]).Panels.of(Dataset(train))
    for record in records_of(evaluated)[:4]:  # nothing retrieved is an original-validation admission's result
        drawn = index.outcomes(record.at([]), "Physical Examination", 80, panels, exclude=record.fingerprint).outcomes
        assert len(drawn) == 60 and not {v.results["Physical Examination"] for v in validation} & set(drawn)

    summary = json.loads((ctx.out_dir / "fit.json").read_text())
    assert (summary["records"], summary["index_records"], sum(summary["class_counts"].values())) == (80, 60, 80)
    report = approved(ctx)
    assert report["index_records"] == 60 and report["records"] == 80
    added = sum(cell["n_estimation"] + cell["n_check"] for entry in report["budget"] for cell in entry["cells"])
    assert added == sum(r.available(t) for r in records for t in TESTS)        # one prefix step per available test of all 80
    assert added > sum(r.available(t) for r in kept for t in TESTS)
    whole, part = (reference.fit(found, TESTS, CLASSES, 7, n_boot=100) for found in (records, kept))
    fitted = reference.Reference.load(ctx.out_dir)
    assert (fitted.weights == whole.weights).all() and not (fitted.weights == part.weights).all()  # R3 saw the whole file
    assert (fitted.budget == whole.budget).all()


def test_an_index_can_never_be_built_over_an_original_validation_admission(tmp_path, monkeypatch):
    """Were the filter lost, the index's own refusal still stands between the admission and W3."""
    train = charts(24, 1000)
    records = records_of(train)
    named = []

    def build(cls, indexed, tests, excluded=()):
        named.append(set(excluded))
        return retrieval_build(indexed, tests, excluded)

    monkeypatch.setattr(fit.retrieval.Index, "build", classmethod(build))
    fit.fit(records, TESTS, {"an evaluated admission"}, 7, tmp_path, n_boot=50, original_validation={records[3].fingerprint})
    assert named == [{"an evaluated admission", records[3].fingerprint}]  # the index is told of the original validation split too
    assert json.loads((tmp_path / "fit.json").read_text())["index_records"] == 23
    with pytest.raises(ValueError, match="evaluated or validation"):
        retrieval_build(records, TESTS, named[0])  # so with what the fit names, the unfiltered records are refused


retrieval_build = retrieval.Index.build


@cpu_stack
def test_the_recipes_dataset_is_built_over_the_bound_training_file(tmp_path):
    from tiicee.clinical import use_prior_studies
    use_prior_studies()
    from tim import fixture
    prepared = fixture.build(tmp_path / "baseline") / "prepared"
    dataset = fit.dataset_of(prepared / "train.csv", prepared / "lab_test_mapping.csv")
    assert len(dataset) == fixture.SIZES["train"] and set(dataset.all_tests) == set(fixture.TESTS)
    from tiicee.clinical import results
    records = results.records((prepared / "train.csv").read_bytes(), dataset)  # the real dataset's lab text is reproduced
    assert len(records) == len(dataset) and any(r.labs["Complete Blood Count"] for r in records)
