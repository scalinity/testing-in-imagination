"""The test split is never opened by any E4 stage: every stage runs over stand-ins with a file of its
name planted beside each input, and the interpreter's audit log must not show it opened, listed or copied."""
import json

from test_clinical_folds import RECORDING, recording
from test_clinical_support import approved, context, until_done
from test_e4_support import Dataset, charts, cohort_stage, split_bytes, study_roles
from tiicee.experiments.e4 import analysis, bench, config, fit, replay


def plant(path, planted) -> None:
    """Write a test split where a stage could find it, without the audit taking the test's own write for a stage's."""
    recording_now, RECORDING[0] = RECORDING[0], False
    path.write_bytes(split_bytes(charts(8, 90000)))
    RECORDING[0] = recording_now
    planted.append(path)


def touched_test_split(events) -> list:
    return [(event, path) for event, paths in events for path in paths if path.rstrip("/").endswith("test.csv")]


def test_no_e4_stage_opens_lists_or_copies_the_test_split(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "N_BOOT", 60)
    roles = study_roles(tmp_path / "study")
    (tmp_path / "repairs.json").write_text(json.dumps({"section_8_3_verified": True, "section_8_5_verified": True}))
    roles["repairs"] = tmp_path / "repairs.json"
    planted = []
    plant(tmp_path / "test.csv", planted)
    plant(tmp_path / "study" / "test.csv", planted)
    with recording() as events:
        # the fit stage, over a training file with the test split beside it
        train, held = charts(40, 1000), charts(8, 50000, seed=3)
        (tmp_path / "data").mkdir()
        for name, admissions in (("train.csv", train), ("val.csv", held)):
            (tmp_path / "data" / name).write_bytes(split_bytes(admissions))
        plant(tmp_path / "data" / "test.csv", planted)
        by_file = {str(tmp_path / "data" / "train.csv"): train}
        monkeypatch.setattr(fit, "dataset_of", lambda split, mapping: Dataset(by_file[str(split)]))
        fit_ctx = context(tmp_path / "fit", "e4-fit-val", [], {
            "train_csv": tmp_path / "data" / "train.csv", "lab_test_mapping": tmp_path / "data" / "train.csv",
            "excluded_evaluated": tmp_path / "data" / "val.csv", "excluded_monitored": tmp_path / "data" / "val.csv",
            "excluded_original_validation": tmp_path / "data" / "val.csv"}, {"fitting": 7})
        fit.run(fit_ctx)
        assert approved(fit_ctx)["records"] == 40

        # the bench and every cohort's replay, each policy's inputs with the test split beside them
        for cohort in config.COHORTS:
            make_ctx, _, _, cohort_roles = cohort_stage(tmp_path / cohort, monkeypatch, cohort=cohort, sizes=8)
            for policy in config.policies(cohort):
                plant(cohort_roles[policy.role("split")].parent / "test.csv", planted)
            ctx, _ = until_done(make_ctx, replay.run, limit=20)
            for policy in config.policies(cohort):
                roles[policy.role("replay")], roles[policy.role("fit")] = ctx.out_dir, cohort_roles[policy.role("fit")]
            if cohort == "P":
                bench_ctx = lambda: context(tmp_path / "bench", "e4-bench", ["--admissions", "3"], {**cohort_roles}, {"sampler": 3})  # noqa: E731
                until_done(bench_ctx, bench.run)

        # the analysis
        ctx = context(tmp_path / "analysis", "e4-analysis", [], roles, {"analysis": 11})
        analysis.run(ctx)
        assert approved(ctx)["primary"]["n_units"] == 40
    assert all(path.exists() for path in planted) and len(planted) == 16
    assert events and touched_test_split(events) == []
    assert any(path.endswith("split.csv") for _, paths in events for path in paths)  # the audit does see what is opened
