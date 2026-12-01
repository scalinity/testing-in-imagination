"""Stage e4_bench (tiicee/experiments/e4/bench.py): the replay's own code on a few admissions, timed, and
stopped by its own share of 3 GPU-hours."""
import json

import pytest

from test_clinical_support import approved, until_done
from test_e4_support import TESTS, charts, cohort_stage, records_of
from tiicee.clinical import retrieval
from tiicee.experiments.e4 import bench, config
from tiicee.pipeline import export_guard
from tiicee.pipeline.stages import StageInterrupted


class Clock:
    """Advances by `step` seconds every time it is read."""

    def __init__(self, step):
        self.now, self.step = 0.0, step

    def monotonic(self):
        self.now += self.step
        return self.now


def bench_stage(tmp_path, monkeypatch, admissions=4):
    return cohort_stage(tmp_path, monkeypatch, stage_id="e4-bench", args=["--admissions", str(admissions)])


def test_the_bench_runs_the_replays_two_phases_on_the_first_admissions(tmp_path, monkeypatch):
    make_ctx, engines, _, roles = bench_stage(tmp_path, monkeypatch)
    ctx, processes = until_done(make_ctx, bench.run)
    assert processes == 2 and [call[2] is None for call in engines.calls] == [True, False]
    report = approved(ctx)
    assert report == json.loads((ctx.out_dir / "bench.json").read_text())
    assert (report["policy"], report["admissions_requested"], report["k"]) == ("p", 4, 32)
    assert report["phases"]["w4"]["admissions"] == report["phases"]["r1"]["admissions"] == 4
    assert len(list((ctx.out_dir / "readings" / "p").iterdir())) == 4  # the first four of the ten
    assert report["phases"]["w4"]["sampled"] > 0 and report["phases"]["r1"]["predictives"] > 0
    assert all(phase["seconds_per_admission"] >= 0 and phase["start_seconds"] >= 0 and phase["engines"] == 1
               for phase in report["phases"].values())
    assert set(report["projected_gpu_hours"]) == {"P", "S", "X", "B", "total"}
    assert report["budget_seconds"] < 3 * 3600 and report["probe"]["conforms"]
    export_guard.check_aggregate(report)


def test_an_index_that_holds_an_evaluated_admission_stops_the_bench_before_any_sampling(tmp_path, monkeypatch):
    make_ctx, engines, charts_of, roles = bench_stage(tmp_path, monkeypatch)
    leaked = records_of(charts(48, first_id=1000)) + records_of(charts_of["p"])[-1:]  # the tenth admission: not one of the bench's four
    retrieval.Index.build(leaked, TESTS).save(roles["fit_p"])  # built without naming the evaluated admissions
    with pytest.raises(ValueError, match="holds an evaluated admission"):
        bench.run(make_ctx())
    assert engines.calls == []  # what the replay would refuse, the bench refuses first


def test_the_projection_is_the_measured_rate_over_each_cohorts_admissions():
    phases = {"w4": {"seconds_per_admission": 60.0, "start_seconds": 300.0}, "r1": {"seconds_per_admission": 120.0, "start_seconds": 420.0}}
    hours = bench.projected(phases)
    assert hours["P"] == pytest.approx((240 * 180 + 720) / 3600) and hours["X"] == pytest.approx((2160 * 180 + 5 * 720) / 3600)
    assert hours["total"] == pytest.approx(sum(hours[c] for c in config.COHORTS))
    assert bench.projected({**phases, "r1": {"seconds_per_admission": None, "start_seconds": 0.0}}) == {}
    assert sum(bench.COHORT_ADMISSIONS.values()) == 4080


def test_a_phase_that_reaches_its_share_of_the_budget_admits_no_more(tmp_path, monkeypatch):
    make_ctx, engines, _, _ = bench_stage(tmp_path, monkeypatch, admissions=8)
    monkeypatch.setattr(bench, "time", Clock(step=100.0))
    monkeypatch.setattr(bench, "BUDGET_SECONDS", {"w4": 450.0, "r1": 5000.0})  # the sampler's share ends during its third admission
    ctx, processes = until_done(make_ctx, bench.run)
    report = approved(ctx)
    assert report["phases"]["w4"]["admissions"] == report["phases"]["r1"]["admissions"] < 8  # only what was sampled is read
    assert report["phases"]["w4"]["admissions"] >= 1 and processes == 2
    assert len(list((ctx.out_dir / "readings" / "p").iterdir())) == report["phases"]["r1"]["admissions"]


def test_a_phase_out_of_its_share_is_closed_even_if_slurms_warning_came_as_well(tmp_path, monkeypatch):
    """The warning arriving during the last admission a phase admits must not cost the stage a third process."""
    make_ctx, engines, _, _ = bench_stage(tmp_path, monkeypatch, admissions=8)
    monkeypatch.setattr(bench, "time", Clock(step=100.0))
    monkeypatch.setattr(bench, "BUDGET_SECONDS", {"w4": 450.0, "r1": 5000.0})  # as above: the sampler's share ends after three admissions
    started = []

    def warned():
        ctx = make_ctx()
        if not started:  # the stage's first process: the warning arrives as its third admission completes
            mark = ctx.mark_done

            def mark_done(item, result=None):
                mark(item, result)
                ctx.stop = len(ctx.results()) == 3

            ctx.mark_done = mark_done
        started.append(ctx)
        return ctx

    ctx, processes = until_done(warned, bench.run)
    assert processes == 2 and [call[2] is None for call in engines.calls] == [True, False]  # one engine per phase
    assert approved(ctx)["phases"]["w4"]["admissions"] == approved(ctx)["phases"]["r1"]["admissions"] == 3


def test_an_interrupted_process_counts_against_the_budget_and_not_as_a_longer_engine_start(tmp_path, monkeypatch):
    """Slurm's warning before the first admission costs the sampler a second process. Its seconds are the
    bench's, but a replay starts one engine per phase and policy, so the projection takes one start."""
    reports = {}
    for name in ("whole", "interrupted"):
        make_ctx, _, _, _ = bench_stage(tmp_path / name, monkeypatch)
        monkeypatch.setattr(bench, "time", Clock(step=100.0))
        if name == "interrupted":
            ctx = make_ctx()
            ctx.stop = True
            with pytest.raises(StageInterrupted):
                bench.run(ctx)
        ctx, _ = until_done(make_ctx, bench.run)
        reports[name] = approved(ctx)
    whole, interrupted = reports["whole"], reports["interrupted"]
    assert (whole["phases"]["w4"]["engines"], interrupted["phases"]["w4"]["engines"]) == (1, 2)
    assert interrupted["phases"]["w4"]["start_seconds"] == whole["phases"]["w4"]["start_seconds"] == 100.0
    assert interrupted["projected_gpu_hours"] == whole["projected_gpu_hours"]
    assert interrupted["seconds"] == whole["seconds"] + 100.0  # the process that was stopped at once


def test_slurms_warning_does_not_close_a_phase(tmp_path, monkeypatch):
    make_ctx, engines, _, _ = bench_stage(tmp_path, monkeypatch)
    ctx = make_ctx()
    ctx.stop = True
    with pytest.raises(StageInterrupted):
        bench.run(ctx)
    assert ctx.load_checkpoint()["closed"] == []  # interrupted, not finished: the next process takes the phase up again
    ctx, processes = until_done(make_ctx, bench.run)
    assert approved(ctx)["phases"]["r1"]["admissions"] == 4
