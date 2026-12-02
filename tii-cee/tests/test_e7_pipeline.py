"""E7's steps, graph files, stages and command line: the tiny configuration end to end on fakes."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fake_slurm"))
from pipeline_harness import Study, pin, stage  # noqa: E402

from test_e7_support import FakeReader, FakeSampler  # noqa: E402
from tiicee.experiments.e7 import config, data, manifest, measure, render, run, stages, synthetic  # noqa: E402
from tiicee.pipeline import authorization, export_guard  # noqa: E402
from tiicee.pipeline import graph as graphs  # noqa: E402
from tiicee.pipeline import manifest as manifests  # noqa: E402
from tiicee.pipeline import stage as runner  # noqa: E402
from tiicee.pipeline import stages as registry  # noqa: E402
from tiicee.pipeline.paths import Paths  # noqa: E402

PACKAGE = Path(stages.__file__).parent
REPOSITORY = PACKAGE.parents[3]
CFG = config.tiny()


class Model:
    """What a stage needs of a Scorer when the reader and sampler are the test's own fakes."""

    def __init__(self, name):
        self.model_id, self.revision = name, "0" * 40


def fakes(monkeypatch):
    """Readers that need no tiicee.lm: stages.scorer and stages.build give the fakes of test_e7_support."""
    options = {"fake_a": dict(power=1.5, delta=0.3), "fake_b": dict(power=0.6, delta=-0.2, salt="b")}
    monkeypatch.setattr(stages, "scorer", Model)

    def build(model, dataset, cfg):
        reader = FakeReader(dataset, **options[model.model_id])
        return reader, FakeSampler(dataset, reader)

    monkeypatch.setattr(stages, "build", build)


def local_sources(monkeypatch, files):
    """data.SOURCES pointed at invented local files, with the size and MD5 an official record would give."""
    local = {name: [dict(name=entry["name"], url=(files / name / entry["name"]).as_uri(),
                         **({"md5": hashlib.md5((files / name / entry["name"]).read_bytes()).hexdigest(),
                             "size": (files / name / entry["name"]).stat().st_size} if "md5" in entry else {}))
                    for entry in entries] for name, entries in data.SOURCES.items()}
    monkeypatch.setattr(data, "SOURCES", local)
    return local


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return synthetic.write(tmp_path_factory.mktemp("e7-official"))


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, files):
    out = tmp_path_factory.mktemp("e7-prepared")
    return out, stages.prepare(CFG, files, out)


# ---- steps ------------------------------------------------------------------------------------
def test_download_records_each_files_digest_and_refuses_a_changed_file(tmp_path, files, monkeypatch):
    local = local_sources(monkeypatch, files)
    found = stages.download(tmp_path / "got")
    assert [(e["dataset"], e["name"]) for e in found] == [(name, entry["name"]) for name in config.DATASETS for entry in local[name]]
    for entry in found:
        got = tmp_path / "got" / entry["dataset"] / entry["name"]
        assert got.read_bytes() == (files / entry["dataset"] / entry["name"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(got.read_bytes()).hexdigest() and entry["bytes"] == got.stat().st_size
    assert not list((tmp_path / "got").rglob("*.part"))
    local["ddxplus"][0]["md5"] = "0" * 32
    with pytest.raises(ValueError, match="official record"):
        stages.download(tmp_path / "again", datasets=("ddxplus",))
    assert not list((tmp_path / "again").rglob("*.*"))                                    # a refused file is not left in place
    local["ddxplus"][0].update(md5=hashlib.md5((files / "ddxplus" / "release_evidences.json").read_bytes()).hexdigest(), size=1)
    with pytest.raises(ValueError, match="official record"):
        stages.download(tmp_path / "third", datasets=("ddxplus",))


def test_prepare_writes_what_every_later_step_reads(prepared, files):
    out, summary = prepared
    assert set(summary) == set(config.DATASETS) and json.loads((out / "prepare.json").read_text()) == summary
    export_guard.check_aggregate(summary)
    for name, entry in summary.items():
        dataset, patients, model = stages.load_prepared(out, name, CFG)
        fit, held = data.load(name, files / name, CFG)
        assert dataset == data.fit_encoding(fit, CFG) and patients == data.scored(dataset, held, CFG)
        assert (entry["n_fit"], entry["n_scored"], entry["n_tests"], entry["n_classes"]) == (len(fit.ids), len(held.ids), len(dataset.tests), len(dataset.classes))
        assert entry["horizon"] == CFG.horizon[name] and entry["cost_source"] == "unit" and entry["n_fitted"] == len(fit.ids) * CFG.masks[name]
        assert entry["drawn_tests"] == sum(f.kind == "set" or len(f.outcomes) > CFG.k for f in dataset.tests)
        assert entry["set_tests"] == [{"index": j, "name": f.name, "options": len(f.outcomes), "values": len(f.members)}
                                      for j, f in enumerate(dataset.tests) if f.kind == "set"]
        assert entry["files"] == [{"name": e["name"], "sha256": stages.sha256(files / name / e["name"])} for e in data.SOURCES[name]]
        assert model.outcomes((), dataset.tests[0].name, CFG.k, np.random.default_rng(0)).weights.sum() == pytest.approx(1.0)
    asked = summary["ddxplus"]["set_tests"]                                               # the one multi-choice question of the invented release
    assert [(e["name"], e["values"]) for e in asked] == [("douleurxx_carac", 3)] and 2 <= asked[0]["options"] <= 8
    assert summary["ckd"]["set_tests"] == summary["hcv"]["set_tests"] == []
    one = config.tiny(datasets=("hcv",))
    again = stages.prepare(one, files, out.parent / "again")
    assert again == {"hcv": summary["hcv"]}                                               # the fit is deterministic
    for name in ("patients.json", "spec.json", "empirical.npz"):
        assert (out.parent / "again" / "hcv" / name).read_bytes() == (out / "hcv" / name).read_bytes()


def test_collect_is_resumable_per_patient_and_scores_no_one_twice(tmp_path, prepared, monkeypatch):
    fakes(monkeypatch)
    out, summary = prepared
    total = sum(entry["n_scored"] for entry in summary.values())
    whole, marked = tmp_path / "whole", []
    assert stages.collect(CFG, out, whole, Model("fake_a"), mark=lambda key, counts: marked.append(key)) is True
    assert len(marked) == len(set(marked)) == total and len(list(whole.rglob("*.npz"))) == total + len(config.DATASETS)
    parts, seen = tmp_path / "parts", []
    halt = lambda: len(seen) in (3, 20)                                                   # stopped twice, each time mid-patient
    runs = 0
    while not stages.collect(CFG, out, parts, Model("fake_a"), mark=lambda key, counts: seen.append(key), halt=halt):
        seen.append("stopped")
        runs += 1
    assert runs == 2 and [k for k in seen if k != "stopped"] == marked                    # each patient once, in the same order
    for path in sorted(whole.rglob("*.npz")):
        with np.load(path) as a, np.load(parts / path.relative_to(whole)) as b:
            assert set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
    assert (whole / "hcv" / "content_free.npz").exists() and not list(parts.rglob(".*.npz"))
    assert stages.collect(CFG, out, parts, Model("fake_a"), mark=lambda key, counts: seen.append("again")) and "again" not in seen
    dataset, patients, _ = stages.load_prepared(out, "hcv", CFG)
    assert len(stages.load_records(whole / "hcv", patients)) == len(patients.ids)
    (parts / "hcv" / f"{patients.ids[0]}.npz").unlink()
    assert stages.load_records(parts / "hcv", patients) is None                           # a cell needs every scored patient
    again = []                                                                            # complete on record, its file gone: scored, not marked, again
    assert stages.collect(CFG, out, parts, Model("fake_a"), done=lambda key: True, mark=lambda key, counts: again.append(key))
    assert again == [] and len(stages.load_records(parts / "hcv", patients)) == len(patients.ids)
    with np.load(whole / "hcv" / f"{patients.ids[0]}.npz") as a, np.load(parts / "hcv" / f"{patients.ids[0]}.npz") as b:
        assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
    (parts / "hcv" / f"{patients.ids[1]}.npz").unlink()                                   # a file with no completion on record is scored and marked
    assert stages.collect(CFG, out, parts, Model("fake_a"), done=lambda key: key != f"hcv-{patients.ids[1]}",
                          mark=lambda key, counts: again.append(key)) and again == [f"hcv-{patients.ids[1]}"]


def test_bench_times_the_measurement_and_the_rollouts_apart(prepared, monkeypatch):
    fakes(monkeypatch)
    out, summary = prepared
    ticks = iter(range(10 ** 9))
    report = stages.bench(CFG, out, Model("fake_a"), minutes=10 ** 6, clock=lambda: float(next(ticks)))
    for name in config.DATASETS:
        entry, n = report[name], summary[name]["n_scored"]
        assert (entry["n_scored"], entry["horizon"]) == (n, CFG.horizon[name])
        first, second = entry["measurement"], entry["rollouts"]
        assert first["units_completed"] == second["units_completed"] == n and first["basis"] == second["basis"] == "completed_units"
        assert first["states"] == n * CFG.horizon[name] and first["states_per_unit"] == CFG.horizon[name] == first["states_per_unit_bound"]
        assert second["states_per_unit"] == pytest.approx(second["states"] / n) and second["states_per_unit_bound"] == 4 * (CFG.horizon[name] - 1)
        assert second["states_per_unit"] <= second["states_per_unit_bound"]               # each rollout starts at a state already known
        assert first["seconds"] == first["states"] + n                                    # this clock ticks once per reading, and once per new state
        assert second["seconds"] >= second["states"] + n                                  # and before a known state is given the sampler's weights
        for phase in (first, second):
            assert phase["tokens_per_second"] is None
            assert phase["projected_gpu_hours"] == pytest.approx(phase["seconds"] / n * n / 3600)    # mean seconds of a patient, times patients
            assert phase["seconds_per_state"] is None or phase["seconds_per_state"] == pytest.approx(phase["seconds"] / phase["states"])
        assert entry["projected_gpu_hours"] == pytest.approx(first["projected_gpu_hours"] + second["projected_gpu_hours"])
        assert entry["rollout_share"] == pytest.approx(second["seconds"] / (first["seconds"] + second["seconds"]))
    for key in ("measurement", "rollouts"):
        assert report[f"projected_{key}_gpu_hours"] == pytest.approx(sum(report[name][key]["projected_gpu_hours"] for name in config.DATASETS))
    assert report["projected_gpu_hours"] == pytest.approx(report["projected_measurement_gpu_hours"] + report["projected_rollouts_gpu_hours"])
    export_guard.check_aggregate(report)


def test_bench_projects_from_a_bound_when_no_patient_completes(prepared, monkeypatch):
    fakes(monkeypatch)
    out, summary = prepared
    ticks = iter(range(10 ** 9))                                                          # a clock that runs out during the first patient
    short = stages.bench(CFG, out, Model("fake_a"), minutes=2 / 60, clock=lambda: float(next(ticks)))
    for name in config.DATASETS:
        entry, n, horizon = short[name], summary[name]["n_scored"], CFG.horizon[name]
        first, second = entry["measurement"], entry["rollouts"]
        assert first["units_completed"] == second["units_completed"] == 0 and first["states"] == 1 < horizon and second["states"] == 0
        assert first["basis"] == second["basis"] == "states_bound" and first["states_per_unit"] is None
        assert first["projected_gpu_hours"] == pytest.approx(first["seconds_per_state"] * horizon * n / 3600)
        assert second["seconds_per_state"] is None                                       # no rollout state timed: the measurement's rate
        assert second["projected_gpu_hours"] == pytest.approx(first["seconds_per_state"] * 4 * (horizon - 1) * n / 3600)
        assert entry["rollout_share"] == pytest.approx(4 * (horizon - 1) / (5 * horizon - 4))
    stopped = stages.bench(CFG, out, Model("fake_a"), minutes=10 ** 6, stop=lambda: True)
    for name in config.DATASETS:
        entry = stopped[name]
        assert entry["measurement"]["states"] == 0 and entry["measurement"]["basis"] == entry["rollouts"]["basis"] == "nothing_timed"
        assert entry["projected_gpu_hours"] is None and entry["rollout_share"] is None and entry["prefix_sharing"] is None
    assert stopped["projected_gpu_hours"] is None and stopped["projected_rollouts_gpu_hours"] is None


def test_a_bench_that_runs_out_of_time_has_timed_ddxplus(prepared, monkeypatch):
    fakes(monkeypatch)
    out, _ = prepared
    read = []                                                                             # a clock that counts its readings: Slurm warns after 40
    report = stages.bench(CFG, out, Model("fake_a"), minutes=10 ** 6, clock=lambda: float(read.append(1) or len(read)),
                          stop=lambda: len(read) > 40)
    assert report["ddxplus"]["measurement"]["states"] > 0 and report["ddxplus"]["measurement"]["projected_gpu_hours"] > 0
    assert report["ckd"]["measurement"]["basis"] == report["hcv"]["measurement"]["basis"] == "nothing_timed"
    assert report["projected_gpu_hours"] is None                                          # and says what it could not time


def test_bench_reports_how_much_of_a_states_prompts_is_shared(prepared, monkeypatch):
    out, _ = prepared
    cfg = config.tiny(k=32)
    dataset, patients, model = stages.load_prepared(out, "hcv", cfg)

    class Words:
        """A scorer whose tokens are words, so the counts can be read off the prompts."""

        model_id, revision = "fake_a", "0" * 40

        def chat(self, system, user):
            return f"S {system} U {user} A"

        def tokenizer(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

    reader = FakeReader(dataset)
    scene = measure.Scene(dataset, patients, 0, reader, FakeSampler(dataset, reader), model, cfg)
    state = scene.state(scene.start)
    found = stages.prompt_sharing(Words(), dataset, cfg, scene.start, state)
    belief = render.belief(dataset)
    reads = [Words().chat(*belief(render.extend(scene.start, dataset.tests[j].name, o))).split()
             for j, read in zip(state.tests, state.outcomes) for o in read]
    head = Words().chat(*belief(scene.start)).split()
    shared = head.index("none") + 1                                                       # through "Patient findings so far:" and the dash of the finding
    assert found["unit"] == "tokens" and found["reads"]["requests"] == len(reads) == sum(len(read) for read in state.outcomes)
    assert found["reads"]["shared"] == shared and all(r[:shared] == reads[0][:shared] for r in reads)
    assert len({r[shared] for r in reads}) > 1                                            # and no further
    assert found["reads"]["differing_total"] == sum(len(r) - shared for r in reads)
    assert found["reads"]["differing_mean"] == pytest.approx(found["reads"]["differing_total"] / len(reads))
    assert found["reads"]["longest"] == max(len(r) for r in reads) > shared
    assert found["sampler"]["requests"] == len(dataset.tests) and found["sampler"]["shared"] > 0
    assert found["class_continuations"] == sum(len(name.split()) for name in dataset.classes)
    assert found["sampler_continuations"] == sum(len(text.split()) for f in dataset.tests for _, text in render.options(dataset)(f.name))
    sex = [f.name for f in dataset.tests].index("Sex")                                    # one test, two results: they part at the result
    two = measure.State((sex,), state.b, [["f", "m"]], [state.q[sex][:2]], [0], {}, [0.0])
    pair = stages.prompt_sharing(Words(), dataset, cfg, scene.start, two)
    assert pair["reads"] == {"requests": 2, "shared": head.index("none") + 2, "differing_total": 2 * (len(head) - head.index("Which") + 1),
                             "differing_mean": float(len(head) - head.index("Which") + 1), "longest": len(head) - 1}
    plain = stages.prompt_sharing(Model("fake_a"), dataset, cfg, scene.start, state)      # no tokenizer: characters
    assert plain["unit"] == "characters" and plain["reads"]["shared"] > found["reads"]["shared"]
    fakes(monkeypatch)
    report = stages.bench(cfg, out, Model("fake_a"), minutes=10 ** 6)
    assert report["hcv"]["prefix_sharing"] == plain                                       # the first patient's starting state
    assert report["ddxplus"]["prefix_sharing"]["reads"]["shared"] > report["hcv"]["prefix_sharing"]["reads"]["shared"]   # 4 classes named, and context


def test_manifest_keeps_only_what_the_export_guard_accepts(tmp_path, prepared):
    kept = manifest.clean({"model_id": "org/model-1.7B", "row_tokens": 4096, "clock_changes": None, "dtype": "bfloat16",
                           "words": "two words", "nested": {"patients": 3, "ok": float("nan"), "list": ["a", "b c", 2]}})
    assert kept == {"model_id": "org/model-1.7B", "clock_changes": None, "dtype": "bfloat16", "nested": {"ok": None, "list": ["a", 2]}}
    out, _ = prepared
    (tmp_path / "cells.json").write_text("{}\n")
    written = manifest.build(CFG, ["python", "-m", "tiicee.experiments.e7.run", "manifest"], tmp_path, out, {})
    exported = manifest.clean(written)
    export_guard.check_aggregate(exported)
    assert written["costs"] == {"source": "unit", "normalized": "sum_to_one_per_dataset", **data.COST_CITATION}
    assert exported["costs"] == {"source": "unit", "normalized": "sum_to_one_per_dataset", "paper": "arXiv:2510.18988", "section": "4.2",
                                 "code_repository": "https://github.com/Sr933/actmed", "code_repository_checked": True,
                                 "code_repository_commit": "e16a7b59b1fd17f1615f3f51343eeb209cf45fc8"}      # the two sentences stay behind
    as_json = json.loads(json.dumps(written))
    assert {key: value for key, value in exported.items() if key != "costs"} == {key: value for key, value in as_json.items() if key != "costs"}
    assert (written["study_id"], written["experiment_id"], written["amendments"]) == ("TII-CEE-1", "E7", ["A1", "A2", "A3", "A4"])
    assert written["card"]["sha256"] == hashlib.sha256((REPOSITORY / manifest.CARD).read_bytes()).hexdigest()
    assert [entry["file"] for entry in written["authorization"]] == list(manifest.AUTHORIZATION) and all(e["sha256"] for e in written["authorization"])
    bound = {entry["file"]: entry["sha256"] for entry in written["bound_files"]}
    for name in ("tiicee/experiments/e7/measure.py", "tiicee/experiments/e7/graph_e7_main.json", "tiicee/cee/core.py", "tiicee/stats/rank.py", "tiicee/interfaces.py"):
        assert bound[name] == hashlib.sha256((PACKAGE.parents[2] / name).read_bytes()).hexdigest()
    assert written["config"]["k"] == CFG.k and written["seeds"] == {"seed": 0, "analysis_seed": CFG.analysis_seed}
    assert written["decisions"]["track"] == "stateful" and written["decisions"]["scale_layer"] == "skipped_g2c_not_met"
    assert written["data"]["ckd"]["files"][0]["name"] == "data.csv" and written["outputs"] == [
        {"file": "cells.json", "sha256": hashlib.sha256(b"{}\n").hexdigest(), "bytes": 3}]


# ---- graph files ------------------------------------------------------------------------------
def load(name):
    return graphs.Graph(json.loads((PACKAGE / name).read_text()), graphs.load_allowances(Paths(code=REPOSITORY)))


def test_the_graph_files_are_graphs_the_pipeline_loads():
    bench, main = load("graph_e7_bench.json"), load("graph_e7_main.json")
    assert (bench.study, bench.milestone, bench.stage_modules) == ("TII-CEE-1", "M3", ["tiicee.experiments.e7.stages"])
    readers = list(config.READERS)
    assert [s["id"] for s in bench.stages] == ["e7-download", "e7-prepare"] + [f"e7-bench-{r}" for r in readers]
    assert main.stages[:len(bench.stages)] == bench.stages                                # the bench graph's stages, unchanged
    assert [s["id"] for s in main.stages[len(bench.stages):]] == [f"e7-main-{r}" for r in readers] + ["e7-analysis"]
    assert {s["command"][0] for s in main.stages} <= set(registry.REGISTRY)               # every stage name is registered
    assert all(s["experiment"] == s["allowance_key"] == "E7" and s["kind"] == "normal" and s["pairing_unit"] == "patient" for s in main.stages)


def test_resources_estimates_and_inputs_follow_the_card():
    main = load("graph_e7_main.json")
    by_id, card = main.by_id, config.card()
    gpu = [s for s in main.stages if s["resources"]["gpus"]]
    assert authorization.GPU_GRES == "gpu:rtx_pro_6000:1" and all(s["resources"]["gpus"] == 1 for s in gpu)   # one RTX PRO 6000 a job
    assert [s["id"] for s in main.stages if not s["resources"]["gpus"]] == ["e7-download", "e7-prepare", "e7-analysis"]
    benches = [s for s in gpu if s["command"][0] == "e7_bench"]
    assert sum(s["resources"]["time_hours"] for s in benches) <= 3 and sum(s["estimate_gpu_hours"] for s in benches) <= 3
    assert all(s["estimate_gpu_hours"] >= s["resources"]["time_hours"] for s in benches)  # a bench cannot outrun its estimate
    # Main estimates are the benches' projections under amendment A4 (graph notes), within the allowance.
    assert sum(s["estimate_gpu_hours"] for s in main.stages) == pytest.approx(213.8)
    assert sum(s["estimate_gpu_hours"] for s in main.stages) <= main.allowances["E7"]["allowance_gpu_hours"]
    assert main.allowances["E7"]["estimate_gpu_hours"] == 150
    prepared = "$TII/private/stages/e7-prepare/out"
    for reader in card.readers:
        bench, run_ = by_id[f"e7-bench-{reader}"], by_id[f"e7-main-{reader}"]
        assert bench["command"] == ["e7_bench", "--reader", reader, "--minutes", "3"] and run_["command"] == ["e7_main", "--reader", reader]
        scoring = len(card.datasets) * float(bench["command"][-1])                        # Slurm warns 600 s before the limit (sbatch.py)
        assert 60 * bench["resources"]["time_hours"] - 10 - scoring >= 10                 # minutes left to load the model before the timed datasets
        assert bench["depends_on"] == ["e7-prepare"] and run_["depends_on"] == ["e7-prepare", f"e7-bench-{reader}"]
        assert bench["bind"] == run_["bind"] == {"prepared": prepared} and run_["resources"]["time_hours"] == 24
        for s in (bench, run_):
            assert s["env"] == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}
            assert s["resources"]["cpus"] == 4 and s["seeds"] == {"seed": card.seed}
    analysis = by_id["e7-analysis"]
    assert analysis["depends_on"] == [f"e7-main-{r}" for r in card.readers]
    assert analysis["bind"] == {"prepared": prepared, **{f"records_{r}": f"$TII/private/stages/e7-main-{r}/out" for r in card.readers}}
    assert analysis["seeds"] == {"seed": card.seed, "analysis": card.analysis_seed}
    assert by_id["e7-prepare"]["bind"] == {"downloads": "$TII/private/stages/e7-download/out"} and by_id["e7-download"]["depends_on"] == []
    assert all(s["command"][1:] == [] or "--config" not in s["command"] for s in main.stages)             # the card's configuration


# ---- stages -----------------------------------------------------------------------------------
def e7_stage(name, command, depends=(), bind=None, gpus=0):
    return stage(name, command, depends_on=depends, gpus=gpus, experiment="E7", bind=bind, estimate=0.5 if gpus else 0)


@pytest.fixture
def study(tmp_path, files, monkeypatch):
    pin(monkeypatch)
    for name in ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS"):
        monkeypatch.delenv(name, raising=False)
    fakes(monkeypatch)
    local_sources(monkeypatch, files)
    out = lambda name: f"$TII/private/stages/{name}/out"
    tiny = ["--config", "tiny"]
    s = Study(tmp_path, [
        e7_stage("e7-download", ["e7_download"]),
        e7_stage("e7-prepare", ["e7_prepare", *tiny], ["e7-download"], {"downloads": out("e7-download")}),
        e7_stage("e7-bench-fake_a", ["e7_bench", "--reader", "fake_a", "--minutes", "0.5", *tiny], ["e7-prepare"], {"prepared": out("e7-prepare")}, 1),
        e7_stage("e7-main-fake_a", ["e7_main", "--reader", "fake_a", *tiny], ["e7-prepare"], {"prepared": out("e7-prepare")}, 1),
        e7_stage("e7-main-fake_b", ["e7_main", "--reader", "fake_b", *tiny], ["e7-prepare"], {"prepared": out("e7-prepare")}, 1),
        e7_stage("e7-analysis", ["e7_analysis", *tiny], ["e7-main-fake_a", "e7-main-fake_b"],
                 {"prepared": out("e7-prepare"), "records_fake_a": out("e7-main-fake_a"), "records_fake_b": out("e7-main-fake_b")}),
    ])
    s.write_graph(json.loads(s.paths.graph.read_text())["stages"], stage_modules=["tiicee.experiments.e7.stages"])
    return s


def run_stage(s, name):
    graph = graphs.load(s.paths)
    manifests.ensure(s.paths, graph, graph.by_id[name])
    return runner.run_stage(s.paths, name)


def approved(s, name):
    return json.loads((s.paths.approved / "E7" / name).read_text())


def test_the_stages_run_end_to_end_and_export_aggregates_only(study, monkeypatch):
    s = study
    for name in ("e7-download", "e7-prepare", "e7-bench-fake_a"):
        assert run_stage(s, name) == runner.DONE
    downloads = approved(s, "downloads.json")["files"]
    assert {(e["dataset"], e["name"]) for e in downloads} == {(name, entry["name"]) for name in config.DATASETS for entry in data.SOURCES[name]}
    assert all(set(e) == {"dataset", "name", "sha256", "bytes"} and len(e["sha256"]) == 64 for e in downloads)
    assert approved(s, "prepare.json")["ddxplus"]["n_scored"] == CFG.n_eval["ddxplus"]
    bench = approved(s, "bench_fake_a.json")
    assert bench["reader"] == "fake_a" and bench["model"]["model_id"] == "fake_a"
    assert bench["datasets"]["hcv"]["measurement"]["states"] > 0 and 0 < bench["datasets"]["hcv"]["rollout_share"] < 1
    assert bench["datasets"]["hcv"]["prefix_sharing"]["reads"]["shared"] > 0 and bench["datasets"]["projected_gpu_hours"] > 0
    assert approved(s, "prepare.json")["ddxplus"]["set_tests"][0]["name"] == "douleurxx_carac"

    patient, seen = measure.patient, []

    def warned(scene):                                                                     # Slurm's warning, after the third patient
        record = patient(scene)
        seen.append(1)
        if len(seen) == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return record

    monkeypatch.setattr(measure, "patient", warned)
    assert run_stage(s, "e7-main-fake_a") == runner.CONTINUE
    assert len(s.items("e7-main-fake_a")) == 3 and not s.paths.done_marker("e7-main-fake_a").exists()
    monkeypatch.setattr(measure, "patient", patient)
    assert run_stage(s, "e7-main-fake_a") == runner.DONE and run_stage(s, "e7-main-fake_b") == runner.DONE
    total = sum(entry["n_scored"] for entry in approved(s, "prepare.json").values())
    items = s.items("e7-main-fake_a")
    assert len(items) == len(set(items)) == total                                         # every patient once, across both parts
    assert approved(s, "reader_fake_a.json")["n_units"] == total and s.progress("e7-main-fake_a") ["done"] == total
    assert s.progress("e7-main-fake_a")["unit"] == "patient"

    assert run_stage(s, "e7-analysis") == runner.DONE
    verdict, cells, written = approved(s, "verdict.json"), approved(s, "cells.json")["cells"], approved(s, "manifest.json")
    assert verdict["n_cells"] == verdict["n_expected_cells"] == len(cells) == 12 and verdict["complete"]
    assert written["experiment_id"] == "E7" and written["stage_manifest"] == json.loads(s.paths.manifest("e7-analysis").read_text())["manifest_id"]
    assert {entry["file"] for entry in written["outputs"]} == {"cells.json", "verdict.json"}
    assert written["readers"]["fake_a"]["n_units"] == total
    whole = json.loads((s.paths.stage_out("e7-analysis") / "manifest.json").read_text())
    assert whole["costs"]["quote"].startswith("Although our framework") and "quote" not in written["costs"]
    assert written["costs"]["section"] == "4.2" and written["costs"]["code_repository_checked"] is True
    assert written["costs"]["code_repository_commit"] == data.COST_CITATION["code_repository_commit"]
    assert whole["costs"]["code_repository_finding"] == data.COST_CITATION["code_repository_finding"] and "code_repository_finding" not in written["costs"]
    assert written["amendments"] == ["A1", "A2", "A3", "A4"]
    assert export_guard.file_violations(s.paths) == []                                    # nothing but aggregates where the Mac reads
    exported = sorted(p.name for p in (s.paths.approved / "E7").iterdir())
    assert exported == ["bench_fake_a.json", "cells.json", "downloads.json", "manifest.json", "prepare.json",
                        "reader_fake_a.json", "reader_fake_b.json", "verdict.json"]
    assert not list(s.paths.approved.rglob("*.npz"))                                      # records stay in the stages' private folders
    assert run_stage(s, "e7-analysis") == runner.DONE                                     # a finished stage is not run again


def test_prepare_refuses_files_other_than_the_downloaded_ones(study):
    s = study
    assert run_stage(s, "e7-download") == runner.DONE
    record = s.paths.stage_out("e7-download") / "downloads.json"
    found = json.loads(record.read_text())
    found[0]["sha256"] = "0" * 64
    record.write_text(json.dumps(found))
    graph = graphs.load(s.paths)
    manifests.ensure(s.paths, graph, graph.by_id["e7-prepare"])
    with pytest.raises(ValueError, match="not the file the download stage recorded"):
        runner.run_stage(s.paths, "e7-prepare")
    assert not any((s.paths.stage_dir("e7-prepare") / "out.partial").iterdir())           # refused before anything was fitted


def test_prepare_refuses_a_file_the_download_stage_did_not_record(study):
    s = study
    assert run_stage(s, "e7-download") == runner.DONE
    record = s.paths.stage_out("e7-download") / "downloads.json"
    record.write_text(json.dumps(json.loads(record.read_text())[:-1]))                    # the last file is there, and not on record
    graph = graphs.load(s.paths)
    manifests.ensure(s.paths, graph, graph.by_id["e7-prepare"])
    with pytest.raises(ValueError, match="release_test_patients.zip of ddxplus is not the file the download stage recorded"):
        runner.run_stage(s.paths, "e7-prepare")
    assert not any((s.paths.stage_dir("e7-prepare") / "out.partial").iterdir())


# ---- command line -----------------------------------------------------------------------------
def test_the_command_line_runs_the_tiny_configuration_on_tiicee_lms_fake(tmp_path, capsys):
    pytest.importorskip("tiicee.lm.reader")
    work, out = tmp_path / "work", tmp_path / "out"
    tiny = ["--config", "tiny"]
    assert run.main(["synthetic", "--data", str(tmp_path / "data")]) == 0
    assert run.main(["prepare", "--data", str(tmp_path / "data"), "--work", str(work), *tiny]) == 0
    for reader in ("fake_a", "fake_b"):
        assert run.main(["measure", "--work", str(work), "--reader", reader, *tiny]) == 0
    assert run.main(["analyze", "--work", str(work), "--out", str(out), *tiny]) == 0
    assert run.main(["manifest", "--work", str(work), "--out", str(out), *tiny]) == 0
    verdict, cells = json.loads((out / "verdict.json").read_text()), json.loads((out / "cells.json").read_text())["cells"]
    written = json.loads((out / "manifest.json").read_text())
    assert verdict["complete"] and len(cells) == 12 and {c["reader"] for c in cells} == {"fake_a", "fake_b"}
    assert written["readers"]["fake_a"]["model"]["model_id"] == "fake_a" and written["command"][-1] == "tiny"
    assert written["outputs"][1] == {"file": "verdict.json", "sha256": hashlib.sha256((out / "verdict.json").read_bytes()).hexdigest(),
                                     "bytes": (out / "verdict.json").stat().st_size}
    for value in (verdict, {"cells": cells}, manifest.clean(written)):
        export_guard.check_aggregate(value)
    assert written["costs"]["quote"] == data.COST_CITATION["quote"]
    capsys.readouterr()
    assert run.main(["measure", "--work", str(work), "--reader", "fake_a", *tiny]) == 0   # nothing left to score
    assert "states" not in capsys.readouterr().out
    assert run.main(["bench", "--work", str(work), "--reader", "fake_a", "--minutes", "0.01", *tiny]) == 0
    assert json.loads((work / "bench" / "fake_a.json").read_text())["ckd"]["measurement"]["states"] > 0
    with pytest.raises(SystemExit):
        run.main(["measure", "--work", str(work)])                                        # a step says what it needs


def test_a_step_is_one_score_call_per_kind_through_tiicee_lm(prepared):
    pytest.importorskip("tiicee.lm.reader")
    from tiicee.lm.fake import FakeScorer

    out, _ = prepared
    cfg = config.tiny(k=32)
    dataset, patients, model = stages.load_prepared(out, "ckd", cfg)
    scorer = FakeScorer(model_id="fake_a")
    reader, w4 = stages.build(scorer, dataset, cfg)
    assert tuple(reader.classes) == dataset.classes
    scene = measure.Scene(dataset, patients, 0, reader, w4, model, cfg)
    state = scene.state(scene.start)
    reads = sum(len(read) for read in state.outcomes)
    assert scorer.calls == [1 + reads, len(dataset.tests)]                               # the beliefs of the step, then its predictives
    assert state.b == pytest.approx(reader.belief(scene.start)) and state.b.sum() == pytest.approx(1.0)
    first = dataset.tests[0]
    assert state.q[0][1] == pytest.approx(reader.read(scene.start, first.name, first.outcomes[1]))
    assert state.weights["w4"][0][:len(first.outcomes)] == pytest.approx(w4.outcomes(scene.start, first.name).weights)
    record = measure.patient(scene)
    ok = record["w4_converged"]
    assert (record["w4_kl_inc"] + record["w4_prior_term"] + record["w4_wm_term"])[ok] == pytest.approx(record["w4_gain"][ok], abs=1e-9)
    assert stages.scorer("fake_b").model_id == "fake_b"


def test_tiicee_lm_is_imported_only_where_a_reader_is_built():
    source = {path.name: path.read_text() for path in PACKAGE.glob("*.py")}
    importing = {name for name, text in source.items() if "from tiicee.lm" in text or "import tiicee.lm" in text}
    assert importing == {"stages.py"}
    top = source["stages.py"].split("\ndef ", 1)[0]
    assert "tiicee.lm" not in top.split('"""', 2)[2]                                       # not at module level
    for name, text in source.items():
        assert "import torch" not in text and "import transformers" not in text and "import vllm" not in text
