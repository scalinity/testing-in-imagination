"""E2's stages, graph, command line and manifest, on the tiny configuration with stand-ins for the GPU Scorer and the hub.

The last test runs the whole graph through the pipeline's own run_stage, with manifests bound as the
watcher binds them, a model the hub refuses, and a reader stopped by the scheduler's warning signal.
"""
import dataclasses
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fake_slurm"))
from pipeline_harness import Study, pin  # noqa: E402
from test_e2_support import Gated, StubScorer, approved, context, stub_hub, stub_loader, unanswered  # noqa: E402

from tiicee.experiments.e2 import collect, config, graph, paths, prompts, report, run, stages  # noqa: E402
from tiicee.lm import panel, verbalized  # noqa: E402
from tiicee.pipeline import export_guard  # noqa: E402
from tiicee.pipeline import graph as graphs  # noqa: E402
from tiicee.pipeline import manifest as manifests  # noqa: E402
from tiicee.pipeline import stage as runner  # noqa: E402
from tiicee.pipeline import stages as registry  # noqa: E402
from tiicee.pipeline.paths import Paths  # noqa: E402
from tiicee.pipeline.stages import StageInterrupted  # noqa: E402

TINY = config.tiny()
PACKAGE = Path(__file__).resolve().parents[1]
FOLDER = PACKAGE / "tiicee" / "experiments" / "e2"
ARGS = ("--config", "tiny")


def publish(ctx):
    """What run_stage does when a stage returns: its outputs take their final name."""
    out = ctx.paths.stage_out(ctx.stage_id)
    os.rename(ctx.out_dir, out)
    return out


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """paths, fetch and bench done on the tiny configuration: (their output files by role, the scorers loaded)."""
    ctx = context(tmp_path, "e2-paths", ARGS)
    stages.paths_stage(ctx)
    files = {"paths": publish(ctx) / "paths.json"}
    stub_hub(monkeypatch)
    ctx = context(tmp_path, "e2-fetch", ARGS)
    stages.fetch_stage(ctx)
    files["fetch"] = publish(ctx) / "fetch.json"
    loaded, _ = stub_loader(monkeypatch, stages)
    ctx = context(tmp_path, "e2-bench", (*ARGS, "--seconds", "0"), {"paths": files["paths"], "fetch": files["fetch"]})
    stages.bench_stage(ctx)
    files["bench"] = publish(ctx) / "bench.json"
    loaded.clear()
    return files, loaded


def read_reader(tmp_path, files, key, *extra):
    ctx = context(tmp_path, graph.stage_id(key), (*ARGS, "--reader", key, *extra), {"paths": files["paths"], "bench": files["bench"]})
    stages.reader_stage(ctx)
    return ctx


# ---------------------------------------------------------------------------------------------
# The CPU stages
# ---------------------------------------------------------------------------------------------
def test_the_paths_stage_writes_the_paths_and_counts_the_work(tmp_path):
    ctx = context(tmp_path, "e2-paths", ARGS)
    stages.paths_stage(ctx)
    record = json.loads((ctx.out_dir / "paths.json").read_text())
    assert record == paths.build(TINY) and paths.verified(record, TINY)
    found = approved(ctx)
    model = paths.context(TINY).twin("full").model
    assert found["sha256"] == paths.digest(record) and (found["units"], found["horizon"], found["split"]) == (6, 3, "test")
    starts = {selector: sorted({model.tests.index(path[0][0]) for path in record["selectors"][selector]}) for selector in TINY.selectors}
    assert found["first_tests"] == starts and found["random_order"] == "patient"
    assert len(starts["rand"]) > 1 and starts["ig"] == [model.tests.index("CT")]         # a test per patient; CT for every patient
    assert {k: found[k] for k in ("beliefs", "distributions")} == collect.workload(TINY, model, record, 6)


def test_the_fetch_stage_downloads_pinned_revisions_and_records_a_refused_model(tmp_path, monkeypatch):
    gated = panel.model(4).model_id
    calls = stub_hub(monkeypatch, refuse={gated: Gated})
    ctx = context(tmp_path, "e2-fetch", ARGS)
    stages.fetch_stage(ctx)
    assert calls == [(panel.model(n).model_id, panel.model(n).revision, stages.IGNORED) for n in (1, 4)]     # the tiny panel
    found = json.loads((ctx.out_dir / "fetch.json").read_text())["models"]
    assert found["m1"] == {"model": panel.model(1).model_id, "revision": panel.model(1).revision, "available": True, "reason": None}
    assert (found["m4"]["available"], found["m4"]["reason"]) == (False, "Gated")
    assert approved(ctx)["models"] == found
    stages.fetch_stage(context(tmp_path, "e2-fetch", ARGS))
    assert len(calls) == 2                                           # a model already recorded is not asked for again


def test_a_download_that_fails_for_another_reason_fails_the_stage(tmp_path, monkeypatch):
    stub_hub(monkeypatch, fail=[panel.model(4).model_id])
    ctx = context(tmp_path, "e2-fetch", ARGS)
    with pytest.raises(ConnectionError):
        stages.fetch_stage(ctx)
    assert ctx.is_done("m1") and not ctx.is_done("m4") and not (ctx.out_dir / "fetch.json").exists()


def test_the_fetch_stage_of_the_card_asks_for_all_nine(tmp_path, monkeypatch):
    calls = stub_hub(monkeypatch)
    stages.fetch_stage(context(tmp_path, "e2-fetch"))
    assert [(model_id, revision) for model_id, revision, _ in calls] == [(m.model_id, m.revision) for m in panel.PANEL]


# ---------------------------------------------------------------------------------------------
# The bench
# ---------------------------------------------------------------------------------------------
def bench(tmp_path, monkeypatch, fetched=None, **by_number):
    ctx = context(tmp_path, "e2-paths", ARGS)
    stages.paths_stage(ctx)
    path_file = ctx.out_dir / "paths.json"
    fetch_file = tmp_path / "fetch.json"
    models = {f"m{n}": {"available": True, "reason": None} for n in (1, 4)}
    models.update(fetched or {})
    fetch_file.write_text(json.dumps({"models": models}))
    loaded, released = stub_loader(monkeypatch, stages, **by_number)
    ctx = context(tmp_path, "e2-bench", (*ARGS, "--seconds", "0"), {"paths": path_file, "fetch": fetch_file})
    stages.bench_stage(ctx)
    return json.loads((ctx.out_dir / "bench.json").read_text()), loaded, released, ctx


def test_the_bench_measures_each_model_and_estimates_each_readout(tmp_path, monkeypatch):
    found, loaded, released, ctx = bench(tmp_path, monkeypatch)
    record = paths.build(TINY)
    model = paths.context(TINY).twin("full").model
    assert found["workload"] == collect.workload(TINY, model, record, 6) and found["paths_sha256"] == paths.digest(record)
    assert loaded == [(1, "tree"), (4, "tree")] and released == [panel.model(1).model_id, panel.model(4).model_id]
    m1, m4 = found["models"]["m1"], found["models"]["m4"]
    assert list(m1["throughput"]) == ["logit"] and list(m4["throughput"]) == ["logit", "verbalized"]      # m4 and m4v
    one_path = collect.needs(model, paths.of_patient(record, 0)["rand"])
    for measured in (m1["throughput"]["logit"], m4["throughput"]["verbalized"]):
        assert (measured["beliefs"], measured["distributions"]) == (len(one_path[0]), len(one_path[1]))   # --seconds 0: one path
        assert measured["seconds_per_belief"] == measured["seconds"] / measured["beliefs"] > 0 and measured["tokens"] > 0
    for entry in (m1, m4):
        assert entry["available"] and entry["scoring"] == "tree" and entry["facts"]["dtype"] == "bfloat16"
        assert entry["conformance"]["conforms"] and entry["conformance"]["max_gap"] == 0.0 and entry["conformance"]["error"] is None
        assert entry["conformance"]["requests"] == len(TINY.templates) * (len(one_path[0][::max(1, len(one_path[0]) // 40)])
                                                                         + len(one_path[1][::max(1, len(one_path[1]) // 8)]))
        for readout, hours in entry["estimate_gpu_hours"].items():
            expected = entry["load_seconds"] + entry["throughput"][readout]["seconds_per_belief"] * found["workload"]["beliefs"]
            assert hours == pytest.approx(expected / 3600)
    assert approved(ctx)["models"] == found["models"]                 # and the export guard accepted it
    # The verbalized readout says how many of its answers could not be read, before a reader's run is spent on them.
    stated = m4["throughput"]["verbalized"]
    assert (stated["asked"], stated["unread"], stated["unread_share"]) == (len(one_path[0]), 0, 0.0)
    assert "unread_share" not in m4["throughput"]["logit"] and "unread_share" not in m1["throughput"]["logit"]
    silent, _, _, _ = bench(tmp_path / "silent", monkeypatch, m4=dict(unreadable=1))      # a model that never states a number
    assert silent["models"]["m4"]["throughput"]["verbalized"]["unread_share"] == 1.0


def test_a_model_that_was_not_fetched_or_will_not_load_is_reported_and_the_rest_proceed(tmp_path, monkeypatch):
    found, loaded, released, _ = bench(tmp_path, monkeypatch, fetched={"m1": {"available": False, "reason": "Gated"}},
                                       m4=MemoryError("no room"))
    assert loaded == [] and released == []                            # m1 is never loaded; m4's load fails
    assert found["models"]["m1"] == {"available": False, "reason": "Gated", "model": panel.model(1).model_id,
                                     "revision": panel.model(1).revision}
    assert (found["models"]["m4"]["available"], found["models"]["m4"]["reason"]) == (False, "MemoryError")


def test_a_model_whose_tree_scores_disagree_with_its_plain_scores_is_scored_plainly(tmp_path, monkeypatch):
    found, _, _, _ = bench(tmp_path, monkeypatch, m1=dict(tree_shift=0.2), m4=dict(tree_error=RuntimeError("mask")))
    shifted, failing = found["models"]["m1"], found["models"]["m4"]
    assert not shifted["conformance"]["conforms"] and shifted["conformance"]["mean_gap"] == pytest.approx(0.2)
    assert shifted["scoring"] == "plain" and shifted["conformance"]["mean_belief_tv"] == pytest.approx(0.0, abs=1e-12)
    assert failing["conformance"] == {"conforms": False, "error": "RuntimeError", "requests": shifted["conformance"]["requests"]}
    assert failing["scoring"] == "plain" and failing["throughput"]["logit"]["beliefs"] > 0               # measured in the mode it will use
    assert shifted["facts"]["mode"] == failing["facts"]["mode"] == "plain"                                # and its facts name that mode
    small, _, _, _ = bench(tmp_path / "again", monkeypatch, m1=dict(tree_shift=0.04))
    assert small["models"]["m1"]["conformance"]["conforms"] and small["models"]["m1"]["scoring"] == "tree"   # within bf16's rounding
    assert small["models"]["m1"]["facts"]["mode"] == "tree"
    assert found["limits"] == {"mean_gap": 0.05, "max_gap": 0.5}


def test_scores_that_are_not_finite_never_reach_the_benchs_record(tmp_path, monkeypatch):
    """A tree whose mask overflows returns NaN without raising: that model is scored plainly. Plain scores that
    are not finite leave nothing to read: that model is unavailable. Either way the bench completes, and its
    record is valid JSON."""
    found, loaded, released, ctx = bench(tmp_path, monkeypatch, m1=dict(tree_shift=float("nan")), m4=dict(plain_shift=float("inf")))
    overflowing = found["models"]["m1"]
    assert overflowing["conformance"]["error"] == "NonFiniteTreeScores" and not overflowing["conformance"]["conforms"]
    assert set(overflowing["conformance"]) == {"conforms", "error", "requests"}
    assert overflowing["available"] and overflowing["scoring"] == "plain" and overflowing["throughput"]["logit"]["beliefs"] > 0
    assert found["models"]["m4"] == {"available": False, "reason": "FloatingPointError", "model": panel.model(4).model_id,
                                     "revision": panel.model(4).revision}
    assert loaded == [(1, "tree"), (4, "tree")] and released == [panel.model(1).model_id, panel.model(4).model_id]
    assert approved(ctx)["models"] == found["models"]


def test_a_model_that_fails_while_it_is_measured_is_reported_and_released(tmp_path, monkeypatch):
    found, loaded, released, _ = bench(tmp_path, monkeypatch, m1=dict(plain_error=MemoryError("no room")))
    assert loaded == [(1, "tree"), (4, "tree")] and released == [panel.model(1).model_id, panel.model(4).model_id]
    assert found["models"]["m1"] == {"available": False, "reason": "MemoryError", "model": panel.model(1).model_id,
                                     "revision": panel.model(1).revision}
    assert found["models"]["m4"]["available"] and found["models"]["m4"]["estimate_gpu_hours"]["verbalized"] > 0


# ---------------------------------------------------------------------------------------------
# One reader
# ---------------------------------------------------------------------------------------------
def test_a_reader_stage_writes_every_patient_and_names_its_run(tmp_path, prepared):
    files, loaded = prepared
    ctx = read_reader(tmp_path, files, "m4")
    assert loaded == [(4, "tree")]
    twin, record = paths.context(TINY).twin("full"), paths.build(TINY)
    assert sorted(p.name for p in (ctx.out_dir / "patients").iterdir()) == [f"p{i:06d}.npz" for i in range(6)]
    stored = collect.load(ctx.out_dir / "patients", 6)
    alone = collect.run_reader(TINY, twin, record, StubScorer(panel.model(4)), "logit", tmp_path / "alone")
    expected = collect.load(tmp_path / "alone", 6)
    assert all(np.array_equal(stored[f], expected[f], equal_nan=True) for f in collect.FIELDS) and alone["complete"]
    found = json.loads((ctx.out_dir / "reader.json").read_text())
    assert approved(ctx) == {"stage": "e2-m4", **found}
    assert (found["reader"], found["model"], found["revision"]) == ("m4", panel.model(4).model_id, panel.model(4).revision)
    assert (found["readout"], found["scoring"], found["units"], found["dtype"]) == ("logit", "tree", 6, "bfloat16")
    assert found["paths_sha256"] == paths.digest(record) and found["wording_sha256"] == prompts.digest()
    assert {k: found[k] for k in ("beliefs", "distributions")} == collect.workload(TINY, twin.model, record, 6)
    assert found["unread_share"] is None and found["seconds"] > 0
    assert sorted(ctx.results()) == [paths.key(record, i) for i in range(6)]
    for i in range(6):
        file_hash = hashlib.sha256(collect.patient_file(ctx.out_dir / "patients", i).read_bytes()).hexdigest()
        assert ctx.results()[paths.key(record, i)] == {"sha256": file_hash}


def test_the_verbalized_readout_is_read_from_generated_answers(tmp_path, prepared):
    files, _ = prepared
    stated = collect.load(read_reader(tmp_path, files, "m4v").out_dir / "patients", 6)
    scored = collect.load(read_reader(tmp_path, files, "m4").out_dir / "patients", 6)
    assert not np.allclose(stated["now"], scored["now"]) and np.array_equal(stated["w4"], scored["w4"], equal_nan=True)
    found = json.loads((tmp_path / "tii" / "private" / "stages" / "e2-m4v" / "out.partial" / "reader.json").read_text())
    assert found["readout"] == "verbalized" and found["unread_share"] == 0.0
    # A stored belief is the answer the model gave to that history's prompt, as the readout reads it.
    twin, record, stub = paths.context(TINY).twin("full"), paths.build(TINY), StubScorer(panel.model(4))
    for i, c, s, t in ((0, 0, 0, 0), (3, 2, 1, 1), (5, 1, 0, 2)):
        history = paths.of_patient(record, i)[TINY.selectors[s]][:t]
        answer = stub.respond(stub.chat(*prompts.stated(twin, TINY.templates[c], stub.model_id)(history)))
        assert np.array_equal(stated["now"][i, c, s, t], verbalized.parse(answer, twin.model.classes))
    assert np.allclose(stated["now"].sum(-1), 1.0)


def test_a_stopped_reader_resumes_at_the_first_patient_not_done_and_ends_the_same(tmp_path, prepared, monkeypatch):
    files, loaded = prepared
    whole = collect.load(read_reader(tmp_path / "whole", {k: v for k, v in files.items()}, "m1").out_dir / "patients", 6)
    bound = {"paths": files["paths"], "bench": files["bench"]}
    ctx = context(tmp_path, "e2-m1", (*ARGS, "--reader", "m1"), bound)
    real = ctx.mark_done

    def mark_then_warn(key, result):
        real(key, result)
        ctx.stop = len(ctx.results()) >= TINY.chunk            # the scheduler's warning arrives during the first group
    monkeypatch.setattr(ctx, "mark_done", mark_then_warn)
    with pytest.raises(StageInterrupted):
        stages.reader_stage(ctx)
    assert len(ctx.results()) == TINY.chunk and not (ctx.out_dir / "reader.json").exists()
    first = ctx.load_checkpoint()
    assert first["beliefs"] > 0 and first["identity"]["reader"] == "m1"
    again = context(tmp_path, "e2-m1", (*ARGS, "--reader", "m1"), bound)
    assert len(again.results()) == TINY.chunk
    stages.reader_stage(again)
    assert len(again.results()) == 6
    resumed = collect.load(again.out_dir / "patients", 6)
    assert all(np.array_equal(resumed[f], whole[f], equal_nan=True) for f in collect.FIELDS)
    found = json.loads((again.out_dir / "reader.json").read_text())
    assert found["beliefs"] > first["beliefs"] and found["seconds"] > first["seconds"]          # both parts are counted
    # The second part scores again what it shares with the first (every path starts at the empty history), so
    # the calls made exceed the distinct beliefs, which the record states beside them.
    assert found["workload"] == collect.workload(TINY, paths.context(TINY).twin("full").model, paths.build(TINY), 6)
    assert found["beliefs"] > found["workload"]["beliefs"] and found["distributions"] > found["workload"]["distributions"]
    lines = (again.dir / "items.jsonl").read_text().splitlines()
    assert len(lines) == 6 and len({json.loads(line)["key"] for line in lines}) == 6            # no patient scored twice


def unread_share_of(twin, record, units: int, number: int, one_in: int) -> float:
    """What a verbalized reader's run must report when its StubScorer leaves one answer in `one_in` unreadable:
    of the distinct histories of its patients, in every rendering, the share whose prompt is left so."""
    stub = StubScorer(panel.model(number))
    histories = {h for i in range(units) for path in paths.of_patient(record, i).values() for h in collect.needs(twin.model, path)[0]}
    answers = [stub.chat(*prompts.stated(twin, template, stub.model_id)(h)) for template in TINY.templates for h in histories]
    assert len(answers) == collect.workload(TINY, twin.model, record, units)["beliefs"]
    return sum(unanswered(prompt, one_in) for prompt in answers) / len(answers)


def test_the_share_of_unread_answers_is_the_same_however_the_run_is_split(tmp_path, prepared, monkeypatch):
    """Which answers could not be read is kept per patient, in the patient's own file, and an answer several
    patients rest on counts once. A run in one part and a run stopped after its first group, whose second part
    asks again for the answers it shares with the first, report the same share."""
    files, _ = prepared
    stub_loader(monkeypatch, stages, m4=dict(unreadable=3))
    twin, record = paths.context(TINY).twin("full"), paths.build(TINY)
    expected = unread_share_of(twin, record, 6, 4, 3)
    assert 0.0 < expected < 1.0
    whole = json.loads((read_reader(tmp_path / "whole", files, "m4v").out_dir / "reader.json").read_text())
    assert whole["unread_share"] == expected and whole["beliefs"] == whole["workload"]["beliefs"]
    bound = {"paths": files["paths"], "bench": files["bench"]}
    ctx = context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v"), bound)
    real = ctx.mark_done

    def mark_then_warn(key, result):
        real(key, result)
        ctx.stop = True
    monkeypatch.setattr(ctx, "mark_done", mark_then_warn)
    with pytest.raises(StageInterrupted):
        stages.reader_stage(ctx)
    again = context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v"), bound)
    assert 0 < len(again.results()) < 6
    stages.reader_stage(again)
    found = json.loads((again.out_dir / "reader.json").read_text())
    assert found["unread_share"] == expected and found["workload"] == whole["workload"]
    assert found["beliefs"] > whole["beliefs"]                                                  # the answers asked for twice
    assert json.loads((read_reader(tmp_path / "logit", files, "m4").out_dir / "reader.json").read_text())["unread_share"] is None


def test_a_reader_killed_outright_resumes_as_the_same_run_and_loses_no_count(tmp_path, prepared, monkeypatch):
    """A kill runs no handler. What the next part is held to was saved before the first patient, the work done was
    saved after every group, and which of a patient's answers could not be read is in its own file."""
    files, _ = prepared
    stub_loader(monkeypatch, stages, m4=dict(unreadable=3))
    twin, record = paths.context(TINY).twin("full"), paths.build(TINY)
    bound = {"paths": files["paths"], "bench": files["bench"]}
    ctx = context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v"), bound)
    real = collect.save

    class Killed(BaseException):
        pass

    def save_until_killed(directory, index, arrays):
        if index == 3:
            raise Killed()
        return real(directory, index, arrays)
    monkeypatch.setattr(collect, "save", save_until_killed)
    with pytest.raises(Killed):
        stages.reader_stage(ctx)
    monkeypatch.setattr(collect, "save", real)
    assert sorted(ctx.results()) == [paths.key(record, i) for i in range(3)]                    # the first group, and one patient more
    left = ctx.load_checkpoint()
    assert left["identity"]["reader"] == "m4v" and left["identity"]["scoring"] == "tree" and left["beliefs"] > 0
    with pytest.raises(RuntimeError, match="earlier parts"):                                    # another mode cannot join the run
        stages.reader_stage(context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v", "--scoring", "plain"), bound))
    checkpoint = ctx.dir / "checkpoint.json"
    kept = checkpoint.read_text()
    checkpoint.unlink()
    with pytest.raises(RuntimeError, match="cannot be checked"):                                # nor can a part with nothing to be held to
        stages.reader_stage(context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v"), bound))
    checkpoint.write_text(kept)
    again = context(tmp_path, "e2-m4v", (*ARGS, "--reader", "m4v"), bound)
    stages.reader_stage(again)
    found = json.loads((again.out_dir / "reader.json").read_text())
    assert found["unread_share"] == unread_share_of(twin, record, 6, 4, 3)                      # the killed part's answers included
    assert found["beliefs"] > left["beliefs"] and len((again.dir / "items.jsonl").read_text().splitlines()) == 6


def test_a_reader_can_be_limited_to_the_first_patients_and_told_how_to_score(tmp_path, prepared):
    files, loaded = prepared
    ctx = read_reader(tmp_path, files, "m1", "--patients", "4", "--scoring", "plain")
    assert loaded == [(1, "plain")]
    found = json.loads((ctx.out_dir / "reader.json").read_text())
    assert (found["units"], found["scoring"]) == (4, "plain") and len(list((ctx.out_dir / "patients").iterdir())) == 4


def test_a_slow_reader_is_stopped_between_smaller_groups_of_patients(tmp_path, prepared, monkeypatch):
    """The stop flag is read between groups, so a group must end inside the scheduler's warning window."""
    files, _ = prepared
    model = paths.context(TINY).twin("full").model
    one_patient = collect.workload(TINY, model, paths.build(TINY), 1)["beliefs"]
    seen = {}
    for name, rate in (("fast", 1e-6), ("slow", stages.GROUP_SECONDS / one_patient)):      # slow: one patient fills the window
        benched = json.loads(files["bench"].read_text())
        benched["models"]["m1"]["throughput"]["logit"]["seconds_per_belief"] = rate
        slow = tmp_path / f"{name}.json"
        slow.write_text(json.dumps(benched))
        ctx = context(tmp_path / name, "e2-m1", (*ARGS, "--reader", "m1"), {"paths": files["paths"], "bench": slow})
        seen[name] = []
        monkeypatch.setattr(ctx, "progress", lambda count, total, unit, name=name: seen[name].append((count, total, unit)))
        stages.reader_stage(ctx)
    assert seen["fast"] == [(2, 6, "case"), (4, 6, "case"), (6, 6, "case")]                 # the configuration's groups of two
    assert seen["slow"] == [(i, 6, "case") for i in range(1, 7)]                            # one patient at a time
    for bad in ("0", "7"):
        with pytest.raises(ValueError, match="first patients"):
            read_reader(tmp_path / ("p" + bad), files, "m1", "--patients", bad)


def test_every_prompt_of_a_reader_carries_its_models_system_message(tmp_path, prepared, monkeypatch):
    files, _ = prepared
    made = []
    real = StubScorer.__init__

    def remember(self, *args, **options):
        real(self, *args, **options)
        made.append(self)
    monkeypatch.setattr(StubScorer, "__init__", remember)
    read_reader(tmp_path, files, "m4", "--patients", "2")
    assert made[-1].systems == {prompts.SYSTEM}
    assert prompts.system(panel.model(5).model_id) == "detailed thinking off"               # the one exception, tested with the prompts


def test_a_reader_whose_model_or_prompts_are_not_the_benchs_is_refused(tmp_path, prepared, monkeypatch):
    files, _ = prepared
    benched = json.loads(files["bench"].read_text())
    benched["models"]["m1"] = {"available": False, "reason": "Gated"}
    blocked = tmp_path / "blocked.json"
    blocked.write_text(json.dumps(benched))
    with pytest.raises(RuntimeError, match="BLOCKED"):
        read_reader(tmp_path / "a", {"paths": files["paths"], "bench": blocked}, "m1")
    for clock in (True, None):                                       # the prompt reads the clock, or it cannot be told whether it does
        stub_loader(monkeypatch, stages, m4=dict(clock=clock))
        with pytest.raises(RuntimeError, match="prompts"):
            read_reader(tmp_path / f"b-{clock}", files, "m4")
    stub_loader(monkeypatch, stages, m4=dict(template="another template"))
    with pytest.raises(RuntimeError, match="prompts"):
        read_reader(tmp_path / "c", files, "m4")
    with pytest.raises(ValueError, match="not a reader"):
        read_reader(tmp_path / "d", files, "m9")                     # not in the tiny configuration
    other = tmp_path / "other.json"
    other.write_text(json.dumps(paths.build(config.tiny(split="validation"))))
    with pytest.raises(ValueError, match="stored paths"):
        read_reader(tmp_path / "e", {"paths": other, "bench": files["bench"]}, "m1")


def test_a_part_under_another_mode_than_the_first_is_refused(tmp_path, prepared, monkeypatch):
    files, _ = prepared
    bound = {"paths": files["paths"], "bench": files["bench"]}
    ctx = context(tmp_path, "e2-m1", (*ARGS, "--reader", "m1"), bound)
    monkeypatch.setattr(ctx, "is_done", lambda key: False)
    ctx.stop = True                                                  # stopped before any patient
    with pytest.raises(StageInterrupted):
        stages.reader_stage(ctx)
    with pytest.raises(RuntimeError, match="earlier parts"):
        stages.reader_stage(context(tmp_path, "e2-m1", (*ARGS, "--reader", "m1", "--scoring", "plain"), bound))


# ---------------------------------------------------------------------------------------------
# The analysis stage
# ---------------------------------------------------------------------------------------------
def test_the_analysis_stage_writes_each_readers_record_and_the_verdicts(tmp_path, prepared, monkeypatch):
    files, _ = prepared
    outs = {key: publish(read_reader(tmp_path, files, key)) for key in TINY.readers}
    bound = {"paths": files["paths"], **{"reader_" + key: out for key, out in outs.items()}}
    ctx = context(tmp_path, "e2-analysis", (*ARGS, "--readers", *TINY.readers), bound)
    stages.analysis_stage(ctx)
    assert sorted(p.name for p in ctx.out_dir.iterdir()) == ["m1.json", "m4.json", "m4v.json", "verdicts.json"]
    for key in TINY.readers:
        found = json.loads((ctx.out_dir / f"{key}.json").read_text())
        assert found == approved(ctx, f"E2/{key}.json")
        assert (found["reader"], found["units"], found["readout"]) == (key, 6, config.reader(key)[1])
        assert found["model"] == panel.model(config.reader(key)[0]).model_id and found["paths_sha256"] == paths.digest(paths.build(TINY))
        assert ctx.results()[key] == {"distinguishable": found["distinguishable"]}
    verdicts = json.loads((ctx.out_dir / "verdicts.json").read_text())
    assert verdicts == approved(ctx, "E2/verdicts.json") and list(verdicts["readers"]) == list(TINY.readers)
    assert verdicts["kill"]["missing"] == [] and set(verdicts["kill"]["distinguishable"]) == {"m1", "m4"}   # the primary readout only
    assert verdicts["kill"]["killed"] is False and (verdicts["track"], verdicts["scale_variant"]) == ("stateful", "shrink-only")
    # What the calls rest on is stated beside them: a first test per patient under the random selector, one for all under ig.
    model = paths.context(TINY).twin("full").model
    starts = verdicts["first_points"]
    assert verdicts["random_order"] == "patient" and len(starts["rand"]["tests"]) > 1 and not starts["rand"]["shared_by_every_unit"]
    assert starts["ig"] == {"tests": [model.tests.index("CT")], "shared_by_every_unit": True}
    assert all(json.loads((ctx.out_dir / f"{key}.json").read_text())["worlds"][world]["first_points"] == starts
               for key in TINY.readers for world in config.WORLDS)
    export_guard.check_aggregate(verdicts)

    calls = []
    monkeypatch.setattr(stages.report, "analyze", lambda *a: calls.append(a) or pytest.fail("a finished reader was analyzed again"))
    stages.analysis_stage(context(tmp_path, "e2-analysis", (*ARGS, "--readers", *TINY.readers), bound))
    assert calls == []


def test_outputs_bound_under_another_readers_name_are_refused(tmp_path, prepared):
    files, _ = prepared
    out = publish(read_reader(tmp_path, files, "m4"))
    ctx = context(tmp_path, "e2-analysis", (*ARGS, "--readers", "m1"), {"paths": files["paths"], "reader_m1": out})
    with pytest.raises(ValueError, match="another reader"):
        stages.analysis_stage(ctx)


def test_a_reader_limited_to_fewer_patients_is_analyzed_on_those(tmp_path, prepared):
    files, _ = prepared
    out = publish(read_reader(tmp_path, files, "m1", "--patients", "4"))
    ctx = context(tmp_path, "e2-analysis", (*ARGS, "--readers", "m1"), {"paths": files["paths"], "reader_m1": out})
    stages.analysis_stage(ctx)
    found = json.loads((ctx.out_dir / "m1.json").read_text())
    assert found["units"] == 4 and found["worlds"]["W0"]["first"]["log_tau_b"]["units"] == 4
    assert json.loads((ctx.out_dir / "verdicts.json").read_text())["kill"]["missing"] == ["m4"]


# ---------------------------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------------------------
def load(found: dict):
    return graphs.Graph(found, graphs.load_allowances(Paths(code=PACKAGE.parent)))


def test_the_committed_graphs_are_what_the_code_writes_and_the_pipeline_loads_them():
    card = config.card()
    main = json.loads((FOLDER / "graph_e2.json").read_text())
    assert main == graph.build(card) and json.loads((FOLDER / "graph_e2_bench.json").read_text()) == graph.build(card, phase="bench")
    loaded = load(main)
    assert (loaded.study, loaded.milestone, loaded.stage_modules) == ("TII-CEE-1", "M3", ["tiicee.experiments.e2.stages"])
    assert [s["id"] for s in loaded.stages] == ["e2-paths", "e2-fetch", "e2-bench", *("e2-" + key for key in card.readers), "e2-analysis"]
    assert [s["id"] for s in load(graph.build(card, phase="bench")).stages] == ["e2-paths", "e2-fetch", "e2-bench"]
    assert {s["command"][0] for s in loaded.stages} <= set(registry.REGISTRY)            # every stage name is registered
    for stage in loaded.stages:
        assert stage["allowance_key"] == stage["experiment"] == "E2" and stage["kind"] == "normal" and stage["pairing_unit"] == "patient"
        assert stage["seeds"] == {"environment": 0, "analysis": card.analysis_seed} and stage["gate"] is None
        gpu = stage["command"][0] in ("e2_bench", "e2_reader")
        assert stage["resources"]["gpus"] == (1 if gpu else 0) and stage["resources"]["time_hours"] <= 24
        assert stage["env"] == ({"HF_HUB_OFFLINE": "1"} if gpu else {})
        assert (stage["estimate_gpu_hours"] > 0) == gpu


def test_the_graph_gives_each_stage_the_inputs_it_reads_from_stages_it_waits_for():
    loaded = load(graph.build(config.card()))
    roles = {"e2_paths": set(), "e2_fetch": set(), "e2_bench": {"paths", "fetch"}, "e2_reader": {"paths", "bench"}}
    for stage in loaded.stages:
        name = stage["command"][0]
        expected = roles.get(name, {"paths"} | {"reader_" + key for key in config.card().readers})
        assert set(stage["bind"]) == expected, stage["id"]
        for path in stage["bind"].values():
            assert path.startswith("$TII/private/stages/") and path.split("/")[3] in stage["depends_on"]
    by_id = loaded.by_id
    assert by_id["e2-m9v"]["command"] == ["e2_reader", "--reader", "m9v"] and by_id["e2-m9v"]["depends_on"] == ["e2-paths", "e2-bench"]
    assert by_id["e2-analysis"]["command"] == ["e2_analysis", "--readers", *config.card().readers]
    assert by_id["e2-analysis"]["bind"]["reader_m4v"] == "$TII/private/stages/e2-m4v/out"
    assert by_id["e2-bench"]["bind"] == {"paths": "$TII/private/stages/e2-paths/out/paths.json",
                                         "fetch": "$TII/private/stages/e2-fetch/out/fetch.json"}


def test_before_the_bench_the_estimates_are_the_cards_hours_scaled_for_the_enumeration():
    """The card's 90 GPU-hours were shared out when one order served every patient. Amendment A2's order per
    patient asks a reader for about twice the distinct beliefs, and the estimates grow in that proportion."""
    card = config.card()
    one_order = dataclasses.replace(card, random_order="seed")
    for cfg in (card, one_order):                                       # the two counts graph.py carries are the code's own
        found = paths.trajectories(cfg)
        model = next(iter(found.values())).model
        assert collect.workload(cfg, model, paths.build(cfg, found), cfg.n_patients)["beliefs"] == graph.BELIEFS[cfg.random_order]
    before = graph.card_estimates(one_order)
    assert sum(before.values()) + graph.BENCH_GPU_HOURS == pytest.approx(90.0)
    hours, scale = graph.card_estimates(card), graph.BELIEFS["patient"] / graph.BELIEFS["seed"]
    assert 2.0 < scale < 2.2 and all(hours[key] == pytest.approx(scale * before[key]) for key in card.readers)
    assert hours["m9"] / hours["m1"] == pytest.approx(32.0 / 1.7) and hours["m9v"] == pytest.approx(3 * hours["m9"])
    stages_ = {s["id"]: s for s in graph.build(card)["stages"]}
    assert stages_["e2-bench"]["estimate_gpu_hours"] == stages_["e2-bench"]["resources"]["time_hours"] == 3.0
    total = sum(s["estimate_gpu_hours"] for s in stages_.values())
    unrounded = graph.BENCH_GPU_HOURS + sum(hours.values())
    assert unrounded <= total <= unrounded + 0.1 * len(card.readers)                      # each reader's rounded up to a tenth
    assert total == pytest.approx(185.2)
    assert total <= graphs.load_allowances(Paths(code=PACKAGE.parent))["E2"]["allowance_gpu_hours"] == 370                     # AUTHORIZATION_ADDENDUM_3.md
    assert (stages_["e2-m1"]["resources"]["mem_gb"], stages_["e2-m8"]["resources"]["mem_gb"], stages_["e2-m9"]["resources"]["mem_gb"]) == (16, 24, 48)


def test_the_benchs_report_sets_the_estimates_and_drops_what_is_unavailable():
    card = config.card()
    models = {f"m{n}": {"available": True, "reason": None, "estimate_gpu_hours": {"logit": 0.21 * n, "verbalized": 2.0 * n}} for n in range(1, 10)}
    models["m9"] = {"available": False, "reason": "GatedRepoError"}
    found = graph.build(card, {"models": models})
    by_id = {s["id"]: s for s in found["stages"]}
    assert "e2-m9" not in by_id and "e2-m9v" not in by_id                                 # both readouts of the blocked model
    assert by_id["e2-m4"]["estimate_gpu_hours"] == 0.9 and by_id["e2-m4v"]["estimate_gpu_hours"] == 8.0
    assert by_id["e2-m4"]["resources"]["time_hours"] == 2 and by_id["e2-m4v"]["resources"]["time_hours"] == 13
    readers = [key for key in card.readers if key not in ("m9", "m9v")]
    assert by_id["e2-analysis"]["command"] == ["e2_analysis", "--readers", *readers]
    assert set(by_id["e2-analysis"]["manifest"]["bind"]) == {"paths"} | {"reader_" + key for key in readers}
    assert sum("unavailable (GatedRepoError)" in note for note in found["notes"]) == 2
    load(found)
    dropped = {s["id"] for s in graph.build(card, {"models": models}, drop=("m4v",))["stages"]}
    assert "e2-m4v" not in dropped and "e2-m4" in dropped
    with pytest.raises(ValueError, match="not readers"):               # a mistyped key would leave its reader in the graph
        graph.build(card, {"models": models}, drop=("m4V",))
    with pytest.raises(ValueError, match="another configuration"):
        graph.build(card, {"config": "tiny", "models": models})
    assert graph.build(card, {"config": "card", "models": models}) == found
    with pytest.raises(ValueError, match="no reader is left"):         # an analysis of no reader could not start
        graph.build(card, {"models": models}, drop=card.readers)
    tiny = {s["id"]: s["command"] for s in graph.build(TINY)["stages"]}
    assert tiny["e2-m4v"] == ["e2_reader", "--reader", "m4v", "--config", "tiny"] and tiny["e2-paths"] == ["e2_paths", "--config", "tiny"]
    with pytest.raises(ValueError):
        graph.build(card, phase="later")


# ---------------------------------------------------------------------------------------------
# The command line and the manifest
# ---------------------------------------------------------------------------------------------
def test_the_tiny_configuration_runs_end_to_end_on_a_fake_scorer(tmp_path, capsys):
    out = tmp_path / "E2"
    assert run.main(["paths", "--config", "tiny", "--out", str(out)]) == 0
    for key in TINY.readers:
        assert run.main(["collect", "--config", "tiny", "--out", str(out), "--reader", key, "--scorer", "fake"]) == 0
    work = collect.workload(TINY, paths.context(TINY).twin("full").model, paths.build(TINY), TINY.n_patients)
    assert f"{work['beliefs']} beliefs and {work['distributions']} outcome distributions" in capsys.readouterr().out
    assert run.main(["collect", "--config", "tiny", "--out", str(out), "--reader", "m1", "--scorer", "fake"]) == 0
    assert "m1: 0 beliefs and 0 outcome distributions" in capsys.readouterr().out          # every patient was on disk already
    kept = json.loads((out / "readers" / "m1" / "reader.json").read_text())                # and the run's record still says what it took
    assert (kept["beliefs"], kept["distributions"]) == (work["beliefs"], work["distributions"]) and kept["workload"] == work
    assert run.main(["analyze", "--config", "tiny", "--out", str(out)]) == 0
    assert run.main(["rules", "--config", "tiny", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "kill rule: evaluated, killed False, missing []" in printed and "m4v: W0 scale" in printed
    assert run.main(["manifest", "--config", "tiny", "--out", str(out), "--phase", "tiny check"]) == 0
    assert sorted(p.name for p in (out / "analysis").iterdir()) == ["m1.json", "m4.json", "m4v.json"]
    verdicts = json.loads((out / "verdicts.json").read_text())
    assert list(verdicts["readers"]) == ["m1", "m4", "m4v"] and verdicts["kill"]["status"] == "evaluated"
    reader = json.loads((out / "readers" / "m4v" / "reader.json").read_text())
    assert (reader["scoring"], reader["readout"], reader["units"], reader["unread_share"]) == ("fake", "verbalized", 6, 0.0)

    written = json.loads((out / "manifest.json").read_text())
    assert (written["study_id"], written["experiment_id"], written["phase"]) == ("TII-CEE-1", "E2", "tiny check")
    assert written["config"]["name"] == "tiny" and written["command"].endswith("--phase tiny check")
    card = PACKAGE.parent / written["card"]["path"]
    assert written["card"] == {"path": "reports/research-advancement/EXPERIMENT_CARDS/E2.md", "amendments": ["A1", "A2"],
                               "sha256": hashlib.sha256(card.read_bytes()).hexdigest()}
    assert written["layers_from_e1"]["track"] == "stateful" and written["layers_from_e1"]["scale_variant"] == "shrink-only"
    assert [(m["number"], m["model"], m["revision"]) for m in written["panel"]] == [(m.number, m.model_id, m.revision) for m in panel.PANEL]
    assert written["prompts_sha256"] == prompts.digest() and set(written["readers"]) == {"m1", "m4", "m4v"}
    assert set(written["authorization"]) == {"AUTHORIZATION.md", "AUTHORIZATION_ADDENDUM_1.md"}
    assert {"paths.json", "verdicts.json", "analysis/m1.json", "readers/m4v/reader.json"} <= set(written["files"])
    assert written["files"]["verdicts.json"] == hashlib.sha256((out / "verdicts.json").read_bytes()).hexdigest()
    for name in ("tiicee/experiments/e2/rules.py", "tiicee/experiments/e2/prompts.py", "tiicee/lm/hf.py", "tiicee/lm/trie.py",
                 "tiicee/experiments/e1/batch.py", "tiicee/regime_extension.py", "tiicee/cee/core.py"):
        assert written["bound_files"][name] == hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
    assert written["snapshot"]["author"] == "Edwin Salcedo"


def test_the_command_line_resumes_a_killed_collection_and_refuses_another_run_in_its_place(tmp_path, monkeypatch):
    out = tmp_path / "E2"
    collect_m4v = ["collect", "--config", "tiny", "--out", str(out), "--reader", "m4v", "--scorer", "fake"]
    run.main(["paths", "--config", "tiny", "--out", str(out)])
    real = collect.save

    class Killed(BaseException):
        pass

    def save_until_killed(directory, index, arrays):
        if index == 3:
            raise Killed()
        return real(directory, index, arrays)
    with monkeypatch.context() as patch:
        patch.setattr(collect, "save", save_until_killed)
        with pytest.raises(Killed):
            run.main(collect_m4v)
    directory = out / "readers" / "m4v"
    assert len(list((directory / "patients").glob("p*.npz"))) == 3 and not (directory / "reader.json").exists()
    left = json.loads((directory / "checkpoint.json").read_text())
    assert left["identity"]["scoring"] == "fake" and left["identity"]["paths_sha256"] == paths.digest(paths.build(TINY))
    assert left["beliefs"] > 0                                         # the first group's work was saved when it ended
    with monkeypatch.context() as patch:                               # the same files under another wording: another run
        patch.setattr(prompts, "digest", lambda: "0" * 64)
        with pytest.raises(RuntimeError, match="earlier parts"):
            run.main(collect_m4v)
    kept = (directory / "checkpoint.json").read_text()
    (directory / "checkpoint.json").unlink()
    with pytest.raises(RuntimeError, match="cannot be checked"):       # files with nothing that says which run wrote them
        run.main(collect_m4v)
    (directory / "checkpoint.json").write_text(kept)
    assert run.main(collect_m4v) == 0
    found = json.loads((directory / "reader.json").read_text())
    run.main(["paths", "--config", "tiny", "--out", str(tmp_path / "whole")])
    run.main(["collect", "--config", "tiny", "--out", str(tmp_path / "whole"), "--reader", "m4v", "--scorer", "fake"])
    whole = json.loads((tmp_path / "whole" / "readers" / "m4v" / "reader.json").read_text())
    assert found["workload"] == whole["workload"] and found["unread_share"] == whole["unread_share"] == 0.0
    assert whole["beliefs"] == whole["workload"]["beliefs"] and found["beliefs"] > left["beliefs"]     # the second start adds to the first
    resumed, once = (collect.load(path / "readers" / "m4v" / "patients", 6) for path in (out, tmp_path / "whole"))
    assert all(np.array_equal(resumed[f], once[f], equal_nan=True) for f in collect.FIELDS)


def test_outputs_scored_along_other_paths_are_refused_before_they_are_analyzed(tmp_path):
    """reader.json names the paths its patients were scored along. Under another set of paths of the same
    patients, every array would be laid over the wrong trajectory, and nothing else would notice."""
    out = tmp_path / "E2"
    run.main(["paths", "--config", "tiny", "--out", str(out)])
    run.main(["collect", "--config", "tiny", "--out", str(out), "--reader", "m1", "--scorer", "fake"])
    named = out / "readers" / "m1" / "reader.json"
    other = paths.digest(paths.build(config.tiny(random_order="seed")))                    # one order for every patient
    named.write_text(json.dumps({**json.loads(named.read_text()), "paths_sha256": other}))
    with pytest.raises(ValueError, match="other paths"):
        run.main(["analyze", "--config", "tiny", "--out", str(out), "--readers", "m1"])
    with pytest.raises(ValueError, match="other paths"):
        report.analyze(TINY, paths.build(TINY), out / "readers" / "m1")
    assert not (out / "analysis" / "m1.json").exists()


def test_the_command_line_writes_a_graph_and_asks_for_what_it_needs(tmp_path, capsys):
    target = tmp_path / "graph.json"
    assert run.main(["graph", "--phase", "bench", "--write", str(target)]) == 0
    assert json.loads(target.read_text()) == graph.build(config.card(), phase="bench")
    bench_file = tmp_path / "bench.json"
    hours = {"logit": 1.0, "verbalized": 5.0}
    bench_file.write_text(json.dumps({"models": {f"m{n}": {"available": n != 2, "reason": "Gated", "estimate_gpu_hours": hours}
                                                 for n in range(1, 10)}}))
    capsys.readouterr()
    assert run.main(["graph", "--bench", str(bench_file), "--drop", "m9v"]) == 0
    ids = [s["id"] for s in json.loads(capsys.readouterr().out)["stages"]]
    assert "e2-m2" not in ids and "e2-m9v" not in ids and "e2-m9" in ids
    for missing in (["paths"], ["collect", "--out", str(tmp_path)]):
        with pytest.raises(SystemExit):
            run.main(missing)


def test_the_stage_and_the_command_line_give_the_same_record(tmp_path, prepared):
    """One reader read by the stage and by the command line, analyzed by each: the same numbers."""
    files, _ = prepared
    stage_out = publish(read_reader(tmp_path, files, "m4"))
    ctx = context(tmp_path, "e2-analysis", (*ARGS, "--readers", "m4"), {"paths": files["paths"], "reader_m4": stage_out})
    stages.analysis_stage(ctx)
    by_stage = json.loads((ctx.out_dir / "m4.json").read_text())
    out = tmp_path / "E2"
    run.main(["paths", "--config", "tiny", "--out", str(out)])
    # the command line's fake scorer is named "fake/reader"; the stage's stand-in carries the model's name, which its scores depend on
    stored = collect.load(stage_out / "patients", 6)
    for i in range(6):
        collect.save(out / "readers" / "m4" / "patients", i, {f: stored[f][i] for f in collect.FIELDS})
    (out / "readers" / "m4" / "reader.json").write_text((stage_out / "reader.json").read_text())
    run.main(["analyze", "--config", "tiny", "--out", str(out), "--readers", "m4"])
    assert json.loads((out / "analysis" / "m4.json").read_text()) == by_stage


# ---------------------------------------------------------------------------------------------
# The whole graph through the pipeline's own runner
# ---------------------------------------------------------------------------------------------
def test_the_tiny_graph_runs_through_run_stage_with_a_blocked_model_and_a_stopped_reader(tmp_path, monkeypatch):
    pin(monkeypatch)                                                  # the harness's synthetic authorization files
    for name in ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS"):
        monkeypatch.delenv(name, raising=False)
    study = Study(tmp_path)
    cfg = config.tiny(readers=("m1", "m4", "m4v"))
    stub_hub(monkeypatch, refuse={panel.model(4).model_id: Gated})   # model 4 has become gated
    stub_loader(monkeypatch, stages)

    def install(found):
        study.paths.graph.write_text(json.dumps(found))
        return graphs.load(study.paths)

    def run_one(loaded, name):
        manifests.ensure(study.paths, loaded, loaded.by_id[name])    # bound just before the first start, as the watcher does
        return runner.run_stage(study.paths, name)

    first = install(graph.build(cfg, phase="bench"))
    assert [run_one(first, name) for name in ("e2-paths", "e2-fetch", "e2-bench")] == [0, 0, 0]
    bench_report = json.loads((study.paths.stage_out("e2-bench") / "bench.json").read_text())
    assert bench_report["models"]["m4"] == {"available": False, "reason": "Gated", "model": panel.model(4).model_id,
                                            "revision": panel.model(4).revision}
    assert json.loads((study.paths.approved / "e2-bench.json").read_text())["models"]["m1"]["available"]

    second = install(graph.build(cfg, bench_report))                  # the main graph, from the bench's report
    assert [s["id"] for s in second.stages] == ["e2-paths", "e2-fetch", "e2-bench", "e2-m1", "e2-analysis"]
    assert [runner.run_stage(study.paths, name) for name in ("e2-paths", "e2-fetch", "e2-bench")] == [0, 0, 0]   # done stays done

    warned = []
    real = collect.save

    def save_then_warn(directory, index, arrays):
        path = real(directory, index, arrays)
        if not warned:
            warned.append(index)
            os.kill(os.getpid(), signal.SIGUSR1)                      # Slurm's warning, ten minutes before the limit
        return path
    monkeypatch.setattr(collect, "save", save_then_warn)
    assert run_one(second, "e2-m1") == 10                             # checkpointed; continues in a new job
    assert not study.paths.done_marker("e2-m1").exists()
    assert runner.run_stage(study.paths, "e2-m1") == 0
    assert sorted(p.name for p in (study.paths.stage_out("e2-m1") / "patients").iterdir()) == [f"p{i:06d}.npz" for i in range(6)]
    assert run_one(second, "e2-analysis") == 0
    verdicts = json.loads((study.paths.approved / "E2" / "verdicts.json").read_text())
    assert list(verdicts["readers"]) == ["m1"]                                            # the readers the graph was written for
    assert (verdicts["kill"]["missing"], verdicts["kill"]["killed"]) == (["m4"], False)   # the blocked model is named, and m1 decides
    assert export_guard.surface_check(study.paths) == []                                   # nothing the Mac reads breaks the guard
    assert study.paths.done_marker("e2-analysis").exists()
