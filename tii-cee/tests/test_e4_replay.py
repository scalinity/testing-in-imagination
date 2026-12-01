"""Stage e4_replay (tiicee/experiments/e4/replay.py) over stand-ins for the engines, the environment and
upstream's dataset: what is read, what is kept private, the information boundaries of specification
8.4, and resuming from the last completed admission."""
import dataclasses
import json

import pytest

from test_clinical_support import approved, until_done
from test_e4_support import (CLASSES, COSTS, TESTS, UNAVAILABLE, Engine, Sampling, charts, cohort_stage, cue_scores, reader,
                             records_of, split_bytes)
from tiicee.clinical import reference, results, retrieval, sampler
from tiicee.experiments.e4 import cohorts, config, replay
from tiicee.pipeline import export_guard
from tiicee.pipeline.export_guard import Refused
from tiicee.pipeline.stages import StageInterrupted

P = config.policies("P")[0]


def readings(ctx, policy="p"):
    return {path.stem: json.loads(path.read_text()) for path in sorted((ctx.out_dir / "readings" / policy).iterdir())}


@pytest.fixture
def replayed(tmp_path, monkeypatch):
    make_ctx, engines, charts_of, roles = cohort_stage(tmp_path, monkeypatch)
    before = {path: path.read_bytes() for role, path in roles.items() if path.is_file()}
    ctx, processes = until_done(make_ctx, replay.run)
    return ctx, processes, engines, charts_of, roles, before


def test_one_engine_writes_and_another_reads_each_in_its_own_process(replayed):
    ctx, processes, engines, charts_of, roles, _ = replayed
    assert processes == 2
    assert engines.calls == [("p", "nemotron", None), ("p", "nemotron", str(roles["adapter_p"]))]  # model 5 bare, then the policy
    writer, reader_engine = engines.engines
    assert writer.sampled and not writer.scored and reader_engine.scored and not reader_engine.sampled
    assert all(params_seed is not None for _, params_seed in writer.sampled)
    found = readings(ctx)
    assert len(found) == 10 == len(list((ctx.dir / "w4" / "p").iterdir()))
    report = approved(ctx)
    assert report["stage"] == "e4-replay-p" and report["cohort"] == "P" and report["k"] == 32
    assert report["world_models"] == ["w3", "w4"] and report["sampler"] == "nemotron"
    (policy,) = report["policies"]
    assert (policy["policy"], policy["admissions"], policy["probe"]["conforms"]) == ("p", 10, True)
    assert policy["steps"] == sum(len(r["steps"]) for r in found.values()) > 0
    assert policy["sampled"] * 32 == len(writer.sampled) and policy["parsed"] + policy["plain"] == len(writer.sampled)
    assert policy["unread"] == 0 and policy["imagined_results"] == policy["predictives"] * 32
    short = sum(reading is None for r in found.values() for s in r["steps"] for f in s["imagined"].values() for reading in f["w3"])
    assert policy["missing_draws"] == short > 0  # half the invented training charts have no sonography: fewer than 32 to retrieve
    export_guard.check_aggregate(report)
    stored = json.loads((ctx.out_dir / "replay.json").read_text())
    assert stored["tests"] == list(TESTS) and stored["diseases"] == list(CLASSES) and stored["normalized"] == COSTS
    assert stored["manifest_id"] == ctx.manifest["manifest_id"] and stored["usd"]["ct"] == 1300


def test_an_admissions_record_holds_the_readings_the_design_names(replayed):
    ctx, _, _, charts_of, _, _ = replayed
    records = {r.fingerprint: r for r in records_of(charts_of["p"])}
    r1, _, _ = reader()
    seen_fixed = seen_steps = 0
    for fingerprint, found in readings(ctx).items():
        record, provided = records[fingerprint], found["provided"]
        assert (found["label"], found["patient_id"], found["policy"]) == (record.label, record.patient_id, "p")
        assert len(found["readings"]) == len(provided) + 1 == len(found["steps"]) + 1
        real = r1.prompts([record.at(provided[:n]) for n in range(len(provided) + 1)])
        assert found["readings"] == [pytest.approx([cue_scores(p)[d] for d in CLASSES]) for p in real]  # the logged histories, read whole
        for point, step in enumerate(found["steps"]):
            before, after = record.at(provided[:point]), record.at(provided[:point + 1])
            assert step["test"] == provided[point] and step["stratum"] in range(6) and step["budget"] >= 0
            (unavailable, again) = r1.prompts([before.then(step["test"], UNAVAILABLE), after.then(step["test"], record.results[step["test"]])])
            assert step["unavailable"] == pytest.approx([cue_scores(unavailable)[d] for d in CLASSES])
            assert step["reexposed"] == pytest.approx([cue_scores(again)[d] for d in CLASSES])
            assert set(step["imagined"]) == {t for t in TESTS if t not in provided[:point] and record.available(t)}
            assert step["test"] in step["imagined"]  # the logged test is always among the eligible
            for found_test in step["imagined"].values():
                assert set(found_test) == {"fixed", "w3", "w4"} and len(found_test["w3"]) == len(found_test["w4"]) == 32
                assert all(len(reading) == 4 for world in ("w3", "w4") for reading in found_test[world] if reading is not None)
                if found_test["fixed"]:
                    seen_fixed += 1
                    assert found_test["w3"] == found_test["w4"] == [found_test["w3"][0]] * 32  # a point mass, copied
            seen_steps += 1
    assert seen_steps > 5 and seen_fixed > 0  # the smaller metabolic panel after the larger one


def test_no_logged_trajectory_is_written_and_nothing_is_printed(tmp_path, monkeypatch, capfd):
    make_ctx, _, _, roles = cohort_stage(tmp_path, monkeypatch)
    before = {role: path.read_bytes() for role, path in roles.items() if path.is_file()}
    trees = {role: sorted(p.name for p in path.iterdir()) for role, path in roles.items() if path.is_dir()}
    until_done(make_ctx, replay.run)
    assert {role: path.read_bytes() for role, path in roles.items() if path.is_file()} == before
    assert {role: sorted(p.name for p in path.iterdir()) for role, path in roles.items() if path.is_dir()} == trees
    out, err = capfd.readouterr()
    assert out == "" and err == ""  # no prompt, result, generation or identifier reaches a job log


def test_a_private_record_cannot_be_approved(replayed):
    ctx, _, _, _, _, _ = replayed
    record = next(iter(readings(ctx).values()))
    with pytest.raises(Refused):
        export_guard.check_aggregate(record)            # the pipeline's guard: a forbidden key
    with pytest.raises(Refused):
        replay.export.check({"stage": "x", "worst": {k: v for k, v in record.items() if k != "patient_id"}}, set())
    with pytest.raises(Refused, match="admission_identifier"):
        replay.export.check({"stage": "x", "first": record["fingerprint"]}, {record["fingerprint"]})
    text = json.dumps(approved(ctx))
    assert record["fingerprint"] not in text and str(record["patient_id"]) not in text


def test_an_interrupted_replay_resumes_from_the_last_completed_admission(tmp_path, monkeypatch):
    make_ctx, engines, _, _ = cohort_stage(tmp_path / "whole", monkeypatch)
    whole, _ = until_done(make_ctx, replay.run)
    expected, asked = readings(whole), sum(len(e.sampled) for e in engines.engines)

    make_ctx, engines, _, _ = cohort_stage(tmp_path / "parts", monkeypatch)
    completed = []

    def interrupting():
        ctx = make_ctx()
        mark = ctx.mark_done

        def mark_done(item, result=None):
            mark(item, result)
            completed.append(item)
            if len(completed) % 3 == 0:  # Slurm's warning arrives after every third admission of a phase
                ctx.stop = True

        ctx.mark_done = mark_done
        return ctx

    parts, processes = until_done(interrupting, replay.run, limit=20)
    assert processes > 4 and readings(parts) == expected  # the same replay, admission for admission
    assert len(completed) == len(set(completed)) == 20  # ten admissions, two phases, none twice
    assert sum(len(e.sampled) for e in engines.engines) == asked  # every draw was sampled once
    assert sorted(p.name for p in (parts.out_dir / "readings" / "p").iterdir()) == sorted(f"{f}.json" for f in expected)


def test_a_stage_stopped_mid_phase_leaves_with_the_continue_code(tmp_path, monkeypatch):
    make_ctx, engines, _, _ = cohort_stage(tmp_path, monkeypatch)
    ctx = make_ctx()
    ctx.stop = True  # the warning arrived before the first admission
    with pytest.raises(StageInterrupted):
        replay.run(ctx)
    assert ctx.results() == {} and not (ctx.out_dir / "replay.json").exists()


def test_several_policies_take_turns_and_one_can_be_replayed_alone(tmp_path, monkeypatch):
    make_ctx, engines, _, roles = cohort_stage(tmp_path / "b", monkeypatch, cohort="B", sizes=4)
    ctx, processes = until_done(make_ctx, replay.run)
    assert processes == 6
    assert [(name, backbone, adapter is None) for name, backbone, adapter in engines.calls] == [
        (name, backbone, bare) for name in ("b269", "b270", "b271") for backbone, bare in (("nemotron", True), ("granite", False))]
    assert [p["policy"] for p in approved(ctx)["policies"]] == ["b269", "b270", "b271"]
    assert all(len(readings(ctx, name)) == 4 for name in ("b269", "b270", "b271"))

    make_ctx, engines, _, _ = cohort_stage(tmp_path / "x", monkeypatch, cohort="X", sizes=4, stage_id="e4-replay-f2",
                                           args=["--cohort", "X", "--policy", "f2"])
    ctx, processes = until_done(make_ctx, replay.run)
    assert processes == 2 and [call[0] for call in engines.calls] == ["f2", "f2"]
    assert [p["policy"] for p in approved(ctx)["policies"]] == ["f2"] and approved(ctx)["policies"][0]["fold"] == 2
    with pytest.raises(SystemExit):
        replay.options_of(["--cohort", "P", "--policy", "f2"])


def test_with_f1_blocked_the_sampler_replaces_retrieval_everywhere(tmp_path, monkeypatch):
    make_ctx, _, _, _ = cohort_stage(tmp_path, monkeypatch, data_use="F1 is BLOCKED.\n\nF2 PASSES.\n")
    monkeypatch.setattr(retrieval.Index, "load", lambda directory: pytest.fail("the retrieval index was opened"))
    ctx, _ = until_done(make_ctx, replay.run)
    assert approved(ctx)["world_models"] == ["w4"]
    assert all(set(found) == {"fixed", "w4"} for r in readings(ctx).values() for s in r["steps"] for found in s["imagined"].values())


@pytest.mark.parametrize("break_it, error, message", [
    (lambda roles, monkeypatch: monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG"), RuntimeError, "job environment"),
    (lambda roles, monkeypatch: roles["data_use_check"].write_text("F1 PASSES.\n"), RuntimeError, "BLOCKED"),
    (lambda roles, monkeypatch: roles["probe_report_p"].write_text(json.dumps(
        {**json.loads(roles["probe_report_p"].read_text()), "outcome": "investigate"})), RuntimeError, "does not conform"),
    (lambda roles, monkeypatch: (roles["fit_p"] / "test.csv").write_text("x"), ValueError, "test split is never opened"),
])
def test_a_stage_that_may_not_run_reads_nothing(tmp_path, monkeypatch, break_it, error, message):
    make_ctx, engines, _, roles = cohort_stage(tmp_path, monkeypatch)
    break_it(roles, monkeypatch)
    with pytest.raises(error, match=message):
        replay.run(make_ctx())
    assert engines.calls == []


def test_an_index_that_holds_an_evaluated_admission_stops_the_replay_before_any_engine(tmp_path, monkeypatch):
    make_ctx, engines, charts_of, roles = cohort_stage(tmp_path, monkeypatch)
    leaked = records_of(charts(48, first_id=1000)) + records_of(charts_of["p"])[-1:]
    retrieval.Index.build(leaked, TESTS).save(roles["fit_p"])  # built without naming the evaluated admissions
    with pytest.raises(ValueError, match="holds an evaluated admission"):
        replay.run(make_ctx())
    assert engines.calls == []  # not even the sampler's: its GPU-hours would have been spent for nothing
    ctx = make_ctx()
    with pytest.raises(ValueError, match="holds an evaluated admission"):  # the bench reads through this, and is refused as well
        replay.read(ctx, P, cohorts.trajectories(ctx, P)[0], ("w3", "w4"))
    assert engines.calls == []


def test_draws_that_are_not_the_ones_the_sampler_logged_are_not_read(tmp_path, monkeypatch):
    make_ctx, engines, _, _ = cohort_stage(tmp_path, monkeypatch)
    ctx = make_ctx()
    with pytest.raises(StageInterrupted):
        replay.run(ctx)  # the sampler's phase
    third = cohorts.trajectories(ctx, P)[0][2].fingerprint
    path = ctx.dir / "w4" / "p" / f"{third}.json"
    path.write_text(path.read_text() + " ")  # still the same JSON, no longer the bytes whose digest the item log holds
    with pytest.raises(RuntimeError, match="not the ones the sampler logged"):
        replay.run(make_ctx())
    assert sum(item.startswith("r1:") for item in make_ctx().results()) == 2  # the two admissions before it, and none after


def test_an_unrevealed_result_or_the_diagnosis_cannot_change_a_reading(tmp_path, monkeypatch):
    """Metamorphic (specification 8.4), with the artifacts and the draws' seeds fixed: only the label field moves."""
    monkeypatch.setattr(reference, "DIM", 64)
    monkeypatch.setattr(reference, "MAX_ITER", 40)
    training, evaluated = records_of(charts(48, first_id=1000)), charts(10, first_id=50000, seed=3)
    index, fitted = retrieval.Index.build(training, TESTS), reference.fit(training, TESTS, CLASSES, 7, n_boot=50)
    panels = results.Panels({p: tuple(i) for p, i in __import__("test_e4_support").TEST_IDS.items()}, dict(__import__("test_e4_support").ID_TO_NAME))
    from test_e4_support import rollout
    roles = rollout(tmp_path / "p", evaluated, P)
    logged = {entry["fingerprint"]: entry for entry in map(json.loads, roles["steps_p"].read_text().splitlines())}
    rows = {row["patient_id"]: row for row in map(json.loads, roles["v0_rows_p"].read_text().splitlines())}
    compared = 0
    for record in records_of(evaluated):
        row = rows[record.patient_id]
        trajectory = cohorts.Logged(record.fingerprint, record.patient_id, record.label, logged[record.fingerprint]["steps"], row, row)
        hidden = [t for t in TESTS if t.lower() not in row["requested_tests"] and record.available(t) and t not in panels.ids]
        if not hidden or not row["provided_tests"]:
            continue
        changed = dataclasses.replace(record, label=CLASSES[(CLASSES.index(record.label) + 1) % 4],
                                      results={**record.results, hidden[0]: "A different unrevealed result.\n"})
        found = []
        for version in (record, changed):
            r1, engine, _ = reader()
            w4 = sampler.W4(engine, Sampling(temperature=0.0), "fixed system message", panels, 4352, 3)
            provided = replay.provided_of(trajectory, TESTS)
            draws = {}
            for point in range(len(provided)):
                before = version.at(provided[:point])
                for test in replay.candidates(version, before, TESTS):
                    if not results.fixed(panels, before, test):
                        draws[(point, test)] = w4.draw([(version.fingerprint, before, test)], 8)[0]["texts"]
            found.append(replay.read_admission(r1, version, trajectory, TESTS, panels, index, fitted, draws, 8))
        assert found[0]["label"] != found[1]["label"]
        assert {k: v for k, v in found[0].items() if k != "label"} == {k: v for k, v in found[1].items() if k != "label"}
        compared += 1
    assert compared >= 3


def test_every_retrieval_names_the_evaluated_admission_to_leave_out(tmp_path, monkeypatch):
    make_ctx, _, charts_of, _ = cohort_stage(tmp_path, monkeypatch)
    asked = []
    outcomes = retrieval.Index.outcomes
    monkeypatch.setattr(retrieval.Index, "outcomes", lambda self, history, test, k, panels, exclude=None:
                        asked.append((history.summary, exclude)) or outcomes(self, history, test, k, panels, exclude=exclude))
    until_done(make_ctx, replay.run)
    summaries = {r.summary: r.fingerprint for r in records_of(charts_of["p"])}
    assert asked and all(exclude == summaries[summary] for summary, exclude in asked)


@pytest.mark.parametrize("field, message", [("prompt", "prompts do not reproduce"), ("prompt_ids_sha256", "token ids do not reproduce")])
def test_a_logged_hypothesis_prompt_the_reader_does_not_rebuild_stops_the_reading(tmp_path, monkeypatch, field, message):
    """With nothing substituted the reader's prompt must be the logged one byte for byte, ids included (launch check 7.4a)."""
    make_ctx, _, _, roles = cohort_stage(tmp_path, monkeypatch)
    entries = [json.loads(line) for line in roles["steps_p"].read_text().splitlines()]
    step = next(s for s in entries[4]["steps"] if s["role"] == "hypothesis")
    step[field] = step[field] + " " if field == "prompt" else "0" * 64
    roles["steps_p"].write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries))
    with pytest.raises(StageInterrupted):
        replay.run(make_ctx())  # the sampler does not read prompts
    with pytest.raises(RuntimeError, match=message):
        replay.run(make_ctx())
    ctx = make_ctx()
    assert sum(item.startswith("r1:") for item in ctx.results()) == 4  # the four admissions before it, and none after
    assert not (ctx.out_dir / "replay.json").exists()
