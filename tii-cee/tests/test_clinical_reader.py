"""R1, the trained policy as reader (tiicee/clinical/reader.py): prompts through the environment's own
builder, readings through the conformance probe's scoring, and what is refused."""
import json

import pytest

from test_clinical_rollout import adapter, baseline, rollout_stage  # noqa: F401  (fixtures)
from test_clinical_support import cpu_stack, fake_evaluate, rollout_environment
from test_e4_support import CLASSES, HYPOTHESIS_TEMPLATE, UNAVAILABLE, charts, cue_scores, digest, reader, records_of
from tiicee.clinical import results, rollout


def logged(engine, prompts, special=False):
    return [{"role": "hypothesis", "prompt": p, "prompt_ids_sha256": digest(engine.tokenizer.encode(p, special))} for p in prompts]


def test_a_prompt_is_the_environments_own_over_what_the_history_shows():
    r1, engine, environment = reader()
    record = records_of(charts(4))[2]
    history = record.at(["CT", "Complete Blood Count"])
    (prompt,) = r1.prompts([history])
    shown = (f"Patient History: {record.summary}\n\nCT: {record.results['CT']}\n\n"
             f"Complete Blood Count: {record.results['Complete Blood Count']}")
    assert prompt == ("<system>fixed system message</system><user>" + HYPOTHESIS_TEMPLATE.format(provided_test_results=shown)
                      + "</user><assistant>")
    assert engine.calls == 0 and environment.ha_prompt_ids == []  # nothing generated, nothing kept for training
    assert r1.prompts([]) == [] and len(r1.prompts([history, record.at([])])) == 2


def test_substituted_results_take_their_place_and_nothing_else_changes():
    r1, _, _ = reader()
    record = records_of(charts(4))[2]
    before = record.at(["CT"])
    real, imagined, unavailable, again = r1.prompts([
        before.then("Ultrasound", record.results["Ultrasound"]), before.then("Ultrasound", "An imagined result.\n"),
        before.then("Ultrasound", UNAVAILABLE), before.then("CT", record.results["CT"])])
    assert imagined == real.replace(record.results["Ultrasound"], "An imagined result.\n")
    assert unavailable.endswith(f"Ultrasound: {UNAVAILABLE}</user><assistant>")
    assert again.count(f"CT: {record.results['CT']}") == 2  # an exact re-exposure shows the same result twice
    assert before.provided == (("CT", record.results["CT"]),)  # the history itself is never written to
    with pytest.raises(ValueError, match="two different results"):
        r1.prompts([before.then("CT", "another report")])


def test_a_reading_is_the_probes_sum_for_each_diagnosis_and_is_made_once():
    r1, engine, _ = reader()
    record = records_of(charts(6))[1]
    prompts = r1.prompts([record.at([]), record.at(["CT"]), record.at([])])
    r1.conforms(logged(engine, prompts[:2]), prompts)
    found = r1.scores(prompts)
    assert found[0] == found[2] == pytest.approx([cue_scores(prompts[0])[d] for d in CLASSES])
    assert found[1] == pytest.approx([cue_scores(prompts[1])[d] for d in CLASSES]) and found[1] != found[0]
    assert sorted(set(engine.scored)) == sorted(set(prompts)) and len(engine.scored) == 8  # two prompts, four continuations each
    r1.scores(prompts)
    assert len(engine.scored) == 8  # kept
    r1.forget()
    r1.scores(prompts[:1])
    assert len(engine.scored) == 12


@pytest.mark.parametrize("special", [False, True])
def test_the_encoding_is_read_from_logged_prompts_and_must_keep_holding(special):
    r1, engine, _ = reader()
    record = records_of(charts(3))[0]
    prompts = r1.prompts([record.at([]), record.at(["Physical Examination"])])
    with pytest.raises(RuntimeError, match="settled on logged prompts"):
        r1.scores(prompts)
    r1.conforms(logged(engine, prompts, special), prompts)
    assert r1.special is special
    r1.scores(prompts)
    assert (r1._ids(prompts[0])[0] == 0) is special  # the stand-in's special token leads the ids that are scored
    with pytest.raises(RuntimeError, match="token ids"):  # a later admission logged under the other encoding
        r1.conforms(logged(engine, prompts, not special), prompts)


def test_a_logged_prompt_the_builder_does_not_rebuild_is_an_error():
    r1, engine, _ = reader()
    record = records_of(charts(3))[0]
    prompts = r1.prompts([record.at([]), record.at(["Physical Examination"])])
    with pytest.raises(RuntimeError, match="do not reproduce"):
        r1.conforms(logged(engine, [prompts[0], prompts[1] + " "]), prompts)
    with pytest.raises(RuntimeError, match="do not reproduce"):
        r1.conforms(logged(engine, [prompts[1]]), prompts)  # the first logged step is the empty history's
    with pytest.raises(RuntimeError, match="do not reproduce"):
        r1.conforms([{"role": "decision", "prompt": "x", "prompt_ids_sha256": "y"}], prompts)


def test_a_prompt_that_would_not_fit_is_not_scored():
    r1, engine, _ = reader(limit=40)
    record = records_of(charts(3))[0]
    short, long = r1.prompts([record.at([]), record.at(["CT", "Physical Examination", "Ultrasound"])])
    r1.special = False
    r1.limit = len(engine.tokenizer.encode(short, False)) + 3  # the prompt, the longest continuation, one generated token
    assert r1.scores([short, long]) == [pytest.approx([cue_scores(short)[d] for d in CLASSES]), None]
    assert set(engine.scored) == {short}  # the long prompt was never sent


# ---- the real upstream environment, the replication's templates and tim's scripted rollout


@cpu_stack
def test_every_logged_hypothesis_prompt_of_a_cpu_rollout_is_rebuilt_byte_for_byte(tmp_path, baseline, adapter, monkeypatch):  # noqa: F811
    from replication import gpu, shim
    from replication.config import compose
    from src.dataset.mimic_cdm_dataset import MIMICCDMDataset
    from tim import fixture
    from tiicee.clinical.reader import R1
    rollout_environment(monkeypatch)
    monkeypatch.setattr(gpu, "evaluate", fake_evaluate(fixture.ScriptedPolicy()))
    ctx = rollout_stage(tmp_path / "rollout", baseline, adapter)
    rollout.run(ctx)
    cfg = compose("primary", baseline, None, 269)
    d = cfg.dataset
    dataset = MIMICCDMDataset(data_file=str(baseline / "val.csv"), lab_test_mapping_file=str(baseline / "lab_test_mapping.csv"),
                              lab_tests=list(d.lab_tests), imaging_tests=list(d.imaging_tests), other_tests=list(d.other_tests))
    records = {r.fingerprint: r for r in results.records((baseline / "val.csv").read_bytes(), dataset)}
    original = {test.lower(): test for test in dataset.all_tests}
    policy = fixture.ScriptedPolicy()
    r1 = R1(policy, shim.prepare_environment(cfg), shim._environment_module().Trajectory,
            [x.lower() for x in d.disease_list], None, 4352)
    rows = {row["patient_id"]: row for row in map(json.loads, (ctx.out_dir / "rows.jsonl").read_text().splitlines())}
    rebuilt_steps = 0
    for entry in map(json.loads, (ctx.out_dir / "steps.jsonl").read_text().splitlines()):
        record = records[entry["fingerprint"]]
        provided = [original[name] for name in rows[entry["patient_id"]]["provided_tests"]]
        prompts = r1.prompts([record.at(provided[:n]) for n in range(len(provided) + 1)])
        r1.conforms(entry["steps"], prompts)  # raises on any logged hypothesis prompt or digest not reproduced
        rebuilt_steps += sum(step["role"] == "hypothesis" for step in entry["steps"])
    assert rebuilt_steps > len(records) and r1.special is not None
    assert any(len(row["provided_tests"]) >= 2 for row in rows.values())  # histories with several results were rebuilt
