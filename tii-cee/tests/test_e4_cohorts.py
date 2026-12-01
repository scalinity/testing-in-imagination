"""What an E4 stage requires of a policy before any use (tiicee/experiments/e4/cohorts.py)."""
import json

import pytest

from test_clinical_support import context
from test_e4_support import charts, rollout, study_roles, write_lines
from tiicee.clinical import probe
from tiicee.experiments.e4 import cohorts, config

P = config.policies("P")[0]


def test_the_thirteen_policies_make_the_four_cohorts():
    assert [len(config.policies(c)) for c in config.COHORTS] == [1, 4, 5, 3] and len(config.POLICIES) == 13
    assert [p.backbone for p in config.policies("B")] == ["granite"] * 3 and {p.backbone for p in config.POLICIES[:10]} == {"nemotron"}
    assert [(p.name, p.fold, p.seed) for p in config.policies("X")] == [(f"f{k}", k, 269) for k in range(5)]
    assert [p.seed for p in config.policies("S")] == [270, 271, 272, 273] and P.role("steps") == "steps_p"
    assert len({p.name for p in config.POLICIES}) == 13
    assert config.code("Complete Blood Count") == "complete_blood_count"


@pytest.fixture
def stage(tmp_path):
    roles = {**rollout(tmp_path / "p", charts(14), P), **study_roles(tmp_path / "study")}
    return context(tmp_path, "e4-replay-p", ["--cohort", "P"], roles), roles


def test_a_conforming_policys_trajectories_come_back_in_the_splits_order(stage):
    ctx, _ = stage
    logged, found = cohorts.trajectories(ctx, P)
    assert [t.patient_id for t in logged] == list(range(1000, 1014)) and len({t.fingerprint for t in logged}) == 14
    assert found["conforms"] and found["rate"] == 1.0 and found["report_under_a1"]
    assert all(t.row["patient_id"] == t.v1["patient_id"] == t.patient_id and t.steps[0]["role"] == "hypothesis" for t in logged)
    assert any(t.row["prediction"] is None and t.v1["prediction"] is not None for t in logged)  # V1 is the fallback
    cohorts.no_test_split(ctx)


def rewrite(path, change):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    write_lines(path, change(values))


@pytest.mark.parametrize("role, change, message", [
    ("steps_p", lambda v: v[:-1], "prompt log"),
    ("steps_p", lambda v: v + v[:1], "prompt log"),
    ("v0_rows_p", lambda v: v[1:], "rows"),
    ("v1_rows_p", lambda v: v + v[:1], "rows"),
    ("v1_rows_p", lambda v: [{**v[0], "prediction": "pancreatitis" if v[0]["prediction"] != "pancreatitis" else "appendicitis"}] + v[1:], "V1 changed"),
    ("v1_rows_p", lambda v: [{**v[0], "provided_tests": v[0]["provided_tests"] + ["ct"]}] + v[1:], "V1 changed"),  # not V0's evidence
    ("v1_rows_p", lambda v: [{**v[0], "label": "pancreatitis" if v[0]["label"] != "pancreatitis" else "appendicitis"}] + v[1:], "V1 changed"),
    ("probe_scores_p", lambda v: v[:-1], "not this rollout's"),
    ("probe_scores_p", lambda v: [{**v[0], "index": 99}] + v[1:], "not this rollout's"),
])
def test_outputs_that_do_not_cover_the_split_once_are_refused(stage, role, change, message):
    ctx, roles = stage
    rewrite(roles[role], change)
    with pytest.raises(ValueError, match=message):
        cohorts.trajectories(ctx, P)


def test_a_rollout_of_another_split_adapter_seed_or_backbone_is_refused(stage, tmp_path):
    ctx, roles = stage
    (roles["adapter_p"] / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="not the ones its rollout recorded"):
        cohorts.trajectories(ctx, P)
    other = context(tmp_path / "other", "e4-replay-s", [], {**rollout(tmp_path / "s", charts(8), P), **study_roles(tmp_path / "study2")})
    with pytest.raises(ValueError, match="not the ones its rollout recorded"):
        cohorts.trajectories(other, config.Policy("p", "P", "nemotron", 270))  # the rollout recorded seed 269
    with pytest.raises(ValueError, match="not the ones its rollout recorded"):
        cohorts.trajectories(other, config.Policy("p", "P", "granite", 269))


def report_of(roles):
    return json.loads(roles["probe_report_p"].read_text())


def test_a_probe_that_does_not_conform_is_not_used(stage):
    ctx, roles = stage
    roles["probe_report_p"].write_text(json.dumps({**report_of(roles), "outcome": "investigate"}))
    with pytest.raises(RuntimeError, match="does not conform"):
        cohorts.trajectories(ctx, P)


@pytest.mark.parametrize("fields", [("admissions", "v0_identical"), ("steps", "replayed", "rebuilt_identical", "token_digests_identical")])
def test_a_conforming_report_of_another_rollouts_size_is_refused(stage, fields):
    """A report that agrees with itself, and with the scores' counts, but counts other admissions or steps than this rollout's."""
    ctx, roles = stage
    report = report_of(roles)
    roles["probe_report_p"].write_text(json.dumps({**report, **{field: report[field] + 2 for field in fields}}))
    with pytest.raises(ValueError, match="not this rollout's"):
        cohorts.trajectories(ctx, P)


def test_conformance_is_recounted_under_amendment_a1():
    scores = [{"stored": "appendicitis", "logprobs": {"appendicitis": -1.0, "pancreatitis": -1.0 + gap}} for gap in [0.0] * 197 + [0.0005, 0.002, 0.2]]
    scores.append({"stored": None, "logprobs": {"appendicitis": -1.0, "pancreatitis": -0.5}})  # not aligned
    report = {"steps": 600, "replayed": 600, "rebuilt_identical": 597, "confidence_other_pair": 3, "token_digests_identical": 600,
              "admissions": 240, "v0_identical": 240, "admissions_with_unused_steps": 0, "hypothesis_steps": 201, "aligned": 200,
              "matched": 197, "outcome": "investigate"}  # written before A1: no tolerance, counted with exact equality
    found = cohorts.conformance(report, scores)
    assert (found["aligned"], found["matched"], found["rate"]) == (200, 198, 0.99)  # 0.0005 nats is within the tolerance
    assert found["conforms"] and not found["report_under_a1"] and probe.TOLERANCE == 1e-3
    under = {**report, "tolerance_nats": 0.001, "matched": 198}
    assert not cohorts.conformance(under, scores)["conforms"]  # a report written under A1 must itself say conforms
    assert cohorts.conformance({**under, "outcome": "conforms"}, scores)["conforms"]
    assert not cohorts.conformance({**under, "outcome": "conforms", "matched": 199}, scores)["conforms"]  # disagrees with the recount
    assert not cohorts.conformance(report, scores[:-3] + scores[-1:])["conforms"]  # the scores are not the report's
    for broken in ({"replayed": 599}, {"token_digests_identical": 599}, {"v0_identical": 239}, {"admissions_with_unused_steps": 1},
                   {"rebuilt_identical": 596}):
        assert not cohorts.conformance({**report, **broken}, scores)["conforms"], broken
    worse = scores[:196] + [dict(scores[198])] * 4 + scores[-1:]  # 196 of 200
    assert cohorts.conformance(report, worse)["rate"] == 0.98 and not cohorts.conformance(report, worse)["conforms"]


def test_the_data_use_check_and_e1s_verdicts_are_read_from_what_is_bound(stage):
    ctx, roles = stage
    assert cohorts.study(ctx) == {"f1": True, "world_models": ("w3", "w4"), "track": "stateful", "variant": "shrink-only",
                                  "g2b": True, "g2c": False}
    roles["data_use_check"].write_text("F1 is BLOCKED: one answer cannot be read.\n\nF2 PASSES. Every answer is read.\n")
    assert cohorts.study(ctx)["world_models"] == ("w4",)  # W4 replaces W3 everywhere
    roles["data_use_check"].write_text("F1 PASSES. x\n\nNot yet: F2 PASSES. is not written at a line's start\n")
    with pytest.raises(RuntimeError, match="BLOCKED"):
        cohorts.study(ctx)
    roles["data_use_check"].write_text("F1 PASSES.\nF2 PASSES.\n")
    roles["e1_verdicts"].write_text(json.dumps({**json.loads(roles["e1_verdicts"].read_text()), "track_selection": {"verdict": "stateless"}}))
    with pytest.raises(ValueError, match="stateful track"):
        cohorts.study(ctx)
    assert cohorts.flows((cohorts.Path(__file__).parents[2] / "reports/research-advancement/DATA_USE_CHECK.md").read_text()) == \
        {"F1": True, "F2": True}  # the committed check, as this session found it


def test_a_role_that_is_the_test_split_or_holds_it_is_refused(tmp_path):
    roles = {**rollout(tmp_path / "p", charts(6), P), **study_roles(tmp_path / "study")}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.csv").write_text("Patient ID,Label\n")
    for role, path in (("split_p", tmp_path / "data" / "test.csv"), ("fit_p", tmp_path / "data"), ("anything", tmp_path / "data" / "test.csv")):
        ctx = context(tmp_path / role, "e4-replay-p", [], {**roles, role: path})
        with pytest.raises(ValueError, match="test split is never opened"):
            cohorts.no_test_split(ctx)
    held = context(tmp_path / "held", "e4-replay-p", [], {**roles, "split_p": tmp_path / "data" / "test.csv"})
    with pytest.raises(ValueError, match="test split is never opened"):
        cohorts.trajectories(held, P)
