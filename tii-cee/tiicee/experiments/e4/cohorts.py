"""What an E4 stage requires before any use of a policy, and the policy's logged trajectories.

Cohorts (EXPERIMENT_CARDS/E4.md) and where each policy's unguarded trajectories were written
(tiicee/clinical/graph_training_m6.json; every stage below is COMPLETED):
  P  the existing primary policy       p-rollout-val            probe p-probe
  S  E8's four seed policies           e8-rollout-s270..s273    probes e8-probe-s270..s273
  X  E10's five fold policies, each on its own held-out fold, never trained on or monitored
                                       e10-rollout-f0..f4       probes e10-probe-f0..f4
  B  E9's three Granite policies       e9-rollout-s269..s271    probes e9-probe-s269..s271
A stage binds, per policy, the roles of config.POLICY_ROLES; nothing is found by listing a directory.

Required of a policy, each a refusal to run when it fails:
  - no bound path is the test split or holds a file of its name (`no_test_split`);
  - the prompt log, the V0 rows and the V1 rows each cover exactly the split's admissions, once;
  - the rollout's own record names this split, adapter, seed and backbone;
  - the policy's reader probe conforms under D-PROBE amendment A1 (`conformance`), recomputed from
    the probe's approved report and its private per-step scores, which must be this rollout's: the
    report counts this split's admissions and this prompt log's steps;
  - the V1 rows are the V0 rows with only a missing answer filled: the same label and the same
    provided tests, so V1 is compared on identical evidence.

Study-level inputs (`study`): DATA_USE_CHECK.md must record flow F2 as passing or E4 is BLOCKED
(specification 20.4), and W3 is used only if it records F1 as passing; E1's verdicts give the
track (E1-B), the scale variant (E1-D) and whether gates G2b and G2c were met.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tiicee.clinical import admissions, bound, probe, sha256
from tiicee.clinical.backbone import BACKBONES
from tiicee.pipeline.util import tree_digest

TEST_SPLIT = "test.csv"


@dataclass(frozen=True)
class Logged:
    """One admission of a policy's unguarded rollout."""

    fingerprint: str
    patient_id: int
    label: str
    steps: list  # the prompt log: every generation of every role, in order
    row: dict    # tim's V0 row
    v1: dict     # the same row under tim's hypothesis fallback


def no_test_split(ctx) -> None:
    """Refuse a manifest in which any role is the test split or a directory holding a file of its name."""
    for role in ctx.manifest["bound"]:
        path = Path(bound(ctx, role))
        if path.name == TEST_SPLIT or (path.is_dir() and next(path.rglob(TEST_SPLIT), None) is not None):
            raise ValueError("the test split is never opened in E4")


def flows(text) -> dict:
    """Which of the two new data flows DATA_USE_CHECK.md records as passing."""
    return {flow: re.search(rf"^{flow} PASSES\.", text, re.MULTILINE) is not None for flow in ("F1", "F2")}


def study(ctx) -> dict:
    """The study-level decisions an E4 stage acts on, read from what its manifest binds."""
    passing = flows(bound(ctx, "data_use_check").read_text())
    if not passing["F2"]:
        raise RuntimeError("data flow F2 has not passed: E4 is BLOCKED (specification 20.4)")
    verdicts = json.loads(bound(ctx, "e1_verdicts").read_text())
    track = verdicts["track_selection"]["verdict"]
    if track != "stateful":
        raise ValueError("E4 implements the stateful track that E1-B selected, and no other")
    return {"f1": passing["F1"], "world_models": ("w3", "w4") if passing["F1"] else ("w4",), "track": track,
            "variant": verdicts["variant_selection"]["verdict"],
            "g2b": verdicts["repair_present"]["verdict"] is True, "g2c": verdicts["usable_outside"]["verdict"] is True}


def conformance(report, scores) -> dict:
    """A policy's probe outcome under D-PROBE amendment A1, from the probe's own outputs: the
    approved report's replay counts and the private per-step scores. A report written under A1
    must itself say "conforms" and agree with the recount; an earlier report (P's, which reads
    "investigate" under the rule as first written) is decided by the recount alone."""
    aligned = [s for s in scores if s["stored"] is not None]
    matched = sum(probe.matches(s) for s in aligned)
    rate = matched / len(aligned) if aligned else None
    reproduced = (report["replayed"] == report["steps"] == report["token_digests_identical"]
                  == report["rebuilt_identical"] + report["confidence_other_pair"]
                  and report["v0_identical"] == report["admissions"] and report["admissions_with_unused_steps"] == 0)
    agrees = len(scores) == report["hypothesis_steps"] and len(aligned) == report["aligned"]
    under_a1 = report.get("tolerance_nats") == probe.TOLERANCE
    if under_a1:
        agrees = agrees and matched == report["matched"] and report["outcome"] == "conforms"
    return {"conforms": bool(reproduced and agrees and rate is not None and rate >= probe.RATE),
            "aligned": len(aligned), "matched": matched, "rate": rate, "report_under_a1": under_a1}


def _lines(path) -> list:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def trajectories(ctx, policy):
    """(the policy's logged trajectories in the split's order, its probe conformance), after every
    requirement of the module docstring holds."""
    def role(name):
        return bound(ctx, policy.role(name))

    split = Path(role("split"))
    if split.name == TEST_SPLIT:
        raise ValueError("the test split is never opened in E4")
    data = split.read_bytes()
    members = admissions.read(data).admissions
    admissions.require_unique(members)
    entries, rows, v1 = _lines(role("steps")), _lines(role("v0_rows")), _lines(role("v1_rows"))
    prints = [entry["fingerprint"] for entry in entries]
    if len(set(prints)) != len(prints) or set(prints) != {a.fingerprint for a in members}:
        raise ValueError("the prompt log does not cover exactly the split's admissions, once each")
    for found in (rows, v1):
        if sorted(r["patient_id"] for r in found) != sorted(a.patient_id for a in members):
            raise ValueError("the rollout's rows do not cover exactly the split's admissions, once each")
    record = json.loads((Path(role("steps")).parent / "rollout.json").read_text())
    if (record["split_sha256"], record["adapter_sha256"], record["seed"], record["backbone"]) != \
            (sha256(data), tree_digest(role("adapter"))[0], policy.seed, BACKBONES[policy.backbone].model):
        raise ValueError("the policy's inputs are not the ones its rollout recorded")

    report, scores = json.loads(Path(role("probe_report")).read_text()), _lines(role("probe_scores"))
    hypothesis_steps = {(entry["patient_id"], step["index"]) for entry in entries for step in entry["steps"]
                        if step["role"] == "hypothesis"}
    if (report.get("seed"), report.get("backbone")) != (policy.seed, policy.backbone) or \
            (report.get("admissions"), report.get("steps")) != (len(members), sum(len(entry["steps"]) for entry in entries)) or \
            len(scores) != len(hypothesis_steps) or {(s["patient_id"], s["index"]) for s in scores} != hypothesis_steps:
        raise ValueError("the probe's outputs are not this rollout's")
    found = conformance(report, scores)
    if not found["conforms"]:
        raise RuntimeError("the policy's reader probe does not conform: it is not used (specification 10.1)")

    steps_of = {entry["fingerprint"]: entry["steps"] for entry in entries}
    row_of, v1_of = ({r["patient_id"]: r for r in found_rows} for found_rows in (rows, v1))
    logged = []
    for a in members:
        row, fallback = row_of[a.patient_id], v1_of[a.patient_id]
        if row["label"] != a.label or fallback["label"] != a.label or fallback["provided_tests"] != row["provided_tests"] \
                or (row["prediction"] is not None and fallback["prediction"] != row["prediction"]):
            raise ValueError("a rollout row does not belong to its admission, or V1 changed the evidence or an answer V0 gave")
        logged.append(Logged(a.fingerprint, a.patient_id, a.label, steps_of[a.fingerprint], row, fallback))
    return logged, found
