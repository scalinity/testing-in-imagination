"""E4's graph (tiicee/experiments/e4/graph_e4.json), checked against the pipeline's loader, against what
each E4 stage reads, and against the training graph whose completed stages wrote its inputs."""
import importlib
import json
from pathlib import Path

import pytest

from tiicee.clinical import ROOT, backbone
from tiicee.experiments.e4 import bench, config, replay
from tiicee.pipeline import graph as graphs
from tiicee.pipeline import stages as registry
from tiicee.pipeline.paths import Paths

E4 = ROOT / "tii-cee" / "tiicee" / "experiments" / "e4" / "graph_e4.json"
TRAINING = ROOT / "tii-cee" / "tiicee" / "clinical" / "graph_training_m6.json"
STAGES = "$TII/private/stages/"
MODULES = ["tiicee.experiments.e4.fit", "tiicee.experiments.e4.replay", "tiicee.experiments.e4.bench", "tiicee.experiments.e4.analysis"]


def load(path):
    return graphs.Graph(json.loads(path.read_text()), graphs.load_allowances(Paths(code=ROOT)))


@pytest.fixture(scope="module")
def graph():
    return load(E4)


@pytest.fixture(scope="module")
def training():
    return load(TRAINING)


def test_the_graph_loads_and_names_only_e4s_stages_and_modules(graph):
    assert (graph.study, graph.milestone) == ("TII-CEE-1", "M3") and graph.gates == []
    assert [s["id"] for s in graph.stages] == ["e4-fit-val", *(f"e4-fit-f{k}" for k in range(5)), "e4-bench",
                                               *(f"e4-replay-{p.name}" for p in config.POLICIES), "e4-analysis"]
    assert len(graph.stages) == 21 and sum(s["command"][0] == "e4_replay" for s in graph.stages) == 13  # one replay per policy
    assert graph.stage_modules == MODULES  # nothing an older code export lacks is listed for it to trip on
    for module in graph.stage_modules:
        importlib.import_module(module)
    assert {s["command"][0] for s in graph.stages} == {"e4_fit", "e4_bench", "e4_replay", "e4_analysis"} <= set(registry.REGISTRY)
    assert all(s["experiment"] == s["allowance_key"] == "E4" and s["kind"] == "normal" and s["pairing_unit"] == "admission"
               and s["intervention"] == "new intervention" for s in graph.stages)


def policy_roles(policies):
    return {policy.role(role) for policy in policies for role in config.POLICY_ROLES}


def test_each_stage_binds_the_roles_and_seeds_it_reads(graph):
    study = set(config.STUDY_ROLES)
    for stage in graph.stages:
        name, bind = stage["command"][0], set(stage["bind"])
        if name == "e4_fit":
            assert bind == {"train_csv", "lab_test_mapping", "excluded_evaluated", "excluded_monitored",
                            "excluded_original_validation"} and set(stage["seeds"]) == {"fitting"}
        elif name == "e4_bench":
            assert bind == policy_roles(config.policies("P")) | study and set(stage["seeds"]) == {"sampler"}
        elif name == "e4_replay":
            (policy,) = replay.options_of(stage["command"][1:]).policies  # exactly one policy, named
            granite = {"backbone_overlay"} if policy.backbone == "granite" else set()
            assert bind == policy_roles([policy]) | study | granite and set(stage["seeds"]) == {"sampler"}, stage["id"]
            assert stage["id"] == f"e4-replay-{policy.name}" and stage["command"][1:3] == ["--cohort", policy.cohort]
        else:
            assert bind == {p.role(r) for p in config.POLICIES for r in ("replay", "fit")} | study | {"repairs"}
            assert set(stage["seeds"]) == {"analysis"}
    assert graph.by_id["e4-bench"]["seeds"] == graph.by_id["e4-replay-p"]["seeds"]  # the bench draws what the replay will draw
    assert len({json.dumps(s["seeds"]) for s in graph.stages if s["command"][0] == "e4_replay"}) == 1
    for policy in config.policies("B"):
        overlay = graph.by_id[f"e4-replay-{policy.name}"]["bind"]["backbone_overlay"]
        assert (ROOT / overlay).resolve() == backbone.BACKBONES["granite"].overlay.resolve()
    for role, path in graph.by_id["e4-analysis"]["bind"].items():
        if role in config.STUDY_ROLES:
            assert (ROOT / path).is_file(), role  # the card, the data-use check and E1's verdicts are in the repository


def test_gpu_stages_take_one_gpu_in_the_rollouts_environment_and_estimates_fit_the_allowance(graph):
    for stage in graph.stages:
        gpu = stage["command"][0] in ("e4_bench", "e4_replay")
        assert stage["resources"]["gpus"] == (1 if gpu else 0) and (stage["estimate_gpu_hours"] > 0) == gpu, stage["id"]
        assert int(stage["env"]["OPENBLAS_NUM_THREADS"]) == stage["resources"]["cpus"]
        if gpu:
            assert {k: stage["env"][k] for k in backbone.ROLLOUT_ENVIRONMENT} == backbone.ROLLOUT_ENVIRONMENT
            assert "OMP_NUM_THREADS" not in stage["env"]  # the engine's own threads are left as the probes ran
    bench_stage = graph.by_id["e4-bench"]
    assert bench_stage["estimate_gpu_hours"] == 3.0 and 2 * bench_stage["resources"]["time_hours"] <= 3  # two processes at most
    assert sum(bench.BUDGET_SECONDS.values()) < 3 * 3600
    warned = bench_stage["resources"]["time_hours"] * 3600 - 600  # Slurm's warning (pipeline/sbatch.py): ten minutes before the limit
    assert max(bench.BUDGET_SECONDS.values()) <= warned - 300  # each phase's share ends inside its own job: one process a phase
    total = sum(s["estimate_gpu_hours"] for s in graph.stages)
    assert total <= graph.allowances["E4"]["estimate_gpu_hours"] < graph.allowances["E4"]["allowance_gpu_hours"]
    by_cohort = {c: sum(graph.by_id[f"e4-replay-{p.name}"]["estimate_gpu_hours"] for p in config.policies(c)) for c in config.COHORTS}
    assert by_cohort == {"P": 10.0, "S": 40.0, "X": 90.0, "B": 30.0}  # the cohort totals, now split by policy
    for policy in config.POLICIES:
        admissions = bench.COHORT_ADMISSIONS[policy.cohort] / len(config.policies(policy.cohort))
        seconds = graph.by_id[f"e4-replay-{policy.name}"]["estimate_gpu_hours"] * 3600 / admissions
        assert seconds == pytest.approx(150), policy.name  # specification 14.3, until the bench


def test_inputs_come_from_stages_that_ran_or_that_the_stage_waits_for(graph, training):
    for stage in graph.stages:
        for role, path in stage["bind"].items():
            if path.startswith(STAGES):
                producer, out = path[len(STAGES):].split("/")[:2]
                assert out == "out", path
                if producer.startswith("e4-"):
                    assert producer in stage["depends_on"], (stage["id"], role)
                else:
                    assert producer in training.by_id, (stage["id"], role)  # a completed stage of the training graph
    for policy in config.POLICIES:  # the bench runs first, and a replay waits on its own fit and no other stage
        stage = graph.by_id[f"e4-replay-{policy.name}"]
        fit = stage["bind"][policy.role("fit")][len(STAGES):].split("/")[0]
        assert sorted(stage["depends_on"]) == sorted([fit, "e4-bench"]), policy.name
    assert set(graph.by_id["e4-analysis"]["depends_on"]) == {s["id"] for s in graph.stages} - {"e4-bench", "e4-analysis"}
    assert graph.by_id["e4-bench"]["depends_on"] == ["e4-fit-val"]


def test_each_policys_inputs_are_the_ones_its_conforming_probe_was_given(graph, training):
    """Cohort by cohort, the split, mapping, adapter, prompt log and V0 rows are those the training graph's
    probe stage bound, and the report and scores are that probe's outputs."""
    probes = {"p": "p-probe", **{f"s{s}": f"e8-probe-s{s}" for s in (270, 271, 272, 273)},
              **{f"f{k}": f"e10-probe-f{k}" for k in range(5)}, **{f"b{s}": f"e9-probe-s{s}" for s in (269, 270, 271)}}
    for policy in config.POLICIES:
        probe = training.by_id[probes[policy.name]]
        bind = graph.by_id[f"e4-replay-{policy.name}"]["bind"]
        for role in ("split", "lab_test_mapping", "adapter", "steps", "v0_rows"):
            assert bind[policy.role(role)] == probe["bind"][role], (policy.name, role)
        assert probe["command"] == ["clinical_probe", "--backbone", policy.backbone] and probe["seeds"]["policy"] == policy.seed
        assert bind[policy.role("probe_report")] == f"$TII/export/approved/{probe['id']}.json"
        assert bind[policy.role("probe_scores")] == f"{STAGES}{probe['id']}/out/scores.jsonl"
        assert bind[policy.role("v1_rows")] == bind[policy.role("steps")].replace("steps.jsonl", "v1_rows.jsonl")
        rollout = training.by_id[bind[policy.role("steps")][len(STAGES):].split("/")[0]]
        fit = graph.by_id[bind[policy.role("fit")][len(STAGES):].split("/")[0]]
        assert fit["bind"]["train_csv"] == rollout["bind"]["train_csv"]            # W3 and R3 see what the policy trained on
        assert fit["bind"]["excluded_evaluated"] == bind[policy.role("split")]      # and never what it is replayed on
        assert Path(fit["bind"]["excluded_monitored"]).parent == Path(fit["bind"]["train_csv"]).parent
        assert Path(fit["bind"]["excluded_monitored"]).name == "val.csv"
        analysis = graph.by_id["e4-analysis"]["bind"]
        assert analysis[policy.role("fit")] == bind[policy.role("fit")]
        assert analysis[policy.role("replay")] == f"{STAGES}e4-replay-{policy.name}/out"
    assert len({graph.by_id[f"e4-replay-{p.name}"]["bind"][p.role("split")] for p in config.policies("X")}) == 5  # each fold its own held-out file


def test_every_fit_keeps_the_original_validation_split_out_of_the_index(graph, training):
    """Data flow F1 and specification 8.4: W3 reads training-split results only. Every fit binds the dataset's
    original validation file, the one the primary policy was rolled out and probed on."""
    original = training.by_id["p-probe"]["bind"]["split"]
    assert original == "$TII/private/stages/e8-data/out/val.csv"
    fits = [s for s in graph.stages if s["command"][0] == "e4_fit"]
    assert len(fits) == 6 and all(s["bind"]["excluded_original_validation"] == original for s in fits)
    for k in range(5):  # a fold's training file is its own; what it is replayed on and what it monitored are the fold's
        bind = graph.by_id[f"e4-fit-f{k}"]["bind"]
        assert bind["train_csv"] == training.by_id[f"e10-train-f{k}"]["bind"]["data"] + "/train.csv"
        assert bind["excluded_evaluated"].endswith(f"/fold-{k}/heldout.csv") and bind["excluded_monitored"].endswith(f"/fold-{k}/val.csv")


def test_no_role_of_any_stage_names_the_test_split(graph):
    for stage in graph.stages:
        for role, path in stage["bind"].items():
            parts = Path(path).parts
            assert Path(path).name != "test.csv" and "test" not in parts and not any(part.startswith("test.") for part in parts), (stage["id"], role)
