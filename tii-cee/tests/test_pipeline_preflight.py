"""Preflight and artifact binding, clause by clause (specification 8.3, REVIEW-003).

What the specification asks and where each test below stands:
  one shared preflight at scheduling and at execution        the first two tests
  bound before the first episode or step, and immutable       the next two
  what a manifest binds, on E4's own graph                    the E4 test
  the bytes verified are contents, read again at every start  the content test and the resume tests
  a mismatch is a refusal, never retried, never a new key     the resume tests and the last two

Other files hold the rest: test_pipeline_manifest.py (what a manifest holds, every refusal code),
test_pipeline_stage.py (the stage's contract, the one-shot ledger), test_pipeline_watcher.py (the
retry table), test_e4_graph.py (the roles each E4 stage binds). Everything here is synthetic: a
throwaway study, the fake Slurm, invented files.
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fake_slurm"))
from pipeline_harness import PACKAGE, SLOW, Study, pin, stage  # noqa: E402

from tiicee.pipeline import graph as graphs  # noqa: E402
from tiicee.pipeline import manifest as manifests  # noqa: E402
from tiicee.pipeline import stage as runner  # noqa: E402
from tiicee.pipeline import stages  # noqa: E402
from tiicee.pipeline.manifest import Refusal  # noqa: E402
from tiicee.pipeline.util import sha256_file, tree_digest  # noqa: E402

INDEX = "$TII/private/artifacts/index.bin"
STEPS = ["step-%04d" % step for step in range(6)]  # what SLOW, the paced no-op stage, works through


@pytest.fixture
def study(tmp_path, monkeypatch):
    """A throwaway study with one bound artifact on disk. Code called in this process reads the
    study's synthetic authorization files; the watcher and the jobs run as subprocesses."""
    pin(monkeypatch)
    for name in ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS"):
        monkeypatch.delenv(name, raising=False)
    made = []

    def make(*specs, artifact=b"first"):
        s = Study(tmp_path, specs)
        if artifact is not None:
            index(s).parent.mkdir(parents=True)
            index(s).write_bytes(artifact)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def index(s):
    return s.paths.private / "artifacts" / "index.bin"


def load(s, name="a"):
    graph = graphs.load(s.paths)
    return graph, graph.by_id[name]


def bind(s, name="a"):
    return manifests.ensure(s.paths, *load(s, name))


def code_of(call):
    with pytest.raises(Refusal) as caught:
        call()
    return caught.value.exit_code, caught.value.code, caught.value.role


def refusal(s, name="a"):
    written = json.loads(s.paths.refusal(name).read_text())
    return written["exit"], written["code"], written["role"]


def same_size_and_time(path, data):
    """Replace a file's contents and leave its size and modification time as they were."""
    before = path.stat()
    assert len(data) == before.st_size
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


# ---- one shared preflight at scheduling and at execution -----------------------------------------

def test_scheduling_refuses_what_execution_would_and_execution_accepts_what_scheduling_bound(study):
    s = study(stage("a", bind={"index": INDEX}), artifact=None)
    s.cycle()  # scheduling: the input is missing, so nothing is bound and nothing is submitted
    assert s.calls("sbatch") == [] and not s.paths.manifest("a").exists() and s.status("a") == "BLOCKED"
    assert s.blocked()["manifest:a"]["detail"] == {"stage": "a", "code": "bound_missing", "role": "index"}

    index(s).parent.mkdir(parents=True)
    index(s).write_bytes(b"first")
    s.cycle()  # now bound by the watcher's interpreter, and submitted
    manifest = json.loads(s.paths.manifest("a").read_text())
    assert len(s.calls("sbatch")) == 1 and "manifest:a" not in s.blocked()
    assert manifest["bound"]["index"] == {"path": INDEX, "type": "file", "sha256": sha256_file(index(s))}
    s.advance()  # execution: the stage's interpreter recomputes every digest and finds the same
    s.cycle()
    assert s.status("a") == "COMPLETED" and not s.paths.refusal("a").exists()
    assert json.loads(s.paths.done_marker("a").read_text())["manifest_id"] == manifest["manifest_id"]


@pytest.mark.parametrize("fault, expected", [
    (lambda s: index(s).unlink(), (20, "bound_missing", "index")),
    (lambda s: (s.docs / "AUTHORIZATION.md").write_text("another text\n"), (30, "authorization_changed", None)),
    (lambda s: (s.docs / "AUTHORIZATION.md").unlink(), (30, "authorization_missing", None)),
    (lambda s: (s.docs / "SIGNATURE.md").unlink(), (30, "signature_missing", None)),
    (lambda s: (s.docs / "SIGNATURE.md").write_text("unsigned\n"), (30, "signature_mismatch", None)),
])
def test_the_same_fault_is_the_same_refusal_when_binding_and_when_verifying(study, fault, expected):
    s = study(stage("a", bind={"index": INDEX}), stage("b", bind={"index": INDEX}))
    bind(s, "a")
    fault(s)
    assert code_of(lambda: manifests.verify(s.paths, *load(s, "a"))) == expected  # a stage about to run
    assert code_of(lambda: manifests.ensure(s.paths, *load(s, "b"))) == expected  # the watcher about to submit
    assert not s.paths.manifest("b").exists()


# ---- bound before the first episode or step, and immutable ----------------------------------------

def test_the_manifest_exists_before_the_job_is_submitted_and_is_the_same_bytes_to_the_end(study):
    s = study(stage("slow", SLOW, bind={"index": INDEX}))
    s.cluster.plan("tii-slow", [{"outcome": "usr1", "steps": 2}])
    s.cycle()
    path = s.paths.manifest("slow")
    bound = path.read_bytes()
    assert [job["state"] for job in s.cluster.jobs()] == ["PENDING"] and s.items("slow") == []  # nothing has run
    assert not os.access(path, os.W_OK) and path.stat().st_mtime_ns <= Path(s.calls("sbatch")[0][-1]).stat().st_mtime_ns
    assert json.loads(bound)["manifest_id"] == s.state("slow")["manifest_id"]
    assert json.loads(bound)["bound"]["index"]["sha256"] == sha256_file(index(s))

    s.advance()  # two items, the warning signal, exit 10
    s.cycle()    # resubmitted under the manifest it has
    s.advance()
    s.cycle()
    assert s.status("slow") == "COMPLETED" and s.items("slow") == STEPS and len(s.calls("sbatch")) == 2
    assert path.read_bytes() == bound and os.listdir(s.paths.manifests) == ["slow.json"]
    assert json.loads(s.paths.done_marker("slow").read_text())["manifest_id"] == json.loads(bound)["manifest_id"]


def _alter_manifest(s):
    path = s.paths.manifest("a")
    edited = json.loads(path.read_text())
    edited["bound"]["index"]["sha256"] = sha256_file(index(s))[::-1]
    os.chmod(path, 0o644)
    path.write_text(json.dumps(edited))


def _edit_code(s):
    with open(s.paths.package / "tiicee" / "pipeline" / "stages.py", "a") as handle:
        handle.write("\n# edited\n")


@pytest.mark.parametrize("fault, expected", [
    (lambda s: s.paths.manifest("a").unlink(), (20, "manifest_missing", None)),
    (_alter_manifest, (20, "manifest_altered", None)),
    (lambda s: index(s).write_bytes(b"other"), (20, "bound_changed", "index")),
    (lambda s: index(s).unlink(), (20, "bound_missing", "index")),
    (_edit_code, (20, "code_changed", None)),
    (lambda s: (s.docs / "AUTHORIZATION.md").write_text("another text\n"), (30, "authorization_changed", None)),
    (lambda s: (s.docs / "SIGNATURE.md").unlink(), (30, "signature_missing", None)),
])
def test_a_refused_start_never_enters_the_stage_and_leaves_no_work_behind(study, monkeypatch, fault, expected):
    s = study(stage("a", bind={"index": INDEX}))
    bind(s)
    monkeypatch.setitem(stages.REGISTRY, "noop", lambda ctx: pytest.fail("the stage was entered"))
    fault(s)
    assert runner.run_stage(s.paths, "a") == expected[0] and refusal(s) == expected
    assert [path.name for path in s.paths.stage_dir("a").iterdir()] == ["lock"]  # no outputs, no item log, no checkpoint
    assert not s.paths.done_marker("a").exists() and not s.paths.approved.exists() and not s.paths.ledger.exists()


# ---- what a manifest binds, on E4's own graph ------------------------------------------------------

E4_GRAPH = PACKAGE / "tiicee" / "experiments" / "e4" / "graph_e4.json"
FIT_FILES = ("index.npz", "index.json", "records.jsonl", "reference.npz", "reference.json", "fit.json")  # e4/fit.py


def test_an_e4_replay_binds_by_digest_each_artifact_the_specification_lists(study):
    """E4's graph as committed, over invented files: the manifest of one replay holds a digest of
    the policy checkpoint, the reader probe's outputs, the fit directory (the retrieval index, the
    reference and its budget table), the experiment card, the code and the authorization, and a
    change to any of them is a refusal that names the role."""
    s = study()
    s.paths.graph.write_text(E4_GRAPH.read_text())
    graph, replay = load(s, "e4-replay-s270")
    assert replay["command"][0] == "e4_replay" and replay["resources"]["gpus"] == 1
    for role, spec in replay["bind"].items():
        path = manifests.resolve(s.paths, spec)
        assert s.root in path.parents or s.code in path.parents, role  # nothing outside the throwaway study
        if role.startswith(("adapter_", "fit_")):
            path.mkdir(parents=True)
            for name in (FIT_FILES if role.startswith("fit_") else ("adapter_config.json", "adapter_model.safetensors")):
                (path / name).write_bytes(("invented %s %s" % (role, name)).encode())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("invented %s" % role).encode())

    manifest = manifests.ensure(s.paths, graph, replay)
    assert manifests.verify(s.paths, graph, replay) == manifest
    fit, adapter, bound = (manifests.resolve(s.paths, replay["bind"][role]) for role in ("fit_s270", "adapter_s270", "card"))
    assert manifest["bound"]["adapter_s270"] == {"path": replay["bind"]["adapter_s270"], "type": "tree", "files": 2,
                                                 "sha256": tree_digest(adapter)[0]}
    assert manifest["bound"]["fit_s270"] == {"path": replay["bind"]["fit_s270"], "type": "tree", "files": len(FIT_FILES),
                                             "sha256": tree_digest(fit)[0]}
    assert manifest["bound"]["card"] == {"path": "reports/research-advancement/EXPERIMENT_CARDS/E4.md", "type": "file",
                                         "sha256": sha256_file(bound)}
    assert all(len(entry["sha256"]) == 64 for entry in manifest["bound"].values()) and set(manifest["bound"]) == set(replay["bind"])
    assert manifest["code"]["snapshot"] == manifests.snapshot(s.paths)  # no git here: every code file's digest
    assert manifest["authorization"]["sha256"] == sha256_file(s.docs / "AUTHORIZATION.md")
    assert (manifest["experiment"], manifest["seeds"], manifest["command"]) == ("E4", replay["seeds"], replay["command"])

    for role, relative in (("fit_s270", "index.npz"), ("fit_s270", "reference.npz"), ("adapter_s270", "adapter_model.safetensors"),
                           ("card", None), ("probe_report_s270", None), ("probe_scores_s270", None), ("steps_s270", None),
                           ("split_s270", None)):
        path = manifests.resolve(s.paths, replay["bind"][role])
        path = path / relative if relative else path
        kept = path.read_bytes()
        same_size_and_time(path, kept[::-1])
        assert code_of(lambda: manifests.verify(s.paths, graph, replay)) == (20, "bound_changed", role), (role, relative)
        same_size_and_time(path, kept)
    assert manifests.verify(s.paths, graph, replay) == manifest
    (fit / "another_index.npz").write_bytes(b"added")  # a file the fit never wrote
    assert code_of(lambda: manifests.verify(s.paths, graph, replay)) == (20, "bound_changed", "fit_s270")


# ---- the bytes verified are contents, read again at every start ------------------------------------

def test_a_change_that_keeps_a_files_size_and_time_is_still_a_refusal(study):
    s = study(stage("a", bind={"index": INDEX, "checkpoints": "$TII/private/checkpoints"}))
    inside = s.paths.private / "checkpoints" / "seed-1" / "adapter.bin"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"weights")
    bind(s)
    for path, role in ((index(s), "index"), (inside, "checkpoints")):
        kept = path.read_bytes()
        same_size_and_time(path, kept[:-1] + bytes([kept[-1] ^ 1]))  # one bit of the last byte
        assert runner.run_stage(s.paths, "a") == 20 and refusal(s) == (20, "bound_changed", role)
        same_size_and_time(path, kept)
    assert runner.run_stage(s.paths, "a") == 0


def test_every_start_verifies_again_before_the_stage_is_entered(study, monkeypatch):
    s = study(stage("a", bind={"index": INDEX}))
    bind(s)
    order, verify = [], manifests.verify

    def one_item_a_start(ctx):
        order.append("stage")
        for key in ("case-1", "case-2", "case-3"):
            if not ctx.is_done(key):
                ctx.mark_done(key)
                ctx.save_checkpoint({"after": key})
                if key != "case-3":
                    raise stages.StageInterrupted()
        (ctx.out_dir / "done.json").write_text("{}\n")

    monkeypatch.setitem(stages.REGISTRY, "noop", one_item_a_start)
    monkeypatch.setattr(manifests, "verify", lambda *args: (order.append("verify"), verify(*args))[1])
    assert runner.run_stage(s.paths, "a") == 10 and s.items("a") == ["case-1"]

    index(s).write_bytes(b"other")  # between two parts of the same run
    assert runner.run_stage(s.paths, "a") == 20 and refusal(s) == (20, "bound_changed", "index")
    assert order == ["verify", "stage", "verify"] and s.items("a") == ["case-1"]  # refused before any further item
    assert json.loads((s.paths.stage_dir("a") / "checkpoint.json").read_text()) == {"after": "case-1"}

    index(s).write_bytes(b"first")  # the bound bytes again: the same run, under the same manifest, goes on
    assert runner.run_stage(s.paths, "a") == 10 and runner.run_stage(s.paths, "a") == 0
    assert order == ["verify", "stage", "verify", "verify", "stage", "verify", "stage"]
    assert s.items("a") == ["case-1", "case-2", "case-3"]
    assert runner.run_stage(s.paths, "a") == 0 and order.count("stage") == 3  # complete: not entered again


# ---- a mismatch is a refusal: never retried, never a new key ----------------------------------------

@pytest.mark.parametrize("interruption, outcome, retried", [
    ({"outcome": "usr1", "steps": 2}, "continue", 0),                         # the warning signal: exit 10, no retry counted
    ({"outcome": "kill", "state": "NODE_FAIL", "steps": 2}, "interrupt", 1),  # a lost node: one of three retries
])
def test_a_resumed_job_that_finds_a_changed_artifact_is_refused_and_never_submitted_again(study, interruption, outcome, retried):
    s = study(stage("slow", SLOW, bind={"index": INDEX}), stage("after", depends_on=["slow"]))
    s.cluster.plan("tii-slow", [interruption])
    s.cycle()
    s.advance()  # two of six items, then the interruption
    bound, checkpoint = s.paths.manifest("slow").read_bytes(), s.paths.stage_dir("slow") / "checkpoint.json"
    assert s.items("slow") == STEPS[:2] and json.loads(checkpoint.read_text())["next"] == 2

    index(s).write_bytes(b"other")  # the artifact changes while the stage waits to resume
    s.cycle()                       # the watcher resubmits under the manifest the stage has; it binds no new one
    assert s.status("slow") == "QUEUED" and len(s.calls("sbatch")) == 2 and s.paths.manifest("slow").read_bytes() == bound
    s.advance()                     # the resumed job verifies, and refuses
    s.cycle()
    state = s.state("slow")
    assert state["status"] == "REFUSED" and state["refusal"] == {"exit": 20, "reason": "bound_changed", "role": "index"}
    assert [(a["outcome"], a["exit_code"]) for a in state["attempts"]] == [(outcome, state["attempts"][0]["exit_code"]), ("refused", 20)]
    assert state["retries"] == {"interrupt": retried, "oom": 0, "other": 0}
    assert s.items("slow") == STEPS[:2] and json.loads(checkpoint.read_text())["next"] == 2  # no item by the refused job

    index(s).write_bytes(b"first")  # even with the bound bytes back, a refusal is not retried by the watcher
    s.cycle()
    s.cycle()
    assert len(s.calls("sbatch")) == 2 and s.status("slow") == "REFUSED" and s.status("after") == "PLANNED"
    assert s.paths.manifest("slow").read_bytes() == bound and os.listdir(s.paths.manifests) == ["slow.json"]
    assert "refused:slow" in s.blocked() and s.final()["kind"] == "all remaining items blocked"


def test_a_refused_test_stage_keeps_its_one_ledger_entry_and_its_one_manifest(study):
    s = study(stage("e6", SLOW, kind="test", bind={"index": INDEX}))
    s.cluster.plan("tii-e6", [{"outcome": "usr1", "steps": 2}])
    s.cycle()
    s.advance()  # the ledger entry is written before the first item; two items, then exit 10
    bound, entry = s.paths.manifest("e6").read_bytes(), s.paths.ledger_entry("e6").read_bytes()
    assert json.loads(entry)["manifest_id"] == json.loads(bound)["manifest_id"] and s.items("e6") == STEPS[:2]

    index(s).write_bytes(b"other")
    s.cycle()
    s.advance()
    for _ in range(3):
        s.cycle()
    assert s.status("e6") == "REFUSED" and s.state("e6")["refusal"]["reason"] == "bound_changed"
    assert len(s.calls("sbatch")) == 2 and s.items("e6") == STEPS[:2]  # no test item scored again, none added
    assert s.paths.manifest("e6").read_bytes() == bound and os.listdir(s.paths.manifests) == ["e6.json"]
    assert s.paths.ledger_entry("e6").read_bytes() == entry and os.listdir(s.paths.ledger) == ["e6.json"]


def test_an_authorization_changed_after_scheduling_is_a_refusal_at_execution_and_not_retried(study):
    s = study(stage("a", bind={"index": INDEX}))
    s.cycle()  # in force at scheduling: bound and submitted
    with open(s.docs / "AUTHORIZATION.md", "a") as handle:
        handle.write("one more line\n")
    s.advance()
    s.cycle()
    state = s.state("a")
    assert state["status"] == "REFUSED" and state["attempts"][0]["exit_code"] == 30
    assert state["refusal"] == {"exit": 30, "reason": "authorization_changed"}
    s.cycle()
    assert len(s.calls("sbatch")) == 1 and not s.paths.stage_out("a").exists() and s.items("a") == []
