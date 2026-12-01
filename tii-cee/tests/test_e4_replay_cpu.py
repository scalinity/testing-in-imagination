"""E4's stages on the replication's and tim's real CPU code: Hydra's composed recipe, upstream's dataset and
environment, tim's scripted rollout, the rollout and probe stages' real outputs, then e4_fit, e4_replay
and the analysis of the one policy. Skipped in tii-cee's own environment; run with tim's:
    cd tii-cee && ../cdm-extension/daniel-escalante/.venv/bin/python -m pytest -q tests/test_e4_replay_cpu.py
"""
import json
from types import SimpleNamespace

import pytest

from test_clinical_probe import DISEASES, digest, rolled, run_probe  # noqa: F401  (fixtures)
from test_clinical_rollout import adapter, baseline  # noqa: F401  (fixtures)
from test_clinical_support import approved, context, cpu_stack, fake_evaluate, until_done
from test_e4_support import study_roles
from tiicee.clinical import reference
from tiicee.experiments.e4 import analysis, config, fit, replay
from tiicee.pipeline import export_guard


class CpuEngine:
    """Both of vLLM's parts over the scripted policy's tokenizer: prompt log probabilities that favour the
    stored hypothesis of a logged prompt, and one written result per sampling request."""

    def __init__(self, stored):
        from tim import fixture
        self.tokenizer, self.stored, self.sampled, self.scored = fixture.ScriptedPolicy().get_tokenizer(), stored, 0, 0
        self.continuation = {d: self.tokenizer.encode(f"Hypothesis: {d}") for d in DISEASES}

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, requests, sampling_params=None, use_tqdm=False):
        outputs = []
        for position, request in enumerate(requests):
            if isinstance(request, dict):
                ids = request["prompt_token_ids"]
                (d, tail), = [(d, c) for d, c in self.continuation.items() if ids[-len(c):] == c]
                start, best = len(ids) - len(tail), self.stored.get(digest(ids[:-len(tail)])) or DISEASES[len(ids) % 4]
                self.scored += 1
                outputs.append(SimpleNamespace(prompt_logprobs=[
                    {token: SimpleNamespace(logprob=0.0 if j < start else -0.05 if j < start + len(tail) - 1
                                            else (-0.1 if d == best else -2.0))} for j, token in enumerate(ids)]))
            else:
                self.sampled += 1
                text = f"Invented written result {sampling_params[position]['seed'] % 5}."
                outputs.append(SimpleNamespace(prompt=request, prompt_token_ids=self.tokenizer.encode(request),
                                               outputs=[SimpleNamespace(text=text, token_ids=tuple(self.tokenizer.encode(text)))]))
        return outputs


@cpu_stack
def test_the_stages_run_on_the_real_recipe_dataset_and_environment(tmp_path, rolled, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reference, "DIM", 64)
    monkeypatch.setattr(reference, "MAX_ITER", 40)
    monkeypatch.setattr(config, "N_BOOT", 100)
    monkeypatch.setattr(config, "K", 4)  # four draws keep the scripted engine's work small; the code path is the same
    monkeypatch.setattr(config, "K_SENSITIVITY", (2,))
    probe_ctx, probe_report, _ = run_probe(tmp_path, rolled, monkeypatch=monkeypatch)
    assert probe_report["outcome"] == "conforms"

    prepared = rolled.baseline
    fit_ctx = context(tmp_path / "fit", "e4-fit-val", [], {
        "train_csv": prepared / "train.csv", "lab_test_mapping": prepared / "lab_test_mapping.csv",
        "excluded_evaluated": prepared / "val.csv", "excluded_monitored": prepared / "val.csv",
        "excluded_original_validation": prepared / "val.csv"}, {"fitting": 7})
    fit.run(fit_ctx)
    assert approved(fit_ctx)["records"] == 48 and len(approved(fit_ctx)["budget"]) == 12  # the recipe's twelve tests

    roles = {**study_roles(tmp_path / "study"), "split_p": prepared / "val.csv", "lab_test_mapping_p": prepared / "lab_test_mapping.csv",
             "adapter_p": rolled.adapter, "steps_p": rolled.out / "steps.jsonl", "v0_rows_p": rolled.out / "rows.jsonl",
             "v1_rows_p": rolled.out / "v1_rows.jsonl", "probe_report_p": probe_ctx.paths.approved / "p-probe.json",
             "probe_scores_p": probe_ctx.out_dir / "scores.jsonl", "fit_p": fit_ctx.out_dir}
    engines = []

    def evaluate(*args, **kwargs):
        engines.append(CpuEngine(rolled.stored))
        return fake_evaluate(engines[-1])(*args, **kwargs)

    monkeypatch.setattr(rolled.gpu, "evaluate", evaluate)
    before = {path.name: path.read_bytes() for path in rolled.out.iterdir()}
    ctx, processes = until_done(lambda: context(tmp_path / "replay", "e4-replay-p", ["--cohort", "P"], roles, {"sampler": 3}), replay.run)
    assert processes == 2 and len(engines) == 2
    assert engines[0].sampled > 0 and engines[0].scored == 0 and engines[1].scored > 0 and engines[1].sampled == 0
    assert {path.name: path.read_bytes() for path in rolled.out.iterdir()} == before  # no trajectory was written to

    report = approved(ctx)
    export_guard.check_aggregate(report)
    (policy,) = report["policies"]
    assert policy["admissions"] == 24 and policy["probe"]["conforms"] and policy["unread"] == 0
    assert policy["sampled"] * 4 == engines[0].sampled and policy["steps"] > 0 and policy["fixed"] >= 0
    stored = json.loads((ctx.out_dir / "replay.json").read_text())
    assert len(stored["tests"]) == 12 and stored["diseases"] == list(config.CLASSES)
    assert stored["normalized"]["ct"] == pytest.approx(0.1282) and stored["usd"]["ct"] == 1306  # the recipe's own costs
    rows = {row["patient_id"]: row for row in map(json.loads, (rolled.out / "rows.jsonl").read_text().splitlines())}
    records = [json.loads(path.read_text()) for path in sorted((ctx.out_dir / "readings" / "p").iterdir())]
    assert len(records) == 24
    probes = []
    for record in records:
        row = rows[record["patient_id"]]
        assert [t.lower() for t in record["provided"]] == row["provided_tests"] and len(record["readings"]) == len(row["provided_tests"]) + 1
        assert all(len(reading) == 4 for reading in record["readings"])
        for step in record["steps"]:
            assert step["test"] in step["imagined"]
            probes += [step["unavailable"], step["reexposed"]]
            assert all(len(found[world]) == 4 for found in step["imagined"].values() for world in ("w3", "w4"))

    # the fixture's longest histories leave no room for a result shown twice: such a probe is not read, never cut
    assert all(probe is None or len(probe) == 4 for probe in probes) and sum(probe is not None for probe in probes) > len(probes) / 2

    part = analysis.read_policy(records, stored, json.loads((fit_ctx.out_dir / "fit.json").read_text())["class_counts"], ("w3", "w4"))
    rows_w3 = part["rows"][("w3", 4)]
    assert len(rows_w3) == 24 and part["unread"] == 0
    assert any(point["layer"] == "projected" for row in rows_w3 for point in row["points"])
    assert all(len(row["a1"]) == 4 and row["a1"][0]["stop"] <= row["results"] for row in rows_w3)
