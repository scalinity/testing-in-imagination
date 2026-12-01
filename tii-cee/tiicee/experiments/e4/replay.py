"""Stage e4_replay (GPU): one cohort's fixed-evidence replay (EXPERIMENT_CARDS/E4.md, "Design").

    e4_replay --cohort P|S|X|B [--policy NAME]

Manifest: for each policy of the cohort (or the one named), the roles of config.POLICY_ROLES as
"<role>_<policy>"; the study roles "card", "data_use_check" and "e1_verdicts"; "backbone_overlay"
for the Granite cohort; seed "sampler". Job environment: the rollout's (backbone.ROLLOUT_ENVIRONMENT).

For every admission of a policy's logged unguarded trajectory, and every step with a provided
result (the history before it is a decision point), the stage obtains R1's reading
  - before the result and after the real result (the logged histories, prompts byte-identical);
  - after K = 32 imagined results of every eligible test, from W3 (only if data flow F1 passes)
    and from W4. Eligible: not yet provided and on the chart; availability is the chart's, as
    logged. A test the history already determines (evidence identity) is a point mass, copied
    and neither retrieved nor sampled;
  - for the two model-free probes: after the logged test coming back unavailable, and after the
    real result shown a second time.
Imagined and probe results are placed in a copy of the history; no logged trajectory is written.
It also records R3's stratum and the B-held-out budget of the logged test at each decision point.

Two engines, never in one process: model 5 without an adapter writes W4's draws for a policy
("w4"), then the policy's merged adapter reads ("r1"). After each the stage exits with the
continue code. An admission is complete for a phase when its file is written and its key is in
the stage's item log; a resumed part skips it, so each admission is sampled once and read once
under the one manifest, and an interrupted replay is the same replay. The reader takes an
admission's draws only if their file still has the digest the sampler logged for it. W3's index
is refused before any engine starts if it holds an admission of the replay.

Private outputs: w4/<policy>/<fingerprint>.json in the stage directory (generated clinical
text), out/readings/<policy>/<fingerprint>.json (readings, no text) and out/replay.json. Nothing
of these is printed or logged. Approved for export: counts per policy.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tiicee.clinical import bound, remember, results, sha256, use_prior_studies
from tiicee.clinical.backbone import BACKBONES, ROLLOUT_ENVIRONMENT, chosen, compose, require_environment, runtime
from tiicee.clinical.reader import R1
from tiicee.clinical.reference import Reference
from tiicee.clinical.retrieval import Index
from tiicee.clinical.rollout import SPLIT
from tiicee.clinical.sampler import W4
from tiicee.experiments.e4 import cohorts, config, export
from tiicee.pipeline.stages import StageInterrupted, register
from tiicee.pipeline.util import write_text

PHASES = ("w4", "r1")


def key(phase, policy, fingerprint) -> str:
    return f"{phase}:{policy.name}:{fingerprint}"


def pending(ctx, policy, logged, phase) -> list:
    return [t for t in logged if not ctx.is_done(key(phase, policy, t.fingerprint))]


def with_engine(ctx, policy, backbone, adapter, seed, evaluator) -> None:
    """Call evaluator(cfg, dataset, model, sampling_params) inside replication.gpu.evaluate, as the
    rollout and the probe do: its engine, its adapter merge (none when `adapter` is None), its
    dataset over the policy's split, handed over as the split named "val" in a private directory."""
    use_prior_studies()
    from replication import gpu
    from replication.config import stream_seed
    input_dir = ctx.dir / "input" / policy.name
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / f"{SPLIT}.csv").write_bytes(Path(bound(ctx, policy.role("split"))).read_bytes())
    (input_dir / "lab_test_mapping.csv").write_bytes(Path(bound(ctx, policy.role("lab_test_mapping"))).read_bytes())
    cfg = compose(backbone, input_dir, None, policy.seed)
    with runtime(backbone, cfg), patch.object(gpu, "_evaluate_with_model", evaluator):
        gpu.evaluate(cfg, input_dir, split=SPLIT, seed=stream_seed(seed, SPLIT, "policy"), adapter_dir=adapter)


def environment_of(cfg):
    """(the environment the rollout ran, upstream's Trajectory class)."""
    from replication import shim
    return shim.prepare_environment(cfg), shim._environment_module().Trajectory


def costs_of(cfg) -> dict:
    """What a provided test costs: the recipe's normalized cost (the reward's, sign removed) and US dollars."""
    (reward,) = [r for r in cfg.reward_function.reward_functions if r["_target_"].endswith("TestCostReward")]
    return {"normalized": {test: abs(float(cost)) for test, cost in reward["test_cost"].items()},
            "usd": {test: float(cost) for test, cost in cfg.evaluation.test_costs_usd.items()}}


def provided_of(logged, tests) -> list:
    """The tests whose results the logged trajectory was given, in order, under the names the chart uses."""
    original = {test.lower(): test for test in tests}
    return [original[name] for name in logged.row["provided_tests"]]


def candidates(record, history, tests) -> list:
    """The eligible tests at a history: not yet provided, and on the chart."""
    shown = {test for test, _ in history.provided}
    return [test for test in tests if test not in shown and record.available(test)]


def _records(ctx, policy, dataset) -> dict:
    data = Path(bound(ctx, policy.role("split"))).read_bytes()
    return {record.fingerprint: record for record in results.records(data, dataset)}


def _stopped(ctx, stop) -> bool:
    return ctx.stop or (stop is not None and stop())


def checked_index(ctx, policy, logged):
    """W3's index for a policy, refused if it holds an admission the policy is replayed on."""
    index = Index.load(Path(bound(ctx, policy.role("fit"))))
    if any(index.holds(t.fingerprint) for t in logged):
        raise ValueError("the retrieval index holds an evaluated admission")
    return index


def generate(ctx, policy, todo, stop=None) -> None:
    """Phase w4: model 5 writes K results for every eligible test the history does not determine."""
    backbone, seed = BACKBONES[config.SAMPLER_BACKBONE], ctx.manifest["seeds"]["sampler"]

    def evaluate(cfg, dataset, model, sampling_params):
        records, panels, tests = _records(ctx, policy, dataset), results.Panels.of(dataset), list(dataset.all_tests)
        sampler = W4(model, sampling_params, cfg.environment.system_prompt, panels,
                     cfg.environment.max_length + cfg.training.max_completion_length, seed)
        for done, logged in enumerate(todo):
            if _stopped(ctx, stop):
                break
            record, provided = records[logged.fingerprint], provided_of(logged, tests)
            jobs = []
            for point in range(len(provided)):
                before = record.at(provided[:point])
                jobs += [(point, test, before) for test in candidates(record, before, tests) if not results.fixed(panels, before, test)]
            drawn = sampler.draw([(logged.fingerprint, history, test) for _, test, history in jobs], config.K)
            text = json.dumps({"draws": [{"point": point, "test": test, **found} for (point, test, _), found in zip(jobs, drawn)]},
                              sort_keys=True)
            write_text(ctx.dir / "w4" / policy.name / f"{logged.fingerprint}.json", text)
            counts = Counter({"sampled": len(jobs)})
            for found in drawn:
                counts.update({kind: found[kind] for kind in ("parsed", "unparsed", "plain", "empty", "too_long")})
            ctx.mark_done(key("w4", policy, logged.fingerprint), {"sha256": sha256(text.encode()), "counts": dict(counts)})
            ctx.progress(done + 1, len(todo), "admission")
        return []

    with_engine(ctx, policy, backbone, None, seed, evaluate)


def read_admission(r1, record, logged, tests, panels, index, fitted, draws, k) -> dict:
    """One admission's private record: R1's reading at every history the design names. `draws` maps
    (decision point, test) to W4's k results; `index` is None when W3 is not used."""
    provided = provided_of(logged, tests)
    histories = [record.at(provided[:n]) for n in range(len(provided) + 1)]
    real = r1.prompts(histories)
    r1.conforms(logged.steps, real)
    wanted, steps, missing = list(histories), [], 0  # every history to read, in one list; a step keeps positions into it

    def place(history) -> int:
        wanted.append(history)
        return len(wanted) - 1

    for point, test in enumerate(provided):
        before, after = histories[point], histories[point + 1]
        budget, eligible, stratum = fitted.budget_at(before, test)
        step = {"test": test, "budget": budget, "budget_eligible": eligible, "stratum": stratum,
                "unavailable": place(before.then(test, results.UNAVAILABLE_TEXT)),
                "reexposed": place(after.then(test, record.results[test])), "imagined": {}}
        for candidate in candidates(record, before, tests):
            if results.fixed(panels, before, candidate):  # evidence identity: the history determines it
                copied = panels.render(results.copy_observed(panels, before, candidate, {}))
                texts = {world: [copied] * k for world in (("w3", "w4") if index is not None else ("w4",))}
            else:
                texts = {"w4": draws[(point, candidate)]}
                if index is not None:
                    found = list(index.outcomes(before, candidate, k, panels, exclude=record.fingerprint).outcomes)
                    texts["w3"] = found + [None] * (k - len(found))
            missing += sum(text is None for drawn in texts.values() for text in drawn)
            step["imagined"][candidate] = {"fixed": results.fixed(panels, before, candidate), **{
                world: [None if text is None else place(before.then(candidate, text)) for text in drawn]
                for world, drawn in texts.items()}}
        steps.append(step)

    readings = r1.scores(real + r1.prompts(wanted[len(histories):]))
    r1.forget()

    def reading(position):
        return None if position is None else readings[position]

    for step in steps:
        step["unavailable"], step["reexposed"] = reading(step["unavailable"]), reading(step["reexposed"])
        for found in step["imagined"].values():
            for world in found:
                if world != "fixed":
                    found[world] = [reading(position) for position in found[world]]
    return {"fingerprint": record.fingerprint, "patient_id": record.patient_id, "label": record.label,
            "provided": provided, "readings": readings[:len(histories)], "steps": steps, "missing_draws": missing,
            "v0_answer": logged.row["prediction"], "v1_answer": logged.v1["prediction"]}


def read(ctx, policy, todo, world_models, stop=None) -> None:
    """Phase r1: the policy's merged engine reads every history of each admission."""
    index = checked_index(ctx, policy, todo) if "w3" in world_models else None
    fitted = Reference.load(Path(bound(ctx, policy.role("fit"))))

    def evaluate(cfg, dataset, model, sampling_params):
        records, panels, tests = _records(ctx, policy, dataset), results.Panels.of(dataset), list(dataset.all_tests)
        if tuple(tests) != fitted.tests:
            raise ValueError("the fitted artifacts were built for another list of tests")
        diseases = [d.lower() for d in cfg.dataset.disease_list]
        r1 = R1(model, *environment_of(cfg), diseases, sampling_params, cfg.environment.max_length + cfg.training.max_completion_length)
        remember(ctx, recipe={"tests": tests, "diseases": diseases, **costs_of(cfg)})
        sampled = ctx.results()
        for done, logged in enumerate(todo):
            if _stopped(ctx, stop):
                break
            written = (ctx.dir / "w4" / policy.name / f"{logged.fingerprint}.json").read_bytes()
            if sha256(written) != sampled[key("w4", policy, logged.fingerprint)]["sha256"]:
                raise RuntimeError("an admission's draws are not the ones the sampler logged")
            draws = {(draw["point"], draw["test"]): draw["texts"] for draw in json.loads(written)["draws"]}
            record = read_admission(r1, records[logged.fingerprint], logged, tests, panels, index, fitted, draws, config.K)
            text = json.dumps({**record, "policy": policy.name}, sort_keys=True, allow_nan=False)
            write_text(ctx.out_dir / "readings" / policy.name / f"{logged.fingerprint}.json", text)
            imagined = [found[world] for step in record["steps"] for found in step["imagined"].values() for world in world_models]
            ctx.mark_done(key("r1", policy, logged.fingerprint), {"sha256": sha256(text.encode()), "counts": {
                "steps": len(record["steps"]), "predictives": len(imagined),
                "fixed": sum(found["fixed"] for step in record["steps"] for found in step["imagined"].values()),
                "imagined_results": sum(len(drawn) for drawn in imagined),
                "missing_draws": record["missing_draws"],  # W3 found fewer than K results, or a W4 draw gave none
                "unread": sum(reading is None for drawn in imagined for reading in drawn) - record["missing_draws"]
                          + sum(reading is None for reading in record["readings"])}})  # a prompt too long to score whole
            ctx.progress(done + 1, len(todo), "admission")
        return []

    with_engine(ctx, policy, chosen(ctx, policy.backbone), bound(ctx, policy.role("adapter")), policy.seed, evaluate)


def advance(ctx, loaded, world_models, stop=None) -> bool:
    """Run the first phase that has admissions left, with its engine. Returns whether one ran."""
    for policy, (logged, _) in loaded.items():
        for phase in PHASES:
            todo = pending(ctx, policy, logged, phase)
            if todo:
                generate(ctx, policy, todo, stop) if phase == "w4" else read(ctx, policy, todo, world_models, stop)
                return True
    return False


def summary(ctx, cohort, loaded, decided) -> dict:
    """Counts per policy over the completed admissions, from the item log."""
    done, policies = ctx.results(), []
    for policy, (logged, conformance) in loaded.items():
        counts = Counter()
        for phase in PHASES:
            for t in logged:
                counts.update(done[key(phase, policy, t.fingerprint)]["counts"])
        policies.append({"policy": policy.name, "backbone": policy.backbone, "seed": policy.seed, "fold": policy.fold,
                         "admissions": len(logged), "probe": conformance, **dict(counts)})
    return {"cohort": cohort, "k": config.K, "world_models": list(decided["world_models"]),
            "sampler": config.SAMPLER_BACKBONE, "policies": policies}


def options_of(args):
    parser = argparse.ArgumentParser(prog="e4_replay")
    parser.add_argument("--cohort", choices=config.COHORTS, required=True)
    parser.add_argument("--policy", choices=[p.name for p in config.POLICIES])
    options = parser.parse_args(args)
    options.policies = [p for p in config.policies(options.cohort) if options.policy in (None, p.name)]
    if not options.policies:
        parser.error("the policy is not of this cohort")
    return options


@register("e4_replay")
def run(ctx):
    options = options_of(ctx.args)
    require_environment(ROLLOUT_ENVIRONMENT)
    cohorts.no_test_split(ctx)
    decided = cohorts.study(ctx)
    loaded = {policy: cohorts.trajectories(ctx, policy) for policy in options.policies}
    if "w3" in decided["world_models"]:  # before any engine: a leaking index must not first cost the sampler's GPU-hours
        for policy, (logged, _) in loaded.items():
            checked_index(ctx, policy, logged)
    if advance(ctx, loaded, decided["world_models"]) and any(
            pending(ctx, policy, logged, phase) for policy, (logged, _) in loaded.items() for phase in PHASES):
        raise StageInterrupted()  # an engine ran in this process: whatever is left needs a process of its own
    report = {"stage": ctx.stage_id, **summary(ctx, options.cohort, loaded, decided)}
    recipe = ctx.load_checkpoint()["recipe"]
    (ctx.out_dir / "replay.json").write_text(json.dumps({**report, **recipe, "manifest_id": ctx.manifest["manifest_id"]},
                                                        sort_keys=True, indent=2) + "\n")
    private = {value for logged, _ in loaded.values() for t in logged for value in (t.fingerprint, t.patient_id)}
    export.approve(ctx, ctx.stage_id + ".json", report, private)
