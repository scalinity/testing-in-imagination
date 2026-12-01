"""Stage e4_bench (GPU): the replay's two phases on the first admissions of the primary policy, timed,
inside 3 GPU-hours (specification 14.3; EXPERIMENT_CARDS/E4.md, "Bench of at most 3 GPU-hours first").

    e4_bench [--admissions N]

Manifest: as e4_replay --cohort P: the primary policy's roles, the study roles, seed "sampler".
It calls replay.generate and replay.read, the code of the main run, on the first N admissions of
P's validation rollout. Its readings are a bench's and are used for nothing else: the replay of
cohort P runs once, later, under its own manifest, and draws the same results from the same seeds.

The 3 GPU-hour limit is the stage's own, across its processes. Each phase has a share of it
(BUDGET_SECONDS), measured on the process clock from the stage's entry, engine start included and
summed over the processes the phase takes; a phase that reaches its share admits no further
admission and is closed, and the report covers what was completed. Each share ends before Slurm's
warning in the stage's job (graph_e4.json: 1.5 hours, warned ten minutes before), so a phase takes
one process and the stage two; a phase takes another only if its process was interrupted before
its share was spent. The reading phase reads only admissions whose draws were written.

Report (bench.json, also approved; counts and seconds only): per phase, the admissions completed,
the engines started, the seconds one engine start takes (the mean over them), the seconds of work
and per admission, and the counts the replay keeps (draws by kind, predictives, readings); and the
GPU-hours each cohort's replay would take at these rates, which replace the card's assumption of
150 GPU-seconds per admission (specification 14.3) before the main run.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from tiicee.clinical import remember
from tiicee.clinical.backbone import ROLLOUT_ENVIRONMENT, require_environment
from tiicee.experiments.e4 import cohorts, config, export, replay
from tiicee.pipeline.stages import StageInterrupted, register

ADMISSIONS = 16
BUDGET_SECONDS = {"w4": 1.1 * 3600, "r1": 1.2 * 3600}  # of 3 GPU-hours, each inside one job; the rest is scheduling and margin
COHORT_ADMISSIONS = {"P": 240, "S": 4 * 240, "X": 2160, "B": 3 * 240}  # EXPERIMENT_CARDS/E4.md, "Cohorts"


def projected(phases) -> dict:
    """GPU-hours of each cohort's replay at the measured seconds per admission, with two engine starts per policy."""
    if any(phase["seconds_per_admission"] is None for phase in phases.values()):
        return {}
    per_admission = sum(phase["seconds_per_admission"] for phase in phases.values())
    starts = sum(phase["start_seconds"] for phase in phases.values())
    hours = {cohort: (COHORT_ADMISSIONS[cohort] * per_admission + len(config.policies(cohort)) * starts) / 3600
             for cohort in config.COHORTS}
    return {**hours, "total": sum(hours.values())}


@register("e4_bench")
def run(ctx):
    entered = time.monotonic()
    parser = argparse.ArgumentParser(prog="e4_bench")
    parser.add_argument("--admissions", type=int, default=ADMISSIONS)
    options = parser.parse_args(ctx.args)
    require_environment(ROLLOUT_ENVIRONMENT)
    cohorts.no_test_split(ctx)
    decided = cohorts.study(ctx)
    (policy,) = config.policies("P")
    logged, conformance = cohorts.trajectories(ctx, policy)
    if "w3" in decided["world_models"]:  # over all of P's admissions, as its replay will require, and before any sampling
        replay.checked_index(ctx, policy, logged)
    logged = logged[:options.admissions]
    state = ctx.load_checkpoint() or {}
    clock, closed = state.get("clock", {}), state.get("closed", [])

    for phase in replay.PHASES:
        if phase in closed:
            continue
        wanted = logged if phase == "w4" else [t for t in logged if ctx.is_done(replay.key("w4", policy, t.fingerprint))]
        spent, first = clock.get(phase, {"start": 0.0, "work": 0.0, "engines": 0}), []

        def over():  # asked before each admission: the first call is the moment the engine is ready
            if not first:
                first.append(time.monotonic())
            return spent["start"] + spent["work"] + time.monotonic() - entered > BUDGET_SECONDS[phase]

        todo = replay.pending(ctx, policy, wanted, phase)
        if todo:
            replay.generate(ctx, policy, todo, over) if phase == "w4" else replay.read(ctx, policy, todo, decided["world_models"], over)
        ended = time.monotonic()
        ready = first[0] if first else ended
        clock[phase] = {"start": spent["start"] + ready - entered, "work": spent["work"] + ended - ready,
                        "engines": spent["engines"] + (1 if todo else 0)}
        if not replay.pending(ctx, policy, wanted, phase) or over():
            closed = closed + [phase]  # complete, or out of its share of the budget, whether or not Slurm's warning came as well
        remember(ctx, clock=clock, closed=closed)
        if todo and closed != list(replay.PHASES):
            raise StageInterrupted()  # an engine ran here: the next phase, or the rest of this one, needs a new process

    done, phases = ctx.results(), {}
    for phase in replay.PHASES:
        results = [done[k] for k in (replay.key(phase, policy, t.fingerprint) for t in logged) if k in done]
        counts = Counter()
        for result in results:
            counts.update(result["counts"])
        # One engine start, not the sum over a phase's processes: the projection counts one per phase and policy.
        phases[phase] = {"admissions": len(results), "engines": clock[phase]["engines"],
                         "start_seconds": clock[phase]["start"] / max(clock[phase]["engines"], 1), "work_seconds": clock[phase]["work"],
                         "seconds_per_admission": clock[phase]["work"] / len(results) if results else None, **dict(counts)}
    report = {"stage": ctx.stage_id, "policy": policy.name, "admissions_requested": len(logged), "k": config.K,
              "world_models": list(decided["world_models"]), "probe": conformance, "phases": phases,
              "seconds": sum(clock[phase]["start"] + clock[phase]["work"] for phase in replay.PHASES),
              "budget_seconds": sum(BUDGET_SECONDS.values()), "projected_gpu_hours": projected(phases)}
    (ctx.out_dir / "bench.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    export.approve(ctx, ctx.stage_id + ".json", report, {value for t in logged for value in (t.fingerprint, t.patient_id)})
