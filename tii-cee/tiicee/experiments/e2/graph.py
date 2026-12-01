"""The stage graph of E2 (tiicee.pipeline.graph), written by code so that the bench's estimates replace the card's.

    e2-paths, e2-fetch (CPU)  ->  e2-bench (GPU)  ->  one stage per reader, e2-m1 .. e2-m9, e2-m4v, e2-m9v (GPU)
                                                  ->  e2-analysis (CPU)

Two graphs, installed one after the other, because a stage's estimate is bound into its manifest at
its first submission and cannot change afterwards:

    phase "bench"   paths, fetch and the bench. Installed first.
    phase "main"    the same three stages and every reader and the analysis. Written from the bench's
                    report: each reader's estimate is the bench's, a model the bench found unavailable
                    is left out (it is a BLOCKED item) and the analysis covers the readers that remain.
                    Without a report the estimates are the card's 90 GPU-hours less the bench, shared
                    out by parameter count, a verbalized reader counted three times, and then scaled
                    for amendment A2: one random order per patient about doubles the distinct beliefs a
                    reader is asked for. graph_e2.json is that graph, committed so the wiring can be
                    read and tested, not to be installed.

Every GPU stage takes one RTX PRO 6000 (the pipeline's only GPU request), is charged to the E2
allowance, runs offline, and asks for at most 24 hours; a reader that needs longer continues in a
new job from its last completed patient.

    python -m tiicee.experiments.e2.run graph --phase bench --write tiicee/experiments/e2/graph_e2_bench.json
    python -m tiicee.experiments.e2.run graph --bench bench.json --write graph.json
"""
from __future__ import annotations

import math

from tiicee.experiments.e2 import config
from tiicee.lm import panel

MODULE = "tiicee.experiments.e2.stages"
STORE = "$TII/private/stages"
ALLOWANCE = "E2"
CARD_GPU_HOURS, BENCH_GPU_HOURS = 90.0, 3.0         # the card's estimate, and its limit for the bench
VERBALIZED_WEIGHT = 3.0                             # before the bench: generation shares no prefix and writes its answer
# Distinct beliefs per reader in the card's configuration (collect.workload): with one random order per patient
# (A2), and with one order for every patient, the reading the card's 90 GPU-hours were first shared out for.
BELIEFS = {"patient": 1_083_699, "seed": 519_045}
OFFLINE = {"HF_HUB_OFFLINE": "1"}                   # only e2-fetch touches the network


def stage_id(key: str) -> str:
    return "e2-" + key


def out(stage: str, name: str = "") -> str:
    return f"{STORE}/{stage}/out" + (f"/{name}" if name else "")


def card_estimates(cfg) -> dict:
    """reader -> GPU-hours before any measurement: the card's estimate less the bench, by parameter count,
    scaled by how many distinct beliefs the configuration's random order asks for."""
    weight = {key: panel.model(config.reader(key)[0]).billions * (VERBALIZED_WEIGHT if config.reader(key)[1] == "verbalized" else 1.0)
              for key in cfg.readers}
    total = (CARD_GPU_HOURS - BENCH_GPU_HOURS) * BELIEFS[cfg.random_order] / BELIEFS["seed"]
    return {key: total * w / sum(weight.values()) for key, w in weight.items()}


def bench_estimates(cfg, bench: dict) -> tuple:
    """(reader -> the bench's GPU-hours, reader -> why its model is unavailable)."""
    if bench.get("config", cfg.name) != cfg.name:
        raise ValueError("the bench's report is another configuration's")
    hours, unavailable = {}, {}
    for key in cfg.readers:
        number, readout = config.reader(key)
        found = bench["models"][f"m{number}"]
        if found["available"]:
            hours[key] = found["estimate_gpu_hours"][readout]
        else:
            unavailable[key] = found["reason"]
    return hours, unavailable


def _stage(cfg, name: str, command: list, resources: dict, depends: list, estimate: float, bind: dict = None, env: dict = None) -> dict:
    return {"id": name, "experiment": "E2", "kind": "normal", "command": command + (["--config", cfg.name] if cfg.name != "card" else []),
            "resources": resources, "depends_on": depends, "allowance_key": ALLOWANCE, "estimate_gpu_hours": estimate,
            "env": env or {}, "manifest": {"intervention": "new intervention", "bind": bind or {},
                                           "seeds": {"environment": cfg.seed, "analysis": cfg.analysis_seed}, "pairing_unit": "patient"}}


def _gpu(billions: float, hours: float) -> dict:
    """One GPU; host memory by model size (a model is placed on the GPU shard by shard); time with room, at most a day."""
    return {"gpus": 1, "cpus": 4, "mem_gb": 16 if billions <= 8 else 24 if billions <= 14 else 48,
            "time_hours": min(24, max(1, math.ceil(1.5 * hours + 0.5)))}


def build(cfg, bench: dict = None, phase: str = "main", drop=()) -> dict:
    """The graph as graph.json holds it. bench is e2-bench's report; drop names readers to leave out."""
    if phase not in ("bench", "main"):
        raise ValueError("phase is 'bench' or 'main'")
    unknown = [key for key in drop if key not in cfg.readers]
    if unknown:             # a mistyped key would leave its reader, and its GPU-hours, in the graph
        raise ValueError(f"{unknown} are not readers of this configuration, so they cannot be dropped")
    paths_file, bench_file = out("e2-paths", "paths.json"), out("e2-bench", "bench.json")
    stages = [
        _stage(cfg, "e2-paths", ["e2_paths"], {"gpus": 0, "cpus": 1, "mem_gb": 8, "time_hours": 0.5}, [], 0),
        _stage(cfg, "e2-fetch", ["e2_fetch"], {"gpus": 0, "cpus": 2, "mem_gb": 8, "time_hours": 8}, [], 0),
        _stage(cfg, "e2-bench", ["e2_bench"], {"gpus": 1, "cpus": 4, "mem_gb": 48, "time_hours": BENCH_GPU_HOURS},
               ["e2-paths", "e2-fetch"], BENCH_GPU_HOURS, {"paths": paths_file, "fetch": out("e2-fetch", "fetch.json")}, OFFLINE),
    ]
    notes = ["Written by tiicee/experiments/e2/graph.py; see its docstring. The loader ignores the keys 'notes' and 'note'."]
    if phase == "main":
        if bench is None:
            hours, unavailable = card_estimates(cfg), {}
            notes.append("Estimates are the card's 90 GPU-hours less the bench, by parameter count, scaled for the distinct "
                         "beliefs of the configuration's random order: not measured. Not to be installed.")
        else:
            hours, unavailable = bench_estimates(cfg, bench)
            notes.append("Reader estimates are e2-bench's, rounded up to a tenth of a GPU-hour.")
        notes += [f"{key} is left out: its model is unavailable ({reason}), a BLOCKED item." for key, reason in unavailable.items()]
        notes += [f"{key} is left out on request." for key in drop if key in hours]
        readers = [key for key in cfg.readers if key in hours and key not in drop]
        if not readers:
            raise ValueError("no reader is left to run: every one is unavailable or dropped")
        for key in readers:
            entry = panel.model(config.reader(key)[0])
            estimate = max(0.1, math.ceil(10 * hours[key]) / 10)
            stages.append(_stage(cfg, stage_id(key), ["e2_reader", "--reader", key], _gpu(entry.billions, estimate),
                                 ["e2-paths", "e2-bench"], estimate, {"paths": paths_file, "bench": bench_file}, OFFLINE))
        # At the card's size one reader's record takes about half a minute and under 1 GB (measured on twin readers).
        stages.append(_stage(cfg, "e2-analysis", ["e2_analysis", "--readers", *readers], {"gpus": 0, "cpus": 2, "mem_gb": 8, "time_hours": 2},
                             ["e2-paths"] + [stage_id(key) for key in readers], 0,
                             {"paths": paths_file, **{"reader_" + key: out(stage_id(key)) for key in readers}}))
    return {"study": "TII-CEE-1", "milestone": "M3", "notes": notes, "stage_modules": [MODULE], "stages": stages, "gates": []}
