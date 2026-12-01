"""The patients of E2 and their selector paths, computed once on a CPU under W0 and shared by every reader.

Patients are cases 0 to n-1 of the generation stream of the configured seed and split, on the full
twin's configured variant. The two selectors are E1's, through tiicee.experiments.e1.points:

    rand   a random order of the tests from the behavior stream, one order per patient (amendment A2;
           E1's selector "patient"). With random_order "seed" it is one order for every patient,
           E1's S_rand: every patient then starts at the same test
    ig     greedy exact information gain under W0, ties to the lowest index. Its first test is the
           same for every patient by construction: at the empty history every patient is alike

A path is the tests one patient is asked for and the outcomes they return, over the horizon. No
reader takes part: every reader is read along the same paths, so its patients, renderings and paths
are identical to every other reader's. Whoever uses a stored paths file recomputes it and compares.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

from tiicee.experiments.e1 import config as e1_config
from tiicee.experiments.e1 import points
from tiicee.experiments.e1.context import Context
from tiicee.experiments.e2.config import Config


def context(cfg: Config) -> Context:
    """E1's cell context for E2's patients: the twin of the variant, and the random order of the seed."""
    settings = dataclasses.replace(e1_config.card(), name=f"E2/{cfg.name}", seeds=(cfg.seed,), n_eval=cfg.n_patients,
                                   eval_split=cfg.split, horizon_full=cfg.horizon)
    return Context(settings, cfg.seed, cfg.variant)


def trajectories(cfg: Config, ctx: Context = None) -> dict:
    """selector -> E1's Trajectories: the patients followed under that selector, with every exact quantity along the way."""
    if cfg.random_order not in ("seed", "patient"):
        raise ValueError(f"random_order is 'seed' or 'patient', not {cfg.random_order!r}")
    e1_name = {"rand": "rand" if cfg.random_order == "seed" else "patient", "ig": "ig"}
    ctx = ctx or context(cfg)
    return {selector: points.Trajectories(ctx, e1_name[selector]) for selector in cfg.selectors}


def build(cfg: Config, found: dict = None) -> dict:
    """The paths as a JSON-ready record: who the patients are, and what each is asked and answers, by name."""
    found = found or trajectories(cfg)
    model = next(iter(found.values())).model
    record = {"experiment": "E2", "config": cfg.name, "seed": cfg.seed, "variant": cfg.variant, "split": cfg.split,
              "horizon": cfg.horizon, "random_order": cfg.random_order, "twin": model.name, "snapshot": model.source,
              "tests": list(model.tests), "outcomes": list(model.outcomes), "fingerprints": None, "selectors": {}}
    for selector, traj in found.items():
        if record["fingerprints"] not in (None, traj.fingerprints):
            raise AssertionError("the selectors must follow the same patients")
        record["fingerprints"] = list(traj.fingerprints)
        record["selectors"][selector] = [
            [[model.tests[int(step.tests[i])], model.outcomes[int(step.outcomes[i])]] for step in traj.steps]
            for i in range(traj.n)]
    return record


def digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verified(record: dict, cfg: Config) -> dict:
    """The stored record, after checking that this code computes the same one for this configuration."""
    if digest(record) != digest(build(cfg)):
        raise ValueError("the stored paths are not the ones this configuration and code give")
    return record


def of_patient(record: dict, index: int) -> dict:
    """selector -> one patient's path as a tuple of (test, outcome) pairs."""
    return {selector: tuple((test, outcome) for test, outcome in paths[index]) for selector, paths in record["selectors"].items()}


def key(record: dict, index: int) -> str:
    """What a patient's completed work is recorded under: the case number and the fingerprint of its latent content."""
    return f"{index:06d}-{record['fingerprints'][index]}"
