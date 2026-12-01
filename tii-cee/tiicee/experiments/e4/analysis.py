"""Stage e4_analysis (CPU): E4's endpoints and decision rules from the replays' private readings.

Manifest: for each of the thirteen policies, "replay_<policy>" (the output directory of the replay
stage that read it) and "fit_<policy>" (its fit stage's output directory: the training class
counts); the study roles "card", "data_use_check", "e1_verdicts"; "repairs", a JSON record of
whether the repairs of specification 8.3 and 8.5 are verified, which gate G3's rule reads; seed
"analysis".

Every fitted piece is cross-fitted by admission, within each policy's own admissions, in
INNER_FOLDS folds stratified by diagnosis and assigned by content:
  - the five-parameter output calibration (calibration.py), on the initial readings;
  - CEE-Gate's bounds (specification 5.8): by test, the upper 90% bootstrap bounds of the absolute
    mean prior and world-model terms over the other folds' steps (tiicee.cee.bootstrap_upper_bound,
    admissions resampled); the gate is disabled for a fold whose other folds' mean realized gain
    is not positive, and does not allow a test the other folds never read.
The B-held-out budgets came from the training split (fit.py), which holds no scored admission.

Arms, by replay (layer.py): Raw (R1, the policy's own stop and answer), V1 (the policy's own
hypothesis fallback) and A1 (CEE-Read on the stateful track, CEE-Commit, recall-aligned utility,
lambda 1; frontier 0, 0.5, 1, 2). A1s is recorded as skipped by gate G2c (rules.a1s).

Every interval comes from tiicee.stats, each on its own stream of the analysis seed, named by what
it is the interval of. Cohort X: admissions resampled within folds. Cohorts S and B: admissions
and policies resampled together, the between-policy spread beside it. T5 contrasts are Holm-adjusted
within one family per world model: A1 minus V1 on cohorts P, S, X and B.

Outputs: tables/<policy>.<world>.jsonl (one row per admission at K = 32) and analysis.json,
private; the aggregates, approved through export.approve.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from tiicee import cee, stats
from tiicee.clinical import bound
from tiicee.experiments.e4 import calibration, cohorts, config, export, layer, rules
from tiicee.pipeline.stages import register

NOT_EXPORTED = ("method", "test", "null", "interval", "n_rows")  # sentences, and a name the export guard forbids
CLIPPED = ("clipped_low", "clipped_high")


def rng(seed, *name):
    return np.random.default_rng([seed, zlib.crc32("|".join(str(part) for part in name).encode())])


def inner_folds(labels, fingerprints) -> np.ndarray:
    """Each admission's cross-fitting fold: dealt in (diagnosis, fingerprint) order."""
    order = sorted(range(len(labels)), key=lambda n: (labels[n], fingerprints[n]))
    folds = np.empty(len(labels), dtype=np.int64)
    folds[order] = np.arange(len(labels)) % config.INNER_FOLDS
    return folds


def load(ctx, policy):
    """(a policy's private records, the replay's recipe, the training class counts)."""
    out = Path(bound(ctx, policy.role("replay")))
    recipe = json.loads((out / "replay.json").read_text())
    (described,) = [p for p in recipe["policies"] if p["policy"] == policy.name]
    paths = sorted(p for p in (out / "readings" / policy.name).iterdir() if not p.name.startswith("."))
    records = [json.loads(path.read_text()) for path in paths]
    if len(records) != described["admissions"] or len({r["fingerprint"] for r in records}) != len(records) \
            or any(r["policy"] != policy.name for r in records) or tuple(recipe["diseases"]) != tuple(config.CLASSES):
        raise ValueError("the replay's readings are not this policy's admissions, once each")
    counts = json.loads((Path(bound(ctx, policy.role("fit"))) / "fit.json").read_text())["class_counts"]
    return records, recipe, counts


def read_policy(records, recipe, class_counts, world_models) -> dict:
    """A policy's rows for every world model and k, each admission calibrated without its own fold."""
    records = sorted(records, key=lambda r: r["fingerprint"])
    readable = [r for r in records if all(reading is not None for reading in r["readings"])]
    labels = [config.CLASSES.index(r["label"]) for r in readable]
    folds = inner_folds(labels, [r["fingerprint"] for r in readable])
    fitted = calibration.crossfit([r["readings"][0] for r in readable], labels, folds)
    utility, costs = layer.utility_of(class_counts, config.CLASSES), {kind: recipe[kind] for kind in ("normalized", "usd")}
    rows = {(world, k): [layer.admission(r, fitted[int(f)], world, k, list(config.CLASSES), utility, costs)
                         for r, f in zip(readable, folds)]
            for world in world_models for k in (config.K, *config.K_SENSITIVITY)}
    return {"rows": rows, "folds": folds, "calibrations": fitted, "unread": len(records) - len(readable)}


def gate(rows, folds, seed, name) -> dict:
    """(admission, results read) -> whether CEE-Gate allows that step's correction, bounds from the other folds."""
    applied = [(n, int(folds[n]), p) for n, row in enumerate(rows) for p in row["points"] if p["gain"] is not None]
    allowed = {}
    for fold in sorted({f for _, f, _ in applied}):
        others = [(n, p) for n, f, p in applied if f != fold]
        enabled = bool(others) and float(np.mean([p["gain"] for _, p in others])) > 0
        for test in sorted({p["test"] for _, f, p in applied if f == fold}):
            same, bounds = [(n, p) for n, p in others if p["test"] == test], None
            if enabled and same:
                bounds = [cee.bootstrap_upper_bound([p[term] for _, p in same], [n for n, _ in same],
                                                    rng(seed, name, fold, test, term), level=config.GATE_LEVEL,
                                                    n_boot=config.N_BOOT, absolute=True) for term in ("prior_term", "world_term")]
            for n, f, p in applied:
                if f == fold and p["test"] == test:
                    allowed[(n, p["read"])] = bounds is not None and cee.gate_allows(p["kl_inc"], *bounds)
    return allowed


def applications(rows, allowed) -> dict:
    """Applications of CEE-Read, harmful (realized gain below zero) and beneficial, ungated and gated."""
    def count(points):
        return {"applications": len(points), "harmful": sum(p["gain"] < 0 for p in points), "beneficial": sum(p["gain"] > 0 for p in points)}

    applied = [(n, p) for n, row in enumerate(rows) for p in row["points"] if p["gain"] is not None]
    return {"ungated": count([p for _, p in applied]), "gated": count([p for n, p in applied if allowed[(n, p["read"])]])}


def _a1(row, lam):
    (found,) = [a for a in row["a1"] if a["lam"] == lam]
    return found


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _members(cohort, parts, world, k):
    """[(policy, row)] of a cohort; for several policies on the same admissions, only those every policy has."""
    policies = config.policies(cohort)
    members = [(policy, row) for policy in policies for row in parts[policy]["rows"][(world, k)]]
    if cohort != "X" and len(policies) > 1:
        shared = set.intersection(*({row["fingerprint"] for row in parts[policy]["rows"][(world, k)]} for policy in policies))
        members = [(policy, row) for policy, row in members if row["fingerprint"] in shared]
    return members


def mean_interval(cohort, parts, world, k, a, b, seed, name) -> dict:
    """The mean over a cohort's admissions of a(row) - b(row), or of a(row) with b None, with its interval."""
    members, generator = _members(cohort, parts, world, k), rng(seed, name, cohort, world, k)
    values_a = [a(row) for _, row in members]
    values_b = None if b is None else [b(row) for _, row in members]
    units = [row["fingerprint"] for _, row in members]
    if cohort == "X" or len(config.policies(cohort)) == 1:
        within = [policy.fold for policy, _ in members] if cohort == "X" else None
        return stats.paired_interval(values_a, values_b, units, config.N_BOOT, rng=generator, within=within)
    return stats.paired_interval_policies(values_a, values_b, units, [policy.name for policy, _ in members], config.N_BOOT, rng=generator)


def t5_contrast(cohort, parts, world, lam, seed) -> dict:
    """Delta T5, A1 minus V1, paired by admission (specification 15)."""
    members, generator = _members(cohort, parts, world, config.K), rng(seed, "t5", cohort, world, lam)
    if cohort == "X" or len(config.policies(cohort)) == 1:
        within = [policy.fold for policy, _ in members] if cohort == "X" else None
        return stats.t5_contrast([_a1(row, lam)["answer"] for _, row in members], [row["v1"] for _, row in members],
                                 [row["label"] for _, row in members], config.CLASSES, config.N_BOOT, rng=generator, within=within)
    by_policy = {policy: {row["fingerprint"]: row for p, row in members if p == policy} for policy in config.policies(cohort)}
    units = sorted(next(iter(by_policy.values())))
    truth = [next(iter(by_policy.values()))[u]["label"] for u in units]
    return stats.t5_contrast([[_a1(found[u], lam)["answer"] for u in units] for found in by_policy.values()],
                             [[found[u]["v1"] for u in units] for found in by_policy.values()],
                             truth, config.CLASSES, config.N_BOOT, rng=generator)


def t5_levels(cohort, parts, world, lam) -> dict:
    """T5 of each arm: over the cohort's admissions, or the mean of the policies' T5 where they share admissions."""
    groups = [_members(cohort, parts, world, config.K)]
    if cohort != "X" and len(config.policies(cohort)) > 1:
        groups = [[(p, row) for p, row in groups[0] if p == policy] for policy in config.policies(cohort)]
    answers = {"raw": lambda row: row["v0"], "v1": lambda row: row["v1"], "a1": lambda row: _a1(row, lam)["answer"]}
    return {arm: float(np.mean([stats.t5([answer(row) for _, row in group], [row["label"] for _, row in group], config.CLASSES)
                                for group in groups])) for arm, answer in answers.items()}


def curve(rows) -> list:
    """Forced continuation: log loss and error against the number of results read, raw and corrected."""
    found = []
    for read in range(max((row["results"] for row in rows), default=-1) + 1):
        reached = [row for row in rows if row["results"] >= read]
        found.append({"read": read, "n": len(reached),
                      "raw_loss": _mean(row["raw_loss"][read] for row in reached),
                      "corrected_loss": _mean(row["corrected_loss"][read] for row in reached),
                      "raw_error": _mean(not row["raw_right"][read] for row in reached),
                      "corrected_error": _mean(not row["corrected_right"][read] for row in reached)})
    return found


def coordinates(rows, seed, name) -> dict:
    """Amendment A1: tau_B under B-held-out at the first decision point, its interval, the share of
    clipped searches and location incoherence at the same point; then the per-step profile."""
    first = [(row["fingerprint"], row["points"][0]) for row in rows if row["points"] and row["points"][0]["log_tau_b"] is not None]
    found = {"n": len(first), "tau_b": None, "tau_b_ci": None, "clipped": None, "kl_inc_at_tau_b": None, "kl_inc": None}
    if first:
        interval = stats.paired_interval([p["log_tau_b"] for _, p in first], None, [f for f, _ in first], config.N_BOOT,
                                         rng=rng(seed, "tau_b", name))
        found.update(tau_b=float(np.exp(interval["estimate"])), tau_b_ci=[float(np.exp(v)) for v in interval["ci"]],
                     clipped=_mean(p["tau_path"] in CLIPPED for _, p in first),
                     kl_inc_at_tau_b=_mean(p["kl_inc_at_tau_b"] for _, p in first), kl_inc=_mean(p["kl_inc"] for _, p in first))
    points = [p for row in rows for p in row["points"] if p["log_tau_b"] is not None]
    profile = []
    for read in (0, 1, 2):  # results already read: 0, 1, 2 or more
        here = [p for p in points if min(p["read"], 2) == read]
        profile.append({"read": read, "n": len(here), "tau_b": float(np.exp(_mean(p["log_tau_b"] for p in here))) if here else None,
                        "clipped": _mean(p["tau_path"] in CLIPPED for p in here)})
    return {**found, "profile": profile}


def audit(rows) -> dict:
    """Means over a policy's steps of the audit quantities, the probes and the gain's terms."""
    points = [p for row in rows for p in row["points"]]
    read = [p for p in points if p["drift"] is not None]
    return {"points": len(points), "projected": sum(p["layer"] == "projected" for p in points),
            "fallback": sum(p["layer"] == "fallback" for p in points), "no_predictive": sum(p["layer"] == "no_predictive" for p in points),
            "kl_inc": _mean(p["kl_inc"] for p in read), "responsiveness": _mean(p["responsiveness"] for p in read),
            "drift": [_mean(p["drift"][d] for p in read) for d in range(len(config.CLASSES))],
            "unavailable_kl": _mean(p["unavailable_kl"] for p in points), "reexposed_kl": _mean(p["reexposed_kl"] for p in points),
            "gain": _mean(p["gain"] for p in points), "prior_term": _mean(p["prior_term"] for p in points),
            "world_term": _mean(p["world_term"] for p in points)}


def step_interval(cohort, parts, world, value, seed, name):
    """The mean of a per-step quantity over a cohort's admissions (an admission's steps stay together), where
    each admission is read by one policy; None for cohorts whose policies share admissions."""
    if cohort != "X" and len(config.policies(cohort)) > 1:
        return None
    found = [(policy, row["fingerprint"], value(p)) for policy, row in _members(cohort, parts, world, config.K)
             for p in row["points"] if value(p) is not None]
    if not found:
        return None
    within = [policy.fold for policy, _, _ in found] if cohort == "X" else None
    return stats.paired_interval([v for _, _, v in found], None, [f for _, f, _ in found], config.N_BOOT,
                                 rng=rng(seed, name, cohort, world), within=within)


def cohort_report(cohort, parts, world, counts, seed) -> dict:
    def change(row):
        return _a1(row, config.LAMBDA)["loss"]

    rows = [row for _, row in _members(cohort, parts, world, config.K)]
    contrasts = {lam: t5_contrast(cohort, parts, world, lam, seed) for lam in config.FRONTIER}  # each drawn once; lambda 1 is among them
    frontier = []
    for lam, contrast in contrasts.items():
        frontier.append({"lam": lam, "delta_t5": contrast["delta_t5"], "ci": contrast["ci"], "p_value": contrast["p_value"],
                         "a1_t5": t5_levels(cohort, parts, world, lam)["a1"],
                         "a1_normalized": _mean(_a1(row, lam)["normalized"] for row in rows),
                         "a1_usd": _mean(_a1(row, lam)["usd"] for row in rows), "a1_stop": _mean(_a1(row, lam)["stop"] for row in rows),
                         "log_loss_change": _mean(_a1(row, lam)["loss"] - row["raw_loss"][-1] for row in rows)})
    return {
        "world": world, "admissions": len({row["fingerprint"] for row in rows}),  # admissions, not one for each policy that read them
        "log_loss_change": mean_interval(cohort, parts, world, config.K, change, lambda row: row["raw_loss"][-1], seed, "loss"),
        "k_sensitivity": [{"k": k, **mean_interval(cohort, parts, world, k, change, lambda row: row["raw_loss"][-1], seed, "loss")}
                          for k in config.K_SENSITIVITY],
        "same_evidence_change": mean_interval(cohort, parts, world, config.K, lambda row: row["corrected_loss"][-1],
                                              lambda row: row["raw_loss"][-1], seed, "same_evidence"),
        "t5": t5_levels(cohort, parts, world, config.LAMBDA),
        "t5_a1_minus_v1": contrasts[config.LAMBDA],
        "cost": {"v1_normalized": _mean(row["normalized"] for row in rows), "v1_usd": _mean(row["usd"] for row in rows),
                 "a1_minus_v1_normalized": mean_interval(cohort, parts, world, config.K, lambda row: _a1(row, config.LAMBDA)["normalized"],
                                                         lambda row: row["normalized"], seed, "cost")},
        "stop": {"v1": _mean(row["results"] for row in rows), "a1": _mean(_a1(row, config.LAMBDA)["stop"] for row in rows)},
        "frontier": frontier, "curve": curve(rows),
        # Every application each policy made in its replay, also on an admission another policy of the cohort could not read.
        "applications": {kind: {key: sum(counts[policy][world][kind][key] for policy in config.policies(cohort))
                                for key in ("applications", "harmful", "beneficial")} for kind in ("ungated", "gated")},
        "gain": step_interval(cohort, parts, world, lambda p: p["gain"], seed, "gain"),
        "drift": [None if found is None else {"class": label, **found} for d, label in enumerate(config.CLASSES)
                  for found in [step_interval(cohort, parts, world, lambda p, d=d: None if p["drift"] is None else p["drift"][d], seed, f"drift{d}")]],
        "drift_top_diagnosis": step_interval(cohort, parts, world, lambda p: p["drift_top"], seed, "drift_top"),
    }


def public(value):
    """The report without what the export guard would refuse: method sentences and one forbidden name."""
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items() if key not in NOT_EXPORTED}
    return [public(item) for item in value] if isinstance(value, list) else value


def analyse(loaded, decided, repairs, seed) -> tuple:
    """(the report, the private rows by policy and world) from {policy: (records, recipe, class counts)}."""
    world_models = decided["world_models"]
    parts, counts, described = {}, {}, []
    for policy, (records, recipe, class_counts) in loaded.items():
        if tuple(recipe["world_models"]) != tuple(world_models):
            raise ValueError("the replay used other world models than the data-use check allows now")
        parts[policy] = read_policy(records, recipe, class_counts, world_models)
        fitted = list(parts[policy]["calibrations"].values())
        counts[policy], worlds = {}, []
        for world in world_models:
            rows = parts[policy]["rows"][(world, config.K)]
            counts[policy][world] = applications(rows, gate(rows, parts[policy]["folds"], seed, f"gate|{policy.name}|{world}"))
            worlds.append({"world": world, "first_point": coordinates(rows, seed, f"{policy.name}|{world}"),
                           "audit": audit(rows), "applications": counts[policy][world]})
        described.append({"policy": policy.name, "cohort": policy.cohort, "backbone": policy.backbone, "seed": policy.seed,
                          "fold": policy.fold, "admissions": len(records), "unread": parts[policy]["unread"],
                          "calibration": {"temperature": _mean(c.temperature for c in fitted),
                                          "offsets": [float(v) for v in np.mean([c.offsets for c in fitted], axis=0)],
                                          "converged": all(c.converged for c in fitted)},
                          "worlds": worlds})
    cohort_reports = [{"cohort": cohort, "policies": [p.name for p in config.policies(cohort)],
                       "worlds": [cohort_report(cohort, parts, world, counts, seed) for world in world_models]}
                      for cohort in config.COHORTS]
    families = {world: stats.holm({entry["cohort"]: found["t5_a1_minus_v1"]["p_value"] for entry in cohort_reports
                                   for found in entry["worlds"] if found["world"] == world}) for world in world_models}
    primary_world = config.PRIMARY_WORLD_MODEL if config.PRIMARY_WORLD_MODEL in world_models else world_models[0]
    (x,) = [found for entry in cohort_reports if entry["cohort"] == config.PRIMARY_COHORT
            for found in entry["worlds"] if found["world"] == primary_world]
    report = {"k": config.K, "world_models": list(world_models), "primary_world_model": primary_world,
              "primary_cohort": config.PRIMARY_COHORT, "lam": config.LAMBDA, "n_boot": config.N_BOOT,
              "decided": {**decided, "world_models": list(world_models)},
              "arms": {"raw": "evaluated", "v1": "evaluated", "a1": "evaluated", "a1s": rules.SKIPPED},
              "primary": x["log_loss_change"], "cohorts": cohort_reports, "policies": described,
              "holm_t5_a1_minus_v1": families,
              "rules": rules.evaluate(decided, x["log_loss_change"], x["t5_a1_minus_v1"], x["drift"], x["drift_top_diagnosis"],
                                      x["applications"]["ungated"], repairs)}
    tables = {(policy.name, world): parts[policy]["rows"][(world, config.K)] for policy in loaded for world in world_models}
    return report, tables


@register("e4_analysis")
def run(ctx):
    cohorts.no_test_split(ctx)
    decided = cohorts.study(ctx)
    repairs = json.loads(Path(bound(ctx, "repairs")).read_text())
    loaded = {policy: load(ctx, policy) for policy in config.POLICIES}
    report, tables = analyse(loaded, decided, repairs, ctx.manifest["seeds"]["analysis"])
    report = {"stage": ctx.stage_id, **report}
    (ctx.out_dir / "tables").mkdir(exist_ok=True)
    for (policy, world), rows in tables.items():
        (ctx.out_dir / "tables" / f"{policy}.{world}.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    (ctx.out_dir / "analysis.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    private = {value for records, _, _ in loaded.values() for r in records for value in (r["fingerprint"], r["patient_id"])}
    export.approve(ctx, ctx.stage_id + ".json", public(report), private)
