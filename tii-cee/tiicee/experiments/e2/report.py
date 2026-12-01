"""One reader's results as a record of names and numbers: the card's measurements with their intervals, and the calls.

The record is an aggregate. It holds no row, and every key and string in it passes the pipeline's
export guard (tiicee.pipeline.export_guard), so the same file serves on the cluster and in
results/E2. Tests are named by their position in the twin's list. Per world model (W0, and W4, the
reader as its own sampler):

    first         the first decision point (A1): tau_B absolute, R0's own, and relative to R0 (intervals on the
                  log scale, and the three geometric means under "tau_b"); location
                  incoherence at tau_B for both and their difference; responsiveness, the exact budget and the
                  reader's own budget; how the searches ended; the same by rendering and by selector, with
                  each selector's own intervals of the two quantities the calls rest on
    calls         the regime calls: scale, drift, unresponsive (rules.py), over both selectors together
    first_points  what those calls rest on, per selector: the tests trajectories start with, and whether every
                  patient starts with the same one. The random selector gives each patient its own order (A2), so
                  its first test differs by patient. Greedy information gain starts every patient with the same
                  test by construction, so its rows are one decision point per rendering and add no
                  patient-to-patient variation to an interval
    profile       per step, the means of the coordinates: the secondary diagnostic of A1
    points        means over every decision point: the audit quantities, the two probes, the identity's terms,
                  the one-step regrets
    log_loss      exact expected log loss of the raw read; each layer's change; CEE-Scale against projection alone
    repairs       the E1 judgments of projection and of CEE-Scale
    applications  how often the ungated projection gains and loses (no gate is fitted in E2)
    regret        per agent, raw and repaired: the replayed utility and regret by component in the declared order
                  selection, reading, commitment, with the other order beside it
    k_error       W4 only: K draws against the exact form

and for the reader as a whole: the slopes p_abnormal and p_normal at the first decision points (A1), the
sensitivity to rendering and to the order of history items, and whether any regime call holds.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from tiicee import regime_extension
from tiicee.experiments.e2 import collect, config, intervals, measure, paths, rules

FIRST = ("log_tau_b", "log_tau_b_r0", "kl_inc_at_tau_b", "kl_inc_at_tau_b_r0", "kl_inc", "drift_l1", "responsiveness",
         "exact_budget", "own_budget", "probe_unavailable")
PROFILE = ("log_tau_b", "log_tau_b_r0", "kl_inc_at_tau_b", "kl_inc_at_tau_b_r0", "kl_inc", "responsiveness", "exact_budget",
           "clipped", "clipped_r0", "search_converged", "converged")
POINTS = ("kl_inc", "kl_inc_at_tau_b", "drift_l1", "responsiveness", "exact_budget", "probe_unavailable", "probe_reexposure",
          "gain", "gain_prior", "gain_world_model", "regret_raw", "regret_repaired")
LAYERS = ("stateless", "stateful", "stateless_scale", "stateful_scale")


def _mean(values):
    """The mean of the finite entries, or None when there is none."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else None


def _first(cfg, p: dict, world: str) -> dict:
    here = p["step"] == 0
    unit = p["unit"][here]

    def interval(metric, minus=None):
        name = f"{world}/first/{metric}" + (f"-{minus}" if minus else "")
        return intervals.mean(p[metric][here], unit, cfg, name, None if minus is None else p[minus][here])

    def split(index, names):
        out = {}
        for i, name in enumerate(names):
            part = here & (p[index] == i)
            out[name] = {"log_tau_b": _mean(p["log_tau_b"][part]), "log_tau_b_r0": _mean(p["log_tau_b_r0"][part]),
                         "log_tau_b_relative": _mean(p["log_tau_b"][part] - p["log_tau_b_r0"][part]),
                         "kl_inc_at_tau_b": _mean(p["kl_inc_at_tau_b"][part]), "exact_budget": _mean(p["exact_budget"][part])}
        return out

    out = {metric: interval(metric) for metric in FIRST}
    out["log_tau_b_relative"] = interval("log_tau_b", "log_tau_b_r0")
    out["tau_b"] = {name: math.exp(out[metric]["estimate"]) for name, metric in     # geometric means, for reading
                    (("reader", "log_tau_b"), ("r0", "log_tau_b_r0"), ("relative", "log_tau_b_relative"))}
    out["kl_inc_at_tau_b_difference"] = interval("kl_inc_at_tau_b", "kl_inc_at_tau_b_r0")
    margin = p["responsiveness"][here] - cfg.unresponsive * p["exact_budget"][here]
    out["responsiveness_margin"] = intervals.mean(margin, unit, cfg, f"{world}/first/responsiveness_margin")
    out["shares"] = {name: float(p[name][here].mean()) for name in ("clipped", "clipped_r0", "fallback", "fallback_r0",
                                                                    "search_converged", "search_converged_r0")}
    out["shares"]["unconverged_at_tau_b"] = float(np.isnan(p["kl_inc_at_tau_b"][here]).mean())
    out["shares"]["unconverged_at_tau_b_r0"] = float(np.isnan(p["kl_inc_at_tau_b_r0"][here]).mean())
    out["by_template"], out["by_selector"] = split("template", cfg.templates), split("selector", cfg.selectors)
    for i, selector in enumerate(cfg.selectors):
        part, tag = here & (p["selector"] == i), f"{world}/first/{selector}/"
        out["by_selector"][selector]["intervals"] = {
            "log_tau_b_relative": intervals.mean(p["log_tau_b"][part], p["unit"][part], cfg, tag + "log_tau_b-log_tau_b_r0",
                                                 p["log_tau_b_r0"][part]),
            "kl_inc_at_tau_b_difference": intervals.mean(p["kl_inc_at_tau_b"][part], p["unit"][part], cfg,
                                                         tag + "kl_inc_at_tau_b-kl_inc_at_tau_b_r0", p["kl_inc_at_tau_b_r0"][part])}
    return out


def first_points(cfg, p: dict) -> dict:
    """Per selector, the tests its trajectories start with and whether every patient starts with the same one."""
    out = {}
    for i, selector in enumerate(cfg.selectors):
        tests = sorted(int(test) for test in np.unique(p["test"][(p["step"] == 0) & (p["selector"] == i)]))
        out[selector] = {"tests": tests, "shared_by_every_unit": len(tests) == 1}
    return out


def _calls(cfg, world: str, first: dict) -> dict:
    shares = first["shares"]
    return {"scale": rules.scale(cfg, world, first["log_tau_b_relative"], first["own_budget"], first["exact_budget"],
                                 shares["clipped"], shares["clipped_r0"]),
            "drift": rules.drift(first["kl_inc_at_tau_b_difference"], shares["unconverged_at_tau_b"], shares["unconverged_at_tau_b_r0"]),
            "unresponsive": rules.unresponsive(cfg, first["responsiveness"], first["exact_budget"])}


def _regret(cfg, e: dict, world: str) -> dict:
    def interval(metric, minus=None):
        name = f"{world}/episodes/{metric}" + (f"-{minus}" if minus else "")
        return intervals.mean(e[metric], e["unit"], cfg, name, None if minus is None else e[minus])

    out = {}
    for agent in measure.AGENTS:
        own, both = f"utility_{agent}", f"utility_{agent}_both"
        parts = {"selection": interval(f"selection_{agent}"),
                 "reading": interval(f"utility_{agent}_reading", own),
                 "commitment": interval(both, f"utility_{agent}_reading")}
        total = sum(part["estimate"] for part in parts.values())
        out[agent] = {"utility": interval(own), "utility_references": interval(both), "requests": interval(f"requests_{agent}"),
                      **parts, "total": total,
                      "shares": {name: part["estimate"] / total for name, part in parts.items()} if total > 1e-9 else None,
                      "other_order": {"commitment": interval(f"utility_{agent}_commitment", own),
                                      "reading": interval(both, f"utility_{agent}_commitment")}}
    return out


def world_report(cfg, measured: dict, world: str) -> dict:
    """The record of one reader under one world model, from tiicee.experiments.e2.measure.run."""
    p, e = measured["points"], measured["episodes"]
    unit, steps = p["unit"], int(p["step"].max()) + 1
    defined = {"probe_reexposure": p["step"] >= 1}      # the probe exists from the second step on: only those points enter it

    def interval(metric, minus=None):
        name = f"{world}/points/{metric}" + (f"-{minus}" if minus else "")
        where = defined.get(metric, slice(None))
        return intervals.mean(p[metric][where], unit[where], cfg, name, None if minus is None else p[minus][where])

    first = _first(cfg, p, world)
    changes = {layer: interval("change_" + layer) for layer in LAYERS}
    against_projection = {track: interval(f"change_{track}_scale", "change_" + track) for track in config.TRACKS}
    gained = p["gain"][np.isfinite(p["gain"])]
    out = {
        "first": first, "calls": _calls(cfg, world, first), "first_points": first_points(cfg, p),
        "profile": {metric: [_mean(p[metric][p["step"] == t]) for t in range(steps)] for metric in PROFILE},
        "points": {**{metric: interval(metric) for metric in POINTS}, "identity_error_max": float(p["identity_error"].max()),
                   "n": int(unit.size)},
        "log_loss": {"raw": interval("loss_raw"), "change": changes, "scale_against_projection": against_projection},
        "repairs": rules.repairs(cfg, changes, against_projection),
        "applications": {"converged_share": float(p["converged"].mean()),
                         "beneficial_share": float((gained > 0).mean()) if gained.size else None,
                         "harmful_share": float((gained < 0).mean()) if gained.size else None},
        "regret": _regret(cfg, e, world),
    }
    if world == "W4":
        out["k_error"] = {f"k{k}": {"tv": interval(f"k{k}_tv"), "kl_inc": interval(f"k{k}_kl_inc_error")} for k in cfg.k_draws}
    return out


def slopes(cfg, found: dict, stored: dict) -> dict:
    """A1: the first-decision-point temper by result kind, p_abnormal on class-pointing findings and p_normal on
    the nonspecific finding, fitted with a shared class term (tiicee.regime_extension.slopes). One fit per
    distinct first decision point; the means weight each by the share of trajectories that start there."""
    model = next(iter(found.values())).model
    mask = regime_extension.abnormal(model)
    fits = []
    for point in measure.first_reads(cfg, found, stored):
        fitted = regime_extension.slopes(model, point["test"], point["reads"], point["w0"], mask)
        fits.append({"template": point["template"], "selector": point["selector"], "test": point["test"], "share": point["share"], **fitted})
    out = {"fits": fits}
    for name in ("p_abnormal", "p_normal"):
        known = [(fit["share"], fit[name]) for fit in fits if fit[name] is not None]
        out[name] = sum(share * value for share, value in known) / sum(share for share, _ in known) if known else None
    return out


def reader_report(cfg, found: dict, stored: dict, identity: dict) -> dict:
    """Everything E2 reports for one reader. identity names it (reader key, model, revision, readout and whatever
    its run recorded), in guard-safe names."""
    model = next(iter(found.values())).model
    worlds = {world: measure.run(cfg, found, stored, world) for world in config.WORLDS}
    report = {"experiment": "E2", "config": cfg.name, **identity, "units": int(stored["now"].shape[0]),
              "templates": list(cfg.templates), "selectors": list(cfg.selectors), "horizon": int(stored["now"].shape[3]),
              "tests": len(model.tests), "track": cfg.track, "scale_variant": cfg.scale_variant,
              "worlds": {world: world_report(cfg, measured, world) for world, measured in worlds.items()},
              "slopes": slopes(cfg, found, stored)}
    tv, patients = measure.rendering_tv(cfg, stored)
    order = worlds["W0"]["points"]
    turned = order["step"] >= 2             # a history has an order to reverse from the third step on
    report["sensitivity"] = {"rendering_tv": intervals.mean(tv, patients, cfg, "sensitivity/rendering_tv"),
                             "order_tv": intervals.mean(order["order_tv"][turned], order["unit"][turned], cfg, "sensitivity/order_tv")}
    report["regimes"] = {world: {call: found_call["verdict"] for call, found_call in section["calls"].items()}
                         for world, section in report["worlds"].items()}
    report["distinguishable"] = rules.distinguishable({world: section["calls"] for world, section in report["worlds"].items()})
    report["limits"] = list(rules.LIMITS)
    return _finite(report)


def analyze(cfg, record: dict, directory) -> dict:
    """One reader's record from the directory its run wrote: reader.json, which names it, and patients/.

    A run may cover only the first patients of the configuration; the record is then about those, and says so.
    Outputs scored along other paths than `record` are refused before anything is read from them: their arrays
    would be laid over the wrong trajectories.
    """
    identity = json.loads((Path(directory) / "reader.json").read_text())
    if identity.get("paths_sha256") != paths.digest(record):
        raise ValueError("the reader's outputs follow other paths than the stored ones")
    here = dataclasses.replace(cfg, n_patients=identity["units"])
    found = paths.trajectories(here)
    mine = paths.build(here, found)
    if mine["fingerprints"] != record["fingerprints"][:here.n_patients] or any(
            mine["selectors"][s] != record["selectors"][s][:here.n_patients] for s in cfg.selectors):
        raise ValueError("the reader's patients are not the first patients of the stored paths")
    return reader_report(here, found, collect.load(Path(directory) / "patients", here.n_patients), identity)


def verdicts(cfg, reports: dict) -> dict:
    """The panel at a glance, from the readers' records: each reader's calls and repairs, and the kill rule."""
    readers = {key: {"model": found.get("model"), "readout": found.get("readout"), "units": found["units"],
                     "regimes": found["regimes"], "distinguishable": found["distinguishable"],
                     "repairs": {world: {name: section["repairs"][name] for name in ("projection_present", "scale_present")}
                                 for world, section in found["worlds"].items()}}
               for key, found in reports.items()}
    calls = {key: {world: section["calls"] for world, section in found["worlds"].items()} for key, found in reports.items()}
    # The same for every reader of a whole run. A reader limited to its first patients starts at fewer tests, so
    # the points are those of the reader that covers the most patients.
    points = max(reports.values(), key=lambda found: found["units"])["worlds"]["W0"]["first_points"] if reports else {}
    return {"experiment": "E2", "config": cfg.name, "track": cfg.track, "scale_variant": cfg.scale_variant,
            "random_order": cfg.random_order, "first_points": points,
            "readers": readers, "kill": rules.kill(cfg, calls), "limits": list(rules.LIMITS)}


def _finite(value):
    """The record with numpy scalars made plain and anything not finite made None, so it is valid JSON everywhere."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value
