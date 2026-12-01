"""The decision rules of EXPERIMENT_CARDS/E4.md, as deterministic code over the analysis's aggregates.

Written before any E4 run. Each rule states the card's sentence and the reading the code implements
where the sentence leaves a choice open. No rule looks at anything but its arguments, and no rule
compares T5 to choose a layer or an arm (specification 14.2).

Shared readings:
- "The primary interval" is the 95% paired bootstrap interval of the mean change in log loss of the
  final belief, A1 minus raw, on cohort X, admissions resampled within folds; A1 under the primary
  world model at K = 32 and lambda 1. A negative change is an improvement.
- A rule whose interval could not be assessed is not evaluated: status "incomplete", verdict None.
"""
from __future__ import annotations

from tiicee.experiments.e4 import config

REPAIRS = ("section_8_3_verified", "section_8_5_verified")
SKIPPED = "SKIPPED BY GATE"


def a1s(decided) -> dict:
    """Card: arm A1s (CEE-Read and CEE-Scale) is evaluated only if G2c passed. G2c was not met, so
    the arm is recorded as skipped by that gate. Were G2c recorded as met, this code could not
    supply the arm, and says so instead of leaving it out."""
    if decided["g2c"]:
        raise RuntimeError("gate G2c is recorded as met: arm A1s must be implemented before E4 is analysed")
    return {"status": SKIPPED, "gate": "G2c", "reason": "g2c_not_met", "variant": decided["variant"]}


def layer_rule(decided) -> dict:
    """Card: "scale-and-projection if G2c passed and the scale stage's cross-fitted realized gain on
    cohort X has a 95% interval above 0; otherwise projection only." With G2c not met the second
    condition is never reached."""
    a1s(decided)
    return {"status": "evaluated", "layer": "projection_only", "reason": "g2c_not_met", "track": decided["track"]}


def g3(primary, t5, repairs) -> dict:
    """Card: "the primary interval excludes 0 in the improving direction, A1's T5 is not below V1's in
    point estimate on cohort X, and the repairs of sections 8.3 and 8.5 are verified." The repairs
    are an input: each must be recorded as verified, exactly true."""
    verified = {name: repairs.get(name) is True for name in REPAIRS}
    if primary.get("ci") is None or t5.get("delta_t5") is None:
        return {"status": "incomplete", "met": None, **verified}
    improves, not_below = primary["ci"][1] < 0, t5["delta_t5"] >= 0
    return {"status": "evaluated", "met": bool(improves and not_below and all(verified.values())),
            "primary_improves": bool(improves), "t5_not_below_v1": bool(not_below), **verified}


def kill(primary, drift, top) -> dict:
    """Card: "the primary interval excludes 0 in the harmful direction, or no measurable violation."
    Amendment A2: a violation of conservation of expected evidence is measurable when, on cohort X,
    any of five 95% intervals of a mean drift (imagined mean minus belief, at each step) excludes 0:
    one per diagnosis (`drift`), and one at the reader's own most likely diagnosis (`top`). The
    intervals are not adjusted for there being five. The fifth is there because a reader that moves
    too far, or not far enough, drifts in a direction that follows its belief, so its drift by
    diagnosis can average to zero over a cohort while the violation stands."""
    intervals = [*(drift or ()), top]
    if primary.get("ci") is None or not drift or any(found is None or found.get("ci") is None for found in intervals):
        return {"status": "incomplete", "killed": None}
    harmful = primary["ci"][0] > 0
    measurable = any(found["ci"][0] > 0 or found["ci"][1] < 0 for found in intervals)
    return {"status": "evaluated", "killed": bool(harmful or not measurable), "primary_harmful": bool(harmful),
            "violation_measurable": bool(measurable)}


def a4(applications) -> dict:
    """Card: "A4 trigger for E5: at least 20% harmful applications in this replay." Read on cohort X
    under the primary world model: the share of ungated applications of CEE-Read whose realized
    gain is negative."""
    total = applications["applications"]
    if not total:
        return {"status": "incomplete", "triggered": None}
    share = applications["harmful"] / total
    return {"status": "evaluated", "triggered": bool(share >= config.HARMFUL_SHARE), "harmful_share": share,
            "threshold": config.HARMFUL_SHARE}


def evaluate(decided, primary, t5, drift, top, applications, repairs) -> dict:
    return {"a1s": a1s(decided), "layer": layer_rule(decided), "g3": g3(primary, t5, repairs), "kill": kill(primary, drift, top),
            "a4": a4(applications),
            # Amendment A1: the coordinates are descriptive; clinical data has no R0, so no regime is called.
            "regime_call": {"status": "not_made", "reason": "no_r0_on_clinical_data",
                            "limit": "history_dependent_distortion_not_visible"}}
