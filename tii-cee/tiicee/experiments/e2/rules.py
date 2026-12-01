"""The decision rules of the E2 card (specification 10.2) as amended by A1, as code over one reader's intervals.

Written before the first run. Each rule states the card's sentence and, where that sentence leaves
a choice open, the reading the code implements. A rule sees intervals and shares only (dicts with
"estimate", "lo", "hi" from tiicee.experiments.e2.intervals), never a row. More than one regime
may hold for a reader. Every call is made per world model, W0 and W4, at the first decision point
of each trajectory: the empty history and the test the selector requests there. Both selectors'
trajectories enter a call together. The random selector gives each patient its own order (amendment
A2), so its first test differs by patient; greedy information gain starts every patient with the
same test by construction, and the record says so beside the calls (report.first_points).

The coordinate's limit, stated wherever a regime map is drawn (A1): it cannot see a distortion that
depends on the history, and for one that depends on the result it follows the outcome frequencies
(RESEARCH_LEDGER.md, "D-REGIME extension").
"""
from __future__ import annotations

from tiicee.cee import FLOOR
from tiicee.experiments.e2 import config

# A difference in location incoherence is called only above the probability floor. The floor alone gives a
# coherent reader a KL_inc of about 5e-8 at tau_B (D-REGIME validation, R0 under W0), so a smaller difference
# is the floor's effect or rounding, not a measurement.
RESOLUTION = FLOOR
NO_CHANGE = 1e-9            # nats: the E1 card's no-harm limit for a change in expected log loss
LIMITS = ("history_dependent_distortion_not_seen", "result_dependent_distortion_follows_outcome_frequencies")
CALLS = ("scale", "drift", "unresponsive")


def scale(cfg, world: str, relative: dict, own_budget: dict, exact_budget: dict, clipped: float, clipped_r0: float) -> dict:
    """A1: scale regime if the paired 95% interval of log tau_B(reader) - log tau_B(R0) lies wholly outside
    +-log(1.01). Not identified: under W4, the reader's own budget under its sampler is below 5% of the exact
    budget; or any first-decision-point search of the reader or of R0 ends clipped at 1/8 or 16.

    Reading: the budget condition compares the two means over the first decision points. direction is "over"
    when the reader's tau_B is above R0's (it reacts more than the test can justify), "under" when below.
    """
    reasons = []
    if world == "W4" and own_budget["estimate"] < cfg.unresponsive * exact_budget["estimate"]:
        reasons.append("own_budget_below_threshold")
    if clipped > 0 or clipped_r0 > 0:
        reasons.append("search_clipped")
    out = {"band_log": cfg.band, "reasons": reasons, "direction": None}
    if reasons:
        return {"status": "not_identified", "verdict": None, **out}
    over, under = relative["lo"] > cfg.band, relative["hi"] < -cfg.band
    return {"status": "evaluated", "verdict": bool(over or under), **out, "direction": "over" if over else "under" if under else None}


def drift(difference: dict, unconverged: float, unconverged_r0: float) -> dict:
    """Card: drift regime if the interval of location incoherence at tau_B lies above the same quantity for R0
    under identical sampling.

    Reading: the paired 95% interval of KL_inc at tau_B (reader) minus KL_inc at tau_B (R0), same patients,
    renderings, paths and world model, lies above RESOLUTION. KL_inc exists only for a converged projection,
    so if one at tau_B did not converge at any first decision point, for the reader or for R0, the call is
    not identified.
    """
    if unconverged > 0 or unconverged_r0 > 0:
        return {"status": "not_identified", "verdict": None, "reasons": ["projection_unconverged"], "resolution": RESOLUTION}
    return {"status": "evaluated", "verdict": bool(difference["lo"] > RESOLUTION), "reasons": [], "resolution": RESOLUTION}


def unresponsive(cfg, responsiveness: dict, exact_budget: dict) -> dict:
    """Card: unresponsive if responsiveness is below 5% of the exact budget.

    Reading: the mean responsiveness over the first decision points against 5% of the mean exact budget there.
    """
    limit = cfg.unresponsive * exact_budget["estimate"]
    return {"status": "evaluated", "verdict": bool(responsiveness["estimate"] < limit), "limit": limit}


def effect(change: dict) -> str:
    """E1's reading of "improves with the paired 95% interval excluding 0", for a change in expected log loss.
    A change within NO_CHANGE of 0 is no change: without it, rounding alone would be called an effect."""
    return "improves" if change["hi"] < -NO_CHANGE else "harms" if change["lo"] > NO_CHANGE else "no_detectable_effect"


def repairs(cfg, changes: dict, against_projection: dict) -> dict:
    """Card: repairs are judged by the E1 rules.

    Projection (E1-B): present when the exact expected log loss falls with the paired 95% interval excluding 0.
    Scale (E1-D): present when the scaled layer improves on both comparators, the raw read and projection
    alone. Both are read on the track E1-B chose; the other track is reported.
    changes maps a layer to the interval of its loss minus the raw loss; against_projection maps a track to
    the interval of its scaled loss minus its projected loss.
    """
    out = {"track": cfg.track, "projection": {}, "scale": {}}
    for track in config.TRACKS:
        out["projection"][track] = effect(changes[track])
        both = (effect(changes[track + "_scale"]), effect(against_projection[track]))
        out["scale"][track] = {"against_raw": both[0], "against_projection": both[1], "present": both == ("improves", "improves")}
    out["projection_present"] = out["projection"][cfg.track] == "improves"
    out["scale_present"] = out["scale"][cfg.track]["present"]
    return out


def distinguishable(regimes: dict) -> bool:
    """Whether any regime call holds for a reader, under either world model. regimes: world -> call -> record."""
    return any(record["verdict"] is True for calls in regimes.values() for record in calls.values())


def kill(cfg, regimes: dict) -> dict:
    """Card: the result that kills the claim is every reader indistinguishable from R0, so there is nothing to audit.

    Reading: a reader is distinguishable when at least one regime call holds for it under W0 or W4, and
    indistinguishable when every one of its calls was evaluated and none holds. A call that is not identified
    (A1) is neither: it was not made, so it cannot say that a reader is like R0. The rule is about the panel
    with its primary readout; the verbalized readout is reported and takes no part. The claim stands as soon as
    one present reader is distinguishable. It is killed only when every reader of the panel is present, every
    call was evaluated, and none holds. Otherwise the rule is not decided: "incomplete" with a reader missing
    (a blocked model), "not_identified" with a call not identified. regimes: reader -> world -> call.
    """
    panel = config.primary(cfg)
    present = [key for key in panel if key in regimes]
    missing = [key for key in panel if key not in regimes]
    found = {key: distinguishable(regimes[key]) for key in present}
    unidentified = sorted(key for key in present
                          if any(record["status"] != "evaluated" for calls in regimes[key].values() for record in calls.values()))
    if any(found.values()):
        killed, status = False, "evaluated"
    elif missing or not present:
        killed, status = None, "incomplete"
    elif unidentified:
        killed, status = None, "not_identified"
    else:
        killed, status = True, "evaluated"
    return {"status": status, "killed": killed, "distinguishable": found, "missing": missing,
            "with_a_call_not_identified": unidentified}
