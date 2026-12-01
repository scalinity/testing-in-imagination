"""The decision rules of E2 (specification 10.2 as amended by A1) on intervals written by hand, at their edges."""
import math

import pytest

from tiicee.cee import FLOOR
from tiicee.experiments.e2 import config, report, rules

CFG = config.card()
BAND = math.log(1.01)


def interval(estimate, lo=None, hi=None):
    return {"estimate": estimate, "lo": estimate if lo is None else lo, "hi": estimate if hi is None else hi}


def scale(relative, world="W0", own=0.2, exact=0.2, clipped=0.0, clipped_r0=0.0):
    return rules.scale(CFG, world, relative, interval(own), interval(exact), clipped, clipped_r0)


def test_the_band_is_the_error_bound_of_two_searches_at_one_percent():
    assert CFG.band == BAND and rules.RESOLUTION == FLOOR == 1e-6 and rules.NO_CHANGE == 1e-9


@pytest.mark.parametrize("lo, hi, verdict, direction", [
    (0.02, 0.05, True, "over"),                 # wholly above the band
    (-0.05, -0.02, True, "under"),              # wholly below it
    (0.5 * BAND, 0.05, False, None),            # reaches into the band from above
    (-0.05, -0.5 * BAND, False, None),
    (-0.05, 0.05, False, None),                 # straddles it
    (-0.001, 0.001, False, None),               # inside it
    (BAND, 0.05, False, None),                  # an end exactly on the band's edge is not outside
    (-0.05, -BAND, False, None),
])
def test_scale_regime_needs_the_whole_interval_outside_the_band(lo, hi, verdict, direction):
    found = scale(interval((lo + hi) / 2, lo, hi))
    assert (found["status"], found["verdict"], found["direction"], found["reasons"]) == ("evaluated", verdict, direction, [])
    assert found["band_log"] == BAND


def test_a_clipped_search_of_the_reader_or_of_r0_leaves_the_scale_call_not_identified():
    wide = interval(0.7)
    for clipped, clipped_r0 in ((0.001, 0.0), (0.0, 0.001), (1.0, 1.0)):
        for world in config.WORLDS:
            found = scale(wide, world, clipped=clipped, clipped_r0=clipped_r0)
            assert (found["status"], found["verdict"], found["reasons"], found["direction"]) == ("not_identified", None, ["search_clipped"], None)


def test_under_w4_a_reader_whose_own_budget_is_under_five_percent_is_not_identified():
    wide = interval(0.7)
    assert scale(wide, "W4", own=0.0099, exact=0.2)["reasons"] == ["own_budget_below_threshold"]
    assert scale(wide, "W4", own=0.0101, exact=0.2)["verdict"] is True                  # 5% of 0.2 is 0.01
    assert scale(wide, "W0", own=0.0, exact=0.2)["verdict"] is True                     # the condition is W4's alone
    assert scale(wide, "W4", own=0.0, exact=0.2, clipped=0.5)["reasons"] == ["own_budget_below_threshold", "search_clipped"]


@pytest.mark.parametrize("lo, verdict", [(1e-3, True), (2 * FLOOR, True), (FLOOR, False), (1e-9, False), (0.0, False), (-1e-3, False)])
def test_drift_regime_needs_the_difference_from_r0_above_what_the_floor_itself_moves(lo, verdict):
    found = rules.drift(interval(lo + 1e-4, lo, lo + 2e-4), 0.0, 0.0)
    assert found == {"status": "evaluated", "verdict": verdict, "reasons": [], "resolution": FLOOR}


def test_drift_is_not_identified_when_a_projection_at_tau_b_did_not_converge():
    for unconverged, unconverged_r0 in ((0.01, 0.0), (0.0, 0.01)):
        found = rules.drift(interval(0.5), unconverged, unconverged_r0)
        assert (found["status"], found["verdict"], found["reasons"]) == ("not_identified", None, ["projection_unconverged"])


def test_unresponsive_is_responsiveness_below_five_percent_of_the_exact_budget():
    assert rules.unresponsive(CFG, interval(0.0099), interval(0.2))["verdict"] is True
    assert rules.unresponsive(CFG, interval(0.0101), interval(0.2))["verdict"] is False
    limit = 0.05 * 0.2
    at_the_limit = rules.unresponsive(CFG, interval(limit), interval(0.2))
    assert at_the_limit == {"status": "evaluated", "verdict": False, "limit": limit}       # at the limit is not below it


def test_an_effect_needs_the_interval_clear_of_zero_by_more_than_rounding():
    assert rules.effect(interval(-0.02, -0.03, -0.01)) == "improves" and rules.effect(interval(0.02, 0.01, 0.03)) == "harms"
    assert rules.effect(interval(0.0, -0.01, 0.01)) == rules.effect(interval(-0.02, -0.04, 0.0)) == "no_detectable_effect"
    assert rules.effect(interval(1e-12)) == rules.effect(interval(-1e-12)) == "no_detectable_effect"
    assert rules.effect(interval(2e-9)) == "harms" and rules.effect(interval(-2e-9)) == "improves"


def test_repairs_follow_the_e1_rules_on_the_track_e1_chose():
    better, worse, flat = interval(-0.05, -0.06, -0.04), interval(0.05, 0.04, 0.06), interval(0.0, -0.01, 0.01)
    changes = {"stateless": flat, "stateful": better, "stateless_scale": better, "stateful_scale": better}
    found = rules.repairs(CFG, changes, {"stateless": better, "stateful": flat})
    assert found["track"] == "stateful" and found["projection"] == {"stateless": "no_detectable_effect", "stateful": "improves"}
    assert found["projection_present"] is True
    assert found["scale"]["stateless"] == {"against_raw": "improves", "against_projection": "improves", "present": True}
    assert found["scale"]["stateful"] == {"against_raw": "improves", "against_projection": "no_detectable_effect", "present": False}
    assert found["scale_present"] is False                                               # it must beat both comparators
    assert rules.repairs(CFG, {**changes, "stateful": worse}, {"stateless": better, "stateful": better})["projection_present"] is False
    assert rules.repairs(CFG, changes, {"stateless": worse, "stateful": better})["scale_present"] is True


# ---------------------------------------------------------------------------------------------
# The kill rule
# ---------------------------------------------------------------------------------------------
def calls(scale_call=False, drift_call=False, unresponsive_call=False, status="evaluated"):
    return {world: {"scale": {"verdict": scale_call, "status": status}, "drift": {"verdict": drift_call, "status": "evaluated"},
                    "unresponsive": {"verdict": unresponsive_call, "status": "evaluated"}} for world in config.WORLDS}


PANEL = config.primary(CFG)


def test_a_reader_is_distinguishable_when_any_call_holds_under_either_world_model():
    assert not rules.distinguishable(calls())
    assert rules.distinguishable(calls(scale_call=True)) and rules.distinguishable(calls(drift_call=True))
    assert rules.distinguishable(calls(unresponsive_call=True))
    one = calls()
    one["W4"]["drift"]["verdict"] = True
    assert rules.distinguishable(one)
    assert not rules.distinguishable(calls(scale_call=None, status="not_identified"))    # not identified is not a call


def test_the_claim_is_killed_only_when_the_whole_panel_is_present_and_no_reader_is_distinguishable():
    nothing = {key: calls() for key in PANEL}
    found = rules.kill(CFG, nothing)
    assert (found["status"], found["killed"], found["missing"]) == ("evaluated", True, [])
    assert found["distinguishable"] == {key: False for key in PANEL}
    one = {**nothing, "m7": calls(drift_call=True)}
    assert rules.kill(CFG, one)["killed"] is False and rules.kill(CFG, one)["distinguishable"]["m7"] is True


def test_a_missing_reader_leaves_the_rule_open_unless_another_is_already_distinguishable():
    partial = {key: calls() for key in PANEL if key != "m9"}                             # a blocked model
    found = rules.kill(CFG, partial)
    assert (found["status"], found["killed"], found["missing"]) == ("incomplete", None, ["m9"])
    partial["m2"] = calls(scale_call=True)
    found = rules.kill(CFG, partial)
    assert (found["status"], found["killed"], found["missing"]) == ("evaluated", False, ["m9"])
    assert rules.kill(CFG, {}) == {"status": "incomplete", "killed": None, "distinguishable": {}, "missing": list(PANEL),
                                   "with_a_call_not_identified": []}


def test_the_verbalized_readout_takes_no_part():
    nothing = {key: calls() for key in PANEL}
    assert rules.kill(CFG, {**nothing, "m4v": calls(drift_call=True)})["killed"] is True
    assert "m4v" not in rules.kill(CFG, {**nothing, "m4v": calls(drift_call=True)})["distinguishable"]
    open_call = {**nothing, "m4v": calls(scale_call=None, status="not_identified")}       # nor does a call it could not make
    assert (rules.kill(CFG, open_call)["killed"], rules.kill(CFG, open_call)["with_a_call_not_identified"]) == (True, [])


def test_a_call_that_is_not_identified_leaves_the_rule_open_unless_another_reader_is_distinguishable():
    """A1's "not identified" says a call was not made. It does not say the reader is like R0, so it cannot kill."""
    nothing = {key: calls() for key in PANEL}
    open_call = {**nothing, "m3": calls(scale_call=None, status="not_identified")}
    found = rules.kill(CFG, open_call)
    assert (found["status"], found["killed"], found["missing"]) == ("not_identified", None, [])
    assert found["with_a_call_not_identified"] == ["m3"] and found["distinguishable"] == {key: False for key in PANEL}
    every = {key: calls(scale_call=None, status="not_identified") for key in PANEL}       # a panel clipped throughout
    assert (rules.kill(CFG, every)["status"], rules.kill(CFG, every)["killed"]) == ("not_identified", None)
    found = rules.kill(CFG, {**open_call, "m7": calls(drift_call=True)})                  # one distinguishable reader settles it
    assert (found["status"], found["killed"], found["with_a_call_not_identified"]) == ("evaluated", False, ["m3"])
    partial = {key: value for key, value in open_call.items() if key != "m9"}             # a missing reader is named first
    found = rules.kill(CFG, partial)
    assert (found["status"], found["killed"], found["missing"], found["with_a_call_not_identified"]) == ("incomplete", None, ["m9"], ["m3"])


def test_the_panels_first_points_are_those_of_the_reader_that_covers_the_most_patients():
    """A reader limited to its first patients starts at fewer tests than a whole run does, whichever is listed first."""
    def record(units, tests):
        return {"units": units, "regimes": {}, "distinguishable": False,
                "worlds": {world: {"calls": calls()[world], "repairs": {"projection_present": False, "scale_present": False},
                                   "first_points": {"rand": {"tests": tests, "shared_by_every_unit": False}}}
                           for world in config.WORLDS}}
    found = report.verdicts(CFG, {"m1": record(4, [2, 5]), "m2": record(1000, [0, 2, 5, 7]), "m3": record(6, [2, 5, 7])})
    assert found["first_points"] == {"rand": {"tests": [0, 2, 5, 7], "shared_by_every_unit": False}}
    assert [found["readers"][key]["units"] for key in ("m1", "m2", "m3")] == [4, 1000, 6]
    assert report.verdicts(CFG, {})["first_points"] == {}
