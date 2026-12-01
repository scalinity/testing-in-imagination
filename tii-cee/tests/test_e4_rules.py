"""The decision rules of EXPERIMENT_CARDS/E4.md (tiicee/experiments/e4/rules.py), on hand-set aggregates."""
import pytest

from tiicee.experiments.e4 import rules

DECIDED = {"f1": True, "world_models": ("w3", "w4"), "track": "stateful", "variant": "shrink-only", "g2b": True, "g2c": False}
VERIFIED = {"section_8_3_verified": True, "section_8_5_verified": True}
IMPROVES = {"estimate": -0.02, "ci": [-0.03, -0.01]}
FLAT = {"ci": [-0.001, 0.002]}
MOVING = [FLAT, {"ci": [0.004, 0.02]}, FLAT, {"ci": [-0.03, -0.01]}]
TOP = {"ci": [-0.08, -0.05]}  # the drift at the reader's own most likely diagnosis


def test_g3_needs_the_improving_interval_the_t5_point_estimate_and_both_repairs():
    met = rules.g3(IMPROVES, {"delta_t5": 0.0}, VERIFIED)
    assert met == {"status": "evaluated", "met": True, "primary_improves": True, "t5_not_below_v1": True, **VERIFIED}
    assert rules.g3({"ci": [-0.03, 0.0]}, {"delta_t5": 1.0}, VERIFIED)["met"] is False        # the interval must exclude 0
    assert rules.g3({"ci": [0.01, 0.03]}, {"delta_t5": 1.0}, VERIFIED)["met"] is False        # and on the improving side
    assert rules.g3(IMPROVES, {"delta_t5": -0.1}, VERIFIED)["met"] is False                   # A1's T5 below V1's
    for repairs in ({**VERIFIED, "section_8_5_verified": False}, {"section_8_3_verified": True},
                    {**VERIFIED, "section_8_3_verified": "yes"}, {}):
        found = rules.g3(IMPROVES, {"delta_t5": 2.0}, repairs)
        assert found["met"] is False and found["primary_improves"] and found["t5_not_below_v1"], repairs
    assert rules.g3({"ci": None}, {"delta_t5": 2.0}, VERIFIED) == {"status": "incomplete", "met": None, **VERIFIED}


def test_the_claim_is_killed_by_a_harmful_interval_or_by_no_measurable_violation():
    assert rules.kill(IMPROVES, MOVING, FLAT) == {"status": "evaluated", "killed": False, "primary_harmful": False, "violation_measurable": True}
    assert rules.kill({"ci": [0.001, 0.02]}, MOVING, FLAT)["killed"] is True
    quiet = rules.kill(IMPROVES, [FLAT] * 4, FLAT)
    assert quiet["killed"] is True and quiet["violation_measurable"] is False
    assert rules.kill({"ci": [-0.01, 0.01]}, MOVING, FLAT)["killed"] is False  # no detectable effect is not a kill
    for missing in ([], [FLAT, None, FLAT, FLAT], [{"ci": None}] * 4):
        assert rules.kill(IMPROVES, missing, TOP) == {"status": "incomplete", "killed": None}
    for missing in (None, {"ci": None}):  # the fifth interval is read like the other four
        assert rules.kill(IMPROVES, MOVING, missing) == {"status": "incomplete", "killed": None}


def test_a_drift_only_at_the_readers_own_most_likely_diagnosis_is_a_measurable_violation():
    """Amendment A2: any of the five intervals, each at 95% and not adjusted for there being five."""
    shown = rules.kill(IMPROVES, [FLAT] * 4, TOP)
    assert shown == {"status": "evaluated", "killed": False, "primary_harmful": False, "violation_measurable": True}
    assert rules.kill(IMPROVES, [FLAT] * 4, {"ci": [0.0001, 0.02]})["violation_measurable"] is True   # in either direction
    assert rules.kill(IMPROVES, [FLAT] * 4, {"ci": [0.0, 0.02]})["violation_measurable"] is False     # an interval that reaches 0 does not exclude it
    assert rules.kill({"ci": [0.001, 0.02]}, [FLAT] * 4, TOP)["killed"] is True                       # a harmful interval kills whatever is measured


def test_a4_is_triggered_at_twenty_percent_harmful_applications():
    assert rules.a4({"applications": 100, "harmful": 20, "beneficial": 70})["triggered"] is True
    below = rules.a4({"applications": 1000, "harmful": 199, "beneficial": 801})
    assert below["triggered"] is False and below["harmful_share"] == pytest.approx(0.199) and below["threshold"] == 0.20
    assert rules.a4({"applications": 0, "harmful": 0, "beneficial": 0}) == {"status": "incomplete", "triggered": None}


def test_a1s_is_skipped_by_g2c_and_the_layer_is_projection_only():
    assert rules.a1s(DECIDED) == {"status": "SKIPPED BY GATE", "gate": "G2c", "reason": "g2c_not_met", "variant": "shrink-only"}
    assert rules.layer_rule(DECIDED) == {"status": "evaluated", "layer": "projection_only", "reason": "g2c_not_met", "track": "stateful"}
    for rule in (rules.a1s, rules.layer_rule):
        with pytest.raises(RuntimeError, match="A1s must be implemented"):
            rule({**DECIDED, "g2c": True})


def test_no_regime_is_called_and_every_rule_is_reported():
    found = rules.evaluate(DECIDED, IMPROVES, {"delta_t5": 1.5}, MOVING, FLAT, {"applications": 10, "harmful": 1, "beneficial": 9}, VERIFIED)
    assert set(found) == {"a1s", "layer", "g3", "kill", "a4", "regime_call"}
    assert found["regime_call"]["status"] == "not_made" and found["g3"]["met"] and not found["kill"]["killed"]
    assert found["a4"]["triggered"] is False
