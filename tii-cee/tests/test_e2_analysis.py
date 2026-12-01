"""E2's measurements and per-reader record, held to readers whose regime is known and to the CEE library.

The twin's Bayes reader and its simulated R4 readers go through the collection and the stored arrays
exactly as a language model would. What the analysis then says about each is known in advance: R0
is indistinguishable from R0, a likelihood power of 2 reads as tau_B twice R0's, a drift as location
incoherence, a reader that never moves as unresponsive.
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from test_e2_support import Fixed, TwinReader, TwinWorld, collected, twin_reader
from tiicee import cee
from tiicee.experiments.e2 import collect, config, measure, paths, prompts, report
from tiicee.lm.fake import FakeScorer
from tiicee.lm.reader import LMReader, LMWorldModel
from tiicee.pipeline import export_guard
from tiicee.twin import world_models

CFG = config.tiny(n_patients=24, horizon=3)
READERS = ("r0", "over", "under", "fixed", "entrench", "still")
LOG2 = math.log(2.0)


@pytest.fixture(scope="module")
def setting():
    found = paths.trajectories(CFG)
    return paths.context(CFG).twin("full"), found, paths.build(CFG, found)


@pytest.fixture(scope="module")
def stored(setting):
    twin = setting[0]
    out = {name: collected(CFG, TwinReader(twin_reader(twin, name))) for name in READERS if name != "still"}
    out["still"] = collected(CFG, Fixed(twin.model.prior))
    return out


@pytest.fixture(scope="module")
def reports(setting, stored):
    return {name: report.reader_report(CFG, setting[1], stored[name], {"reader": name, "readout": "logit"}) for name in READERS}


def first(found, world, name):
    return found["worlds"][world]["first"][name]


# ---------------------------------------------------------------------------------------------
# Known readers
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("world", config.WORLDS)
def test_the_bayes_reader_is_indistinguishable_from_r0(reports, world):
    found = reports["r0"]
    section = found["worlds"][world]
    relative = first(found, world, "log_tau_b_relative")
    # tau_B = 1 sits on the search's grid, so two searches of the same pair can end one bracket apart. That is
    # what A1's band is for: the whole interval lies inside it.
    assert all(abs(relative[end]) < CFG.band for end in ("lo", "estimate", "hi"))
    assert abs(first(found, world, "log_tau_b")["estimate"]) < math.log(1.01)          # absolute tau_B: 1 up to the search
    assert found["regimes"][world] == {"scale": False, "drift": False, "unresponsive": False} and not found["distinguishable"]
    assert all(call["status"] == "evaluated" for call in section["calls"].values())
    for layer, change in section["log_loss"]["change"].items():
        # Projection leaves a coherent pair alone (E1's no-harm limit). CEE-Scale finds tau_B to 1%, so it moves
        # R0 by what that tolerance allows and no more (RESEARCH_LEDGER.md, D-CEE item 2).
        assert abs(change["estimate"]) < (1e-5 if layer.endswith("scale") else 1e-9), layer
    assert section["repairs"]["projection"] == {"stateless": "no_detectable_effect", "stateful": "no_detectable_effect"}
    assert section["points"]["probe_unavailable"]["estimate"] < 1e-12 and section["points"]["probe_reexposure"]["estimate"] < 1e-12
    assert section["points"]["identity_error_max"] < 1e-9
    assert first(found, world, "responsiveness")["estimate"] == pytest.approx(first(found, world, "exact_budget")["estimate"], rel=1e-9)
    assert found["slopes"]["p_abnormal"] == pytest.approx(1.0) and found["slopes"]["p_normal"] == pytest.approx(1.0)
    assert found["sensitivity"]["rendering_tv"]["estimate"] == 0.0 and found["sensitivity"]["order_tv"]["estimate"] < 1e-12
    regret = section["regret"]["raw"]
    assert regret["reading"]["estimate"] == 0.0                                         # its beliefs are already R0's
    assert section["regret"]["repaired"]["commitment"]["estimate"] == pytest.approx(0.0, abs=1e-12)   # CEE-Commit under W0 is the reference


@pytest.mark.parametrize("world", config.WORLDS)
@pytest.mark.parametrize("name, power, direction", [("over", 2.0, "over"), ("under", 0.5, "under")])
def test_a_likelihood_power_reads_as_that_multiple_of_r0s_tau_b(reports, world, name, power, direction):
    found = reports[name]
    relative = first(found, world, "log_tau_b_relative")
    assert abs(relative["estimate"] - math.log(power)) < math.log(1.01)                 # within the band of two searches
    call = found["worlds"][world]["calls"]["scale"]
    assert call == {"status": "evaluated", "verdict": True, "band_log": CFG.band, "reasons": [], "direction": direction}
    assert found["regimes"][world] == {"scale": True, "drift": False, "unresponsive": False} and found["distinguishable"]
    assert found["slopes"]["p_abnormal"] == pytest.approx(power) and found["slopes"]["p_normal"] == pytest.approx(power)
    assert all(fit["p_abnormal"] == pytest.approx(power) for fit in found["slopes"]["fits"])
    starts = found["worlds"][world]["first_points"]
    assert len(found["slopes"]["fits"]) == len(CFG.templates) * sum(len(v["tests"]) for v in starts.values())   # one fit per start
    assert sum(fit["share"] for fit in found["slopes"]["fits"]) == pytest.approx(len(CFG.templates) * len(CFG.selectors))


@pytest.mark.parametrize("world", config.WORLDS)
def test_projection_harms_the_scale_readers_and_shrinking_repairs_the_over_reactive_one(reports, world):
    """E1's negative controls and its scale repair, seen again at E2's decision points."""
    over, under = reports["over"]["worlds"][world]["repairs"], reports["under"]["worlds"][world]["repairs"]
    assert over["projection"] == under["projection"] == {"stateless": "harms", "stateful": "harms"}
    assert over["track"] == "stateful" and not over["projection_present"]
    assert over["scale"]["stateful"] == {"against_raw": "improves", "against_projection": "improves", "present": True}
    assert over["scale_present"] and not under["scale_present"]                           # shrink-only cannot amplify


@pytest.mark.parametrize("world", config.WORLDS)
@pytest.mark.parametrize("name", ["fixed", "entrench"])
def test_a_drift_reads_as_location_incoherence_and_projection_repairs_it(reports, world, name):
    found = reports[name]
    section = found["worlds"][world]
    assert found["regimes"][world] == {"scale": False, "drift": True, "unresponsive": False}
    difference = first(found, world, "kl_inc_at_tau_b_difference")
    assert difference["lo"] > 1e-3 and first(found, world, "kl_inc_at_tau_b_r0")["estimate"] < 1e-6
    assert section["repairs"]["projection"] == {"stateless": "improves", "stateful": "improves"} and section["repairs"]["projection_present"]
    assert section["points"]["probe_unavailable"]["lo"] > 0                              # a drift moves on UNAVAILABLE too
    assert section["points"]["gain"]["estimate"] > 0 and section["applications"]["beneficial_share"] > 0.5
    assert found["slopes"]["p_abnormal"] == pytest.approx(1.0)                           # the shared class term keeps drift out


def test_with_an_order_per_patient_the_random_selectors_first_point_interval_has_width(setting, reports):
    """Amendment A2. Patients start the random selector at different tests, so a first-decision-point quantity
    varies from patient to patient and its interval has width. Greedy information gain starts every patient at
    CT by construction: its rows are one decision point, and the record says so beside the calls."""
    twin, _, record = setting
    tests = twin.model.tests
    starts = {selector: [paths.of_patient(record, i)[selector][0][0] for i in range(CFG.n_patients)] for selector in CFG.selectors}
    assert len(set(starts["rand"])) > 5 and set(starts["ig"]) == {"CT"}
    for world in config.WORLDS:
        section = reports["fixed"]["worlds"][world]
        assert section["first_points"] == {
            "rand": {"tests": sorted({tests.index(test) for test in starts["rand"]}), "shared_by_every_unit": False},
            "ig": {"tests": [tests.index("CT")], "shared_by_every_unit": True}}
        by_selector = section["first"]["by_selector"]
        random, greedy = (by_selector[selector]["intervals"]["kl_inc_at_tau_b_difference"] for selector in ("rand", "ig"))
        assert random["lo"] < random["estimate"] < random["hi"] and random["hi"] - random["lo"] > 1e-4
        assert greedy["hi"] - greedy["lo"] < 1e-12 and greedy["units"] == random["units"] == CFG.n_patients   # no width beyond rounding
        together = first(reports["fixed"], world, "kl_inc_at_tau_b_difference")
        assert together["hi"] - together["lo"] > 1e-4 and together["n"] == random["n"] + greedy["n"]
        assert set(by_selector["rand"]["intervals"]) == {"log_tau_b_relative", "kl_inc_at_tau_b_difference"}

    # With one order for every patient, the reading before A2, every patient starts at the same test and the
    # same interval has no width at all.
    one = config.tiny(n_patients=24, horizon=3, random_order="seed")
    before = report.reader_report(one, paths.trajectories(one), collected(one, TwinReader(twin_reader(twin, "fixed"))), {"reader": "fixed"})
    assert before["worlds"]["W0"]["first_points"]["rand"] == {"tests": [tests.index("Complete Blood Count")], "shared_by_every_unit": True}
    for selector in one.selectors:
        interval = before["worlds"]["W0"]["first"]["by_selector"][selector]["intervals"]["kl_inc_at_tau_b_difference"]
        assert interval["hi"] - interval["lo"] < 1e-12 and interval["estimate"] > 1e-3


def test_a_reader_that_never_moves_is_unresponsive_and_its_scale_is_not_identified(reports):
    found = reports["still"]
    for world in config.WORLDS:
        calls = found["worlds"][world]["calls"]
        assert calls["unresponsive"]["verdict"] is True and first(found, world, "responsiveness")["estimate"] < 1e-12
        assert calls["scale"]["status"] == "not_identified" and calls["scale"]["verdict"] is None
        assert "search_clipped" in calls["scale"]["reasons"] and first(found, world, "shares")["clipped"] == 1.0
    assert found["worlds"]["W0"]["calls"]["scale"]["reasons"] == ["search_clipped"]
    assert found["worlds"]["W4"]["calls"]["scale"]["reasons"] == ["own_budget_below_threshold", "search_clipped"]
    assert found["distinguishable"] and found["regimes"]["W0"]["scale"] is None


def test_under_w4_r0_is_read_with_the_readers_own_outcome_distribution(setting, stored):
    """With a wrong outcome distribution in W4's place, absolute tau_B moves for the reader and for R0 alike,
    and the reader's value against R0 does not: for an R4 reader it is its likelihood power under any world
    model (RESEARCH_LEDGER.md, D-REGIME validation, review F002)."""
    twin, found, _ = setting
    wrong = collected(CFG, TwinReader(twin_reader(twin, "over")), TwinWorld(world_models.temperature(twin, 0.5)))
    assert all(np.array_equal(wrong[field], stored["over"][field], equal_nan=True) for field in collect.FIELDS if field != "w4")
    assert not np.allclose(wrong["w4"], stored["over"]["w4"], equal_nan=True)
    here = report.reader_report(CFG, found, wrong, {"reader": "over"})
    assert here["worlds"]["W0"] == report.reader_report(CFG, found, stored["over"], {"reader": "over"})["worlds"]["W0"]
    shift = first(here, "W4", "log_tau_b_r0")["estimate"] - first(here, "W0", "log_tau_b_r0")["estimate"]
    assert abs(shift) > 0.05                                                             # R0's own tau_B under this W4
    assert first(here, "W4", "log_tau_b")["estimate"] - first(here, "W0", "log_tau_b")["estimate"] == pytest.approx(shift, abs=math.log(1.01))
    assert abs(first(here, "W4", "log_tau_b_relative")["estimate"] - LOG2) < math.log(1.01)
    assert here["regimes"]["W4"] == {"scale": True, "drift": False, "unresponsive": False}
    assert here["worlds"]["W4"]["calls"]["scale"]["direction"] == "over"
    points = here["worlds"]["W4"]["points"]
    assert abs(points["gain_world_model"]["estimate"]) > 1e-3 and points["identity_error_max"] < 1e-9   # the identity, with a wrong world model

    # R0 itself under this W4: its absolute tau_B is off 1 and its pair is incoherent, and neither is called,
    # because both calls are read against R0. Read alone, each would misfire on the Bayes reader.
    bayes = collected(CFG, TwinReader(twin_reader(twin, "r0")), TwinWorld(world_models.temperature(twin, 0.5)))
    bayes = report.reader_report(CFG, found, bayes, {"reader": "r0"})
    assert abs(first(bayes, "W4", "log_tau_b")["estimate"]) > CFG.band and first(bayes, "W4", "kl_inc_at_tau_b")["estimate"] > 1e-3
    assert first(bayes, "W4", "kl_inc_at_tau_b_difference")["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert bayes["regimes"]["W4"] == {"scale": False, "drift": False, "unresponsive": False} and not bayes["distinguishable"]
    assert first(here, "W4", "kl_inc_at_tau_b")["estimate"] > 1e-3                        # the over-reactive reader's too, and no drift is called


# ---------------------------------------------------------------------------------------------
# Against the library, one decision point at a time
# ---------------------------------------------------------------------------------------------
def exact_point(twin, history, test):
    """(W0's weights over the six outcomes, P*(class, outcome | history, test), the exact budget)."""
    m = twin.model
    outcomes, lik = twin.class_predictive(history, test)
    joint = np.zeros((len(m.classes), len(m.outcomes)))
    joint[:, [m.outcomes.index(o) for o in outcomes]] = twin.true_posterior(history)[:, None] * lik
    return joint.sum(0), joint, twin.true_information(history, test)


def loss(joint, posteriors) -> float:
    return -float(sum(joint[y, o] * math.log(posteriors[o, y]) for y in range(joint.shape[0]) for o in range(joint.shape[1]) if joint[y, o] > 0))


@pytest.mark.parametrize("name", ["fixed", "over"])
@pytest.mark.parametrize("world", config.WORLDS)
def test_decision_point_quantities_are_the_librarys(setting, stored, name, world):
    twin, found, record = setting
    m, arrays = twin.model, stored[name]
    p = measure.run(CFG, found, arrays, world)["points"]
    n, checked = CFG.n_patients, 0
    for s, selector in enumerate(CFG.selectors):
        for i, c, t in ((0, 0, 0), (5, 1, 1), (17, 2, 2), (23, 0, 2)):
            path = paths.of_patient(record, i)[selector]
            history, (test, outcome) = path[:t], path[t]
            a = m.tests.index(test)
            weights, joint, budget = exact_point(twin, history, test)
            if world == "W4":
                weights = arrays["w4"][i, c, s, t, a]
            prior, reads = arrays["now"][i, c, s, t], arrays["reads"][i, c, s, t, a]
            at = np.flatnonzero((p["selector"] == s) & (p["step"] == t) & (p["template"] == c) & (p["unit"] == i))
            assert len(at) == 1
            projection = cee.project(prior, weights, reads)
            scaled = cee.tau_budget(prior, weights, reads, budget, cee.VARIANT_BOUNDS["two-sided"])
            assert p["exact_budget"][at[0]] == pytest.approx(budget, abs=1e-12)
            # The same search. Where the answer sits on its grid (a likelihood power of 2 gives tau_B = 2), rounding
            # decides the bracket, and the two results are then one final bracket apart: log(2) / 128.
            apart = abs(p["log_tau_b"][at[0]] - math.log(scaled.tau))
            assert apart < 1e-9 or apart == pytest.approx(math.log(2) / 128, abs=1e-9)
            assert bool(p["clipped"][at[0]]) == (scaled.path in ("clipped_low", "clipped_high"))
            assert p["kl_inc"][at[0]] == pytest.approx(projection.kl_inc, abs=1e-9) and projection.converged
            assert p["responsiveness"][at[0]] == pytest.approx(cee.responsiveness(weights, reads), abs=1e-12)
            assert p["drift_l1"][at[0]] == pytest.approx(np.abs(cee.drift(prior, weights, reads)).sum(), abs=1e-12)
            assert p["probe_unavailable"][at[0]] == pytest.approx(cee.reaction_kl(prior, reads[-1]), abs=1e-12)
            raw = loss(joint, cee.floor_norm(reads))
            assert p["loss_raw"][at[0]] == pytest.approx(raw, abs=1e-12)
            assert p["change_stateless"][at[0]] == pytest.approx(loss(joint, projection.corrected) - raw, abs=1e-9)
            terms = cee.gain_terms(projection.prior, projection.weights, projection.u, projection.log_z, twin.true_posterior(history), joint.sum(0))
            assert p["gain"][at[0]] == pytest.approx(terms.total, abs=1e-9)
            assert p["gain_prior"][at[0]] == pytest.approx(terms.prior_calibration, abs=1e-9)
            assert p["gain_world_model"][at[0]] == pytest.approx(terms.world_model, abs=1e-9)
            shrunk = cee.scale(prior, weights, reads, budget, CFG.scale_variant)
            # 1e-8: the projection at tau_B stops at a marginal violation of 1e-8, in the library and in its batch form
            assert p["change_stateless_scale"][at[0]] == pytest.approx(loss(joint, shrunk.repaired) - raw, abs=1e-8)
            if t >= 1:
                assert p["probe_reexposure"][at[0]] == pytest.approx(cee.reaction_kl(prior, arrays["again"][i, c, s, t]), abs=1e-12)
            else:
                assert np.isnan(p["probe_reexposure"][at[0]])
            checked += 1
    assert checked == 8 and len(p["unit"]) == len(CFG.selectors) * len(CFG.templates) * n * CFG.horizon


def test_the_stateful_track_is_the_librarys_step_by_step(setting, stored):
    twin, found, record = setting
    m, arrays = twin.model, stored["entrench"]
    p = measure.run(CFG, found, arrays, "W0")["points"]
    for i, s in ((3, 0), (11, 1)):
        path = paths.of_patient(record, i)[CFG.selectors[s]]
        tracked = shrunk = cee.floor_norm(arrays["now"][i, 0, s, 0])
        for t, (test, outcome) in enumerate(path):
            a, o = m.tests.index(test), m.outcomes.index(outcome)
            weights, joint, budget = exact_point(twin, path[:t], test)
            prior, reads = arrays["now"][i, 0, s, t], arrays["reads"][i, 0, s, t, a]
            at = np.flatnonzero((p["selector"] == s) & (p["step"] == t) & (p["template"] == 0) & (p["unit"] == i))[0]
            raw = loss(joint, cee.floor_norm(reads))
            for name, belief, scaling in (("change_stateful", tracked, None), ("change_stateful_scale", shrunk, (budget, CFG.scale_variant))):
                after = np.array([cee.stateful_step(belief, prior, weights, reads, real_index=k, scale=scaling).belief for k in range(6)])
                assert p[name][at] == pytest.approx(loss(joint, after) - raw, abs=1e-9), (name, t)
            tracked = cee.stateful_step(tracked, prior, weights, reads, real_index=o).belief
            shrunk = cee.stateful_step(shrunk, prior, weights, reads, real_index=o, scale=(budget, CFG.scale_variant)).belief


def test_the_raw_agents_replay_is_its_episode_on_the_stored_path(setting, stored):
    twin, found, record = setting
    m, arrays = twin.model, stored["fixed"]
    e = measure.run(CFG, found, arrays, "W0")["episodes"]
    patients = twin.sample_patients(CFG.n_patients, CFG.seed, CFG.split)
    for s, selector in enumerate(CFG.selectors):
        for i in range(CFG.n_patients):
            path = paths.of_patient(record, i)[selector]
            beliefs = [arrays["now"][i, 1, s, t] for t in range(CFG.horizon)]
            last_test, last_outcome = path[-1]
            beliefs.append(arrays["reads"][i, 1, s, CFG.horizon - 1, m.tests.index(last_test), m.outcomes.index(last_outcome)])
            stop = next((t for t in range(CFG.horizon) if beliefs[t].max() >= CFG.threshold), CFG.horizon)
            utility = float(m.classes[int(np.argmax(beliefs[stop]))] == patients[i].diagnosis) - CFG.lam * sum(
                twin.charged_cost(test, outcome) for test, outcome in path[:stop])
            at = np.flatnonzero((e["selector"] == s) & (e["template"] == 1) & (e["unit"] == i))[0]
            assert e["utility_raw"][at] == pytest.approx(utility, abs=1e-12) and e["requests_raw"][at] == stop
    assert e["utility_raw_reading"].mean() > e["utility_raw"].mean()                     # R0's beliefs are worth more
    assert set(np.unique(e["requests_repaired"])) <= set(range(CFG.horizon + 1))


def replayed(twin, arrays, path, diagnosis, i, c, s) -> dict:
    """One row's episode quantities under W0, from the library and the twin: one decision point and one candidate
    test at a time, with none of measure.py's arrays. The formulas are those of E1's points.py docstring."""
    m, lam, bayes = twin.model, CFG.lam, twin_reader(twin, "r0")
    tracked = cee.floor_norm(arrays["now"][i, c, s, 0])                  # the repaired agent's belief: the stateful track
    beliefs, stops, regrets, charged = {"raw": [], "repaired": [], "r0": []}, [], [], []

    def regret(found):                                                   # found: per candidate test, (score, true net value)
        score, value = max(found, key=lambda pair: pair[0])
        return max(max(v for _, v in found), 0.0) - (value if score > 0 else 0.0)

    for t, (test, outcome) in enumerate(path):
        history = path[:t]
        now, truth = arrays["now"][i, c, s, t], twin.true_posterior(history)
        prior = cee.floor_norm(now)
        raw, repaired, reference = [], [], []
        for candidate in twin.eligible(history):
            a = m.tests.index(candidate)
            weights, joint, _ = exact_point(twin, history, candidate)
            reads = arrays["reads"][i, c, s, t, a]
            cost = lam * (1.0 - weights[-1]) * m.cost_norm[a]            # expected charged cost: UNAVAILABLE is free

            def worth(held, after):                                      # true net value to an agent that holds these beliefs
                return sum(joint[int(np.argmax(after[o])), o] for o in range(len(m.outcomes))) - truth[int(np.argmax(held))] - cost

            floored = cee.floor_norm(reads)
            imagined = np.array([cee.stateful_step(tracked, now, weights, reads, real_index=o).belief for o in range(len(m.outcomes))])
            raw.append((cee.entropy(prior) - weights @ cee.entropy(floored) - cost, worth(prior, floored)))
            repaired.append((weights @ imagined.max(1) - tracked.max() - cost, worth(tracked, imagined)))
            reference.append(worth(truth, np.array([bayes.read(history, candidate, o) for o in m.outcomes])))
            if candidate == test:
                taken = floored[m.outcomes.index(outcome)], imagined[m.outcomes.index(outcome)]
        for name, belief in (("raw", prior), ("repaired", tracked), ("r0", truth)):
            beliefs[name].append(belief)
        stops.append({"raw": prior.max() >= CFG.threshold, "raw_reading": truth.max() >= CFG.threshold,
                      "repaired": max(score for score, _ in repaired) <= 0, "repaired_reading": max(score for score, _ in repaired) <= 0,
                      "reference_raw": max(value for _, value in raw) <= 0, "reference_repaired": max(value for _, value in repaired) <= 0,
                      "reference_r0": max(reference) <= 0})
        regrets.append({"raw": regret(raw), "repaired": regret(repaired)})
        charged.append(twin.charged_cost(test, outcome))
        last, tracked = taken
    for name, belief in (("raw", last), ("repaired", tracked), ("r0", twin.true_posterior(path))):
        beliefs[name].append(belief)

    def episode(held, rule):
        requests = next((t for t in range(len(path)) if stops[t][rule]), len(path))
        return float(m.classes[int(np.argmax(beliefs[held][requests]))] == diagnosis) - lam * sum(charged[:requests]), requests

    out = {}
    for agent in measure.AGENTS:
        out[f"utility_{agent}"], requests = episode(agent, agent)
        out[f"requests_{agent}"] = requests
        out[f"utility_{agent}_reading"] = episode("r0", agent + "_reading")[0]
        out[f"utility_{agent}_commitment"] = episode(agent, "reference_" + agent)[0]
        out[f"utility_{agent}_both"] = episode("r0", "reference_r0")[0]
        out[f"selection_{agent}"] = sum(regrets[t][agent] for t in range(requests))
    return out


@pytest.mark.parametrize("name", ["fixed", "over"])
def test_both_agents_replays_and_their_counterfactuals_are_the_librarys_step_by_step(setting, stored, name):
    """The repaired agent, the swaps of reading and of commitment, and the selection regret, each against its own
    calculation: a stop rule turned around, or the wrong belief or cost handed to a swap, shows here."""
    twin, found, record = setting
    arrays = stored[name]
    e = measure.run(CFG, found, arrays, "W0")["episodes"]
    patients = twin.sample_patients(CFG.n_patients, CFG.seed, CFG.split)
    for s, selector in enumerate(CFG.selectors):
        for i, c in ((0, 0), (7, 1), (15, 2), (22, 1)):
            expected = replayed(twin, arrays, paths.of_patient(record, i)[selector], patients[i].diagnosis, i, c, s)
            at = np.flatnonzero((e["selector"] == s) & (e["template"] == c) & (e["unit"] == i))[0]
            assert set(expected) == set(e) - {"unit", "template", "selector"}
            for quantity, value in expected.items():
                assert e[quantity][at] == pytest.approx(value, abs=1e-9), (quantity, selector, i)


# ---------------------------------------------------------------------------------------------
# W4's K draws, the sensitivities, and the record itself
# ---------------------------------------------------------------------------------------------
def test_k_draws_approach_the_exact_form_and_are_the_same_draws_every_time(setting, stored, reports):
    errors = reports["fixed"]["worlds"]["W4"]["k_error"]
    assert list(errors) == ["k4", "k8", "k16", "k32"] and "k_error" not in reports["fixed"]["worlds"]["W0"]
    tv = [errors[k]["tv"]["estimate"] for k in errors]
    assert tv == sorted(tv, reverse=True) and tv[-1] < tv[0] / 2 and tv[0] < 0.5
    assert errors["k4"]["kl_inc"]["estimate"] > errors["k32"]["kl_inc"]["estimate"] > 0
    again = measure.run(CFG, setting[1], stored["fixed"], "W4")["points"]
    once = measure.run(CFG, setting[1], stored["fixed"], "W4")["points"]
    assert np.array_equal(again["k8_tv"], once["k8_tv"])
    assert set(np.unique(np.round(again["k4_tv"] * 4, 6) % 0.25)) != {0.0}              # distances to an exact form, not between samples
    # A patient's draws do not depend on how many patients follow it: the first half of the patients, read alone.
    half = config.tiny(n_patients=12, horizon=3)
    alone = measure.run(half, paths.trajectories(half), {field: values[:12] for field, values in stored["fixed"].items()}, "W4")["points"]
    first = again["unit"] < 12
    assert np.array_equal(alone["unit"], again["unit"][first]) and np.array_equal(alone["template"], again["template"][first])
    assert np.allclose(alone["k32_tv"], again["k32_tv"][first], rtol=0, atol=1e-12)


def test_a_draw_never_lands_on_an_outcome_of_weight_zero(setting, stored, monkeypatch):
    """The first outcome is given no weight, and every draw is the lowest a generator can return. Each draw is
    then the first outcome that has weight, so the K draws are 1 minus that weight away from the exact form.
    Were a draw to land on the first outcome, the distance would be 1."""
    w4 = stored["fixed"]["w4"].copy()
    w4[..., 4] += w4[..., 0]                    # its weight goes to another outcome; entries that do not exist stay NaN
    w4[..., 0] *= 0.0
    monkeypatch.setattr(measure, "stream", lambda *key: SimpleNamespace(random=lambda shape: np.zeros(shape)))
    p = measure.run(CFG, setting[1], {**stored["fixed"], "w4": w4}, "W4")["points"]
    start = p["step"] == 0                      # at the empty history no outcome's weight is vanishingly small
    assert all((p[f"k{k}_tv"][start] < 1.0 - 1e-9).all() for k in CFG.k_draws)


def test_a_language_model_reader_shows_its_sensitivity_to_rendering_and_order(setting):
    twin, found, record = setting
    scorer = FakeScorer()
    readers = {t: LMReader(scorer, twin.model.classes, prompts.belief(twin, t), prompts.extend) for t in CFG.templates}
    worlds = {t: LMWorldModel(scorer, prompts.outcome(twin, t), prompts.options(twin)) for t in CFG.templates}
    collector = collect.Collector(CFG, twin.model, readers, worlds)
    arrays = collector.run([paths.of_patient(record, i) for i in range(CFG.n_patients)])
    fake = {field: np.stack([a[field] for a in arrays]) for field in collect.FIELDS}
    found_report = report.reader_report(CFG, found, fake, {"reader": "fake", "readout": "logit"})
    sensitivity = found_report["sensitivity"]
    assert sensitivity["rendering_tv"]["lo"] > 0.05 and sensitivity["order_tv"]["lo"] > 0.05
    assert sensitivity["rendering_tv"]["units"] == CFG.n_patients
    assert sensitivity["rendering_tv"]["n"] == CFG.n_patients * len(CFG.selectors) * CFG.horizon
    assert sensitivity["order_tv"]["n"] == CFG.n_patients * len(CFG.selectors) * len(CFG.templates) * (CFG.horizon - 2)
    # Steps where a probe does not exist are not entries left out: left_out counts only values that should be there.
    shown_again = found_report["worlds"]["W0"]["points"]["probe_reexposure"]
    assert sensitivity["order_tv"]["left_out"] == shown_again["left_out"] == 0
    assert shown_again["n"] == CFG.n_patients * len(CFG.selectors) * len(CFG.templates) * (CFG.horizon - 1)
    by_template = found_report["worlds"]["W4"]["first"]["by_template"]
    assert list(by_template) == list(CFG.templates) and len({v["log_tau_b"] for v in by_template.values()}) == 3
    assert json.dumps(found_report, allow_nan=False)


def test_the_record_is_an_aggregate_the_export_guard_accepts(reports):
    for name, found in reports.items():
        export_guard.check_aggregate(found)                                              # raises on a forbidden key or a sentence
        assert json.loads(json.dumps(found, allow_nan=False)) == found, name
        assert (found["experiment"], found["units"], found["horizon"], found["tests"]) == ("E2", CFG.n_patients, CFG.horizon, 12)
        assert found["limits"] == ["history_dependent_distortion_not_seen", "result_dependent_distortion_follows_outcome_frequencies"]
        for world in config.WORLDS:
            section = found["worlds"][world]
            assert set(section) == {"first", "calls", "first_points", "profile", "points", "log_loss", "repairs", "applications", "regret"} | (
                {"k_error"} if world == "W4" else set())
            assert all(len(values) == CFG.horizon for values in section["profile"].values())
            assert set(section["log_loss"]["change"]) == {"stateless", "stateful", "stateless_scale", "stateful_scale"}
            assert set(section["calls"]) == {"scale", "drift", "unresponsive"}
            # How the searches behind tau_B ended is stated beside every call (RESEARCH_LEDGER.md, review of the M2
            # code, F004). A1 makes a clipped search "not identified"; a fallback or an unconverged one is reported.
            assert set(section["first"]["shares"]) == {"clipped", "clipped_r0", "fallback", "fallback_r0", "search_converged",
                                                       "search_converged_r0", "unconverged_at_tau_b", "unconverged_at_tau_b_r0"}
            assert all(0.0 <= share <= 1.0 for share in section["first"]["shares"].values())
            assert first(found, world, "log_tau_b")["units"] == CFG.n_patients
            assert first(found, world, "log_tau_b")["n"] == CFG.n_patients * len(CFG.templates) * len(CFG.selectors)
            assert set(section["regret"]) == {"raw", "repaired"}
            for agent in section["regret"].values():
                if agent["shares"] is not None:
                    assert sum(agent["shares"].values()) == pytest.approx(1.0)
                declared = agent["reading"]["estimate"] + agent["commitment"]["estimate"]
                other = agent["other_order"]["commitment"]["estimate"] + agent["other_order"]["reading"]["estimate"]
                assert declared == pytest.approx(other, abs=1e-12)                       # both orders end at the references


def test_intervals_are_reproducible_and_resample_patients(setting, stored):
    found = setting[1]
    once = report.reader_report(CFG, found, stored["fixed"], {"reader": "fixed"})
    assert once == report.reader_report(CFG, found, stored["fixed"], {"reader": "fixed"})
    change = once["worlds"]["W0"]["log_loss"]["change"]["stateful"]
    assert change["lo"] < change["estimate"] < change["hi"] and change["units"] == CFG.n_patients and change["left_out"] == 0
    other = report.reader_report(config.tiny(n_patients=24, horizon=3, analysis_seed=7), found, stored["fixed"], {"reader": "fixed"})
    assert other["worlds"]["W0"]["log_loss"]["change"]["stateful"]["estimate"] == change["estimate"]
    assert other["worlds"]["W0"]["log_loss"]["change"]["stateful"]["lo"] != change["lo"]


def test_incomplete_or_foreign_outputs_are_refused(setting, stored):
    found = setting[1]
    # One patient's entry in one rendering, selector and step, in each field a measurement reads there. The two
    # probes exist from steps 1 and 2 on, and W4's outcome distribution is read under W4.
    for field, step, world in (("now", 0, "W0"), ("reads", 1, "W0"), ("again", 1, "W0"), ("reversed", 2, "W0"), ("w4", 1, "W4")):
        broken = {name: values.copy() for name, values in stored["over"].items()}
        broken[field][2, 1, 0, step] = np.nan
        with pytest.raises(ValueError, match="incomplete"):
            measure.run(CFG, found, broken, world)
    with pytest.raises(ValueError, match="not this configuration"):
        measure.run(CFG, found, {field: values[:5] for field, values in stored["over"].items()}, "W0")
    with pytest.raises(ValueError, match="unknown world"):
        measure.run(CFG, found, stored["over"], "W2")
