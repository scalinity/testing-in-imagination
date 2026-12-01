"""One admission's CEE quantities, track and arms (tiicee/experiments/e4/layer.py), on hand-built readings
of a small exact model: four diagnoses, tests with two outcomes that are equally likely under a uniform belief."""
import numpy as np
import pytest

from tiicee import cee
from tiicee.experiments.e4 import analysis, config, layer, rules
from tiicee.experiments.e4.calibration import Calibration

CLASSES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")
IDENTITY = Calibration(np.zeros(4), 1.0)
UTILITY = layer.utility_of({c: 10 for c in CLASSES}, CLASSES)  # equal class counts: the identity utility
COSTS = {"normalized": {"ct": 0.13, "ultrasound": 0.12}, "usd": {"ct": 1300.0, "ultrasound": 1200.0}}
CT = np.array([[0.8, 0.6, 0.4, 0.2], [0.2, 0.4, 0.6, 0.8]])          # P(outcome | diagnosis), outcomes in rows
ULTRASOUND = np.array([[0.7, 0.3, 0.7, 0.3], [0.3, 0.7, 0.3, 0.7]])


def posterior(belief, likelihood):
    q = belief * likelihood
    return q / q.sum(-1, keepdims=True)


def log(values):
    return np.log(values).tolist()


def record(distort=lambda q, b: q, label="appendicitis", outcomes=(0,), worlds=("w3",), tests=("CT", "Ultrasound"), exact=False):
    """An admission that reads `tests` in order with the given real outcomes; `distort` turns the exact
    posterior into the reader's (the same for real and imagined results). The world model draws each
    outcome once, or with `exact` fifty times in the proportions the belief gives them."""
    models = {"CT": CT, "Ultrasound": ULTRASOUND}
    belief, readings, steps = np.full(4, 0.25), [], []
    readings.append(log(belief))
    for n, outcome in enumerate(outcomes):
        imagined = {}
        for test in tests[n:]:
            both = [log(distort(posterior(belief, models[test][o]), belief)) for o in (0, 1)]
            if exact:
                first = round(50 * float(belief @ models[test][0]))
                both = [both[0]] * first + [both[1]] * (50 - first)
            imagined[test] = {"fixed": False, **{world: both for world in worlds}}
        after = distort(posterior(belief, models[tests[n]][outcome]), belief)
        steps.append({"test": tests[n], "budget": 0.05, "stratum": 0, "unavailable": log(belief), "reexposed": log(after),
                      "imagined": imagined})
        readings.append(log(after))
        belief = after
    return {"fingerprint": "print", "patient_id": 7, "label": label, "provided": list(tests[:len(outcomes)]),
            "readings": readings, "steps": steps, "v0_answer": "appendicitis", "v1_answer": "appendicitis"}


def run(found, k=2, lams=(1.0,), world="w3", calibration=IDENTITY):
    return layer.admission(found, calibration, world, k, CLASSES, UTILITY, COSTS, lams)


def two_class(mirrored, draws, name, power=1.0):
    """One admission of a two-diagnosis example: belief 0.7 in the first diagnosis (in the second when
    `mirrored`) and a test whose two equally likely outcomes take an exact reader to 0.9 and to 0.5. The
    reader moves `power` times as far in log odds; `draws` are the outcomes the world model drew."""
    b, exact = np.array([0.7, 0.3]), np.array([[0.9, 0.1], [0.5, 0.5]])
    q = b * (exact / b) ** power
    q /= q.sum(1, keepdims=True)
    if mirrored:
        b, q = b[::-1], q[:, ::-1]
    step = {"test": "CT", "budget": 0.05, "stratum": 0, "unavailable": log(b), "reexposed": log(q[0]),
            "imagined": {"CT": {"fixed": False, "w3": [log(q[o]) for o in draws]}}}
    found = {"fingerprint": name, "patient_id": 7, "label": CLASSES[0], "provided": ["CT"], "readings": [log(b), log(q[0])],
             "steps": [step], "v0_answer": CLASSES[0], "v1_answer": CLASSES[0]}
    return layer.admission(found, Calibration(np.zeros(2), 1.0), "w3", len(draws), CLASSES[:2], np.eye(2), COSTS, (1.0,))


def cohort_x(rows) -> dict:
    """Rows dealt in turn to the five fold policies of cohort X, as the analysis holds a cohort."""
    policies = config.policies("X")
    return {policy: {"rows": {("w3", config.K): rows[n::len(policies)]}} for n, policy in enumerate(policies)}


def drift_intervals(rows):
    """(the interval of the mean drift for each of the two diagnoses, the one at the reader's own most likely diagnosis)."""
    parts = cohort_x(rows)
    by_diagnosis = [analysis.step_interval("X", parts, "w3", lambda p, d=d: p["drift"][d], 11, f"drift{d}") for d in range(2)]
    return by_diagnosis, analysis.step_interval("X", parts, "w3", lambda p: p["drift_top"], 11, "drift_top")


def drifting(q, b):
    moved = q * np.array([2.0, 1.0, 1.0, 0.5])  # a class factor that does not depend on the result
    return moved / moved.sum()


def test_a_coherent_reader_is_left_as_it_is():
    row = run(record(outcomes=(0, 1), exact=True), k=50)  # 25 and 25 draws at the empty history, then 27 and 23
    assert row["results"] == 2 and [p["layer"] for p in row["points"]] == ["projected", "projected"]
    assert row["points"][1]["kl_inc"] == pytest.approx(0.0, abs=1e-9) and row["points"][1]["draws"] == 50
    assert row["points"][0]["kl_inc"] == pytest.approx(0.0, abs=1e-9) and row["points"][0]["gain"] == pytest.approx(0.0, abs=1e-8)
    assert row["points"][0]["drift"] == pytest.approx([0.0] * 4, abs=1e-12)
    assert row["corrected_loss"] == pytest.approx(row["raw_loss"], abs=1e-7)
    assert row["raw_loss"][0] == pytest.approx(np.log(4)) and row["raw_loss"][1] == pytest.approx(-np.log(0.4))
    assert row["points"][0]["unavailable_kl"] == pytest.approx(0.0, abs=1e-12)
    assert row["points"][0]["reexposed_kl"] == pytest.approx(0.0, abs=1e-12)


def test_a_drifting_readers_step_is_projected_and_its_gain_is_the_sum_of_its_terms():
    found = record(drifting, outcomes=(0,))
    row = run(found)
    (point,) = row["points"]
    assert point["kl_inc"] > 1e-3 and np.abs(point["drift"]).max() > 0.05 and point["responsiveness"] > 0
    assert point["gain"] == pytest.approx(point["kl_inc"] + point["prior_term"] + point["world_term"], abs=1e-12)
    assert point["gain"] == pytest.approx(row["raw_loss"][1] - row["corrected_loss"][1], abs=1e-9)  # the change in log score
    # the corrected posteriors average to the tracked belief: conservation of expected evidence restored
    b = np.full(4, 0.25)
    q = np.array([drifting(posterior(b, CT[o]), b) for o in (0, 1)])
    projection = cee.stateful_step(cee.floor_norm(b), b, np.array([0.5, 0.5]), q, real_index=0).projection
    assert np.array([0.5, 0.5]) @ projection.corrected == pytest.approx(cee.floor_norm(b), abs=1e-8)
    exact = posterior(b, CT[0])
    corrected = np.exp(-row["corrected_loss"][1])  # the drift is a class factor, which the projection removes entirely
    assert corrected == pytest.approx(exact[0], abs=1e-6)


def test_the_drift_at_the_readers_own_most_likely_diagnosis_follows_its_belief_and_a_tie_goes_to_the_first_class():
    uniform = run(record(drifting, outcomes=(0,)))["points"][0]
    assert uniform["drift_top"] == uniform["drift"][0] != 0  # a uniform belief: all four tie, the first class is taken
    first, second = (two_class(mirrored, (0, 1), "x", power=2.0)["points"][0] for mirrored in (False, True))
    assert first["drift_top"] == first["drift"][0] and second["drift_top"] == second["drift"][1]
    unread = record(drifting, outcomes=(0,))
    unread["steps"][0]["imagined"]["CT"]["w3"] = [None, None]
    assert run(unread)["points"][0]["drift_top"] is None  # no predictive: no drift of any kind


def test_a_reader_that_moves_too_far_cancels_by_diagnosis_and_shows_at_its_own_most_likely_one(monkeypatch):
    """Card amendment A2. At belief 0.7 a doubled step takes the exact posteriors 0.9 and 0.5 to 0.972 and 0.3: their
    mean is 0.636, a drift of -0.064 at the likelier diagnosis. Mirrored at 0.3 the same diagnosis drifts by +0.064. Over
    a balanced cohort the drift by diagnosis averages to zero; at the reader's own most likely diagnosis it does not."""
    monkeypatch.setattr(config, "N_BOOT", 1000)
    rows = [two_class(n % 2 == 1, (0, 1), f"admission-{n}", power=2.0) for n in range(20)]  # each fold: two at 0.7, two at 0.3
    assert rows[0]["points"][0]["drift"] == pytest.approx([-0.064, 0.064], abs=1e-9)
    assert rows[1]["points"][0]["drift"] == pytest.approx([0.064, -0.064], abs=1e-9)
    assert all(row["points"][0]["drift_top"] == pytest.approx(-0.064, abs=1e-9) for row in rows)
    by_diagnosis, top = drift_intervals(rows)
    assert all(found["estimate"] == pytest.approx(0.0, abs=1e-12) and found["ci"][0] < 0 < found["ci"][1] for found in by_diagnosis)
    assert top["estimate"] == pytest.approx(-0.064, abs=1e-9) and top["ci"][1] < 0 and top["n_units"] == 20
    improves = {"ci": [-0.03, -0.01]}
    assert rules.kill(improves, by_diagnosis, top) == {"status": "evaluated", "killed": False, "primary_harmful": False,
                                                       "violation_measurable": True}
    assert rules.kill(improves, by_diagnosis, by_diagnosis[0])["killed"] is True  # by diagnosis alone the claim would have been killed


def test_a_coherent_readers_sampling_noise_is_no_violation_at_its_most_likely_diagnosis(monkeypatch):
    """An exact reader, and a world model whose four draws hold one outcome three times: the drift is the draws' noise,
    0.1 either way, and averages to zero by diagnosis and at the reader's own most likely diagnosis alike."""
    monkeypatch.setattr(config, "N_BOOT", 1000)
    draws = ((0, 0, 0, 1), (0, 1, 1, 1))
    rows = [two_class(n % 4 >= 2, draws[n % 2], f"admission-{n}") for n in range(20)]  # each fold: one of each of the four
    assert sorted({round(row["points"][0]["drift_top"], 9) for row in rows}) == [-0.1, 0.1]
    by_diagnosis, top = drift_intervals(rows)
    assert all(found["estimate"] == pytest.approx(0.0, abs=1e-12) and found["ci"][0] < 0 < found["ci"][1] for found in (*by_diagnosis, top))
    assert rules.kill({"ci": [-0.03, -0.01]}, by_diagnosis, top) == {"status": "evaluated", "killed": True, "primary_harmful": False,
                                                                     "violation_measurable": False}


def test_a_result_the_history_determines_does_not_move_the_coherent_belief():
    """Re-exposure of identical evidence (specification 8.4): the world model's point mass makes the
    projected posterior the tracked belief, whatever the raw reader does with the repeated result."""
    found = record(drifting, outcomes=(0, 0), tests=("CT", "CT"))
    repeated = found["steps"][1]["imagined"]["CT"]
    repeated["fixed"], repeated["w3"] = True, [found["readings"][2]] * 2  # every draw is the copied result
    found["steps"][0]["reexposed"] = found["readings"][2]  # the probe: the same result shown a second time
    row = run(found)
    assert row["raw_loss"][2] != pytest.approx(row["raw_loss"][1], abs=1e-3)       # the raw reader moved again
    assert row["corrected_loss"][2] == pytest.approx(row["corrected_loss"][1], abs=1e-7)  # the coherent belief did not
    assert row["points"][1]["gain"] is not None and row["points"][0]["reexposed_kl"] > 1e-4  # and the probe sees the reader move


def test_tau_b_reads_a_power_distortion_at_the_first_decision_point():
    b = np.full(4, 0.25)
    exact = np.array([posterior(b, CT[o]) for o in (0, 1)])
    information = float(np.array([0.5, 0.5]) @ cee.kl(exact, b))
    for power in (2.0, 0.5):
        def distorted(q, prior, power=power):
            moved = prior * (q / prior) ** power
            return moved / moved.sum()

        found = record(distorted, outcomes=(0,))
        found["steps"][0]["budget"] = information  # the budget of the coherent pair
        point = run(found)["points"][0]
        assert np.exp(point["log_tau_b"]) == pytest.approx(power, rel=0.02) and point["tau_path"] == "solved"
        assert point["kl_inc_at_tau_b"] == pytest.approx(0.0, abs=1e-6)
    found = record(outcomes=(0,))
    found["steps"][0]["budget"] = 0.0  # no budget: the search ends at its upper bound
    assert run(found)["points"][0]["tau_path"] == "clipped_high"


def test_a1_commits_where_no_eligible_test_is_worth_its_cost():
    found = record(outcomes=(0, 1))
    rows = {a["lam"]: a for a in run(found, lams=(0.0, 0.5, 1.0, 2.0, 50.0))["a1"]}
    assert rows[0.0]["stop"] == 2 and rows[0.0]["usd"] == 2500.0 and rows[0.0]["normalized"] == pytest.approx(0.25)
    assert rows[50.0]["stop"] == 0 and rows[50.0]["usd"] == 0.0 and rows[50.0]["loss"] == pytest.approx(np.log(4))
    assert [rows[lam]["stop"] for lam in (0.0, 0.5, 1.0, 2.0, 50.0)] == sorted(rows[lam]["stop"] for lam in rows)[::-1]
    assert rows[0.0]["answer"] == CLASSES[int(np.argmax(np.exp(found["readings"][2])))]
    # at the empty history the CT's coherent VOI is 0.5 * (0.4 + 0.4) - 0.25 = 0.15: worth 0.13 at lambda 1, not at lambda 2
    assert rows[1.0]["stop"] >= 1 and rows[2.0]["stop"] == 0


def test_the_recall_aligned_utility_decides_the_answer():
    found = record(outcomes=(0,))  # after the first CT outcome the belief is 0.4, 0.3, 0.2, 0.1
    rare = layer.utility_of({"appendicitis": 70, "cholecystitis": 10, "diverticulitis": 10, "pancreatitis": 10}, CLASSES)
    plain = layer.admission(found, IDENTITY, "w3", 2, CLASSES, UTILITY, COSTS, (0.0,))["a1"][0]
    weighed = layer.admission(found, IDENTITY, "w3", 2, CLASSES, rare, COSTS, (0.0,))["a1"][0]
    assert plain["answer"] == "appendicitis" and weighed["answer"] == "cholecystitis"  # 0.3 / 0.1 beats 0.4 / 0.7


def test_fewer_draws_are_the_first_draws():
    found = record(drifting, outcomes=(0,))
    found["steps"][0]["imagined"]["CT"]["w3"] = found["steps"][0]["imagined"]["CT"]["w3"] * 8  # sixteen draws
    changed = record(drifting, outcomes=(0,))
    changed["steps"][0]["imagined"]["CT"]["w3"] = found["steps"][0]["imagined"]["CT"]["w3"][:8] + [log([0.97, 0.01, 0.01, 0.01])] * 8
    assert run(found, k=8) == run(changed, k=8)  # what lies beyond the first eight does not enter
    assert run(found, k=16) != run(changed, k=16)


def test_draws_that_could_not_be_read_are_left_out_and_none_at_all_means_no_layer():
    found = record(drifting, outcomes=(0,))
    padded = record(drifting, outcomes=(0,))
    draws = padded["steps"][0]["imagined"]["CT"]["w3"]
    padded["steps"][0]["imagined"]["CT"]["w3"] = [draws[0], None, draws[1], None]
    assert run(padded, k=4)["points"] == run(found, k=2)["points"]
    empty = record(drifting, outcomes=(0,))
    empty["steps"][0]["imagined"]["CT"]["w3"] = [None, None]
    row = run(empty)
    assert row["points"][0]["layer"] == "no_predictive" and row["points"][0]["draws"] == 0 and row["points"][0]["gain"] is None
    assert row["corrected_loss"] == pytest.approx(row["raw_loss"])  # the raw reader is carried forward


def test_after_a_step_without_a_predictive_the_next_projection_starts_from_the_raw_update():
    """The tracked belief is carried forward unfloored, as the library projects it (tiicee/cee/tracks.py), so the
    layer's own raw update is the proposal the projection corrected and the gain is the step's change in log score."""
    found = record(drifting, outcomes=(0, 1))
    found["steps"][0]["imagined"]["CT"]["w3"] = [None, None]
    row = run(found)
    first, second = row["points"]
    assert (first["layer"], second["layer"]) == ("no_predictive", "projected")
    assert row["corrected_loss"][1] == pytest.approx(row["raw_loss"][1], abs=1e-12)  # the raw reader, carried forward
    assert second["kl_inc"] > 1e-3
    assert second["gain"] == pytest.approx(second["kl_inc"] + second["prior_term"] + second["world_term"], abs=1e-12)
    assert second["gain"] == pytest.approx(row["raw_loss"][2] - row["corrected_loss"][2], abs=1e-9)


def test_a_projection_that_does_not_converge_leaves_the_raw_reader_in_the_track_and_in_the_values(monkeypatch):
    """Specification 5.3: non-convergence is recorded and the raw reader is used."""
    step = cee.stateful_step
    monkeypatch.setattr(cee, "stateful_step", lambda *args, **more: step(*args, **more, max_iter=0))  # u is never updated
    row = run(record(drifting, outcomes=(0, 1)), lams=(0.0,))
    assert [p["layer"] for p in row["points"]] == ["fallback", "fallback"]
    assert all(p["gain"] is None and p["prior_term"] is None and p["world_term"] is None for p in row["points"])
    assert all(p["kl_inc"] is None for p in row["points"])  # a divergence only once the projection has converged
    assert all(p["drift"] is not None and p["log_tau_b"] is not None for p in row["points"])  # the reader's own pair is still audited
    assert row["corrected_loss"] == pytest.approx(row["raw_loss"], abs=1e-12)  # the raw update at every step
    assert row["a1"][0]["stop"] == 2  # at lambda 0 the raw score of a test is positive: A1 reads to the end of the evidence
    b, w = np.full(4, 0.25), np.array([0.5, 0.5])
    q = np.array([drifting(posterior(b, CT[o]), b) for o in (0, 1)])
    assert layer._value(cee.floor_norm(b), b, (q, w), False, UTILITY) == pytest.approx(cee.raw_voi_score(b, w, q, UTILITY), abs=1e-12)
    monkeypatch.undo()
    assert layer._value(cee.floor_norm(b), b, (q, w), False, UTILITY) != pytest.approx(cee.raw_voi_score(b, w, q, UTILITY), abs=1e-6)


def test_the_analysis_leaves_a_step_without_convergence_out_of_its_mean_incoherence(monkeypatch):
    converged = run(record(drifting, outcomes=(0,)))
    step = cee.stateful_step
    monkeypatch.setattr(cee, "stateful_step", lambda *args, **more: step(*args, **more, max_iter=0))
    monkeypatch.setattr(analysis.config, "N_BOOT", 200)
    fallen = [{**run(record(drifting, outcomes=(0,))), "fingerprint": name} for name in ("second", "third")]
    assert all(row["points"][0]["layer"] == "fallback" and row["points"][0]["kl_inc"] is None for row in fallen)
    rows, incoherence = [converged, *fallen], converged["points"][0]["kl_inc"]
    audited = analysis.audit(rows)
    assert (audited["points"], audited["projected"], audited["fallback"]) == (3, 1, 2)
    assert audited["kl_inc"] == pytest.approx(incoherence) and incoherence > 1e-3  # the one converged step's, not a mean over three
    assert audited["drift"] == pytest.approx(converged["points"][0]["drift"])     # the reader's own pair is audited at every step
    first = analysis.coordinates(rows, 3, "x")
    assert first["n"] == 3 and first["kl_inc"] == pytest.approx(incoherence)
    assert analysis.audit(fallen)["kl_inc"] is None and analysis.coordinates(fallen, 3, "x")["kl_inc"] is None  # none to average: no number


def test_an_admission_whose_real_history_could_not_be_read_has_no_row():
    found = record(outcomes=(0,))
    found["readings"][1] = None
    assert run(found) is None


def test_the_calibration_is_the_readers_readout_everywhere():
    found = record(drifting, outcomes=(0,))
    cooled = Calibration(np.array([0.3, -0.1, -0.1, -0.1]), 2.0)
    row = run(found, calibration=cooled)
    assert row["raw_loss"][0] == pytest.approx(-np.log(cooled.apply(np.array(found["readings"][0]))[0]))
    assert row["raw_loss"] != run(found)["raw_loss"] and row["points"][0]["kl_inc"] != run(found)["points"][0]["kl_inc"]


def test_the_other_world_models_draws_do_not_enter():
    found = record(drifting, outcomes=(0,), worlds=("w3", "w4"))
    changed = record(drifting, outcomes=(0,), worlds=("w3", "w4"))
    changed["steps"][0]["imagined"]["CT"]["w4"] = [log([0.7, 0.1, 0.1, 0.1])] * 2
    assert run(found, world="w3") == run(changed, world="w3") and run(found, world="w4") != run(changed, world="w4")


def test_a_test_the_history_determines_is_never_worth_requesting():
    """Its coherent VOI is zero by the world model's point mass, whatever readings its draws carry."""
    found = record(outcomes=(0,), tests=("CT",))
    assert run(found, lams=(0.0,))["a1"][0]["stop"] == 1  # at lambda 0 the CT is worth reading
    found["steps"][0]["imagined"]["CT"]["fixed"] = True
    assert run(found, lams=(0.0,))["a1"][0]["stop"] == 0  # determined: nothing is worth requesting, so A1 commits


def test_the_diagnosis_scores_the_beliefs_and_never_shapes_them():
    """Specification 8.4: with the readings fixed, the hidden diagnosis cannot change a belief, a stop or an answer."""
    one = run(record(drifting, outcomes=(0, 1), label="appendicitis"), lams=(0.0, 1.0))
    other = run(record(drifting, outcomes=(0, 1), label="pancreatitis"), lams=(0.0, 1.0))
    assert [(a["stop"], a["answer"], a["usd"]) for a in one["a1"]] == [(a["stop"], a["answer"], a["usd"]) for a in other["a1"]]
    for p, q in zip(one["points"], other["points"]):
        assert {k: p[k] for k in ("kl_inc", "drift", "drift_top", "responsiveness", "log_tau_b", "tau_path", "unavailable_kl", "layer")} == \
            {k: q[k] for k in ("kl_inc", "drift", "drift_top", "responsiveness", "log_tau_b", "tau_path", "unavailable_kl", "layer")}
        assert p["gain"] != q["gain"]  # the realized gain is measured at the diagnosis
    assert one["raw_loss"] != other["raw_loss"] and one["corrected_loss"] != other["corrected_loss"]
