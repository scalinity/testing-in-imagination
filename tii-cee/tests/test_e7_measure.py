"""E7's per-patient measurement and rollouts, held to the CEE library's public functions on fake readers."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from test_e7_support import FakeReader, FakeSampler, _factors, tiny_world
from tiicee import cee
from tiicee.experiments.e7 import config, measure, render
from tiicee.experiments.e7.config import PAIRINGS
from tiicee.experiments.e7.empirical import EmpiricalWorldModel
from tiicee.interfaces import UNAVAILABLE

CFG = config.tiny()               # K = 4: most tabular tests have more options, so they are drawn
EXACT = config.tiny(k=32)         # the card's K: every tabular test is enumerated


@pytest.fixture(scope="module")
def prepared():
    return tiny_world()


def scene_of(prepared, name, i=0, cfg=CFG, patients=None, **reader):
    dataset, scored, model = prepared[name]
    fake = FakeReader(dataset, **reader)
    return measure.Scene(dataset, patients or scored, i, fake, FakeSampler(dataset, fake), model, cfg), fake


# ---- states -----------------------------------------------------------------------------------
def test_a_state_is_two_batched_calls_and_is_kept(prepared):
    scene, reader = scene_of(prepared, "ckd", cfg=EXACT)
    state = scene.state(scene.start)
    dataset = scene.dataset
    assert (reader.calls, scene.w4.calls) == (1, 1)                              # every read of the step in one call each
    assert state.tests == tuple(range(24)) and len(state.q) == 24
    assert reader.histories == 1 + sum(len(read) for read in state.outcomes) and scene.w4.items == 24
    assert scene.calls == {"states": 1, "requests": reader.histories + 24}
    assert scene.state(scene.start) is state and (reader.calls, scene.w4.calls) == (1, 1)
    assert scene.belief(scene.start) is state.b and reader.calls == 1
    for n, j in enumerate(state.tests):
        feature = dataset.tests[j]
        assert state.outcomes[n][:len(feature.outcomes)] == list(feature.outcomes)     # the exact form: every option, once
        assert state.outcomes[n][state.real[n]] == scene.tokens[j]
        assert state.q[n].shape == (len(state.outcomes[n]), 2)
        assert state.q[n][0] == pytest.approx(reader.read(scene.start, feature.name, feature.outcomes[0]))
        for p in PAIRINGS:
            w = state.weights[p][n]
            assert w.shape == (len(state.outcomes[n]),) and w.sum() == pytest.approx(1.0) and (w >= 0).all()
        assert state.weights["w4"][n][:len(feature.outcomes)] == pytest.approx(scene.w4.exact(scene.start, feature.name).weights)
        assert state.weights["empirical"][n][:len(feature.outcomes)] == pytest.approx(scene.empirical.outcomes(scene.start, feature.name).weights)
        assert state.budget[n] == pytest.approx(scene.empirical.budget(scene.start, feature.name))


def test_the_samplers_weights_are_asked_for_only_when_a_pairing_needs_them(prepared):
    scene, reader = scene_of(prepared, "hcv", cfg=EXACT)
    state = scene.state(scene.start, ("empirical",))
    assert scene.w4.calls == 0 and set(state.weights) == {"empirical"}
    assert scene.state(scene.start, ("w4",)) is state and scene.w4.calls == 1 and set(state.weights) == set(PAIRINGS)
    assert reader.calls == 1                                                      # same options, so nothing new to read


def test_an_outcome_no_training_record_showed_is_read_and_has_no_weight(prepared):
    dataset, scored, _ = prepared["hcv"]
    j = [f.name for f in dataset.tests].index("Sex")
    odd = replace(scored, tokens=(scored.tokens[0][:j] + ("x",) + scored.tokens[0][j + 1:],) + scored.tokens[1:])
    scene, _ = scene_of(prepared, "hcv", patients=odd, cfg=EXACT)
    state = scene.state(scene.start)
    assert state.outcomes[j] == ["f", "m", "x"] and state.real[j] == 2
    assert state.weights["w4"][j][2] == 0 and state.weights["empirical"][j][2] == 0
    record = measure.measure(scene)
    row = np.flatnonzero((record["row_step"] == 0) & (record["row_test"] == j))[0]
    assert np.isfinite(record["w4_gain"][row]) and np.isfinite(record["empirical_wm_term"][row])


def test_a_test_that_cannot_be_enumerated_is_read_at_the_union_of_both_pairings_draws(prepared):
    cfg = config.tiny(k=3)                                                        # seven combinations on the list: more than K
    scene, reader = scene_of(prepared, "ddxplus", cfg=cfg)
    dataset = scene.dataset
    j = [f.name for f in dataset.tests].index("douleurxx_carac")
    assert not scene.enumerable(dataset.tests[j]) and scene.enumerable(dataset.tests[0])
    first = scene.state(scene.start, ("empirical",))
    before = [list(read) for read in first.outcomes]
    drawn = {o for o, w in zip(before[j], first.weights["empirical"][j]) if w > 0}
    assert drawn and set(before[j]) - drawn <= {scene.tokens[j]}                  # the draws, and the patient's own outcome
    assert (first.weights["empirical"][j] * 3) == pytest.approx(np.round(first.weights["empirical"][j] * 3))   # shares of K draws
    state = scene.state(scene.start)
    assert state is first and all(read[:len(old)] == old for read, old in zip(state.outcomes, before))
    w4, emp = state.weights["w4"][j], state.weights["empirical"][j]
    assert len(w4) == len(emp) == len(state.outcomes[j]) == len(state.q[j]) and w4.sum() == pytest.approx(1.0) == emp.sum()
    assert (w4 * 3) == pytest.approx(np.round(w4 * 3)) and (emp[len(before[j]):] == 0).all()
    for o, q in zip(state.outcomes[j], state.q[j]):
        assert q == pytest.approx(reader.read(scene.start, "douleurxx_carac", o))
    grew = any(len(read) > len(old) for read, old in zip(state.outcomes, before))
    assert reader.calls == 1 + grew                                               # one more call only for outcomes not read yet
    again, _ = scene_of(prepared, "ddxplus", cfg=cfg)
    assert again.state(again.start).outcomes[j] == state.outcomes[j]              # the draws are seeded per patient


def test_a_short_list_of_sets_has_the_readers_exact_weights(prepared):
    dataset = prepared["ddxplus"][0]
    j = [f.name for f in dataset.tests].index("douleurxx_carac")
    feature = dataset.tests[j]
    scene, _ = scene_of(prepared, "ddxplus", cfg=config.tiny(k=len(feature.outcomes)))    # the whole list fits in K
    assert not scene.enumerable(feature)                                          # the fitted model's sets are not a list: it draws
    state = scene.state(scene.start)
    exact = scene.w4.exact(scene.start, feature.name)
    assert set(state.outcomes[j]) >= set(feature.outcomes)                        # every set on the list is read
    found = dict(zip(state.outcomes[j], state.weights["w4"][j]))
    assert [found[o] for o in exact.outcomes] == pytest.approx(exact.weights) and sum(found.values()) == pytest.approx(1.0)
    k = len(feature.outcomes)
    assert (state.weights["empirical"][j] * k) == pytest.approx(np.round(state.weights["empirical"][j] * k))   # shares of K draws
    longer, _ = scene_of(prepared, "ddxplus", cfg=config.tiny(k=k - 1))           # one set too many: K draws from the list
    w4 = longer.state(longer.start).weights["w4"][j]
    assert (w4 * (k - 1)) == pytest.approx(np.round(w4 * (k - 1)))


def test_the_draws_at_a_history_do_not_depend_on_what_was_opened_before(prepared):
    first, _ = scene_of(prepared, "hcv")                                          # K = 4: nearly every test is drawn
    second, _ = scene_of(prepared, "hcv")
    dataset = first.dataset
    assert sum(not first.enumerable(f) for f in dataset.tests) >= 5
    later = render.extend(first.start, dataset.tests[0].name, first.tokens[0])
    first.state(first.start)
    a = first.state(later)                                                        # after the starting state, both pairings at once
    second.state(later, ("empirical",))                                           # before anything else, the sampler's weights afterwards
    b = second.state(later)
    assert a.outcomes == b.outcomes and a.budget == b.budget
    for p in PAIRINGS:
        assert all(np.array_equal(x, y) for x, y in zip(a.weights[p], b.weights[p]))
    assert first.draws("w4", later).random() != first.draws("empirical", later).random() != first.draws("empirical", first.start).random()


def test_an_arm_alone_is_the_arm_after_the_measurement_and_the_other_arms(prepared):
    for name in ("hcv", "ddxplus"):
        for i in (2, 4):
            record = measure.patient(scene_of(prepared, name, i=i, power=1.5, delta=0.2)[0])
            for arm in measure.ARMS:
                alone = measure.rollout(scene_of(prepared, name, i=i, power=1.5, delta=0.2)[0], *arm.split("_"))
                assert np.array_equal(alone, record[f"arm_{arm}"])


def test_a_halted_scene_stops_before_it_opens_another_state(prepared):
    dataset, scored, model = prepared["hcv"]
    fake, asked = FakeReader(dataset), []
    scene = measure.Scene(dataset, scored, 0, fake, FakeSampler(dataset, fake), model, EXACT, halt=lambda: len(asked) > 0)
    first = scene.state(scene.start)
    asked.append(1)
    assert scene.state(scene.start) is first                                      # what is already known stays usable
    with pytest.raises(measure.OutOfTime):
        measure.measure(scene)
    assert fake.calls == 1


def test_a_halted_scene_asks_the_sampler_for_nothing_more(prepared):
    dataset, scored, model = prepared["hcv"]
    fake, asked = FakeReader(dataset), []
    scene = measure.Scene(dataset, scored, 0, fake, FakeSampler(dataset, fake), model, EXACT, halt=lambda: len(asked) > 0)
    first = scene.state(scene.start, ("empirical",))
    asked.append(1)
    assert scene.state(scene.start, ("empirical",)) is first
    with pytest.raises(measure.OutOfTime):
        scene.state(scene.start)                                                  # its W4 weights would be one more call
    assert scene.w4.calls == 0 and set(first.weights) == {"empirical"} and fake.calls == 1


# ---- the measurement --------------------------------------------------------------------------
@pytest.fixture(scope="module", params=["ckd", "hcv", "ddxplus"])
def measured(request, prepared):
    scene, reader = scene_of(prepared, request.param, i=1, power=1.5, delta=0.3)
    return scene, reader, measure.measure(scene)


def test_the_record_has_one_row_per_step_and_remaining_test(measured):
    scene, _, record = measured
    horizon, n_tests, n_class = scene.dataset.horizon, len(scene.dataset.tests), len(scene.dataset.classes)
    n_rows = sum(n_tests - t for t in range(horizon))
    assert record["order"].tolist() == list(scene.order) and len(scene.order) == horizon
    assert record["row_step"].tolist() == [t for t in range(horizon) for _ in range(n_tests - t)]
    for t in range(horizon):
        assert sorted(record["row_test"][record["row_step"] == t]) == sorted(set(range(n_tests)) - set(scene.order[:t]))
    assert record["beliefs_raw"].shape == record["bed"].shape == (horizon + 1, n_class) and record["row_q_real"].shape == (n_rows, n_class)
    assert record["budget"].shape == record["taken_real"].shape == (horizon,) and record["taken_ptr"].shape == (horizon + 1,)
    assert record["taken_q"].shape == (record["taken_ptr"][-1], n_class) and int(record["y"]) == scene.y
    for p in PAIRINGS:
        assert all(record[f"{p}_{name}"].shape == (n_rows,) for name in measure.ROW_FIELDS)
        assert all(record[f"{p}_{name}"].shape == (horizon,) for name in measure.STEP_FIELDS)
        assert record[f"{p}_repaired"].shape == (horizon + 1, n_class) and record[f"{p}_taken_w"].shape == (record["taken_ptr"][-1],)


def test_raw_beliefs_and_reads_are_the_readers_along_the_order(measured):
    scene, reader, record = measured
    history = scene.start
    for t, j in enumerate(scene.order):
        name = scene.dataset.tests[j].name
        assert record["beliefs_raw"][t] == pytest.approx(reader.belief(history))
        row = np.flatnonzero((record["row_step"] == t) & (record["row_test"] == j))[0]
        assert record["row_q_real"][row] == pytest.approx(reader.read(history, name, scene.tokens[j]))
        history = render.extend(history, name, scene.tokens[j])
    assert record["beliefs_raw"][-1] == pytest.approx(reader.belief(history))


def test_every_row_satisfies_the_gain_identity(measured):
    _, _, record = measured
    for p in PAIRINGS:
        ok = record[f"{p}_converged"]
        assert ok.mean() > 0.9
        total = record[f"{p}_kl_inc"] + record[f"{p}_prior_term"] + record[f"{p}_wm_term"]
        assert total[ok] == pytest.approx(record[f"{p}_gain"][ok], abs=1e-9)
        assert (record[f"{p}_kl_inc"][ok] > -1e-9).all()                          # a divergence once the projection converged
        assert record[f"{p}_kl_inc"][ok].max() > 1e-4                             # this reader drifts


def test_rows_agree_with_the_librarys_own_functions(measured):
    """Step 0, where the track starts at the reader's belief: the library's projection, identity and realized gain."""
    scene, reader, record = measured
    state = scene.state(scene.start)
    b = state.b
    for n, j in enumerate(state.tests):
        row = np.flatnonzero((record["row_step"] == 0) & (record["row_test"] == j))[0]
        for p in PAIRINGS:
            w = state.weights[p][n]
            keep = w > 0
            projection = cee.project(b, w[keep], state.q[n][keep])
            if not projection.converged:
                assert not record[f"{p}_converged"][row]
                continue
            assert record[f"{p}_kl_inc"][row] == pytest.approx(projection.kl_inc, abs=1e-10)
            _, log_z_real = cee.apply_to_real(projection.u, state.q[n][state.real[n]])
            assert record[f"{p}_gain"][row] == pytest.approx(cee.realized_gain(projection.u, log_z_real, scene.y), abs=1e-10)
            if keep[state.real[n]]:                                               # the truth as a point mass on what happened
                truth_y, truth_o = np.eye(len(b))[scene.y], np.eye(keep.sum())[np.flatnonzero(keep).tolist().index(state.real[n])]
                terms = cee.gain_terms(projection.prior, projection.weights, projection.u, projection.log_z, truth_y, truth_o)
                assert record[f"{p}_prior_term"][row] == pytest.approx(terms.prior_calibration, abs=1e-10)
                assert record[f"{p}_wm_term"][row] == pytest.approx(terms.world_model, abs=1e-10)
                assert record[f"{p}_gain"][row] == pytest.approx(terms.total, abs=1e-10)


def test_the_track_moves_by_the_taken_test_and_replays_from_the_record(measured):
    scene, _, record = measured
    history = scene.start
    for p in PAIRINGS:
        assert record[f"{p}_repaired"][0] == pytest.approx(cee.floor_norm(record["beliefs_raw"][0]))
        assert measure.track(record, p) == pytest.approx(record[f"{p}_repaired"], abs=1e-12)
    c = {p: cee.floor_norm(record["beliefs_raw"][0]) for p in PAIRINGS}
    for t, j in enumerate(scene.order):
        state = scene.state(history)
        n = state.tests.index(j)
        for p in PAIRINGS:
            w = state.weights[p][n]
            step = cee.stateful_step(c[p], state.b, w[w > 0], state.q[n][w > 0], real_posterior=state.q[n][state.real[n]])
            c[p] = step.belief
            assert record[f"{p}_repaired"][t + 1] == pytest.approx(step.belief, abs=1e-12)
            if not step.fallback:
                moved = step.projection.u * measure.proposal(record[f"{p}_repaired"][t], state.b, state.q[n][state.real[n]])
                assert step.belief == pytest.approx(moved / moved.sum(), abs=1e-12)
        history = render.extend(history, scene.dataset.tests[j].name, scene.tokens[j])


def test_first_decision_point_coordinates_are_the_librarys_scale_on_the_raw_pair(measured):
    scene, _, record = measured
    state = scene.state(scene.start)
    n = state.tests.index(scene.order[0])
    assert record["budget"][0] == pytest.approx(state.budget[n]) and record["budget"][0] >= 0
    for p in PAIRINGS:
        w = state.weights[p][n]
        found = cee.scale(state.b, w[w > 0], state.q[n][w > 0], state.budget[n], "two-sided")
        assert record[f"{p}_tau_b"][0] == found.tau_b and 0.125 <= found.tau_b <= 16
        assert record[f"{p}_tau_clipped"][0] == (found.path in ("clipped_low", "clipped_high"))
        assert record[f"{p}_tau_search"][0] == found.search_converged
        assert not found.converged or record[f"{p}_kl_inc_at_tau"][0] == pytest.approx(found.kl_inc)
        both = cee.tau_budget(state.b, w[w > 0], state.q[n][w > 0], state.budget[n], cee.VARIANT_BOUNDS["two-sided"])
        assert both.tau == found.tau_b


def test_the_prior_times_likelihood_track_updates_by_the_models_likelihood(measured):
    scene, _, record = measured
    belief, history = cee.floor_norm(record["beliefs_raw"][0]), scene.start
    assert record["bed"][0] == pytest.approx(belief)
    for t, j in enumerate(scene.order):
        name = scene.dataset.tests[j].name
        belief = belief * scene.empirical.likelihood(history, name, scene.tokens[j])
        belief = belief / belief.sum()
        assert record["bed"][t + 1] == pytest.approx(belief)
        history = render.extend(history, name, scene.tokens[j])


def test_a_likelihood_too_small_for_a_float_still_updates_the_belief(prepared):
    assert measure.bayes(np.array([0.25, 0.75]), np.log([0.2, 0.6])) == pytest.approx([0.1, 0.9])
    assert measure.bayes(np.array([0.5, 0.5]), np.array([-2000.0, -2001.0])) == pytest.approx([1 / (1 + np.exp(-1.0)), 1 / (1 + np.exp(1.0))])
    assert measure.bayes(np.array([1.0, 0.0]), np.array([-5.0, -1.0])) == pytest.approx([1.0, 0.0])
    dataset, scored, model = prepared["ddxplus"]

    class Faint(EmpiricalWorldModel):
        """Every likelihood smaller by exp(-2000) in every class: the same evidence, and nothing a float can hold."""

        def log_likelihood(self, history, test, outcome):
            return super().log_likelihood(history, test, outcome) - 2000.0

    faint = Faint(dataset, model.w_class, model.w_columns)
    plain, _ = scene_of(prepared, "ddxplus", i=1, power=0.2)
    fake = FakeReader(dataset, power=0.2)
    weak = measure.Scene(dataset, scored, 1, fake, FakeSampler(dataset, fake), faint, CFG)
    first = dataset.tests[plain.order[0]].name
    assert not faint.likelihood(plain.start, first, plain.tokens[plain.order[0]]).any()   # what a product of likelihoods would be
    a, b = measure.measure(plain), measure.measure(weak)
    assert np.isfinite(b["bed"]).all() and b["bed"] == pytest.approx(a["bed"], abs=1e-9)
    assert b["bed"].sum(1) == pytest.approx(np.ones(dataset.horizon + 1))
    assert measure.rollout(weak, "bed") == pytest.approx(measure.rollout(plain, "bed"), abs=1e-9)


def test_a_coherent_pair_has_nothing_to_repair(prepared):
    """A reader that is the Bayes posterior of the sampler's own joint: KL_inc and the correction vanish under W4."""
    dataset, scored, model = prepared["hcv"]

    class Bayes(FakeReader):
        def belief(self, history):
            b = np.full(len(self.classes), 1.0 / len(self.classes))
            for name, token in history:
                options = dataset.by_name[name].outcomes
                lik = np.stack([_factors(f"{name}={o}", len(b)) for o in options], axis=1)
                if token in options:
                    b = b * (lik / lik.sum(1, keepdims=True))[:, options.index(token)]
            return b / b.sum()

    reader = Bayes(dataset)
    i = next(i for i, row in enumerate(scored.tokens) if all(t in f.outcomes for t, f in zip(row, dataset.tests)))
    scene = measure.Scene(dataset, scored, i, reader, FakeSampler(dataset, reader), model, EXACT)
    record = measure.measure(scene)
    assert record["w4_converged"].all() and np.abs(record["w4_kl_inc"]).max() < 1e-12
    assert np.abs(record["w4_gain"]).max() < 1e-7 and record["w4_repaired"] == pytest.approx(record["beliefs_raw"], abs=1e-7)
    assert record["empirical_kl_inc"].max() > 1e-4                                # the fitted model is another joint


def test_track_options_gate_uniform_weights_and_temperature(measured):
    scene, _, record = measured
    horizon, raw = scene.dataset.horizon, record["beliefs_raw"]
    plain = cee.floor_norm(raw[0])
    for t in range(horizon):
        rows = slice(record["taken_ptr"][t], record["taken_ptr"][t + 1])
        plain = measure.proposal(plain, raw[t], record["taken_q"][rows][record["taken_real"][t]])
    for p in PAIRINGS:
        closed = measure.track(record, p, threshold=[np.inf] * horizon)
        assert closed[-1] == pytest.approx(plain, abs=1e-12)                      # a closed gate carries the uncorrected update
        assert measure.track(record, p, threshold=[-np.inf] * horizon) == pytest.approx(record[f"{p}_repaired"], abs=1e-12)
        assert measure.track(record, p, tau=[1.0] * horizon)[-1] == pytest.approx(plain, abs=1e-10)
        assert measure.track(record, p, tau=[1e9] * horizon)[-1] == pytest.approx(cee.floor_norm(raw[0]), abs=1e-6)
        sharp = measure.track(record, p, tau=[0.125] * horizon)
        assert np.isfinite(sharp).all() and sharp.sum(1) == pytest.approx(np.ones(horizon + 1))
        w = record[f"{p}_taken_w"][record["taken_ptr"][0]:record["taken_ptr"][1]]
        q = record["taken_q"][record["taken_ptr"][0]:record["taken_ptr"][1]]
        keep = w > 0
        even = cee.stateful_step(cee.floor_norm(raw[0]), raw[0], np.full(keep.sum(), 1 / keep.sum()), q[keep],
                                 real_posterior=q[record["taken_real"][0]]).belief
        assert measure.track(record, p, uniform=True)[1] == pytest.approx(even, abs=1e-12)
    first = record["w4_kl_inc"][(record["row_step"] == 0) & (record["row_test"] == scene.order[0])][0]
    half = measure.track(record, "w4", threshold=[first - 1e-9] + [np.inf] * (horizon - 1))
    assert half[1] == pytest.approx(record["w4_repaired"][1], abs=1e-12)          # open at step 0 only


def test_scores_of_a_belief():
    log_loss, correct, brier = measure.scores(np.array([0.7, 0.2, 0.1]), 1)
    assert (log_loss, correct, brier) == pytest.approx((-np.log(0.2), 0.0, 0.49 + 0.64 + 0.01))
    assert measure.scores(np.array([0.7, 0.2, 0.1]), 0)[1] == 1.0
    assert np.isfinite(measure.scores(np.array([1.0, 0.0]), 1)[0])


# ---- rollouts ---------------------------------------------------------------------------------
def test_the_raw_arm_requests_the_largest_expected_reaction_until_it_is_confident(prepared):
    scene, reader = scene_of(prepared, "hcv", i=3, power=0.2)                     # a reader that stays unsure
    dataset = scene.dataset
    assert dataset.horizon == 2
    for pairing in PAIRINGS:
        used, correct, log_loss, brier, charged = measure.rollout(scene, "raw", pairing)
        assert used == dataset.horizon and charged <= used / len(dataset.tests) + 1e-12
        state = scene.state(scene.start)
        b = cee.floor_norm(state.b)
        expected = [float(w @ cee.kl(cee.floor_norm(q), b)) for w, q in zip(state.weights[pairing], state.q)]
        first = int(np.argmax(expected))
        assert render.extend(scene.start, dataset.tests[first].name, scene.tokens[first]) in scene.states   # it went where the score pointed
    belief = cee.floor_norm(reader.belief(scene.start))
    quick = measure.Scene(dataset, prepared["hcv"][1], 3, reader, scene.w4, scene.empirical, config.tiny(threshold=belief.max() - 1e-9))
    before = reader.calls
    result = measure.rollout(quick, "raw", "w4")
    assert result[0] == 0 and result[4] == 0 and reader.calls == before + 1      # confident at once: one read, no state
    log_loss, correct, brier = measure.scores(belief, scene.y)
    assert result[1:4] == pytest.approx([correct, log_loss, brier])


def test_the_cee_arm_selects_by_coherent_net_value_and_commits_when_none_is_positive(prepared):
    dataset, scored, model = prepared["hcv"]
    scene, reader = scene_of(prepared, "hcv", i=4, power=2.0)
    state = scene.state(scene.start)
    assert dataset.horizon == 2
    for pairing in PAIRINGS:
        vois, costs = [], []
        for n, j in enumerate(state.tests):
            w = state.weights[pairing][n]
            projection = cee.project(state.b, w[w > 0], state.q[n][w > 0])        # at the start the track is the reader's belief
            assert projection.converged
            vois.append(cee.coherent_voi(projection.prior, projection.weights, projection.corrected, np.eye(len(dataset.classes))))
            costs.append((1 - sum(share for o, share in zip(state.outcomes[n], w) if o == UNAVAILABLE)) * dataset.cost[j])
        for lam in (0.0, CFG.lam, 1e6):
            nets = np.array(vois) - lam * np.array(costs)
            fresh = measure.Scene(dataset, scored, 4, reader, scene.w4, model, config.tiny(lam=lam))
            used, correct, log_loss, brier, charged = measure.rollout(fresh, "cee", pairing)
            if nets.max() > 0:
                first = int(np.argmax(nets))
                assert used >= 1 and render.extend(scene.start, dataset.tests[first].name, scene.tokens[first]) in fresh.states
            else:                                                                 # nothing is worth its cost: commit at once
                assert (used, charged) == (0, 0) and log_loss == pytest.approx(measure.scores(cee.floor_norm(state.b), scene.y)[0])
        assert np.array(vois).min() > -1e-9 and (np.array(vois) - 1e6 * np.array(costs)).max() <= 0


def test_the_prior_times_likelihood_arm_reads_the_reader_once(prepared):
    for name in ("hcv", "ddxplus"):
        scene, reader = scene_of(prepared, name, i=2, power=0.2)
        used, correct, log_loss, brier, charged = measure.rollout(scene, "bed")
        assert reader.calls == 1 and reader.histories == 1 and scene.w4.calls == 0
        assert 0 <= used <= scene.dataset.horizon and np.isfinite(log_loss) and correct in (0.0, 1.0)
    dataset, scored, model = prepared["hcv"]
    belief = cee.floor_norm(reader_belief := FakeReader(dataset, power=0.2).belief(()))
    assert belief.max() < CFG.threshold
    gains = []
    for feature in dataset.tests:                                                 # the first request: the largest information gain
        _, _, lik, weights = model.joint((), feature.name, prior=belief)
        joint = belief[:, None] * lik
        gains.append(float((joint * np.log(joint / (joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)))).sum()))
    first = int(np.argmax(gains))
    moved = belief * model.likelihood((), dataset.tests[first].name, scored.tokens[2][first])
    fake = FakeReader(dataset, power=0.2)
    one = measure.Scene(replace(dataset, horizon=1), scored, 2, fake, FakeSampler(dataset, fake), model, EXACT)
    result = measure.rollout(one, "bed")
    assert result[0] == 1 and result[2] == pytest.approx(measure.scores(moved / moved.sum(), scored.y[2])[0])
    assert reader_belief == pytest.approx(fake.belief(()))


def test_an_unavailable_result_is_free_and_uses_a_step(prepared):
    dataset, scored, model = prepared["ckd"]
    nothing = replace(scored, tokens=tuple(tuple(UNAVAILABLE for _ in row) for row in scored.tokens))
    scene, _ = scene_of(prepared, "ckd", patients=nothing, power=0.2)
    for pairing in PAIRINGS:
        used, _, _, _, charged = measure.rollout(scene, "raw", pairing)
        assert used == dataset.horizon and charged == 0.0
    used, _, _, _, charged = measure.rollout(scene, "bed")
    assert charged == 0.0
    dataset, scored, _ = prepared["hcv"]
    i = next(i for i, row in enumerate(scored.tokens) if UNAVAILABLE not in row)
    scene, _ = scene_of(prepared, "hcv", i=i, power=0.2)
    used, _, _, _, charged = measure.rollout(scene, "raw", "w4")
    assert used == dataset.horizon and charged == pytest.approx(used / len(dataset.tests))


def test_no_rule_sees_the_label_or_an_unrequested_outcome(prepared):
    dataset, scored, model = prepared["hcv"]
    other = replace(scored, y=tuple((y + 1) % len(dataset.classes) for y in scored.y))
    first, second = scene_of(prepared, "hcv", i=5, power=1.5)[0], scene_of(prepared, "hcv", i=5, patients=other, power=1.5)[0]
    a, b = measure.patient(first), measure.patient(second)
    for p in PAIRINGS:
        assert (a[f"{p}_kl_inc"] == b[f"{p}_kl_inc"]).all() and (a[f"{p}_repaired"] == b[f"{p}_repaired"]).all()
        assert (a[f"{p}_tau_b"] == b[f"{p}_tau_b"]).all() and not (a[f"{p}_gain"] == b[f"{p}_gain"]).all()
    for arm in measure.ARMS:
        assert a[f"arm_{arm}"][0] == b[f"arm_{arm}"][0] and a[f"arm_{arm}"][4] == b[f"arm_{arm}"][4]      # same requests, same cost
    assert set(first.states) == set(second.states)
    order = scored.orders[5]
    hidden = order[-1]                                                            # a test the measurement never takes
    swapped = list(scored.tokens[5])
    swapped[hidden] = next(o for o in dataset.tests[hidden].outcomes if o != swapped[hidden])
    changed = replace(scored, tokens=scored.tokens[:5] + (tuple(swapped),) + scored.tokens[6:])
    c = measure.measure(scene_of(prepared, "hcv", i=5, patients=changed, power=1.5)[0])
    untouched = a["row_test"] != hidden
    for p in PAIRINGS:
        assert (c[f"{p}_kl_inc"] == a[f"{p}_kl_inc"]).all() and (c[f"{p}_repaired"] == a[f"{p}_repaired"]).all()
        assert (c[f"{p}_gain"][untouched] == a[f"{p}_gain"][untouched]).all()
        assert not (c[f"{p}_gain"][~untouched] == a[f"{p}_gain"][~untouched]).all()


def test_no_rollout_sees_an_outcome_it_has_not_requested(prepared):
    """Every arm, on a tabular set and on DDXPlus with its multi-choice test: change every result the rollout did
    not request, and it requests the same tests, ends at the same belief and is charged the same."""
    cfg = config.tiny(lam=0.0)                                                    # no cost: CEE-Select requests whatever has value
    requests = []
    for name in ("hcv", "ddxplus"):
        dataset, scored, _ = prepared[name]
        for i, power in ((3, 0.2), (5, 1.5)):                                     # a reader that stays unsure, and one that reacts
            for arm in measure.ARMS:
                requested, belief, charged = measure.path(scene_of(prepared, name, i=i, cfg=cfg, power=power)[0], *arm.split("_"))
                swapped = tuple(token if j in requested else next((o for o in dataset.tests[j].outcomes if o != token), token)
                                for j, token in enumerate(scored.tokens[i]))
                assert sum(old != new for old, new in zip(scored.tokens[i], swapped)) >= len(dataset.tests) - dataset.horizon - 1
                changed = replace(scored, tokens=scored.tokens[:i] + (swapped,) + scored.tokens[i + 1:])
                scene = scene_of(prepared, name, i=i, cfg=cfg, patients=changed, power=power)[0]
                again = measure.path(scene, *arm.split("_"))
                assert again[0] == requested and again[2] == charged and again[1] == pytest.approx(belief, abs=1e-12)
                assert measure.rollout(scene, *arm.split("_"))[0] == len(requested)        # and the stored arm is that path
                requests.append(len(requested))
    assert max(requests) >= 2                                                     # a test chosen after a result was seen


def test_the_raw_arm_keeps_the_readers_own_belief(prepared, monkeypatch):
    scene, reader = scene_of(prepared, "hcv", i=3, power=0.2)

    def refuse(*args, **kwargs):
        raise AssertionError("the raw arm projects nothing")

    monkeypatch.setattr(cee, "stateful_step", refuse)
    for pairing in PAIRINGS:
        requested, belief, _ = measure.path(scene, "raw", pairing)
        history = scene.start
        for j in requested:
            history = render.extend(history, scene.dataset.tests[j].name, scene.tokens[j])
        assert requested and belief == pytest.approx(cee.floor_norm(reader.belief(history)))


def test_a_patients_record_is_reproducible_and_complete(prepared):
    first = measure.patient(scene_of(prepared, "ddxplus", i=3, power=1.5, delta=0.2)[0])
    second = measure.patient(scene_of(prepared, "ddxplus", i=3, power=1.5, delta=0.2)[0])
    assert set(first) == set(second) and {f"arm_{arm}" for arm in measure.ARMS} <= set(first)
    assert all(np.array_equal(first[key], second[key], equal_nan=True) for key in first)
    assert all(first[f"arm_{arm}"].shape == (len(measure.ARM_FIELDS),) for arm in measure.ARMS)
    apart = scene_of(prepared, "ddxplus", i=3, power=1.5, delta=0.2)[0]                   # the two steps, one after the other
    pieces = {**measure.measure(apart), **measure.rollouts(apart)}
    assert set(pieces) == set(first) and all(np.array_equal(first[key], pieces[key], equal_nan=True) for key in first)
    assert list(measure.rollouts(apart)) == [f"arm_{arm}" for arm in measure.ARMS]
    other = measure.patient(scene_of(prepared, "ddxplus", i=3, power=0.5, salt="other")[0])
    assert (other["order"] == first["order"]).all()                               # one order per patient, whoever reads
    assert not np.array_equal(other["beliefs_raw"], first["beliefs_raw"])
