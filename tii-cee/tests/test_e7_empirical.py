"""E7's empirical world model: its units, its fit, its class-conditional form and its budget."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from tiicee.experiments.e7 import config, data, empirical
from tiicee.interfaces import UNAVAILABLE, Predictive

CFG = config.tiny(masks={"ckd": 2}, fit_iterations=400, l2=1e-4, horizon={"ckd": 3})
N = 1000     # 2,000 fitted rows: enough to see the planted joint within the tolerances below, and quick on a busy machine


def planted(n: int, seed: int = 0):
    """A dataset whose joint is known: a fair class; a and b each agree with it 9 times in 10, independently
    given the class; c is a fair coin; s is a multi-choice answer whose two values follow the class 8 in 10."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    agree = lambda p: np.where(rng.random(n) < p, y, 1 - y)
    a, b, c, s1, s2 = agree(0.9), agree(0.9), rng.integers(0, 2, size=n), agree(0.8), agree(0.8)
    word = ("no", "yes")
    values = [(word[a[i]], word[b[i]], word[c[i]], tuple(v for v, on in (("p", s1[i]), ("q", s2[i])) if on) or ("none",)) for i in range(n)]
    text = {"features": {f: f.upper() for f in "abcs"}, "values": {}, "classes": {"0": "healthy", "1": "ill"}}
    table = data.Table("ckd", ("a", "b", "c", "s"), ("categorical",) * 3 + ("set",), (), ("0", "1"), tuple(range(n)),
                       tuple(str(k) for k in y), tuple(values), text, {"s": "none"})
    dataset = data.fit_encoding(table, CFG)
    return dataset, data.encode(dataset, table)


@pytest.fixture(scope="module")
def fitted():
    dataset, patients = planted(N)
    model, info = empirical.fit(dataset, patients, CFG)
    return dataset, patients, model, info


def test_units_follow_the_columns_of_each_feature():
    dataset, _ = planted(200)
    lay = empirical.Layout(dataset)
    assert lay.size.tolist() == [2, 2, 2, 2, 2] and lay.n_units == 10            # a, b, c, and one yes/no column per value of s
    assert lay.columns == [[0], [1], [2], [3, 4]] and lay.column_feature.tolist() == [0, 1, 2, 3, 3]
    assert lay.units(0, "no") == [0] and lay.units(1, "yes") == [3] and lay.units(2, "maybe") == []
    assert lay.units(3, "none") == [6, 8] and lay.units(3, "p") == [7, 8] and lay.units(3, "p|q") == [7, 9]
    assert lay.units(3, "q|z") == [6, 9]                                         # a value no training record showed has no column
    for levels, token in (((0, 0), "none"), ((1, 0), "p"), ((0, 1), "q"), ((1, 1), "p|q")):
        assert lay.token(3, levels) == token and lay.units(3, token) == [6 + levels[0], 8 + levels[1]]
    assert lay.token(1, [1]) == "yes"


def test_segment_log_softmax_normalizes_each_segment_separately():
    z = np.random.default_rng(0).normal(size=(4, 7)) * 30
    start, size = np.array([0, 2, 3]), np.array([2, 1, 4])
    found = empirical.segment_log_softmax(z, start, size)
    for first, n in zip(start, size):
        part = z[:, first:first + n]
        expected = part - np.log(np.exp(part - part.max(1, keepdims=True)).sum(1, keepdims=True)) - part.max(1, keepdims=True)
        assert found[:, first:first + n] == pytest.approx(expected, abs=1e-12)
    assert found[:, 2] == pytest.approx(0.0)


def test_descent_reaches_the_minimum_of_each_softmax():
    """A bias alone fits the frequencies exactly; with an input the gradient of the stated objective vanishes."""
    rng = np.random.default_rng(1)
    labels = rng.choice(3, size=400, p=[0.6, 0.3, 0.1])
    target, ones = np.eye(3)[labels], np.ones((400, 1))
    valid, start, size = np.ones((400, 1), dtype=bool), np.zeros(1, dtype=np.intp), np.array([3])
    w, loss = empirical.descend(ones, target, valid, start, size, 0.5, 300)
    frequency = np.bincount(labels, minlength=3) / 400
    assert np.exp(w[:, 0] - w[:, 0].max()) / np.exp(w[:, 0] - w[:, 0].max()).sum() == pytest.approx(frequency, abs=1e-9)
    assert loss == pytest.approx(-(frequency * np.log(frequency)).sum(), abs=1e-9)
    x = np.hstack([rng.integers(0, 2, size=(400, 2)).astype(float), ones])
    w, _ = empirical.descend(x, target, valid, start, size, 0.05, 3000)
    p = np.exp(empirical.segment_log_softmax(x @ w.T, start, size))
    gradient = (p - target).T @ x / 400
    gradient[:, :-1] += 0.05 * w[:, :-1]
    assert np.abs(gradient).max() < 1e-8
    half = valid.copy()
    half[200:] = False                                              # rows that are not targets do not enter
    w_half, _ = empirical.descend(x, target * half, half, start, size, 0.05, 3000)
    w_first, _ = empirical.descend(x[:200], target[:200], valid[:200], start, size, 0.05, 3000)
    assert w_half == pytest.approx(w_first, abs=1e-8)


def test_the_fit_recovers_the_planted_dependence(fitted):
    dataset, _, model, info = fitted
    assert model.class_prior(()) == pytest.approx([0.5, 0.5], abs=0.1)
    assert model.class_prior((("a", "yes"),)) == pytest.approx([0.1, 0.9], abs=0.1)
    assert model.class_prior((("a", "no"),)) == pytest.approx([0.9, 0.1], abs=0.1)
    assert model.class_prior((("a", "yes"), ("b", "yes"))) == pytest.approx([1 / 82, 81 / 82], abs=0.1)
    assert model.class_prior((("c", "yes"),)) == pytest.approx([0.5, 0.5], abs=0.15)      # c says nothing about the class
    b = model.outcomes((("a", "yes"),), "b")
    assert isinstance(b, Predictive) and b.outcomes == ("no", "yes") and b.weights == pytest.approx([0.18, 0.82], abs=0.1)
    assert model.outcomes((), "b").weights == pytest.approx([0.5, 0.5], abs=0.1)
    outcomes, prior, lik, weights = model.joint((("c", "no"),), "a")
    assert lik == pytest.approx(np.array([[0.9, 0.1], [0.1, 0.9]]), abs=0.1)                       # P(a | class): the class-conditional form
    assert weights == pytest.approx(prior @ lik) and weights.sum() == pytest.approx(1.0) and lik.sum(1) == pytest.approx([1.0, 1.0])
    assert 0 < info["class_loss"] < np.log(2) and info["n_fitted"] == N * 2


def test_budget_is_the_models_own_mutual_information(fitted):
    _, _, model, _ = fitted
    outcomes, prior, lik, weights = model.joint((), "a")
    joint = prior[:, None] * lik
    by_hand = float((joint * np.log(joint / (joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)))).sum())
    assert model.budget((), "a") == pytest.approx(by_hand, abs=1e-12)
    truth = 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5)                             # I(class; a) of the planted joint
    assert model.budget((), "a") == pytest.approx(truth, abs=0.15)
    assert model.budget((), "c") < model.budget((), "a") / 5 and model.budget((("a", "yes"), ("b", "yes")), "c") >= 0
    assert empirical.information(np.array([0.5, 0.5]), np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert empirical.information(np.array([0.3, 0.7]), np.array([[0.4, 0.6], [0.4, 0.6]]), np.array([0.4, 0.6])) == pytest.approx(0.0)


def test_an_outcome_no_class_allows_adds_no_information_and_no_warning():
    prior, lik = np.array([0.5, 0.5]), np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                                    # 0 / 0 would be one
        found = empirical.information(prior, lik, prior @ lik)
        assert empirical.information(np.array([1.0, 0.0]), lik, np.array([0.9, 0.1, 0.0])) == 0.0   # and a class the prior rules out
    assert found == pytest.approx(empirical.information(prior, lik[:, :2], (prior @ lik)[:2])) and found > 0.3


def test_the_likelihood_is_kept_in_logs(fitted):
    _, _, model, _ = fitted
    history = (("a", "yes"),)
    for test, outcome in (("b", "no"), ("s", "p|q"), ("s", "none"), ("a", "sometimes")):
        log_lik = model.log_likelihood(history, test, outcome)
        assert log_lik.shape == (2,) and (log_lik <= 0).all() and np.exp(log_lik) == pytest.approx(model.likelihood(history, test, outcome))
    assert model.log_likelihood((), "a", "sometimes").tolist() == [0.0, 0.0]                # an unknown outcome is no evidence


def test_a_test_already_in_the_history_has_a_point_mass(fitted):
    _, _, model, _ = fitted
    history = (("a", "no"), ("b", "yes"))
    again = model.outcomes(history, "b")
    assert again.outcomes == ("yes",) and again.weights.tolist() == [1.0] and model.budget(history, "b") == 0.0
    drawn = model.outcomes(history, "b", 5, np.random.default_rng(0))
    assert drawn.outcomes == ("yes",) and drawn.weights.tolist() == [1.0]


def test_a_multi_choice_test_is_drawn_from_independent_values_given_the_class(fitted):
    dataset, _, model, _ = fitted
    with pytest.raises(ValueError, match="cannot be enumerated"):
        model.outcomes((), "s")
    with pytest.raises(ValueError, match="random generator"):
        model.outcomes((), "s", 8)
    history = (("a", "yes"),)
    outcomes, prior, lik, weights = model.joint(history, "s", 4000, np.random.default_rng(3))
    assert set(outcomes) <= {"none", "p", "q", "p|q"} and list(outcomes) == sorted(outcomes) and weights.sum() == pytest.approx(1.0)
    for j, token in enumerate(outcomes):
        assert lik[:, j] == pytest.approx(model.likelihood(history, "s", token))
    everything = np.stack([model.likelihood(history, "s", t) for t in ("none", "p", "q", "p|q")], axis=1)
    assert everything.sum(1) == pytest.approx([1.0, 1.0])                                 # the four sets are all there is
    assert everything[1] == pytest.approx([0.04, 0.16, 0.16, 0.64], abs=0.12)             # ill: each value present 8 times in 10
    exact = dict(zip(("none", "p", "q", "p|q"), prior @ everything))
    assert weights == pytest.approx([exact[t] for t in outcomes], abs=0.03)               # the draws follow the mixture
    same = model.joint(history, "s", 16, np.random.default_rng(7))
    again = model.joint(history, "s", 16, np.random.default_rng(7))
    assert same[0] == again[0] and (same[3] == again[3]).all()
    estimate = model.budget(history, "s", 4000, np.random.default_rng(3))
    post = prior[:, None] * everything
    post = post / post.sum(0)
    truth = float(sum(exact[t] * (post[:, j] * np.log(post[:, j] / prior)).sum() for j, t in enumerate(("none", "p", "q", "p|q"))))
    assert estimate == pytest.approx(truth, abs=0.02)


def test_another_prior_replaces_the_models_in_the_mixture_only(fitted):
    _, _, model, _ = fitted
    outcomes, prior, lik, weights = model.joint((), "a", prior=np.array([0.2, 0.8]))
    own = model.joint((), "a")
    assert prior.tolist() == [0.2, 0.8] and lik == pytest.approx(own[2]) and weights == pytest.approx(np.array([0.2, 0.8]) @ own[2])
    drawn = model.joint((), "s", 3000, np.random.default_rng(0), prior=np.array([0.0, 1.0]))
    assert dict(zip(drawn[0], drawn[3]))["p|q"] == pytest.approx(0.64, abs=0.13)


def test_unknown_outcomes_and_context_are_handled_as_documented(fitted):
    _, _, model, _ = fitted
    assert model.class_prior((("a", "sometimes"),)) == pytest.approx(model.class_prior(()))      # switches on no unit
    assert model.likelihood((), "a", "sometimes") == pytest.approx([1.0, 1.0])
    assert model.likelihood((), "a", UNAVAILABLE) == pytest.approx([1.0, 1.0])                    # never missing in training
    assert model.outcomes((("b", "no"),), "a").weights == pytest.approx(model.outcomes((("b", "no"), ("c", "yes")), "a").weights, abs=0.15)


def test_fit_is_deterministic_and_survives_storage(tmp_path):
    dataset, patients = planted(300, seed=4)
    first, _ = empirical.fit(dataset, patients, config.tiny(masks={"ckd": 3}, horizon={"ckd": 3}))
    second, _ = empirical.fit(dataset, patients, config.tiny(masks={"ckd": 3}, horizon={"ckd": 3}))
    assert (first.w_class == second.w_class).all() and (first.w_columns == second.w_columns).all()
    empirical.save(first, tmp_path / "model.npz")
    back = empirical.load(dataset, tmp_path / "model.npz")
    history = (("a", "no"),)
    assert (back.outcomes(history, "b").weights == first.outcomes(history, "b").weights).all()
    with pytest.raises(ValueError, match="do not fit"):
        empirical.EmpiricalWorldModel(dataset, first.w_class[:, :-1], first.w_columns)


def test_context_is_always_observed_and_never_predicted(tmp_path):
    from tiicee.experiments.e7 import synthetic

    files = synthetic.write(tmp_path / "files")
    cfg = config.tiny()
    fit_table, _ = data.load("ddxplus", files / "ddxplus", cfg)
    dataset = data.fit_encoding(fit_table, cfg)
    model, _ = empirical.fit(dataset, data.encode(dataset, fit_table), cfg)
    lay = model.layout
    context_units = np.flatnonzero(lay.column_feature[lay.unit_column] < lay.n_context)
    assert (model.w_columns[context_units] == 0).all()                                    # no softmax was fitted for them
    assert np.abs(model.w_columns[:, context_units]).max() > 0                            # but they are inputs
    start = (("AGE", "bin0"), ("SEX", "F"))
    with pytest.raises(ValueError, match="context"):
        model.outcomes((), "AGE")
    for feature in dataset.tests:
        k = None if feature.kind != "set" else 6
        found = model.outcomes(start, feature.name, k, np.random.default_rng(0))
        assert found.weights.sum() == pytest.approx(1.0) and (found.weights > 0).all()
        assert feature.kind == "set" or found.outcomes == feature.outcomes
