"""The empirical world model of E7: a regularized model of each feature given the observed features,
fitted on the training records (the card, "Readers and pairings"; the chart form of W2 in specification 6.2).

Columns. An ordinary feature is one column whose levels are its option list. A multi-choice feature
is one yes/no column per value its training records show; its outcome is the set of the values
answered yes, and the columns are independent given the class and the history.

Model. Each level and each observed outcome is a unit. A history switches on the units of what it
has observed; nothing else is an input.

    class model      P(y | h)     = softmax over the classes of a linear function of the history's units
    column models    P(l | y, h)  = softmax over the column's levels of a linear function of the
                                    history's units and the class

so the class shifts every column's logits and the history shifts them further: this is the
class-conditional form (W2-cc), whose budget is the B-model. The predictive of a test is the mixture
P(o | h) = sum_y P(y | h) P(o | y, h).

Fit. Every training record gives `masks` rows: a prefix of 0 to horizon - 1 tests in a random order
is observed (context always is), and every unobserved test's columns are targets. Each softmax
minimizes its mean log loss plus (l2 / 2) x squared weights (biases unpenalized), by accelerated
gradient descent with the step the loss's curvature bound allows and a fixed number of iterations.
The fit is deterministic given the records and the fitting stream.

Evidence identity: a test already in the history has a point mass on its recorded outcome. An outcome
no training record showed switches on no unit and has likelihood one for every class.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from tiicee.cee import kl
from tiicee.experiments.e7.config import DATASETS, Config, stream
from tiicee.experiments.e7.data import SEPARATOR, Dataset, Patients
from tiicee.interfaces import Predictive


class Layout:
    """The units of a dataset: which column and feature each belongs to, and the units an outcome switches on."""

    def __init__(self, dataset: Dataset):
        self.features = dataset.context + dataset.tests
        self.n_context = len(dataset.context)
        self.at = {feature.name: i for i, feature in enumerate(self.features)}
        column_feature, sizes, self.columns = [], [], []
        for i, feature in enumerate(self.features):
            levels = [2] * len(feature.members) if feature.kind == "set" else [len(feature.outcomes)]
            self.columns.append(list(range(len(sizes), len(sizes) + len(levels))))
            column_feature += [i] * len(levels)
            sizes += levels
        self.size = np.array(sizes, dtype=np.intp)
        self.start = np.cumsum(self.size) - self.size
        self.column_feature = np.array(column_feature, dtype=np.intp)
        self.unit_column = np.repeat(np.arange(len(sizes)), self.size)
        self.n_units = int(self.size.sum())
        self._index = [{token: k for k, token in enumerate(feature.outcomes)} for feature in self.features]

    def units(self, i: int, token: str) -> list:
        """The units the outcome `token` of feature i switches on: one per column, none for an unknown category."""
        feature = self.features[i]
        if feature.kind == "set":
            chosen = set(token.split(SEPARATOR))
            return [int(self.start[c]) + (member in chosen) for c, member in zip(self.columns[i], feature.members)]
        level = self._index[i].get(token)
        return [] if level is None else [int(self.start[self.columns[i][0]]) + level]

    def token(self, i: int, levels) -> str:
        """The outcome of feature i whose columns have these levels."""
        feature = self.features[i]
        if feature.kind == "set":
            return SEPARATOR.join(m for m, level in zip(feature.members, levels) if level) or feature.default
        return feature.outcomes[int(levels[0])]


def segment_log_softmax(z: np.ndarray, start: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Log of the softmax along the last axis within each segment of units."""
    shifted = z - np.repeat(np.maximum.reduceat(z, start, axis=-1), size, axis=-1)
    return shifted - np.repeat(np.log(np.add.reduceat(np.exp(shifted), start, axis=-1)), size, axis=-1)


def descend(x: np.ndarray, target: np.ndarray, valid: np.ndarray, start: np.ndarray, size: np.ndarray, l2: float,
            iterations: int) -> tuple:
    """Weights [unit, input] of segment-wise softmax regressions, and their mean log loss.

    x is [row, input] with the bias as its last input; target is [row, unit], one-hot within each
    segment where valid [row, segment] is true. Each segment's objective is its mean log loss over
    its valid rows plus (l2 / 2) x its squared weights; the curvature of a softmax's mean log loss
    is at most half the largest squared row norm, which gives the step. Nesterov's momentum.
    """
    rows = valid.sum(0)
    scale = np.repeat(np.where(rows > 0, 1.0 / np.maximum(rows, 1), 0.0), size)
    mask = np.repeat(valid, size, axis=1)
    step = 1.0 / (0.5 * float((x * x).sum(1).max()) + l2)

    def gradient(w):
        g = np.exp(segment_log_softmax(x @ w.T, start, size))
        g *= mask
        g -= target
        g *= scale
        g = g.T @ x
        g[:, :-1] += l2 * w[:, :-1]
        return g

    w = ahead = np.zeros((target.shape[1], x.shape[1]))
    momentum = 1.0
    for _ in range(iterations):
        new = ahead - step * gradient(ahead)
        following = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
        ahead = new + (momentum - 1.0) / following * (new - w)
        w, momentum = new, following
    loss = -(target * segment_log_softmax(x @ w.T, start, size) * scale).sum(0)
    return w, float(np.add.reduceat(loss, start)[rows > 0].mean())


class EmpiricalWorldModel:
    """P_hat(o | h, a) and its class-conditional form, for the tests of one dataset."""

    name = "empirical"

    def __init__(self, dataset: Dataset, w_class: np.ndarray, w_columns: np.ndarray):
        self.dataset, self.layout = dataset, Layout(dataset)
        self.w_class, self.w_columns = np.asarray(w_class, dtype=float), np.asarray(w_columns, dtype=float)
        n_class, n_units = len(dataset.classes), self.layout.n_units
        if self.w_class.shape != (n_class, n_units + 1) or self.w_columns.shape != (n_units, n_units + n_class + 1):
            raise ValueError("the weights do not fit the dataset's units and classes")
        self._last = None

    def _state(self, history) -> tuple:
        """(P(y | h), log P(level | y, h) as [class, unit]) at one history; the latest history is kept."""
        if self._last is None or self._last[0] != history:
            lay, n = self.layout, self.layout.n_units
            on = [u for name, token in history for u in lay.units(lay.at[name], token)]
            logit = self.w_class[:, on].sum(1) + self.w_class[:, -1]
            prior = np.exp(logit - logit.max())
            z = (self.w_columns[:, on].sum(1) + self.w_columns[:, -1])[None, :] + self.w_columns[:, n:-1].T
            self._last = (history, prior / prior.sum(), segment_log_softmax(z, lay.start, lay.size))
        return self._last[1], self._last[2]

    def class_prior(self, history) -> np.ndarray:
        """P(y | h)."""
        return self._state(history)[0]

    def log_likelihood(self, history, test, outcome) -> np.ndarray:
        """log P(outcome | y, h, test) for every class: the sum over the test's columns."""
        log_p = self._state(history)[1]
        return log_p[:, self.layout.units(self.layout.at[test], outcome)].sum(1)

    def likelihood(self, history, test, outcome) -> np.ndarray:
        """P(outcome | y, h, test) for every class: the product over the test's columns."""
        return np.exp(self.log_likelihood(history, test, outcome))

    def joint(self, history, test, k: Optional[int] = None, rng: Optional[np.random.Generator] = None, prior=None) -> tuple:
        """(outcomes, P(y | h), P(o | y, h) as [class, outcome], weights) of one test at one history.

        k None is the exact predictive over the test's option list, which a multi-choice test does not
        have. Otherwise k draws from sum_y prior(y) P(o | y, h), merged: weights are shares of the
        draws. prior replaces P(y | h) in the mixture (the prior-times-likelihood baseline).
        """
        lay, (own, log_p) = self.layout, self._state(history)
        prior = own if prior is None else np.asarray(prior, dtype=float)
        recorded = dict(history).get(test)
        if recorded is not None:
            return (recorded,), prior, np.ones((len(prior), 1)), np.ones(1)
        i = lay.at[test]
        if i < lay.n_context:
            raise ValueError(f"{test!r} is context, not a test")
        columns = lay.columns[i]
        if k is None:
            if lay.features[i].kind == "set":
                raise ValueError(f"the outcomes of {test!r} cannot be enumerated; ask for k draws")
            first = int(lay.start[columns[0]])
            lik = np.exp(log_p[:, first:first + int(lay.size[columns[0]])])
            return lay.features[i].outcomes, prior, lik, prior @ lik
        if rng is None:
            raise ValueError("k draws need a random generator")
        classes = rng.choice(len(prior), size=k, p=prior / prior.sum())
        levels = np.empty((k, len(columns)), dtype=np.intp)
        for j, c in enumerate(columns):
            p = np.exp(log_p[classes, lay.start[c]:lay.start[c] + lay.size[c]])
            levels[:, j] = np.minimum((rng.random(k)[:, None] > np.cumsum(p, axis=1)).sum(1), lay.size[c] - 1)
        drawn = [lay.token(i, row) for row in levels]
        outcomes = tuple(sorted(set(drawn)))
        weights = np.array([drawn.count(o) for o in outcomes], dtype=float) / k
        lik = np.stack([np.exp(log_p[:, lay.units(i, o)].sum(1)) for o in outcomes], axis=1)
        return outcomes, prior, lik, weights

    def outcomes(self, history, test, k: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> Predictive:
        """The WorldModel interface: k None is exact enumeration, otherwise k merged draws."""
        found, _, _, weights = self.joint(history, test, k, rng)
        return Predictive(tuple(found), weights / weights.sum())

    def budget(self, history, test, k: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> float:
        """B-model: the model's own I(Y; O | h, a) in nats; over k draws where the outcomes cannot be enumerated."""
        _, prior, lik, weights = self.joint(history, test, k, rng)
        return information(prior, lik, weights)


def information(prior: np.ndarray, lik: np.ndarray, weights: np.ndarray) -> float:
    """sum_o weights(o) KL(post(. | o) || prior), with post(y | o) proportional to prior(y) x lik[y, o].

    With weights = prior @ lik this is the mutual information of the joint; with shares of draws it
    is its estimate on those draws. An outcome no class allows has no posterior and adds nothing.
    """
    post = prior[:, None] * lik
    total = post.sum(0)
    post = (post / np.where(total > 0, total, 1.0)).T
    return float(np.asarray(weights) @ kl(post, prior))


def fit(dataset: Dataset, patients: Patients, cfg: Config) -> tuple:
    """(the model fitted on these training patients, {"class_loss", "column_loss", "n_fitted"}): the two mean log
    losses at the end of the fit, and the number of masked copies of a record it ran on."""
    lay = Layout(dataset)
    n, n_class, n_tests, n_context = len(patients.ids), len(dataset.classes), len(dataset.tests), lay.n_context
    full = np.zeros((n, lay.n_units))
    for row, (context, tokens) in enumerate(zip(patients.context, patients.tokens)):
        for i, token in enumerate(context + tokens):
            full[row, lay.units(i, token)] = 1.0
    rng = stream(cfg.seed, "fitting", DATASETS.index(dataset.name), 1)
    who = np.repeat(np.arange(n), cfg.masks[dataset.name])
    position = rng.permuted(np.tile(np.arange(n_tests), (len(who), 1)), axis=1)         # each test's place in a random order
    observed = np.ones((len(who), n_context + n_tests), dtype=bool)
    observed[:, n_context:] = position < rng.integers(0, dataset.horizon, size=len(who))[:, None]
    seen = observed[:, lay.column_feature][:, lay.unit_column]
    ones = np.ones((len(who), 1))
    x = full[who] * seen
    w_class, class_loss = descend(np.hstack([x, ones]), np.eye(n_class)[np.array(patients.y)[who]], np.ones((len(who), 1), dtype=bool),
                                  np.zeros(1, dtype=np.intp), np.array([n_class]), cfg.l2, cfg.fit_iterations)
    w_columns, column_loss = descend(np.hstack([x, np.eye(n_class)[np.array(patients.y)[who]], ones]), full[who] * ~seen,
                                     ~observed[:, lay.column_feature], lay.start, lay.size, cfg.l2, cfg.fit_iterations)
    return EmpiricalWorldModel(dataset, w_class, w_columns), {"class_loss": class_loss, "column_loss": column_loss, "n_fitted": int(len(who))}


def save(model: EmpiricalWorldModel, path) -> None:
    np.savez_compressed(path, w_class=model.w_class, w_columns=model.w_columns)


def load(dataset: Dataset, path) -> EmpiricalWorldModel:
    with np.load(path) as stored:
        return EmpiricalWorldModel(dataset, stored["w_class"], stored["w_columns"])
