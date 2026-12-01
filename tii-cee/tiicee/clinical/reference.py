"""R3, the reference reader on charts, and the held-out information budget B-held-out
(specification 5.11 and 6.2), estimated as tiicee/experiments/e1/heldout.py estimates it in the twin.

R3 is a regularized multinomial logistic partial-evidence classifier (E1's ReferenceReader, its
fitting unchanged) on the training split only. Every training admission contributes the prefixes
of one random order of its available tests. Features of a prefix: an intercept and the presence
of each hashed token of the history (retrieval.tokens: words, and the thresholds numeric
laboratory items reach), so the order of results does not enter.

B-held-out. R3 is cross-fitted by admission in FOLDS folds; from the out-of-fold predictions, the
reduction in log loss when one more result is added is grouped by the test added and by the
stratum of the history before it (results already read: 0, 1, 2 or more; R3's largest
probability above 0.8 or not). The budget of a cell is the one-sided lower 90% bootstrap bound of
the mean reduction over the admissions of the estimation folds, floored at zero; the cell is
eligible for CEE-Scale only if that bound does not exceed the mean reduction on the fold kept
apart. A cell without data in both has budget 0 and is not eligible. The scored admissions of E4
are never in the training split, so every budget is measured on folds that exclude them.

Streams of the fitting seed: (seed, 1) the random orders; (seed, 2, test, stratum) each bound's
bootstrap. Admissions are taken in fingerprint order, so nothing depends on file order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tiicee import stats
from tiicee.cee import floor_norm
from tiicee.clinical.retrieval import hashed, tokens
from tiicee.experiments.e1.heldout import N_STRATA, ReferenceReader, stratum

DIM, L2, FOLDS, LEVEL, N_BOOT = 2048, 1.0, 5, 0.90, 10_000
MAX_ITER = 5000  # of each fit; ReferenceReader's own default, as E1 ran it


def features(history) -> np.ndarray:
    """An intercept and the presence of each hashed token of what the history shows."""
    labs, found = dict(history.labs), tokens(history.summary)
    for test, text in history.provided:
        found += tokens(text, labs.get(test, ()))
    x = np.zeros(1 + DIM)
    x[0] = 1.0
    x[1 + hashed(found, DIM)[0]] = 1.0
    return x


@dataclass(frozen=True)
class Reference:
    tests: tuple
    classes: tuple
    weights: np.ndarray   # R3 fitted on every training prefix: the strata of new histories
    budget: np.ndarray    # [test, stratum], nats
    eligible: np.ndarray  # [test, stratum]
    cells: tuple          # how each cell was estimated: counts, means, the bound

    def probabilities(self, history) -> np.ndarray:
        return ReferenceReader._probabilities(features(history)[None, :], self.weights)[0]

    def stratum(self, history) -> int:
        return int(stratum(len(history.provided), self.probabilities(history).max()))

    def budget_at(self, history, test):
        """(budget in nats, eligible, stratum) for adding `test` at this history."""
        cell = self.stratum(history)
        t = self.tests.index(test)
        return float(self.budget[t, cell]), bool(self.eligible[t, cell]), cell

    def save(self, directory) -> None:
        directory = Path(directory)
        np.savez(directory / "reference.npz", weights=self.weights, budget=self.budget, eligible=self.eligible)
        (directory / "reference.json").write_text(json.dumps({
            "tests": list(self.tests), "classes": list(self.classes), "dim": DIM, "l2": L2, "folds": FOLDS,
            "level": LEVEL, "cells": list(self.cells)}, sort_keys=True, indent=2) + "\n")

    @classmethod
    def load(cls, directory) -> "Reference":
        directory = Path(directory)
        described = json.loads((directory / "reference.json").read_text())
        if described["dim"] != DIM:
            raise ValueError("the reference reader was fitted with another feature size")
        with np.load(directory / "reference.npz") as arrays:
            return cls(tuple(described["tests"]), tuple(described["classes"]), arrays["weights"], arrays["budget"],
                       arrays["eligible"], tuple(described["cells"]))


def fit(records, tests, classes, seed, n_boot=N_BOOT) -> Reference:
    """R3 and the budget table from training records."""
    tests, classes = tuple(tests), tuple(classes)
    records = sorted(records, key=lambda r: r.fingerprint)
    if len({r.fingerprint for r in records}) != len(records):
        raise ValueError("a training admission appears more than once")
    ranked = sorted(range(len(records)), key=lambda n: (records[n].label, records[n].fingerprint))
    fold = np.empty(len(records), dtype=np.int64)
    fold[ranked] = np.arange(len(records)) % FOLDS  # stratified by diagnosis, by content
    orders = np.random.default_rng([seed, 1])
    x, y, admission, read, added = [], [], [], [], []
    for n, record in enumerate(records):
        available = [t for t in tests if record.available(t)]
        order = [available[i] for i in orders.permutation(len(available))]
        for k in range(len(order) + 1):
            x.append(features(record.at(order[:k])))
            y.append(classes.index(record.label))
            admission.append(n)
            read.append(k)
            added.append(tests.index(order[k]) if k < len(order) else -1)  # -1: the admission's last prefix
    x, y, admission, read, added = np.array(x), np.array(y), np.array(admission), np.array(read), np.array(added)

    row_fold, probability = fold[admission], np.empty((len(y), len(classes)))
    for f in range(FOLDS):  # cross-fitted by admission: a prefix is predicted by a reader that saw none of its admission
        inside = row_fold == f
        probability[inside] = ReferenceReader(DIM, 1, len(classes), L2).fit(x[~inside], y[~inside], max_iter=MAX_ITER).predict(x[inside])
    loss = -np.log(floor_norm(probability)[np.arange(len(y)), y])
    reduction = np.zeros(len(y))
    reduction[:-1] = loss[:-1] - loss[1:]  # read only where a test was added: the next row is the same admission's
    cell = stratum(read, probability.max(1))

    budget, eligible, cells = np.zeros((len(tests), N_STRATA)), np.zeros((len(tests), N_STRATA), dtype=bool), []
    for t, test in enumerate(tests):
        for s in range(N_STRATA):
            here = (added == t) & (cell == s)
            estimation, check = here & (row_fold < FOLDS - 1), here & (row_fold == FOLDS - 1)
            record = {"test": test, "stratum": s, "n_estimation": int(estimation.sum()), "n_check": int(check.sum()),
                      "mean_estimation": None, "bound": None, "mean_check": None, "budget": 0.0, "eligible": False}
            if estimation.any() and check.any():
                interval = stats.paired_interval(reduction[estimation], None, admission[estimation], n_boot,
                                                 rng=np.random.default_rng([seed, 2, t, s]), level=2 * LEVEL - 1)
                bound, mean_check = interval["ci"][0], float(reduction[check].mean())
                record.update(mean_estimation=float(reduction[estimation].mean()), bound=bound, mean_check=mean_check,
                              budget=max(bound, 0.0), eligible=bool(bound <= mean_check))
                budget[t, s], eligible[t, s] = record["budget"], record["eligible"]
            cells.append(record)
    weights = ReferenceReader(DIM, 1, len(classes), L2).fit(x, y, max_iter=MAX_ITER).weights
    return Reference(tests, classes, weights, budget, eligible, tuple(cells))
