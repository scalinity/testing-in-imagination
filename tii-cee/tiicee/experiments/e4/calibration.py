"""The five-parameter output calibration of R1 (specification 10.1; EXPERIMENT_CARDS/E4.md): four class
offsets a and one temperature T, a named component of the reader.

    belief(h)(d)  proportional to  exp((s_d(h) + a_d) / T),

where s(h) is R1's reading of a history, the log probability of each canonical continuation, which
carries verbalizer and length effects. The parameters are fitted on the initial belief only: they
minimize the log loss of the belief at the empty history against the diagnosis. The same map is
then the reader's readout at every history, before and after a real or an imagined result, so an
increment q / b compares two beliefs read the same way. Only three of the four offsets matter (a
common shift changes nothing); they are reported summing to zero.

Cross-fitting by admission: the calibration applied to an admission is fitted on the folds that
do not hold it (`crossfit`), since it touches labels outside the training split (specification 15).

The fit is the convex problem in (1 / T, a / T), solved by Newton's method with step halving. A
temperature that is not positive means the readings rank the diagnoses backwards; that is an
error, not a calibration. Where the initial readings do not vary across admissions the
temperature is not identified (any temperature fits with other offsets); a penalty of RIDGE per
admission on (1 / T - 1) squared then leaves it at 1, and changes an identified fit by less than
the tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_STEPS, TOLERANCE, RIDGE = 100, 1e-10, 1e-9


@dataclass(frozen=True)
class Calibration:
    offsets: np.ndarray  # one per class, summing to zero
    temperature: float
    converged: bool = True

    def apply(self, scores) -> np.ndarray:
        """The belief for one reading, or one belief per row of readings."""
        logits = (np.asarray(scores, dtype=float) + self.offsets) / self.temperature
        belief = np.exp(logits - logits.max(-1, keepdims=True))
        return belief / belief.sum(-1, keepdims=True)


def _loss(scores, onehot, beta, c) -> float:
    logits = beta * scores + c
    top = logits.max(1, keepdims=True)
    log_loss = -((logits - top - np.log(np.exp(logits - top).sum(1, keepdims=True))) * onehot).sum()
    return float(log_loss + 0.5 * RIDGE * len(scores) * (beta - 1.0) ** 2)


def fit(scores, labels) -> Calibration:
    """scores [n, C] are readings of n initial histories; labels [n] index the true class."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=np.int64)
    n, classes = scores.shape
    onehot = np.eye(classes)[labels]
    beta, c, converged = 1.0, np.zeros(classes), False
    for _ in range(MAX_STEPS):
        logits = beta * scores + c
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        gradient = np.concatenate([[((p - onehot) * scores).sum() + RIDGE * n * (beta - 1.0)], (p - onehot).sum(0)])
        if np.abs(gradient).max() <= TOLERANCE * n:
            converged = True
            break
        mean_score = (p * scores).sum(1)  # per admission, the expected score under the current belief
        hessian = np.empty((1 + classes, 1 + classes))
        hessian[0, 0] = ((p * scores ** 2).sum(1) - mean_score ** 2).sum() + RIDGE * n
        hessian[0, 1:] = hessian[1:, 0] = (p * (scores - mean_score[:, None])).sum(0)
        hessian[1:, 1:] = np.diag(p.sum(0)) - p.T @ p
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]  # minimum norm: no common shift of the offsets
        size, here = 1.0, _loss(scores, onehot, beta, c)
        while size > 1e-12 and _loss(scores, onehot, beta - size * step[0], c - size * step[1:]) > here:
            size /= 2
        beta, c = beta - size * step[0], c - size * step[1:]
    if not beta > 0:
        raise ValueError("the fitted temperature is not positive: the readings rank the diagnoses backwards")
    offsets = c / beta
    return Calibration(offsets - offsets.mean(), float(1.0 / beta), converged)


def crossfit(scores, labels, folds) -> dict:
    """fold -> the calibration fitted on every other fold's initial readings."""
    scores, labels, folds = np.asarray(scores, dtype=float), np.asarray(labels), np.asarray(folds)
    return {int(f): fit(scores[folds != f], labels[folds != f]) for f in np.unique(folds)}
