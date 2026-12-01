"""One patient under one reader: the measurement along its random order, and the rollouts that count tests used.

A reader is any object with `classes` and `beliefs(histories)`; the W4 sampler any object with
`exact_many(items)` (tiicee.lm's LMReader and LMWorldModel, or a fake). Histories are render.py's.

State. At a history, the reader's belief, and for every test not yet in it: the outcomes read, the
reader's belief after each, and each pairing's weight on them. A test with one column and at most K
options on its list is read at every option, once, and the two pairings differ only in their
weights (the exact form). Any other test gets K draws from the fitted model; the reader's own
weights are exact wherever the list has at most K options, a short list of sets included, and K
draws from it otherwise; the union is read. The patient's own outcome is always read. A state is
computed once per history, in two batched reader calls at most. The draws at a history come from a
stream of that history and pairing, so they are the same whichever rollout reaches it first.

Measurement (the card, "Measurements"). The patient follows its random order for `horizon` steps.
At each step every remaining test is scored on the stateful track (the E1-B track), per pairing:

    proposals     m_o = c_t x q_o / b_t, projected onto mean c_t with the pairing's weights: u_t, Z_o
    predicted     KL_inc = sum_y c_t log u_t - sum_o P_hat(o) log Z_o                    (label-free)
    realized      g = log u_t(y) - log Z_real, with Z_real = u_t . m_real                (specification 5.4)
    prior term    log u_t(y) - sum_y c_t log u_t             world-model term   sum_o P_hat(o) log Z_o - log Z_real

so that KL_inc + prior term + world-model term = g on every row. The test the order takes next
moves the track: c_(t+1) = u_t x m_real, normalized. At that test the raw pair's budget-implied
scale tau_B (two-sided, B-model of the empirical model) and its incoherence at tau_B are kept:
amendment A2's coordinates at step 0, their per-step profile after it.

Rollouts (the contract's "tests used"). Each starts at the patient's starting history and requests
tests until it commits or has used `horizon` steps; an UNAVAILABLE result is free and uses a step.

    raw    the raw simulate-and-re-query score, sum_o P_hat(o) KL(q_o || b) per unit cost (ACTMED-style),
           with the confidence-threshold commit, both on the raw reader
    cee    CEE-Select and CEE-Commit on the stateful track: coherent VOI under the identity utility
           minus lambda x expected charged cost
    bed    prior-times-likelihood information gain under the empirical model (BED-LLM-style): the
           reader's starting belief updated by the model's class-conditional likelihood, with the
           confidence-threshold commit. It reads the reader once

No acquisition or commit rule sees the label or an outcome it has not requested.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Optional

import numpy as np

from tiicee import cee
from tiicee.cee import floor_norm
from tiicee.experiments.e7 import render
from tiicee.experiments.e7.config import DATASETS, PAIRINGS, Config, stream
from tiicee.experiments.e7.data import Dataset, Patients
from tiicee.experiments.e7.empirical import EmpiricalWorldModel, information
from tiicee.interfaces import UNAVAILABLE

SCALE_VARIANT = "two-sided"                             # the regime-map diagnostic (amendment A2)
ROW_FIELDS = ("kl_inc", "gain", "prior_term", "wm_term", "converged")
STEP_FIELDS = ("tau_b", "tau_clipped", "tau_search", "kl_inc_at_tau")
ARMS = tuple(f"{arm}_{pairing}" for arm in ("raw", "cee") for pairing in PAIRINGS) + ("bed",)
ARM_FIELDS = ("tests_used", "correct", "log_loss", "brier", "charged")
STREAMS = PAIRINGS + ("bed",)                           # what draws: each pairing, and the prior-times-likelihood arm


class OutOfTime(Exception):
    """Raised before a state is opened, or given the sampler's weights, once a scene's `halt` says so: the bench's
    time limit, or Slurm's warning."""


@dataclass
class State:
    """What the reader and the world models say at one history."""

    tests: tuple        # indices of the tests not yet in the history
    b: np.ndarray       # the reader's belief
    outcomes: list      # per test, the outcomes read
    q: list             # per test, the reader's belief after each outcome read, [outcome, class]
    real: list          # per test, the position of the patient's own outcome among those read
    weights: dict       # pairing -> per test, P_hat of each outcome read (zero outside that pairing's support)
    budget: list        # per test, the B-model of the empirical model


def scores(belief: np.ndarray, y: int) -> tuple:
    """(log loss, correct, Brier score) of one belief. A tracked belief is scored as it stands."""
    target = np.zeros(len(belief))
    target[y] = 1.0
    return float(-np.log(max(belief[y], np.finfo(float).tiny))), float(np.argmax(belief) == y), float(((belief - target) ** 2).sum())


class Scene:
    """One scored patient under one reader and both pairings.

    states holds every state opened so far, by history; calls counts them, and the requests sent to
    the reader and the sampler.
    """

    def __init__(self, dataset: Dataset, patients: Patients, i: int, reader, w4, empirical: EmpiricalWorldModel, cfg: Config,
                 halt=None):
        self.dataset, self.reader, self.w4, self.empirical, self.cfg, self.halt = dataset, reader, w4, empirical, cfg, halt
        self.y, self.tokens = int(patients.y[i]), patients.tokens[i]
        self.order = tuple(patients.orders[i][:dataset.horizon])
        self.start = render.start(dataset, patients, i)
        self.key = (DATASETS.index(dataset.name), i)
        self.utility = cee.identity_utility(len(dataset.classes))
        self.calls = {"states": 0, "requests": 0}
        self.states, self._beliefs = {}, {}

    def draws(self, name: str, history) -> np.random.Generator:
        """The stream of one of STREAMS at one history. What is drawn at a history does not depend on what was
        opened before it, so an arm run alone draws what it draws after the measurement and the other arms."""
        return stream(self.cfg.seed, "montecarlo", *self.key, STREAMS.index(name), zlib.crc32(repr(history).encode()))

    def enumerable(self, feature) -> bool:
        """Whether the fitted model's predictive of a test is exact: one column of at most K options."""
        return feature.kind != "set" and len(feature.outcomes) <= self.cfg.k

    def _read(self, histories: list) -> list:
        self.calls["requests"] += len(histories)
        return [np.asarray(b, dtype=float) for b in self.reader.beliefs(histories)] if histories else []

    def belief(self, history) -> np.ndarray:
        """The reader's belief at a history: one read, unless the history is already known."""
        if history not in self._beliefs:
            self._beliefs[history] = self._read([history])[0]
        return self._beliefs[history]

    def state(self, history, pairings=PAIRINGS) -> State:
        """The state at a history, with at least these pairings' weights."""
        state = self.states.get(history)
        sampler = "w4" in pairings and (state is None or "w4" not in state.weights)
        if (state is None or sampler) and self.halt is not None and self.halt():       # before anything more is asked of a model
            raise OutOfTime
        if state is None:
            state = self.states[history] = self._open(history)
            self.calls["states"] += 1
        if sampler:
            self._add_w4(history, state)
        return state

    def _open(self, history) -> State:
        dataset, known, rng = self.dataset, {name for name, _ in history}, self.draws("empirical", history)
        tests = tuple(j for j, feature in enumerate(dataset.tests) if feature.name not in known)
        outcomes, supports, budget = [], [], []
        for j in tests:
            feature = dataset.tests[j]
            k = None if self.enumerable(feature) else self.cfg.k
            found, prior, lik, weights = self.empirical.joint(history, feature.name, k, rng)
            read = list(found)
            if self.tokens[j] not in read:
                read.append(self.tokens[j])
            outcomes.append(read)
            supports.append(dict(zip(found, weights)))
            budget.append(information(prior, lik, weights))
        imagined = [render.extend(history, dataset.tests[j].name, o) for j, read in zip(tests, outcomes) for o in read]
        beliefs = self._read(([] if history in self._beliefs else [history]) + imagined)
        beliefs = [self._beliefs.setdefault(history, beliefs[0])] + beliefs[len(beliefs) - len(imagined):]
        cuts = np.cumsum([1] + [len(read) for read in outcomes])
        q = [np.array(beliefs[cuts[n]:cuts[n + 1]]) for n in range(len(tests))]
        real = [read.index(self.tokens[j]) for j, read in zip(tests, outcomes)]
        weights = [np.array([support.get(o, 0.0) for o in read]) for support, read in zip(supports, outcomes)]
        return State(tests, beliefs[0], outcomes, q, real, {"empirical": weights}, budget)

    def _add_w4(self, history, state: State) -> None:
        """The reader's own distribution over each test's option list: exact where the list has at most K options
        (the card's "exact form where enumerable"), K draws from it, merged, where it has more."""
        dataset, rng = self.dataset, self.draws("w4", history)
        self.calls["requests"] += len(state.tests)
        predictives = self.w4.exact_many([(history, dataset.tests[j].name) for j in state.tests])
        supports, extra = [], []
        for n, (j, predictive) in enumerate(zip(state.tests, predictives)):
            p = np.asarray(predictive.weights, dtype=float)
            support = dict(zip(predictive.outcomes, p / p.sum()))
            if len(p) > self.cfg.k:
                drawn = rng.choice(len(p), size=self.cfg.k, p=p / p.sum())
                support = {predictive.outcomes[o]: float((drawn == o).mean()) for o in sorted(set(drawn.tolist()))}
            for o in support:
                if o not in state.outcomes[n]:
                    state.outcomes[n].append(o)
                    extra.append((n, render.extend(history, dataset.tests[j].name, o)))
            supports.append(support)
        for (n, _), belief in zip(extra, self._read([h for _, h in extra])):
            state.q[n] = np.vstack([state.q[n], belief])
            state.weights["empirical"][n] = np.append(state.weights["empirical"][n], 0.0)
        state.weights["w4"] = [np.array([support.get(o, 0.0) for o in read]) for support, read in zip(supports, state.outcomes)]


def proposal(c: np.ndarray, b: np.ndarray, q_real: np.ndarray) -> np.ndarray:
    """The stateful track's uncorrected update, c x q_real / b, normalized (specification 5.9)."""
    m = c * floor_norm(q_real) / floor_norm(b)
    return m / m.sum()


def bayes(belief: np.ndarray, log_lik: np.ndarray) -> np.ndarray:
    """belief x likelihood, normalized, from the likelihood's logarithm: a likelihood too small for a float in
    every class (a multi-choice answer's is a product over its values) still leaves a belief."""
    log_b = np.log(np.maximum(belief, np.finfo(float).tiny)) + log_lik
    b = np.exp(log_b - log_b.max())
    return b / b.sum()


def point(c: np.ndarray, b: np.ndarray, w: np.ndarray, q: np.ndarray, q_real: np.ndarray, y: int) -> tuple:
    """One test at one state on the stateful track: (the row of ROW_FIELDS, the belief carried forward if it is taken)."""
    keep = w > 0
    step = cee.stateful_step(c, b, w[keep], q[keep], real_posterior=q_real)
    p = step.projection
    log_u, log_z_real = np.log(p.u), float(np.log(p.u @ proposal(c, b, q_real)))
    row = (p.kl_inc, cee.realized_gain(p.u, log_z_real, y), float(log_u[y] - p.prior @ log_u),
           float(p.weights @ p.log_z - log_z_real), p.converged)
    return row, step.belief


def measure(scene: Scene) -> dict:
    """The patient's record along its random order (the module docstring's "Measurement")."""
    dataset, y = scene.dataset, scene.y
    rows = {name: [] for name in ("row_step", "row_test", "row_q_real")}
    rows.update({f"{p}_{name}": [] for p in PAIRINGS for name in ROW_FIELDS + STEP_FIELDS + ("taken_w",)})
    history, raw, budget, taken_q, taken_real, bed = scene.start, [], [], [], [], []
    for t, taken in enumerate(scene.order):
        state = scene.state(history)
        if t == 0:
            c = {p: floor_norm(state.b) for p in PAIRINGS}
            repaired = {p: [c[p]] for p in PAIRINGS}
            bed.append(floor_norm(state.b))
        raw.append(state.b)
        for n, j in enumerate(state.tests):
            q_real = state.q[n][state.real[n]]
            rows["row_step"].append(t)
            rows["row_test"].append(j)
            rows["row_q_real"].append(q_real)
            for p in PAIRINGS:
                w = state.weights[p][n]
                row, moved = point(c[p], state.b, w, state.q[n], q_real, y)
                for name, value in zip(ROW_FIELDS, row):
                    rows[f"{p}_{name}"].append(value)
                if j == taken:
                    keep = w > 0
                    found = cee.scale(state.b, w[keep], state.q[n][keep], state.budget[n], SCALE_VARIANT)
                    values = (found.tau_b, found.path.startswith("clipped"), found.search_converged,
                              found.kl_inc if found.converged else np.nan)
                    for name, value in zip(STEP_FIELDS, values):
                        rows[f"{p}_{name}"].append(value)
                    rows[f"{p}_taken_w"].append(w)
                    repaired[p].append(moved)
            if j == taken:
                budget.append(state.budget[n])
                taken_q.append(state.q[n])
                taken_real.append(state.real[n])
        name, token = dataset.tests[taken].name, scene.tokens[taken]
        bed.append(bayes(bed[-1], scene.empirical.log_likelihood(history, name, token)))
        c = {p: repaired[p][-1] for p in PAIRINGS}
        history = render.extend(history, name, token)
    raw.append(scene.belief(history))
    record = {"y": np.array(y), "order": np.array(scene.order), "beliefs_raw": np.array(raw), "budget": np.array(budget),
              "bed": np.array(bed), "taken_ptr": np.cumsum([0] + [len(q) for q in taken_q]), "taken_q": np.vstack(taken_q),
              "taken_real": np.array(taken_real)}
    record.update({name: np.array(values) for name, values in rows.items() if not name.endswith("taken_w")})
    record.update({f"{p}_taken_w": np.concatenate(rows[f"{p}_taken_w"]) for p in PAIRINGS})
    record.update({f"{p}_repaired": np.array(repaired[p]) for p in PAIRINGS})
    return record


def track(record: dict, pairing: str, threshold=None, uniform: bool = False, tau=None) -> np.ndarray:
    """Beliefs along the patient's order, replayed from a stored record: [step, class].

    With no option this is the stateful track of the measurement (record[pairing + "_repaired"]).
    threshold, one number per step, is CEE-Gate: the step's correction is applied only if its KL_inc
    exceeds it, and the uncorrected update is carried otherwise. uniform gives every outcome the
    pairing proposed the same weight (the uniform-weight projection). tau, one number per step,
    replaces the projection by the tempered update c x (q_real / b) ** (1 / tau) (the labeled
    evidence temperature).
    """
    raw, q_all, ptr = record["beliefs_raw"], record["taken_q"], record["taken_ptr"]
    c = floor_norm(raw[0])
    out, log_c = [c], np.log(c)
    for t, real in enumerate(record["taken_real"]):
        q, w = q_all[ptr[t]:ptr[t + 1]], record[f"{pairing}_taken_w"][ptr[t]:ptr[t + 1]]
        if tau is not None:                     # kept in logs: a strong temper can take a class below the smallest float
            log_c = log_c + (np.log(floor_norm(q[real])) - np.log(floor_norm(raw[t]))) / tau[t]
            log_c = log_c - log_c.max() - np.log(np.exp(log_c - log_c.max()).sum())
            c = np.exp(log_c)
        else:
            keep = w > 0
            step = cee.stateful_step(c, raw[t], np.full(keep.sum(), 1.0 / keep.sum()) if uniform else w[keep], q[keep],
                                     real_posterior=q[real])
            allowed = threshold is None or step.projection.kl_inc > threshold[t]
            c = step.belief if allowed else proposal(c, raw[t], q[real])
        out.append(c)
    return np.array(out)


def _arm(used: int, belief: np.ndarray, charged: float, y: int) -> np.ndarray:
    log_loss, correct, brier = scores(belief, y)
    return np.array([used, correct, log_loss, brier, charged])


def path(scene: Scene, arm: str, pairing: Optional[str] = None) -> tuple:
    """One rollout of an arm of the module docstring: (the tests it requested, in order; its final belief; the cost
    charged). The label is not read here."""
    dataset, cfg, empirical = scene.dataset, scene.cfg, scene.empirical
    history, requested, charged = scene.start, [], 0.0
    belief = floor_norm(scene.belief(history))
    while len(requested) < dataset.horizon:
        if arm != "cee" and belief.max() >= cfg.threshold:
            break
        if arm == "bed":
            known = {name for name, _ in history}
            tests = [j for j, feature in enumerate(dataset.tests) if feature.name not in known]
            rng, value = scene.draws("bed", history), []
            for j in tests:
                feature = dataset.tests[j]
                _, _, lik, weights = empirical.joint(history, feature.name, None if scene.enumerable(feature) else cfg.k, rng, prior=belief)
                value.append(information(belief, lik, weights) / dataset.cost[j])
            chosen = tests[int(np.argmax(value))]
            moved = bayes(belief, empirical.log_likelihood(history, dataset.tests[chosen].name, scene.tokens[chosen]))
        else:
            state = scene.state(history, (pairing,))
            value = []
            for n, j in enumerate(state.tests):
                w = state.weights[pairing][n]
                keep = w > 0
                if arm == "raw":
                    value.append(cee.entropy_change_surrogate(state.b, w[keep], state.q[n][keep]).reaction_term / dataset.cost[j])
                    continue
                p = cee.stateful_step(belief, state.b, w[keep], state.q[n][keep], real_index=0).projection
                voi = cee.coherent_voi(p.prior, p.weights, p.corrected if p.converged else p.posteriors, scene.utility)
                available = 1.0 - sum(share for o, share in zip(state.outcomes[n], w) if o == UNAVAILABLE)
                value.append(cee.net_value(voi, cee.expected_charged_cost(min(max(available, 0.0), 1.0), dataset.cost[j]), cfg.lam))
            if arm == "cee" and cee.commit(belief, scene.utility, value)[0]:    # no test has positive net value
                break
            n = int(np.argmax(value)) if arm == "raw" else cee.select(value)
            chosen = state.tests[n]
            if arm == "cee":                                                    # the raw arm keeps the reader's own belief
                w, q_real = state.weights[pairing][n], state.q[n][state.real[n]]
                moved = cee.stateful_step(belief, state.b, w[w > 0], state.q[n][w > 0], real_posterior=q_real).belief
        token = scene.tokens[chosen]
        history = render.extend(history, dataset.tests[chosen].name, token)
        requested.append(chosen)
        charged += dataset.cost[chosen] if token != UNAVAILABLE else 0.0
        belief = floor_norm(scene.belief(history)) if arm == "raw" else moved
    return requested, belief, charged


def rollout(scene: Scene, arm: str, pairing: Optional[str] = None) -> np.ndarray:
    """ARM_FIELDS of one rollout for this patient: its path, scored on the label."""
    requested, belief, charged = path(scene, arm, pairing)
    return _arm(len(requested), belief, charged, scene.y)


def rollouts(scene: Scene) -> dict:
    """Every arm's rollout for one patient: {"arm_" + arm: ARM_FIELDS}, in the order of ARMS."""
    return {f"arm_{name}": rollout(scene, *name.split("_")) for name in ARMS}


def patient(scene: Scene) -> dict:
    """Everything E7 keeps of one patient under one reader: the measurement record, then every arm's rollout."""
    record = measure(scene)
    record.update(rollouts(scene))
    return record
