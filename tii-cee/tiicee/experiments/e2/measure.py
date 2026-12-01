"""Every measurement of the card for one reader under one world model, from its stored outputs.

No reader is called here. The exact references (the true joint of class and outcome at every
decision point, W0's predictive, the exact budget, R0's belief and reactions) are E1's, through
tiicee.experiments.e1.points.Trajectories, and the CEE routines are E1's batch forms of the library.

A row is one rendering of one patient under one selector. Exact quantities do not depend on the
rendering, so E1's per-patient arrays are repeated once per rendering. A decision point is a row at
one step: its history and the test the selector requests there. Under W0 the world model's weights
are the true predictive; under W4 they are the reader's own stored outcome distribution, and R0 is
then evaluated with those same weights (amendment A1). The budget is W0's exact one throughout.

Quantities, per decision point unless said otherwise (formulas as in E1's points.py where E1 has them):

    test                the requested test, by its position in the twin's list
    log_tau_b, clipped, fallback, search_converged, kl_inc_at_tau_b    tau_B, two-sided under the exact budget, how
                        its search ended, and location incoherence at tau_B; the same with _r0 for R0
    kl_inc, drift_l1, responsiveness    of the raw pair; own_budget is sum_o P_hat(o) KL(q_o || b)
    probe_unavailable   KL(read(h, a, UNAVAILABLE) || b)      probe_reexposure   KL(read(h, last result again) || b)
    order_tv            total variation between the belief and the belief at the reversed history
    gain, gain_prior, gain_world_model, identity_error    the terms of the gain identity (5.4) for the projection
    loss_raw            exact expected log loss of the raw read, -sum P*(y, o) log q_o(y)
    change_<layer>      the layer's exact expected log loss minus loss_raw, for stateless, stateful, and each with
                        CEE-Scale in the configured variant at the exact budget (a layer that does not converge
                        falls back to the raw read, as specified)
    regret_raw, regret_repaired    one-step regret of the raw score (entropy-change surrogate) and of the
                        coherent score on the configured track, over every test not yet requested
    k<K>_tv, k<K>_kl_inc_error     W4 only: K draws from the exact form against it, in total variation and in KL_inc

Per row (an episode replayed along the stored path, realized on the patient, so Monte Carlo over patients):
the raw agent believes the reader and commits when its belief reaches the threshold; the repaired
agent believes the configured track and commits by CEE-Commit. utility_<agent> is its own;
_reading swaps its beliefs for R0's (a threshold then reads R0's belief; CEE-Commit keeps the agent's
own scores); _commitment swaps its commit rule for the one-step reference (stop when no test has
positive true net value for the beliefs it is handed); _both swaps both. selection_<agent> is the
sum of its one-step regrets over the steps it takes. Everything is forced to commit at the horizon.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tiicee.cee import entropy, floor_norm, kl
from tiicee.experiments.e1 import batch
from tiicee.experiments.e1.points import expected_log_loss, regret, true_net_value
from tiicee.twin.env import stream

DIAGNOSTIC = "two-sided"            # the regime map's tau_B: bounds 1/8 to 16
CLIPPED = (batch.PATHS.index("clipped_low"), batch.PATHS.index("clipped_high"))
FALLBACK = batch.PATHS.index("fallback")
AGENTS = ("raw", "repaired")


def by_row(stored) -> np.ndarray:
    """[patient, rendering, ...] -> [rendering x patient, ...]: rendering-major, the order exact arrays are repeated in."""
    return np.swapaxes(stored, 0, 1).reshape((-1,) + stored.shape[2:])


class _Exact:
    """E1's exact quantities at one step, repeated once per rendering.

    Arrays over pairs hold every (row, test not yet requested), row by row, tests in the twin's order.
    """

    def __init__(self, traj, t: int, copies: int):
        pr = traj.pairs(t, "r0")
        step = traj.steps[t]

        def repeat(array):
            return np.concatenate([array] * copies)

        self.k = pr.k                                           # tests not yet requested, per row
        self.tests = repeat(pr.tests)                           # [pair] test index
        self.taken = np.concatenate([pr.taken + c * traj.n * pr.k for c in range(copies)])   # [row] its decision point's pair
        self.joint, self.p_star, self.cost_true = repeat(pr.joint), repeat(pr.p_star), repeat(pr.cost_true)
        self.r0_reads = repeat(pr.q)                            # [pair, outcome, class], floored
        self.r0_belief, self.b_star = repeat(pr.bf), repeat(pr.b_star)      # [row, class]: floored, and the exact posterior
        self.asked, self.test, self.outcome = repeat(step.asked), repeat(step.tests), repeat(step.outcomes)


def _value(exact: _Exact, belief, posteriors, lam: float) -> np.ndarray:
    """[row, test not yet requested]: what requesting each test is truly worth to an agent that holds `belief`
    now and would hold `posteriors` after the result."""
    hit_now = np.repeat(exact.b_star[np.arange(len(belief)), np.argmax(belief, axis=1)], exact.k)
    pairs = SimpleNamespace(joint=exact.joint, hit_now=hit_now, cost_true=exact.cost_true, k=exact.k)
    return true_net_value(pairs, posteriors, lam)


def _utility(beliefs, stop, y, charged, lam: float) -> tuple:
    """(realized utility, requests made) of committing at the first step `stop` allows, or at the horizon.

    beliefs [row, step 0..T, class]; stop and charged [row, step 0..T-1].
    """
    rows, horizon = np.arange(len(stop)), stop.shape[1]
    requests = np.where(stop.any(1), stop.argmax(1), horizon)
    spent = np.concatenate([np.zeros((len(stop), 1)), np.cumsum(charged, axis=1)], axis=1)[rows, requests]
    return (beliefs[rows, requests].argmax(1) == y) - lam * spent, requests


def _selector(cfg, traj, stored: dict, world: str, number: int) -> tuple:
    """(decision-point quantities as name -> [step, row], episode quantities as name -> [row]) for one selector."""
    copies, model, horizon = len(cfg.templates), traj.model, traj.horizon
    n_rows = copies * traj.n
    rows, absent = np.arange(n_rows), len(model.outcomes) - 1
    points, replay = {}, {}

    def keep(name, values):
        points.setdefault(name, []).append(np.asarray(values, dtype=float))

    def note(name, values):
        replay.setdefault(name, []).append(np.asarray(values))

    for t in range(horizon):
        exact = _Exact(traj, t, copies)
        k, j = exact.k, exact.taken
        now = by_row(stored["now"][:, :, number, t])
        bf, q_all = floor_norm(now), floor_norm(by_row(stored["reads"][:, :, number, t])[~exact.asked])
        w_all = exact.p_star if world == "W0" else by_row(stored["w4"][:, :, number, t])[~exact.asked]
        again, turned = by_row(stored["again"][:, :, number, t]), by_row(stored["reversed"][:, :, number, t])
        needed = [bf, q_all, w_all] + [again] * (t >= 1) + [turned] * (t >= 2)     # the probes exist from steps 1 and 2 on
        if not all(np.isfinite(values).all() for values in needed):
            raise ValueError("the stored reader outputs are incomplete")
        if t == 0:
            tracked = {"stateless": bf, "stateful": bf, "stateful_scale": bf}
        bf_m = np.repeat(bf, k, axis=0)
        w, q, joint, p_star = w_all[j], q_all[j], exact.joint[j], exact.p_star[j]
        budget = batch.information(joint)

        # Every test not yet requested: both tracks' projections, and what each agent's score would pick.
        cost = (1.0 - w_all[:, absent]) * model.cost_norm[exact.tests]
        stateless = batch.stateless_step(bf_m, w_all, q_all)
        stateful = batch.stateful_step(np.repeat(tracked["stateful"], k, axis=0), bf_m, w_all, q_all)
        value_raw = _value(exact, bf, q_all, cfg.lam)
        raw_score = entropy(bf_m) - (w_all * entropy(q_all)).sum(1) - cfg.lam * cost
        keep("regret_raw", regret(raw_score.reshape(n_rows, k), value_raw))
        if cfg.track == "stateful":
            target, own, imagined = tracked["stateful"], tracked["stateful"], stateful.beliefs
        else:
            target, own, imagined = bf, tracked["stateless"], stateless.beliefs
        score = ((w_all * imagined.max(2)).sum(1) - np.repeat(target.max(1), k) - cfg.lam * cost).reshape(n_rows, k)
        value = _value(exact, own, imagined, cfg.lam)
        keep("regret_repaired", regret(score, value))

        # The decision point: the audit of the raw pair, and tau_B for the reader and for R0 under the same weights.
        projection = stateless.projection
        ok = projection.converged[j]
        keep("converged", ok)
        keep("kl_inc", np.where(ok, projection.kl_inc[j], np.nan))
        keep("drift_l1", np.abs(np.einsum("no,noc->nc", w, q) - bf).sum(1))
        keep("responsiveness", batch.responsiveness(w, q))
        keep("own_budget", (w * kl(q, bf[:, None, :])).sum(1))
        keep("exact_budget", budget)
        keep("test", exact.test)
        for suffix, belief, reads in (("", bf, q), ("_r0", exact.r0_belief, exact.r0_reads[j])):
            search, at_tau = batch.scale(belief, w, reads, budget, DIAGNOSTIC)
            keep("log_tau_b" + suffix, np.log(search.tau))
            keep("clipped" + suffix, np.isin(search.path, CLIPPED))
            keep("fallback" + suffix, search.path == FALLBACK)
            keep("search_converged" + suffix, search.converged)
            keep("kl_inc_at_tau_b" + suffix, np.where(at_tau.converged, at_tau.kl_inc, np.nan))
        keep("probe_unavailable", kl(q[:, absent], bf))
        keep("probe_reexposure", kl(floor_norm(again), bf) if t >= 1 else np.full(n_rows, np.nan))
        keep("order_tv", 0.5 * np.abs(now - turned).sum(1) if t >= 2 else np.full(n_rows, np.nan))

        # The gain identity for the projection, and each layer's exact change in expected log loss.
        log_u = np.log(projection.u[j])
        prior_term = ((exact.b_star - bf) * log_u).sum(1)
        world_term = -((p_star - w) * projection.log_z[j]).sum(1)
        gain = projection.kl_inc[j] + prior_term + world_term
        for name, values in (("gain", gain), ("gain_prior", prior_term), ("gain_world_model", world_term)):
            keep(name, np.where(ok, values, np.nan))
        scaling = (budget, cfg.scale_variant)
        after = {"stateless": stateless.beliefs[j], "stateful": stateful.beliefs[j],
                 "stateless_scale": batch.stateless_step(bf, w, q, scaling).beliefs,
                 "stateful_scale": batch.stateful_step(tracked["stateful_scale"], bf, w, q, scaling).beliefs}
        raw_loss = expected_log_loss(joint, q)
        keep("loss_raw", raw_loss)
        for name, beliefs in after.items():
            keep("change_" + name, expected_log_loss(joint, beliefs) - raw_loss)
        keep("identity_error", np.where(ok, np.abs(-points["change_stateless"][-1] - gain), 0.0))

        if world == "W4":       # K draws from the reader's own distribution, against its exact form
            # Drawn patient by patient, so a patient's draws do not depend on how many patients follow it. An
            # outcome is the number of cumulative weights at or below the draw, which never lands on a weight of 0.
            uniform = by_row(stream(cfg.seed, "montecarlo", cfg.split, number, t).random((traj.n, copies, max(cfg.k_draws))))
            cumulative = np.cumsum(w, axis=1)
            drawn = (uniform[:, :, None] >= (cumulative[:, :-1] / cumulative[:, -1:])[:, None, :]).sum(2)
            for draws in cfg.k_draws:
                sampled = (drawn[:, :draws, None] == np.arange(w.shape[1])).mean(1)
                keep(f"k{draws}_tv", 0.5 * np.abs(sampled - w).sum(1))
                found = batch.project(bf, sampled, q)
                keep(f"k{draws}_kl_inc_error", np.where(ok & found.converged, np.abs(found.kl_inc - projection.kl_inc[j]), np.nan))

        # What the replay of each agent needs from this step.
        outcome = exact.outcome
        note("belief_raw", bf)
        note("belief_repaired", own)
        note("belief_r0", exact.b_star)
        note("stop_raw", bf.max(1) >= cfg.threshold)
        note("stop_raw_reading", exact.b_star.max(1) >= cfg.threshold)      # the threshold rule, handed R0's belief
        note("stop_repaired", score.max(1) <= 0)
        note("stop_reference_raw", value_raw.max(1) <= 0)
        note("stop_reference_repaired", value.max(1) <= 0)
        note("stop_reference_r0", _value(exact, exact.b_star, exact.r0_reads, cfg.lam).max(1) <= 0)
        note("charged", model.cost_norm[exact.test] * (outcome != absent))
        tracked = {name: after[name][rows, outcome] for name in ("stateless", "stateful", "stateful_scale")}
        final = {"raw": q[rows, outcome], "repaired": tracked[cfg.track], "r0": exact.r0_reads[j][rows, outcome]}

    y, charged = np.tile(traj.y, copies), np.stack(replay["charged"], axis=1)
    beliefs = {name: np.stack(replay["belief_" + name] + [final[name]], axis=1) for name in final}
    stop = {name: np.stack(values, axis=1) for name, values in replay.items() if name.startswith("stop")}
    stop["stop_repaired_reading"] = stop["stop_repaired"]       # CEE-Commit keeps the agent's own scores
    episodes = {}
    for agent in AGENTS:
        own, requests = _utility(beliefs[agent], stop["stop_" + agent], y, charged, cfg.lam)
        steps_taken = np.arange(horizon) < requests[:, None]
        episodes.update({
            f"utility_{agent}": own, f"requests_{agent}": requests.astype(float),
            f"utility_{agent}_reading": _utility(beliefs["r0"], stop[f"stop_{agent}_reading"], y, charged, cfg.lam)[0],
            f"utility_{agent}_commitment": _utility(beliefs[agent], stop["stop_reference_" + agent], y, charged, cfg.lam)[0],
            f"utility_{agent}_both": _utility(beliefs["r0"], stop["stop_reference_r0"], y, charged, cfg.lam)[0],
            f"selection_{agent}": (np.stack(points["regret_" + agent], axis=1) * steps_taken).sum(1)})
    return {name: np.stack(values) for name, values in points.items()}, episodes


def run(cfg, found: dict, stored: dict, world: str) -> dict:
    """The measurements of one reader under one world model.

    found maps a selector to E1's Trajectories (tiicee.experiments.e2.paths.trajectories); stored
    holds the reader's arrays (tiicee.experiments.e2.collect). Returns
    {"points": {"unit", "template", "selector", "step", name: ...}, "episodes": {"unit", "template", "selector", name: ...}},
    flat arrays with one entry per decision point and per episode; "unit" is the patient.
    """
    if world not in ("W0", "W4"):
        raise ValueError(f"unknown world model {world!r}")
    copies = len(cfg.templates)
    points, episodes = {}, {}
    for number, selector in enumerate(cfg.selectors):
        traj = found[selector]
        if stored["now"].shape[:4] != (traj.n, copies, len(cfg.selectors), traj.horizon):
            raise ValueError("the stored outputs are not this configuration's")
        per_point, per_episode = _selector(cfg, traj, stored, world, number)
        unit, template = np.tile(np.arange(traj.n), copies), np.repeat(np.arange(copies), traj.n)
        index = {"unit": np.tile(unit, traj.horizon), "template": np.tile(template, traj.horizon),
                 "selector": np.full(unit.size * traj.horizon, number), "step": np.repeat(np.arange(traj.horizon), unit.size)}
        for name, values in {**index, **{name: values.reshape(-1) for name, values in per_point.items()}}.items():
            points.setdefault(name, []).append(values)
        for name, values in {"unit": unit, "template": template, "selector": np.full(unit.size, number), **per_episode}.items():
            episodes.setdefault(name, []).append(values)
    return {"points": {name: np.concatenate(values) for name, values in points.items()},
            "episodes": {name: np.concatenate(values) for name, values in episodes.items()}}


def rendering_tv(cfg, stored: dict) -> tuple:
    """(values, patients): at every step of every path, the mean total variation between the beliefs of two renderings."""
    now = stored["now"]                                                 # [patient, rendering, selector, step, class]
    pairs = [(a, b) for a in range(now.shape[1]) for b in range(a + 1, now.shape[1])]
    if not pairs:
        return np.zeros(0), np.zeros(0, dtype=int)
    tv = np.mean([0.5 * np.abs(now[:, a] - now[:, b]).sum(-1) for a, b in pairs], axis=0)      # [patient, selector, step]
    return tv.reshape(-1), np.repeat(np.arange(now.shape[0]), tv[0].size)


def first_reads(cfg, found: dict, stored: dict) -> list:
    """The distinct first decision points: per rendering, selector and first test, the reader's floored reactions
    [outcome, class], W0's outcome probabilities there, and the share of that selector's patients that start there."""
    out = []
    for number, selector in enumerate(cfg.selectors):
        step = found[selector].steps[0]
        for a in np.unique(step.tests):
            patients = np.flatnonzero(step.tests == a)
            w0 = step.joint_all[patients[0], a].sum(0)
            for c, template in enumerate(cfg.templates):
                out.append({"template": template, "selector": selector, "test": int(a), "share": len(patients) / len(step.tests),
                            "w0": w0 / w0.sum(), "reads": floor_norm(stored["reads"][patients[0], c, number, 0, a])})
    return out
