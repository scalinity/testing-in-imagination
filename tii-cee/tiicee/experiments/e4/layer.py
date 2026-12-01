"""One admission's CEE quantities, track and arms, from its stored readings (EXPERIMENT_CARDS/E4.md,
"Design" and "Arms"; specification 5.2 to 5.9). CPU only. Nothing here is fitted: the calibration,
the utility and the costs are given, and every CEE number comes from tiicee.cee.

For one world model and the first k of its draws, with r_j the calibrated belief of R1 at the
history after j results and c_j the tracked coherent belief (c_0 = r_0, floored once):

Reading, at the step that reads result j + 1 (the stateful track, E1-B):
    proposals m_o  proportional to  c_j x q_o / r_j   for the logged test's imagined posteriors q_o
    u_j from projecting them onto mean c_j; c_(j+1)  proportional to  u_j x c_j x r_(j+1) / r_j
  If the projection does not converge, or no imagined result could be read, the raw update
  c_j x r_(j+1) / r_j is carried forward and the step says so (specification 5.3).
  realized gain   g = log u(y) - log Z_real, the step's change in log score at the diagnosis
  its terms       incoherence KL_inc; prior = log u(y) - sum_y c_j log u; world model =
                  -(log Z_real - sum_o P_hat log Z_o). They sum to g exactly (specification 5.4).
  audit           drift and responsiveness of the reader's own pair (r_j, q_o); the same drift at
                  the reader's own most likely diagnosis, the class with the largest r_j and on a
                  tie the first in the class list (card amendment A2); KL_inc of the step, none
                  where the projection did not converge (it is a divergence only once it has)
  tau_B           the two-sided diagnostic on the reader's own pair under the step's B-held-out
                  budget, its path, and KL_inc at tau_B (D-REGIME; the first step is the coordinate)
  probes          KL(belief after "not available" || r_j) and KL(belief after the result shown
                  twice || r_(j+1)); both should be zero

Commitment, at each decision point (the history before a provided result), per lambda:
    VOI(a) = sum_o P_hat(o) phi(m'_o) - phi(c_j) for every eligible test a, with the recall-aligned
    utility; a test the history determines has VOI 0; a test none of whose draws could be read
    has no value and is not worth requesting; net = VOI - lambda x normalized cost.
  A1 commits at the first decision point where no eligible test has positive net value, and at
  the end of the logged evidence otherwise (fixed evidence: it follows a prefix of the logged
  trajectory). Its answer is the utility-maximizing diagnosis under c at that point.

Log loss is evaluated on a belief floored at 1e-6 and renormalized (specification 5).
"""
from __future__ import annotations

import numpy as np

from tiicee import cee
from tiicee.experiments.e4 import config


def utility_of(class_counts, classes) -> np.ndarray:
    """The recall-aligned utility from the training class counts (specification 5.6)."""
    return cee.recall_aligned_utility([class_counts[label] for label in classes])


def predictive(calibration, drawn, k):
    """(posteriors [m, C], weights [m]) of the first k draws that could be read, or None."""
    rows = [reading for reading in drawn[:k] if reading is not None]
    if not rows:
        return None
    return calibration.apply(np.array(rows)), np.full(len(rows), 1.0 / len(rows))


def _loss(belief, y) -> float:
    return float(-np.log(cee.floor_norm(belief)[y]))


def _value(c, b, drawn, fixed, utility):
    """Coherent VOI of one eligible test at a decision point, or None when no draw could be read."""
    if drawn is None:
        return None
    if fixed:
        return 0.0  # a point mass: the projected posterior is c itself
    projection = cee.stateful_step(c, b, drawn[1], drawn[0], real_index=0).projection
    if projection.converged:
        return cee.coherent_voi(projection.prior, projection.weights, projection.corrected, utility)
    return float(projection.weights @ cee.phi(projection.posteriors, utility) - cee.phi(projection.prior, utility))


def _reaction(prior, calibration, reading):
    return None if reading is None else cee.reaction_kl(prior, calibration.apply(np.array(reading)))


def admission(record, calibration, world, k, classes, utility, costs, lams=config.FRONTIER):
    """The row of one admission for one world model and k, or None when one of its real histories
    could not be read. `costs` holds "normalized" and "usd" by lower-cased test."""
    if any(reading is None for reading in record["readings"]):
        return None
    y = classes.index(record["label"])
    r = calibration.apply(np.array(record["readings"]))
    c = cee.floor_norm(r[0])
    tracked, points, stops = [c], [], {}
    for j, step in enumerate(record["steps"]):
        b, q_real = r[j], r[j + 1]
        drawn = {test: predictive(calibration, found[world], k) for test, found in step["imagined"].items()}
        values = {test: _value(c, b, drawn[test], found["fixed"], utility) for test, found in step["imagined"].items()}
        for lam in lams:
            if lam not in stops:
                nets = [value - lam * costs["normalized"][test.lower()] for test, value in values.items() if value is not None]
                committed, answer = cee.commit(c, utility, np.array(nets), budget_reached=False)
                if committed:
                    stops[lam] = (j, answer, c)

        proposal = c * cee.floor_norm(q_real) / cee.floor_norm(b)
        proposal /= proposal.sum()
        point = {"test": step["test"], "stratum": step["stratum"], "budget": step["budget"], "read": j,
                 "draws": 0 if drawn[step["test"]] is None else len(drawn[step["test"]][1]),
                 "layer": "no_predictive", "kl_inc": None, "gain": None, "prior_term": None, "world_term": None,
                 "drift": None, "drift_top": None, "responsiveness": None, "log_tau_b": None, "tau_path": None, "kl_inc_at_tau_b": None,
                 "unavailable_kl": _reaction(b, calibration, step["unavailable"]),
                 "reexposed_kl": _reaction(q_real, calibration, step["reexposed"])}
        if drawn[step["test"]] is None:
            c = proposal
        else:
            q, w = drawn[step["test"]]
            taken = cee.stateful_step(c, b, w, q, real_posterior=q_real)
            projection = taken.projection
            scaled = cee.scale(b, w, q, step["budget"], config.REGIME_VARIANT)
            drift = cee.drift(b, w, q)
            point.update(layer="fallback" if taken.fallback else "projected", kl_inc=None if taken.fallback else projection.kl_inc,
                         drift=[float(v) for v in drift], drift_top=float(drift[int(np.argmax(b))]),  # argmax: the first of a tie
                         responsiveness=cee.responsiveness(w, q),
                         log_tau_b=float(np.log(scaled.tau_b)), tau_path=scaled.path,
                         kl_inc_at_tau_b=scaled.kl_inc if scaled.converged else None)
            if not taken.fallback:
                log_u, log_z_real = np.log(projection.u), float(np.log(proposal @ projection.u))
                point.update(gain=cee.realized_gain(projection.u, log_z_real, y),
                             prior_term=float(log_u[y] - projection.prior @ log_u),
                             world_term=float(-(log_z_real - projection.weights @ projection.log_z)))
            c = taken.belief
        tracked.append(c)
        points.append(point)

    n = len(record["steps"])
    _, last = cee.commit(c, utility, np.zeros(0), budget_reached=True)
    provided = [test.lower() for test in record["provided"]]

    def spent(stop, kind) -> float:
        return float(sum(costs[kind][test] for test in provided[:stop]))

    a1 = []
    for lam in lams:
        stop, answer, belief = stops.get(lam, (n, last, c))
        a1.append({"lam": lam, "stop": stop, "answer": classes[answer], "loss": _loss(belief, y),
                   "normalized": spent(stop, "normalized"), "usd": spent(stop, "usd")})
    return {"fingerprint": record["fingerprint"], "label": record["label"], "results": n,
            "raw_loss": [_loss(belief, y) for belief in r], "raw_right": [bool(np.argmax(belief) == y) for belief in r],
            "corrected_loss": [_loss(belief, y) for belief in tracked],
            "corrected_right": [bool(np.argmax(belief) == y) for belief in tracked],
            "points": points, "a1": a1, "v0": record["v0_answer"], "v1": record["v1_answer"],
            "normalized": spent(n, "normalized"), "usd": spent(n, "usd")}
