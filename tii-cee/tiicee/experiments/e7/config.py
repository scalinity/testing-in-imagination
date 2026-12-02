"""Every parameter of E7 in one place. card() is the frozen card with amendments A1 to A4; tiny() is for tests only.

Random streams are named by purpose, as in the twin (tiicee.twin.env.stream), and never shared:

    split        which patients are scored and which are fitted on: the 70/30 stratified split of a
                 tabular set, the 2,000 DDXPlus patients prepared for scoring (amendment A4 scores
                 the first 200 of them), the DDXPlus fitting sample
    behavior     each prepared patient's one random order of the tests: stream(seed, behavior, dataset, patient)
    fitting      the empirical model's random prefixes, and the five folds of the prepared patients
    montecarlo   the K draws of a predictive that cannot be enumerated: stream(seed, montecarlo, dataset,
                 patient, pairing, history), so that what is drawn at a history does not depend on what
                 was drawn before it; the bootstrap of every interval: stream(analysis_seed, montecarlo, key)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

DATASETS = ("ckd", "hcv", "ddxplus")                # amendment A1: Pima is not used
PAIRINGS = ("w4", "empirical")                      # the reader as its own sampler; the empirical model
PURPOSES = ("split", "behavior", "fitting", "montecarlo")

# AUTHORIZATION.md section 5, "Readers for E7": panel models 1 and 2 (smallest), 4 and 6 (middle), 8 and 9 (largest).
# The models and their pinned revisions are tiicee.lm.panel's; a reader's name here is "m" and its panel number.
READERS = {"m1": 1, "m2": 2, "m4": 4, "m6": 6, "m8": 8, "m9": 9}


def stream(seed: int, purpose: str, *key: int) -> np.random.Generator:
    """The random stream of one (seed, purpose), optionally of one numbered unit within it."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; known: {PURPOSES}")
    spawn_key = (PURPOSES.index(purpose),) + tuple(int(k) for k in key)
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=spawn_key))


@dataclass(frozen=True)
class Config:
    name: str = "card"
    datasets: tuple = DATASETS
    readers: tuple = tuple(READERS)
    seed: int = 0                                   # the card's seed 0: split, sample, orders
    train_fraction: float = 0.7                     # tabular sets: 70/30, stratified by class
    n_eval: dict = field(default_factory=lambda: {"ddxplus": 2000})     # patients of the official test split prepared for scoring
    # Amendment A4 (December 2, 2026): of the patients prepared, the first this many are scored, in the order
    # prepare() lists them; a dataset not named here is scored whole. n_eval stays 2,000: a seed-0 draw of 200
    # is not a subset of the seed-0 draw of 2,000, and e7-prepare had run when this was decided.
    n_scored: dict = field(default_factory=lambda: {"ddxplus": 200})
    n_fit: dict = field(default_factory=lambda: {"ddxplus": 20000})     # patients of the official training split fitted on
    horizon: dict = field(default_factory=lambda: {"ckd": 5, "hcv": 5, "ddxplus": 8})
    n_bins: int = 5                                 # at most five quantile bins per numeric test
    k: int = 32                                     # draws where the outcome set cannot be enumerated
    threshold: float = 0.8                          # confidence-threshold commit
    lam: float = 1.0                                # on normalized cost
    folds: int = 5                                  # of the scored patients: terms, gate bounds, labeled temperature
    masks: dict = field(default_factory=lambda: {"ckd": 16, "hcv": 16, "ddxplus": 4})   # random prefixes per fitted patient
    l2: float = 0.01                                # the empirical model's penalty, on its mean log loss
    fit_iterations: int = 300
    gate_level: float = 0.90
    n_boot: int = 10_000
    analysis_seed: int = 20261113
    sign_transfers: float = 0.80                    # the decision rule's two thresholds
    sign_kills: float = 0.50

    def as_dict(self) -> dict:
        return asdict(self)

    def scored(self, name: str, prepared: int) -> int:
        """How many of a dataset's `prepared` patients are scored: the first n_scored[name] of them, or all."""
        return min(prepared, self.n_scored.get(name, prepared))


def card() -> Config:
    return Config()


def tiny(**changes) -> Config:
    """Short horizons, few draws, few resamples, on the synthetic files of synthetic.py. Never a result."""
    base = Config(
        name="tiny", readers=("fake_a", "fake_b"), n_eval={"ddxplus": 12}, n_fit={"ddxplus": 60},
        horizon={"ckd": 2, "hcv": 2, "ddxplus": 3}, k=4, masks={"ckd": 4, "hcv": 4, "ddxplus": 4},
        fit_iterations=20, n_boot=200,
    )
    return replace(base, **changes)
