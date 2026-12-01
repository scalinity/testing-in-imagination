"""Every parameter of E2 in one place. card() is the frozen card with amendments A1 and A2; tiny() is for tests only.

A reader is named by a key: "m4" is panel model 4 with the primary (logit) readout, "m4v" the same
model with the secondary (verbalized) readout. Which Scorer stands behind a key is the caller's
business: the GPU one on the cluster, a fake one in tests and in the tiny configuration.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

READOUTS = ("logit", "verbalized")
WORLDS = ("W0", "W4")
TRACKS = ("stateless", "stateful")


@dataclass(frozen=True)
class Config:
    name: str = "card"
    seed: int = 0
    variant: str = "base"
    split: str = "test"                         # the evaluation split: E2 chooses no method, so its cases are test cases
    n_patients: int = 1000
    horizon: int = 8
    templates: tuple = ("structured", "narrative", "clinical")      # the twin's three renderings
    selectors: tuple = ("rand", "ig")
    random_order: str = "patient"               # A2: one random order per patient; "seed": one for every patient, E1's S_rand
    readers: tuple = tuple(f"m{n}" for n in range(1, 10)) + ("m4v", "m9v")
    lam: float = 1.0
    threshold: float = 0.8                      # confidence-threshold commit
    track: str = "stateful"                     # chosen in E1-B (results/E1/verdicts.json, track_selection)
    scale_variant: str = "shrink-only"          # chosen in E1-D (variant_selection)
    k_draws: tuple = (4, 8, 16, 32)
    band: float = math.log(1.01)                # A1: the error bound for a difference of two bisected values at RTOL 0.01
    unresponsive: float = 0.05                  # share of the exact budget below which a reader does not respond
    n_boot: int = 10_000
    analysis_seed: int = 20261113               # bootstrap and K-draw streams of the analysis
    chunk: int = 4                              # patients whose prompts go into one score call

    def as_dict(self) -> dict:
        return asdict(self)


def card() -> Config:
    return Config()


def tiny(**changes) -> Config:
    """A handful of patients, three steps, three readers. Never a result."""
    return replace(Config(name="tiny", n_patients=6, horizon=3, readers=("m1", "m4", "m4v"), n_boot=200, chunk=2), **changes)


def reader(key: str) -> tuple:
    """(panel number, readout) of a reader key."""
    readout = "verbalized" if key.endswith("v") else "logit"
    number = key[1:-1] if readout == "verbalized" else key[1:]
    if not (key.startswith("m") and number.isdigit()):
        raise ValueError(f"{key!r} is not a reader key")
    return int(number), readout


def models(cfg: Config) -> tuple:
    """The panel numbers this configuration reads with, in order."""
    return tuple(sorted({reader(key)[0] for key in cfg.readers}))


def primary(cfg: Config) -> tuple:
    """The readers with the primary readout: the panel the regime calls and the kill rule are about."""
    return tuple(key for key in cfg.readers if reader(key)[1] == "logit")
