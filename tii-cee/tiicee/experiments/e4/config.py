"""Every parameter of E4 in one place, as the frozen card states it, and the policies it replays."""
from __future__ import annotations

from dataclasses import dataclass

from tiicee.clinical.folds import CLASSES, FOLDS as COHORT_FOLDS

K = 32                              # imagined results per world model, test and decision point
K_SENSITIVITY = (8, 16)             # by subsampling the same draws: the first 8 and the first 16
WORLD_MODELS = ("w3", "w4")         # retrieval (data flow F1) and the generative sampler (model 5)
PRIMARY_WORLD_MODEL = "w3"          # specification 20.4: W4 replaces W3 only if F1 is blocked
SAMPLER_BACKBONE = "nemotron"       # model 5 for every cohort (AUTHORIZATION.md section 5; the card's contract row)
LAMBDA, FRONTIER = 1.0, (0.0, 0.5, 1.0, 2.0)
N_BOOT = 10_000
INNER_FOLDS = 5                     # cross-fitting by admission of every piece fitted on scored labels
GATE_LEVEL = 0.90                   # CEE-Gate: upper 90% bootstrap bounds (specification 5.8)
REGIME_VARIANT = "two-sided"        # tau_B as the regime-map diagnostic, bounds 1/8 to 16 (D-REGIME)
HARMFUL_SHARE = 0.20                # the A4 trigger for E5
PRIMARY_COHORT = "X"
COHORTS = ("P", "S", "X", "B")
# What each policy's replay reads, one role per policy: "<role>_<policy name>" in the manifest.
POLICY_ROLES = ("split", "lab_test_mapping", "adapter", "steps", "v0_rows", "v1_rows", "probe_report", "probe_scores", "fit")
STUDY_ROLES = ("card", "data_use_check", "e1_verdicts")  # bound by every E4 stage that decides on them


@dataclass(frozen=True)
class Policy:
    name: str       # p, s270..s273, f0..f4, b269..b271
    cohort: str
    backbone: str   # the key of tiicee.clinical.backbone.BACKBONES the policy was trained on
    seed: int       # the policy's training seed, the "policy" seed of its rollout and probe
    fold: int | None = None

    def role(self, name) -> str:
        return f"{name}_{self.name}"


POLICIES = (
    Policy("p", "P", "nemotron", 269),
    *(Policy(f"s{seed}", "S", "nemotron", seed) for seed in (270, 271, 272, 273)),
    *(Policy(f"f{k}", "X", "nemotron", 269, k) for k in range(COHORT_FOLDS)),
    *(Policy(f"b{seed}", "B", "granite", seed) for seed in (269, 270, 271)),
)


def policies(cohort) -> tuple:
    return tuple(p for p in POLICIES if p.cohort == cohort)


def code(name) -> str:
    """A test or diagnosis as an identifier, for approved aggregates (which hold no spaces). It is
    exported as a value, never as a key: the export guard forbids one test's name as a key."""
    return name.lower().replace(" ", "_")


__all__ = ["CLASSES", "COHORTS", "FRONTIER", "GATE_LEVEL", "HARMFUL_SHARE", "INNER_FOLDS", "K", "K_SENSITIVITY",
           "LAMBDA", "N_BOOT", "POLICIES", "POLICY_ROLES", "PRIMARY_COHORT", "PRIMARY_WORLD_MODEL", "Policy",
           "REGIME_VARIANT", "SAMPLER_BACKBONE", "STUDY_ROLES", "WORLD_MODELS", "code", "policies"]
