"""The scoring seam between a language model and everything that reads it.

A Scorer applies its model's chat template and returns, for each request, the total log probability
of each continuation given the prompt. It never samples. Readers and world models are built on
these two methods alone, so a fake Scorer stands in for the GPU one in every local test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class ScoreRequest:
    prompt: str                      # full model input, chat template already applied
    continuations: tuple[str, ...]   # each scored as a continuation of prompt


class Scorer(Protocol):
    model_id: str                    # Hugging Face id, as in the panel
    revision: str                    # pinned revision

    def chat(self, system: str | None, user: str) -> str:
        """The model's chat template applied to one user turn, ending where the assistant's answer begins."""

    def score(self, requests: Sequence[ScoreRequest]) -> list[np.ndarray]:
        """Per request, the total log probability in nats of each continuation's tokens given the prompt (float64, one entry per continuation)."""


def normalized(log_probabilities) -> np.ndarray:
    """The distribution over the scored continuations: the softmax of their total log probabilities."""
    totals = np.asarray(log_probabilities, dtype=float)
    weights = np.exp(totals - totals.max())
    return weights / weights.sum()
