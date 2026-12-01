"""A deterministic Scorer for local tests and tiny configurations. It is no model of anything.

A continuation's log probability is a fixed function of the prompt and the continuation (a hash),
so the same request always scores the same and different prompts score differently. generate
answers through a caller-supplied function of the prompt, for readouts that parse generated text.
"""
from __future__ import annotations

import hashlib

import numpy as np


class FakeScorer:
    def __init__(self, model_id="fake/reader", revision="0" * 40, spread=3.0, respond=None):
        self.model_id, self.revision, self.spread, self.respond = model_id, revision, float(spread), respond
        self.calls = []                     # the number of requests of every score call

    def chat(self, system, user) -> str:
        return (f"<|system|>\n{system}\n" if system else "") + f"<|user|>\n{user}\n<|assistant|>\n"

    def _log_probability(self, prompt: str, continuation: str) -> float:
        digest = hashlib.sha256(f"{self.model_id}\x1f{prompt}\x1f{continuation}".encode()).digest()
        return -0.1 - self.spread * int.from_bytes(digest[:8], "big") / 2 ** 64

    def score(self, requests) -> list:
        self.calls.append(len(requests))
        return [np.array([self._log_probability(r.prompt, c) for c in r.continuations]) for r in requests]

    def generate(self, prompts, max_new_tokens) -> list:
        """One answer per prompt, from `respond`."""
        if self.respond is None:
            raise TypeError("this FakeScorer was given no respond function, so it cannot generate")
        return [self.respond(prompt) for prompt in prompts]
