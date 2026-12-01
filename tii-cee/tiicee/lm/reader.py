"""R5 and W4 of the registry (specification 6.2), over any Scorer.

LMReader is the primary readout: the belief at a history is the softmax, over the classes, of the
total log probabilities of the class continuations after the rendered prompt. Reading an imagined
result is the belief at the extended history; the history given is never changed.

LMWorldModel is W4, the reader as its own sampler: its distribution over a test's outcome options is
the softmax of the option continuations' total log probabilities after a prompt that asks for the
result. k=None gives that exact form; otherwise k draws from it. It knows nothing of evidence
identity: it scores whatever options it is given, at any history.

A history is opaque here. The caller supplies how one is rendered and how one is extended.
"""
from __future__ import annotations

from typing import Any, Callable, Hashable, Optional, Sequence

import numpy as np

from tiicee.interfaces import Predictive
from tiicee.lm.scoring import ScoreRequest, normalized

Render = Callable[[Any], tuple[Optional[str], str]]          # history -> (system, user)
Extend = Callable[[Any, Hashable, Hashable], Any]            # (history, test, outcome) -> new history; never mutates its input
QuestionRender = Callable[[Any, Hashable], tuple[Optional[str], str]]   # (history, test) -> prompt asking for that test's result
Options = Callable[[Hashable], Sequence[tuple[Hashable, str]]]           # test -> (outcome token, continuation text); UNAVAILABLE included where it applies


class LMReader:
    """Satisfies tiicee.interfaces.Reader."""

    def __init__(self, scorer, classes, render, extend, class_text=None):
        """class_text maps a class to the continuation text scored for it (a callable or a mapping); default the class name."""
        self.scorer, self.classes = scorer, tuple(classes)
        self._render, self._extend = render, extend
        text = str if class_text is None else class_text if callable(class_text) else class_text.__getitem__
        self._continuations = tuple(text(c) for c in self.classes)

    def beliefs(self, histories) -> list[np.ndarray]:
        """The belief at every history, from one Scorer.score call."""
        requests = [ScoreRequest(self.scorer.chat(*self._render(h)), self._continuations) for h in histories]
        return [normalized(totals) for totals in self.scorer.score(requests)] if requests else []

    def belief(self, history) -> np.ndarray:
        return self.beliefs([history])[0]

    def read(self, history, test, outcome) -> np.ndarray:
        return self.belief(self._extend(history, test, outcome))


class LMWorldModel:
    """Satisfies tiicee.interfaces.WorldModel (W4)."""

    def __init__(self, scorer, render_question, options):
        self.scorer, self._render, self._options = scorer, render_question, options

    def exact_many(self, items) -> list[Predictive]:
        """The exact form for every (history, test), from one Scorer.score call."""
        found = [tuple(self._options(test)) for _, test in items]
        requests = [ScoreRequest(self.scorer.chat(*self._render(history, test)), tuple(text for _, text in pairs))
                    for (history, test), pairs in zip(items, found)]
        scores = self.scorer.score(requests) if requests else []
        return [Predictive(tuple(token for token, _ in pairs), normalized(totals)) for pairs, totals in zip(found, scores)]

    def outcomes(self, history, test, k=None, rng=None) -> Predictive:
        exact = self.exact_many([(history, test)])[0]
        if k is None:
            return exact
        if rng is None:
            raise ValueError("k draws need a random generator")
        drawn = rng.choice(len(exact.outcomes), size=k, p=exact.weights)
        return Predictive(tuple(exact.outcomes[j] for j in drawn), np.full(k, 1.0 / k), merged=False)
