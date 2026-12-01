"""The secondary readout of R5 (specification 6.2): the probabilities a model states in text.

The model is asked for a number per class and answers by greedy generation. An answer is read as
one number after each class name, a percentage or a probability, and the numbers are normalized to
sum to one. Markdown emphasis around a name or a number is passed over ("**appendicitis:** 40%"),
and a probability may begin with its point (".4"). An answer that gives no number for some class,
or only zeros, cannot be read: the belief is then uniform and the reader counts it, so the share of
unread answers can be reported beside every result of this readout.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

MAX_NEW_TOKENS = 48     # room for four names, each with a number
EMPHASIS = r"[\s*_`]*"   # spaces and markdown emphasis marks, which instruct models put around a name or a number


def parse(answer: str, classes) -> Optional[np.ndarray]:
    """The stated distribution over the classes, or None when the answer cannot be read."""
    text, values = answer.lower(), []
    for name in classes:
        found = re.search(re.escape(name.lower()) + EMPHASIS + r"[:=-]?" + EMPHASIS + r"(\d+(?:\.\d+)?|\.\d+)", text)
        if found is None:
            return None
        values.append(float(found.group(1)))
    total = sum(values)
    return np.array(values) / total if total > 0 else None


class VerbalizedReader:
    """Satisfies tiicee.interfaces.Reader, over a Scorer that can also generate."""

    def __init__(self, scorer, classes, render, extend, max_new_tokens=MAX_NEW_TOKENS):
        self.scorer, self.classes = scorer, tuple(classes)
        self._render, self._extend, self.max_new_tokens = render, extend, max_new_tokens
        self.asked = self.unread = 0        # answers generated, and those that could not be read
        self.last_unread = []               # per history of the last beliefs() call: whether its answer could not be read

    def beliefs(self, histories) -> list:
        prompts = [self.scorer.chat(*self._render(h)) for h in histories]
        found = [parse(answer, self.classes) for answer in self.scorer.generate(prompts, self.max_new_tokens)] if prompts else []
        self.last_unread = [belief is None for belief in found]
        self.asked += len(found)
        self.unread += sum(self.last_unread)
        return [np.full(len(self.classes), 1.0 / len(self.classes)) if belief is None else belief for belief in found]

    def belief(self, history) -> np.ndarray:
        return self.beliefs([history])[0]

    def read(self, history, test, outcome) -> np.ndarray:
        return self.belief(self._extend(history, test, outcome))
