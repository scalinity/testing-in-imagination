"""Histories and questions as text, for the readers of tiicee.lm (the card: rendered text, logit readout over class names).

A history is a tuple of (feature name, outcome) pairs in the order they were learned, context first.
It holds observed features only. Reading an imagined outcome extends a copy; nothing here changes a
history it was given.

    belief(dataset)        history -> (system, user): asks for the diagnosis; the class names are the continuations
    question(dataset, k)   (history, test) -> (system, user): asks for the result of one test (the W4 sampler)
    options(dataset)       test -> (outcome, continuation text) for every outcome on the test's option list

An outcome reads the same wherever it appears: as a finding in a history, and as a continuation the
sampler is scored on. A numeric outcome is its bin, stated as a range. The content-free history is
the empty tuple.

Order of a prompt. Every read of one step shares its history and differs in the last finding only,
and tiicee.lm scores a call's requests on a tree of shared prefixes. So what is shared comes first
(the list of diagnoses, then the findings in the order they were learned), the imagined finding is
the last finding, and only a one-line question follows it.
"""
from __future__ import annotations

from tiicee.experiments.e7.data import Dataset, Patients

SYSTEM = "You are assisting with a diagnostic assessment. Answer with the requested item only, without explanation."


def extend(history, test, outcome) -> tuple:
    """The history after one more result."""
    return tuple(history) + ((test, outcome),)


def start(dataset: Dataset, patients: Patients, i: int) -> tuple:
    """The history a patient starts with: its context features."""
    return tuple((feature.name, token) for feature, token in zip(dataset.context, patients.context[i]))


def findings(dataset: Dataset, history) -> str:
    if not history:
        return "Patient findings so far: none are known yet."
    lines = ["Patient findings so far:"]
    for name, token in history:
        feature = dataset.by_name[name]
        lines.append("- %s%s %s" % (feature.label, "" if feature.label.endswith("?") else ":", feature.text(token)))
    return "\n".join(lines)


def belief(dataset: Dataset):
    """The prompt whose continuations are the class names."""
    head = "Possible diagnoses: %s.\n" % "; ".join(dataset.classes)
    ask = "\nWhich of the possible diagnoses is the most likely? Answer with the diagnosis only."
    return lambda history: (SYSTEM, head + findings(dataset, history) + ask)


def question(dataset: Dataset, k: int):
    """The prompt whose continuations are one test's outcomes. An option list longer than k is not spelled out."""

    def render(history, test):
        feature = dataset.by_name[test]
        lines = [findings(dataset, history), "The next item to be recorded: " + feature.label]
        if len(feature.outcomes) <= k:
            lines.append("Possible results: %s." % "; ".join(feature.text(token) for token in feature.outcomes))
        return SYSTEM, "\n".join(lines + ["Which result is the most likely? Answer with the result only."])

    return render


def options(dataset: Dataset):
    return lambda test: [(token, dataset.by_name[test].text(token)) for token in dataset.by_name[test].outcomes]
