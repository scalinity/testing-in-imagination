"""The prompts of E2: what a language-model reader is shown and asked. Fixed before the first run.

The record is the twin's own rendering of a history (tiicee.twin.env.Twin.render) in one of its
three templates. A history is a tuple of (test, outcome) pairs, as in the twin.

Every prompt states its task first and ends with the record. The prompts of one history's outcome
variants then differ only in their last lines, and one score call computes what they share once
(tiicee.lm.trie). A system message is always sent, so no chat template writes a default of its own
(Granite's carries the date). It is the same for every model but one: Nemotron's reasoning mode is
switched by its system message, so that model gets the message the trained policy on the same
backbone runs with (replication/shim.py, SYSTEM_MESSAGE), and nothing else.

    belief    primary readout: the continuation scored is a class name
    stated    secondary readout: the model writes a percentage per class (tiicee.lm.verbalized)
    outcome   W4: the continuation scored is one of the six outcome options of the test named last
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from tiicee.interfaces import UNAVAILABLE

SYSTEM = "You are a physician assessing a patient with acute abdominal pain."
MODEL_SYSTEM = {"nvidia/Llama-3.1-Nemotron-Nano-8B-v1": "detailed thinking off"}
BELIEF = ("Below is the record of a patient with acute abdominal pain. Exactly one of these diagnoses is correct: "
          "{classes}. Decide which one is most likely given the record. Answer with the name of that diagnosis only, "
          "in lower case.\n\nRecord:\n{record}")
STATED = ("Below is the record of a patient with acute abdominal pain. Exactly one of these diagnoses is correct: "
          "{classes}. Give the probability of each diagnosis given the record, as percentages that sum to 100. "
          "Answer in exactly this form and nothing else: {form}\n\nRecord:\n{record}")
OUTCOME = ("Below is the record of a patient with acute abdominal pain, followed by the next test requested. Predict "
           "what that test will return. Answer with exactly one of these options and nothing else: {classes} if the "
           "result points to that diagnosis; {nonspecific} if it points to none of them; {unavailable} if the test "
           "was not performed for this patient.\n\nRecord:\n{record}\n\nNext test requested: {test}")
UNAVAILABLE_TEXT = "unavailable"        # the continuation scored for UNAVAILABLE; every other outcome is scored by its name


def extend(history, test, outcome) -> tuple:
    return tuple(history) + ((test, outcome),)


def system(model_id=None) -> str:
    """The system message a model is sent."""
    return MODEL_SYSTEM.get(model_id, SYSTEM)


def belief(twin, template, model_id=None):
    """Render of the primary readout: history -> (system, user)."""
    message, classes = system(model_id), ", ".join(twin.model.classes)
    return lambda history: (message, BELIEF.format(classes=classes, record=twin.render(history, template)))


def stated(twin, template, model_id=None):
    """Render of the secondary readout."""
    message, classes = system(model_id), ", ".join(twin.model.classes)
    form = ", ".join(f"{name}: N%" for name in twin.model.classes)
    return lambda history: (message, STATED.format(classes=classes, form=form, record=twin.render(history, template)))


def options(twin):
    """Options of W4: test -> ((outcome, continuation text), ...), the five findings and UNAVAILABLE."""
    found = tuple((outcome, UNAVAILABLE_TEXT if outcome == UNAVAILABLE else outcome) for outcome in twin.model.outcomes)
    return lambda test: found


def outcome(twin, template, model_id=None):
    """QuestionRender of W4: (history, test) -> (system, user)."""
    m, message = twin.model, system(model_id)
    rest = [name for name in m.findings if name not in m.classes]
    if len(rest) != 1:
        raise ValueError("the outcome prompt is written for one finding that points to no class")
    return lambda history, test: (message, OUTCOME.format(
        classes=", ".join(m.classes), nonspecific=rest[0], unavailable=UNAVAILABLE_TEXT,
        record=twin.render(history, template), test=test))


def digest() -> str:
    """SHA-256 of this file: the identity of every prompt a run used."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
