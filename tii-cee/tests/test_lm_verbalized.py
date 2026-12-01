"""The verbalized readout: reading stated probabilities, and the reader built on a generating Scorer."""
import numpy as np
import pytest

from tiicee.lm.fake import FakeScorer
from tiicee.lm.verbalized import MAX_NEW_TOKENS, VerbalizedReader, parse

CLASSES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")


@pytest.mark.parametrize("answer", [
    "appendicitis: 40%, cholecystitis: 30%, diverticulitis: 20%, pancreatitis: 10%",
    "Appendicitis: 0.4\nCholecystitis: 0.3\nDiverticulitis: 0.2\nPancreatitis: 0.1",
    "Sure. pancreatitis = 5, diverticulitis = 10, cholecystitis - 15, appendicitis 20 (percent)",
    "appendicitis:8% cholecystitis:6% diverticulitis:4% pancreatitis:2% and nothing else",
    "**Appendicitis**: 40%\n**Cholecystitis**: 30%\n**Diverticulitis**: 20%\n**Pancreatitis**: 10%",     # markdown emphasis
    "- **appendicitis:** 40%\n- **cholecystitis:** 30%\n- **diverticulitis:** 20%\n- **pancreatitis:** 10%",
    "_appendicitis_ = `40`, _cholecystitis_ = `30`, _diverticulitis_ = `20`, _pancreatitis_ = `10`",
    "appendicitis: .4, cholecystitis: .3, diverticulitis: .2, pancreatitis: .1",                         # a probability from its point
])
def test_an_answer_is_read_as_one_number_per_class_and_normalized(answer):
    assert np.allclose(parse(answer, CLASSES), [0.4, 0.3, 0.2, 0.1])


@pytest.mark.parametrize("answer", [
    "", "The most likely diagnosis is appendicitis.",
    "appendicitis: 40%, cholecystitis: 30%, diverticulitis: 30%",                 # one class has no number
    "appendicitis: 0, cholecystitis: 0, diverticulitis: 0, pancreatitis: 0",      # nothing to normalize
    "40% appendicitis, 30% cholecystitis, 20% diverticulitis, 10% pancreatitis",  # numbers before the names, not after them
    "appendicitis: -40, cholecystitis: 30, diverticulitis: 20, pancreatitis: 10",  # a negative number is not a probability
    "**appendicitis**: **-.4**, cholecystitis: .3, diverticulitis: .2, pancreatitis: .1",
])
def test_an_answer_that_cannot_be_read_gives_none(answer):
    assert parse(answer, CLASSES) is None


def test_a_stated_zero_stays_a_zero():
    assert np.allclose(parse("appendicitis: 100%, cholecystitis: 0%, diverticulitis: 0%, pancreatitis: 0%", CLASSES), [1, 0, 0, 0])


def respond(prompt):
    if "MRI" in prompt:
        return "I cannot tell."
    return "appendicitis: 10%, cholecystitis: 20%, diverticulitis: 30%, pancreatitis: 40%"


def render(history):
    return None, " ".join(f"{t}={o}" for t, o in history)


def extend(history, test, outcome):
    return tuple(history) + ((test, outcome),)


def test_the_reader_generates_once_for_all_histories_and_counts_what_it_could_not_read():
    asked = []

    class Recording(FakeScorer):
        def generate(self, prompts, max_new_tokens):
            asked.append((len(prompts), max_new_tokens))
            return super().generate(prompts, max_new_tokens)

    reader = VerbalizedReader(Recording(respond=respond), CLASSES, render, extend)
    history = (("CT", "nonspecific"),)
    beliefs = reader.beliefs([(), history, history + (("MRI", "UNAVAILABLE"),)])
    assert asked == [(3, MAX_NEW_TOKENS)]
    assert np.allclose(beliefs[0], [0.1, 0.2, 0.3, 0.4]) and np.allclose(beliefs[2], 0.25)
    assert (reader.asked, reader.unread) == (3, 1) and reader.classes == CLASSES
    assert reader.last_unread == [False, False, True]                # which answers of that call could not be read
    assert np.allclose(reader.read(history, "MRI", "UNAVAILABLE"), 0.25) and history == (("CT", "nonspecific"),)
    assert reader.last_unread == [True]
    assert np.allclose(reader.belief(history), [0.1, 0.2, 0.3, 0.4])
    assert (reader.asked, reader.unread) == (5, 2) and reader.beliefs([]) == [] and reader.last_unread == []
