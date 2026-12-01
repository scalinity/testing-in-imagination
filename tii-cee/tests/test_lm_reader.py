"""The scoring seam and the two objects built on it: LMReader (R5's logit readout) and LMWorldModel (W4).

The seam is fixed: E7 is coded against these names and signatures, so the first tests hold them exactly.
"""
import dataclasses
import inspect

import numpy as np
import pytest

from tiicee.interfaces import UNAVAILABLE, Predictive
from tiicee.lm import reader as reader_module
from tiicee.lm.fake import FakeScorer
from tiicee.lm.reader import LMReader, LMWorldModel
from tiicee.lm.scoring import Scorer, ScoreRequest, normalized

CLASSES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")


class Canned:
    """A Scorer whose log probabilities are looked up by (prompt, continuation); it records every call."""

    model_id, revision = "canned/model", "f" * 40

    def __init__(self, table):
        self.table, self.calls = table, []

    def chat(self, system, user):
        return f"[{system}]{user}|"

    def score(self, requests):
        self.calls.append(list(requests))
        return [np.array([self.table[(r.prompt, c)] for c in r.continuations]) for r in requests]


def render(history):
    return "sys", "h:" + ",".join(f"{t}={o}" for t, o in history)


def extend(history, test, outcome):
    return tuple(history) + ((test, outcome),)


def parameters(function):
    return [(p.name, p.default) for p in inspect.signature(function).parameters.values()]


def test_the_seam_has_exactly_the_agreed_names_and_signatures():
    assert [f.name for f in dataclasses.fields(ScoreRequest)] == ["prompt", "continuations"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ScoreRequest("p", ("a",)).prompt = "q"
    empty = inspect.Parameter.empty
    assert set(Scorer.__annotations__) == {"model_id", "revision"}
    assert parameters(Scorer.chat) == [("self", empty), ("system", empty), ("user", empty)]
    assert parameters(Scorer.score) == [("self", empty), ("requests", empty)]
    assert parameters(LMReader.__init__) == [("self", empty), ("scorer", empty), ("classes", empty), ("render", empty),
                                             ("extend", empty), ("class_text", None)]
    assert parameters(LMReader.belief) == [("self", empty), ("history", empty)]
    assert parameters(LMReader.read) == [("self", empty), ("history", empty), ("test", empty), ("outcome", empty)]
    assert parameters(LMReader.beliefs) == [("self", empty), ("histories", empty)]
    assert parameters(LMWorldModel.__init__) == [("self", empty), ("scorer", empty), ("render_question", empty), ("options", empty)]
    assert parameters(LMWorldModel.outcomes) == [("self", empty), ("history", empty), ("test", empty), ("k", None), ("rng", None)]
    assert parameters(LMWorldModel.exact_many) == [("self", empty), ("items", empty)]
    for name in ("Render", "Extend", "QuestionRender", "Options"):
        assert hasattr(reader_module, name)


def test_normalized_is_the_softmax_and_survives_very_negative_totals():
    assert np.allclose(normalized([np.log(1), np.log(3)]), [0.25, 0.75])
    far = normalized([-2000.0, -2000.0 + np.log(3)])
    assert np.allclose(far, [0.25, 0.75]) and far.dtype == np.float64


def test_belief_is_the_softmax_over_the_class_continuations_of_the_rendered_chat_prompt():
    prompt = "[sys]h:CT=nonspecific|"
    scorer = Canned({(prompt, c): v for c, v in zip(CLASSES, np.log([1.0, 2.0, 3.0, 4.0]) - 7.0)})
    reader = LMReader(scorer, CLASSES, render, extend)
    assert reader.classes == CLASSES
    belief = reader.belief((("CT", "nonspecific"),))
    assert np.allclose(belief, [0.1, 0.2, 0.3, 0.4])
    assert scorer.calls == [[ScoreRequest(prompt, CLASSES)]]


def test_read_scores_the_extended_history_and_leaves_the_given_one_untouched():
    scorer = FakeScorer()
    reader = LMReader(scorer, CLASSES, render, extend)
    history = (("CT", "nonspecific"),)
    read = reader.read(history, "MRI", UNAVAILABLE)
    assert history == (("CT", "nonspecific"),)
    assert np.array_equal(read, reader.belief(history + (("MRI", UNAVAILABLE),)))
    assert not np.array_equal(read, reader.belief(history))
    assert np.isclose(read.sum(), 1.0) and (read > 0).all()


def test_beliefs_makes_one_score_call_for_all_histories_and_agrees_with_belief():
    scorer = FakeScorer()
    reader = LMReader(scorer, CLASSES, render, extend)
    histories = [(), (("CT", "appendicitis"),), (("CT", "appendicitis"), ("MRI", UNAVAILABLE))]
    together = reader.beliefs(histories)
    assert scorer.calls == [3]
    assert all(np.array_equal(a, reader.belief(h)) for a, h in zip(together, histories))
    assert reader.beliefs([]) == []


@pytest.mark.parametrize("class_text", [str.upper, {c: c.upper() for c in CLASSES}], ids=["callable", "mapping"])
def test_class_text_names_the_continuation_scored_for_each_class(class_text):
    scorer = Canned({("[sys]h:|", c.upper()): float(-i) for i, c in enumerate(CLASSES)})
    reader = LMReader(scorer, CLASSES, render, extend, class_text=class_text)
    assert np.allclose(reader.belief(()), normalized([0.0, -1.0, -2.0, -3.0]))
    assert scorer.calls[0][0].continuations == tuple(c.upper() for c in CLASSES)


# ---------------------------------------------------------------------------------------------
# W4
# ---------------------------------------------------------------------------------------------
OPTIONS = (("appendicitis", "appendicitis"), ("nonspecific", "nonspecific"), (UNAVAILABLE, "unavailable"))


def question(history, test):
    return None, render(history)[1] + "?" + test


def options(test):
    return OPTIONS


def test_w4_is_the_softmax_over_the_outcome_options_with_unavailable_among_them():
    prompt = "[None]h:?CT|"
    scorer = Canned({(prompt, text): value for (_, text), value in zip(OPTIONS, np.log([2.0, 1.0, 1.0]))})
    world = LMWorldModel(scorer, question, options)
    exact = world.outcomes((), "CT")
    assert isinstance(exact, Predictive) and exact.merged
    assert exact.outcomes == ("appendicitis", "nonspecific", UNAVAILABLE)
    assert np.allclose(exact.weights, [0.5, 0.25, 0.25]) and np.isclose(exact.weights.sum(), 1.0)
    assert scorer.calls == [[ScoreRequest(prompt, ("appendicitis", "nonspecific", "unavailable"))]]


def test_w4_draws_come_from_the_exact_form_and_need_a_generator():
    world = LMWorldModel(FakeScorer(), question, options)
    exact = world.outcomes((), "CT")
    with pytest.raises(ValueError):
        world.outcomes((), "CT", k=4)
    drawn = world.outcomes((), "CT", k=4000, rng=np.random.default_rng(0))
    assert not drawn.merged and len(drawn.outcomes) == 4000 and np.allclose(drawn.weights, 1 / 4000)
    frequency = np.array([drawn.outcomes.count(o) / 4000 for o in exact.outcomes])
    assert np.abs(frequency - exact.weights).max() < 0.03
    again = world.outcomes((), "CT", k=4000, rng=np.random.default_rng(0))
    assert again.outcomes == drawn.outcomes


def test_exact_many_makes_one_score_call_and_agrees_with_outcomes():
    scorer = FakeScorer()
    world = LMWorldModel(scorer, question, options)
    items = [((), "CT"), ((("CT", "nonspecific"),), "MRI")]
    together = world.exact_many(items)
    assert scorer.calls == [2]
    for found, (history, test) in zip(together, items):
        alone = world.outcomes(history, test)
        assert found.outcomes == alone.outcomes and np.array_equal(found.weights, alone.weights)


# ---------------------------------------------------------------------------------------------
# The fake Scorer
# ---------------------------------------------------------------------------------------------
def test_the_fake_scorer_is_deterministic_and_depends_on_prompt_and_continuation():
    a, b = FakeScorer(), FakeScorer()
    requests = [ScoreRequest(a.chat("s", "u"), ("x", "y")), ScoreRequest(a.chat(None, "u"), ("x", "y"))]
    first, second = a.score(requests), b.score(requests)
    assert all(np.array_equal(x, y) for x, y in zip(first, second))
    assert first[0].dtype == np.float64 and first[0].shape == (2,) and (np.concatenate(first) < 0).all()
    assert first[0][0] != first[0][1] and not np.array_equal(first[0], first[1])
    assert a.chat("s", "u").endswith("u\n<|assistant|>\n") and "s" not in a.chat(None, "u").split("u")[0]
    assert len(a.revision) == 40 and a.model_id


def test_the_fake_scorer_generates_only_when_given_a_responder():
    with pytest.raises(TypeError):
        FakeScorer().generate(["p"], 8)
    assert FakeScorer(respond=str.upper).generate(["p", "q"], 8) == ["P", "Q"]
