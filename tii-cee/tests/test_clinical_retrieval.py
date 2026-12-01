"""W3, the retrieval world model (tiicee/clinical/retrieval.py): nearest results, evidence identity,
and the information boundaries of specification 8.4, on invented charts."""
import dataclasses
import json

import numpy as np
import pytest

from test_e4_support import ID_TO_NAME, TEST_IDS, TESTS, UNAVAILABLE, charts, records_of
from tiicee.clinical import results, retrieval

PANELS = results.Panels({panel: tuple(ids) for panel, ids in TEST_IDS.items()}, dict(ID_TO_NAME))
BMP, CMP, CBC = "Basic Metabolic Panel", "Comprehensive Metabolic Panel", "Complete Blood Count"


@pytest.fixture(scope="module")
def training():
    return records_of(charts(60, first_id=1000))


@pytest.fixture(scope="module")
def index(training):
    return retrieval.Index.build(training, TESTS)


@pytest.fixture(scope="module")
def evaluated():
    return records_of(charts(12, first_id=50000, seed=3))


def test_draws_are_training_results_of_the_requested_test_nearest_first(index, training):
    record = training[7]
    drawn = index.outcomes(record.at(["CT"]), "Physical Examination", 5, PANELS)
    assert len(drawn.outcomes) == 5 and drawn.weights == pytest.approx([0.2] * 5) and not drawn.merged
    assert drawn.outcomes[0] == record.results["Physical Examination"]  # the admission itself is its own nearest
    pool = {r.results["Physical Examination"] for r in training}
    assert set(drawn.outcomes) <= pool and UNAVAILABLE not in drawn.outcomes


def test_fewer_draws_are_a_prefix_of_more(index, evaluated):
    history = evaluated[2].at(["Physical Examination"])
    most = index.outcomes(history, "CT", 32, PANELS).outcomes
    assert len(most) == 32
    for k in (8, 16):
        assert index.outcomes(history, "CT", k, PANELS).outcomes == most[:k]


def test_the_evaluated_admission_is_never_returned(index, training):
    record = training[7]
    history = record.at(["CT"])
    kept = index.outcomes(history, "Physical Examination", 60, PANELS)
    left_out = index.outcomes(history, "Physical Examination", 60, PANELS, exclude=record.fingerprint)
    assert record.results["Physical Examination"] in kept.outcomes
    assert record.results["Physical Examination"] not in left_out.outcomes
    assert len(left_out.outcomes) == len(kept.outcomes) - 1


def test_an_index_over_an_evaluated_or_validation_admission_is_refused(training, evaluated):
    with pytest.raises(ValueError, match="evaluated or validation"):
        retrieval.Index.build(training + evaluated[:1], TESTS, excluded={r.fingerprint for r in evaluated})
    with pytest.raises(ValueError, match="more than once"):
        retrieval.Index.build(training + training[:1], TESTS)
    built = retrieval.Index.build(training, TESTS, excluded={r.fingerprint for r in evaluated})
    assert not any(built.holds(r.fingerprint) for r in evaluated) and built.holds(training[0].fingerprint)


def test_an_unrevealed_result_or_the_diagnosis_cannot_change_a_draw(index, evaluated):
    """Metamorphic (specification 8.4): the query is the history; nothing else of the admission enters."""
    record = evaluated[4]
    before = index.outcomes(record.at(["Physical Examination"]), "CT", 8, PANELS, exclude=record.fingerprint)
    changed = dataclasses.replace(record, label="pancreatitis", results={**record.results, "CT": "A different report.\n",
                                                                         "Ultrasound": "Another unrevealed result.\n"})
    after = index.outcomes(changed.at(["Physical Examination"]), "CT", 8, PANELS, exclude=record.fingerprint)
    assert after.outcomes == before.outcomes


def test_training_labels_take_no_part(training):
    relabelled = [dataclasses.replace(r, label="appendicitis") for r in training]
    history = training[3].at(["CT"])
    a = retrieval.Index.build(training, TESTS).outcomes(history, "Ultrasound", 8, PANELS)
    b = retrieval.Index.build(relabelled, TESTS).outcomes(history, "Ultrasound", 8, PANELS)
    assert a.outcomes == b.outcomes


def test_shared_items_are_copied_and_a_covered_panel_is_a_point_mass(index, evaluated):
    record = next(r for r in evaluated if r.available(BMP) and r.available(CMP))
    history = record.at([BMP])
    shown = dict(record.labs[BMP])
    for text in index.outcomes(history, CMP, 8, PANELS, exclude=record.fingerprint).outcomes:
        drawn = PANELS.parse(CMP, text)
        assert {i: drawn[i] for i in shown} == shown  # sodium and potassium as the history shows them
    after_cmp = record.at([CMP])
    fixed = index.outcomes(after_cmp, BMP, 8, PANELS, exclude=record.fingerprint)
    assert fixed.outcomes == (record.results[BMP],) * 8  # every item of the smaller panel was already shown
    again = index.outcomes(after_cmp, CMP, 8, PANELS, exclude=record.fingerprint)
    assert again.outcomes == (record.results[CMP],) * 8  # a provided panel is covered by itself: exact re-exposure, a point mass
    with pytest.raises(ValueError, match="never imagined again"):
        index.outcomes(record.at(["CT"]), "CT", 8, PANELS)


def test_a_test_no_training_admission_has_gives_no_draw(training):
    without = [dataclasses.replace(r, results={**r.results, "CT": UNAVAILABLE}) for r in training]
    drawn = retrieval.Index.build(without, TESTS).outcomes(training[0].at([]), "CT", 8, PANELS)
    assert drawn.outcomes == () and drawn.weights.size == 0
    with pytest.raises(ValueError, match="does not know"):
        retrieval.Index.build(without, TESTS).outcomes(training[0].at([]), "MRI", 8, PANELS)


def test_laboratory_values_near_each_other_share_features():
    near = set(retrieval.tokens("", [(7, "140 mEq/L")])) ^ set(retrieval.tokens("", [(7, "150 mEq/L")]))
    far = set(retrieval.tokens("", [(7, "140 mEq/L")])) ^ set(retrieval.tokens("", [(7, "2 mEq/L")]))
    assert not near and len(far) == 6  # 2 ** 2 up to 2 ** 7
    assert retrieval.tokens("Sodium: NEG, value", [(7, "NEG")]) == ["sodium", "neg", "value"]


def test_a_saved_index_draws_the_same_and_holds_no_label_or_identifier(tmp_path, index, training, evaluated):
    index.save(tmp_path)
    loaded = retrieval.Index.load(tmp_path)
    for record in evaluated[:6]:
        history = record.at([t for t in ("Physical Examination", CBC) if record.available(t)])
        for test in ("CT", CMP):
            a, b = (i.outcomes(history, test, 16, PANELS, exclude=record.fingerprint) for i in (index, loaded))
            assert a.outcomes == b.outcomes and np.array_equal(a.weights, b.weights)
    lines = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert all(set(line) == {"fingerprint", "results", "labs"} for line in lines)
    saved = (tmp_path / "records.jsonl").read_text() + (tmp_path / "index.json").read_text()
    assert not any(r.summary in saved for r in training)
    assert not any(label in saved for label in ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"))
    described = json.loads((tmp_path / "index.json").read_text())
    assert described["records"] == 60 and described["tests"] == list(TESTS)
