"""R3 and the held-out budget (tiicee/clinical/reference.py) on invented charts."""
import numpy as np
import pytest

from test_e4_support import CLASSES, TESTS, charts, records_of
from tiicee.clinical import reference, results


@pytest.fixture(scope="module", autouse=True)
def small_features():
    """The stage's feature size and iteration limit make each fit take minutes; the arithmetic is the same here."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reference, "DIM", 128)
        patch.setattr(reference, "MAX_ITER", 60)
        yield


@pytest.fixture(scope="module")
def training(small_features):
    return records_of(charts(96, first_id=1000))


@pytest.fixture(scope="module")
def fitted(training):
    return reference.fit(training, TESTS, CLASSES, seed=11, n_boot=200)


def test_features_are_an_intercept_and_the_presence_of_what_the_history_shows(training):
    record = training[3]
    both = reference.features(record.at(["CT", "Physical Examination"]))
    assert both.shape == (1 + reference.DIM,) and both[0] == 1.0 and set(np.unique(both)) == {0.0, 1.0}
    assert np.array_equal(both, reference.features(record.at(["Physical Examination", "CT"])))  # order does not enter
    alone = reference.features(record.at([]))
    assert alone.sum() < both.sum() and np.all(both[alone == 1.0] == 1.0)
    relabelled = results.Record(record.fingerprint, record.patient_id, "pancreatitis", record.summary,
                                {**record.results, "Ultrasound": "unrevealed"}, record.labs)
    assert np.array_equal(reference.features(relabelled.at(["CT"])), reference.features(record.at(["CT"])))


def test_the_table_covers_every_test_and_stratum_and_bounds_from_below(fitted):
    assert fitted.budget.shape == fitted.eligible.shape == (len(TESTS), 6) and len(fitted.cells) == 6 * len(TESTS)
    assert (fitted.budget >= 0).all()
    estimated = [c for c in fitted.cells if c["bound"] is not None]
    assert estimated and all(c["n_estimation"] > 0 and c["n_check"] > 0 for c in estimated)
    for c in estimated:
        assert c["bound"] <= c["mean_estimation"] + 1e-12                 # a lower bound of that mean
        assert c["budget"] == max(c["bound"], 0.0) and c["eligible"] == (c["bound"] <= c["mean_check"])
        assert fitted.budget[TESTS.index(c["test"]), c["stratum"]] == c["budget"]
    empty = [c for c in fitted.cells if c["bound"] is None]
    assert all(c["budget"] == 0.0 and not c["eligible"] for c in empty)
    assert fitted.budget[TESTS.index("CT")].max() > 0  # the invented CT report names the diagnosis most of the time


def test_the_reader_learns_from_results_and_gives_a_history_its_stratum(fitted, training):
    record = next(r for r in training if r.available("CT") and r.available("Ultrasound"))
    before, after = fitted.probabilities(record.at([])), fitted.probabilities(record.at(["CT", "Ultrasound"]))
    assert before.sum() == pytest.approx(1.0) and after.max() > before.max()
    assert fitted.stratum(record.at([])) in (0, 1) and fitted.stratum(record.at(["CT"])) in (2, 3)
    assert fitted.stratum(record.at(["CT", "Ultrasound", "Physical Examination"])) in (4, 5)
    budget, eligible, cell = fitted.budget_at(record.at([]), "CT")
    assert (budget, eligible) == (fitted.budget[TESTS.index("CT"), cell], fitted.eligible[TESTS.index("CT"), cell])


class Memorizing:
    """A reader that knows the label of every row it was fitted on and nothing else."""

    def __init__(self, *_):
        self.seen, self.weights = {}, np.zeros((1 + reference.DIM, 4))

    def fit(self, x, y, max_iter=None):
        self.seen = {row.tobytes(): label for row, label in zip(x, y)}
        return self

    def predict(self, x):
        return np.array([np.eye(4)[self.seen[row.tobytes()]] if row.tobytes() in self.seen else np.full(4, 0.25) for row in x])


def test_no_prefix_is_predicted_by_a_reader_fitted_on_its_admission(training, monkeypatch):
    """With a reader that memorizes its training rows, an honest cross-fit sees no reduction anywhere."""
    monkeypatch.setattr(reference, "ReferenceReader", Memorizing)
    found = reference.fit(training[:60], TESTS, CLASSES, seed=11, n_boot=50)
    assert all(c["mean_estimation"] in (None, 0.0) and c["mean_check"] in (None, 0.0) for c in found.cells)
    assert (found.budget == 0).all()


def test_the_fit_is_a_function_of_the_records_and_the_seed(training, fitted):
    again = reference.fit(list(reversed(training)), TESTS, CLASSES, seed=11, n_boot=200)  # file order does not enter
    assert np.array_equal(again.budget, fitted.budget) and np.array_equal(again.weights, fitted.weights)
    other = reference.fit(training, TESTS, CLASSES, seed=12, n_boot=200)
    assert not np.array_equal(other.budget, fitted.budget)
    with pytest.raises(ValueError, match="more than once"):
        reference.fit(training + training[:1], TESTS, CLASSES, seed=11, n_boot=50)


def test_a_saved_reference_reads_the_same(tmp_path, fitted, training):
    fitted.save(tmp_path)
    loaded = reference.Reference.load(tmp_path)
    assert np.array_equal(loaded.budget, fitted.budget) and np.array_equal(loaded.eligible, fitted.eligible)
    assert loaded.tests == fitted.tests and loaded.classes == fitted.classes and loaded.cells == fitted.cells
    history = training[5].at(["Physical Examination"])
    assert loaded.budget_at(history, "CT") == fitted.budget_at(history, "CT")
    saved = (tmp_path / "reference.json").read_text()
    assert not any(r.fingerprint in saved or r.summary in saved for r in training)  # a table by test and stratum only
