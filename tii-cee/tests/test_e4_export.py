"""An E4 aggregate leaves only through export.approve, and a per-admission field cannot be approved."""
import json

import numpy as np
import pytest

from test_clinical_support import context
from tiicee.experiments.e4 import export
from tiicee.pipeline import export_guard
from tiicee.pipeline.export_guard import Refused

PRINT = "5306835acd582752c227ac42e998c7ae8db83141ac8932d7c30e7e4f157bc23f"
PRIVATE = {PRINT, 20123456}
AGGREGATE = {"stage": "e4-analysis", "admissions": 2160, "primary": {"estimate": -0.012, "ci": [-0.02, -0.004]},
             "policies": {"f0": {"tau_b": 1.3, "clipped": 0.1}}, "curve": [0.9, 0.7, 0.6],
             "fit": {"index_sha256": PRINT[::-1], "manifest_id": "a" * 64}}


def refused(value, private=PRIVATE):
    with pytest.raises(Refused) as caught:
        export.check(value, private)
    return caught.value.code


def test_an_aggregate_passes_with_its_artifact_digests():
    export.check(AGGREGATE, PRIVATE)
    export_guard.check_aggregate(AGGREGATE)


@pytest.mark.parametrize("value, code", [
    ({"units": [{"fingerprint": "x", "change": 0.1}]}, "per_admission_key"),
    ({"cohort": {"patient_id": 7}}, "per_admission_key"),
    ({"by_case": {"label": "appendicitis"}}, "per_admission_key"),
    ({"by_case": {"readings": [[0.1, 0.2, 0.3, 0.4]]}}, "per_admission_key"),
    ({"by_case": {PRINT: -0.3}}, "admission_identifier"),          # an admission's fingerprint as a key
    ({"by_case": {"b" * 64: -0.3}}, "admission_identifier"),       # any digest as a key
    ({"worst": PRINT}, "admission_identifier"),                    # a fingerprint as a value
    ({"index_sha256": PRINT}, "admission_identifier"),             # a known fingerprint, even under a digest's name
    ({"worst": "c" * 64}, "admission_identifier"),                 # a digest that no key declares
    ({"worst": [20123456]}, "admission_identifier"),               # a patient identifier as a number
    ({"worst": "20123456"}, "admission_identifier"),               # written out: the pipeline's guard takes it for a name
    ({"by_case": {"20123456": -0.3}}, "admission_identifier"),     # as a JSON object's key
    ({"worst": 20123456.0}, "admission_identifier"),               # as a float, which the pipeline's guard takes for a measurement
    ({"worst": [np.int64(20123456)]}, "admission_identifier"),     # as numpy holds it
    ({"worst": np.float64(20123456)}, "admission_identifier"),
    ({"changes": [0.01] * 240}, "list_too_long"),                  # one value per admission of the smallest cohort
    ({"changes": {f"u{i}": 0.01 for i in range(240)}}, "too_many_keys"),
    ({"nested": [[{"deep": {"fingerprint": 1}}]]}, "per_admission_key"),
])
def test_a_per_admission_field_is_refused_by_rule_not_by_content(value, code):
    assert refused(value) == code
    assert PRINT not in code and "20123456" not in code


def test_true_and_small_numbers_are_not_mistaken_for_identifiers():
    export.check({"met": True, "folds": 5}, {1, 20123456})  # True is not the identifier 1
    export.check({"mean": 20123456.5, "name": "s20123456", "seed": 2012345}, PRIVATE)  # near an identifier is not one
    assert refused({"count": 1}, {1, 20123456}) == "admission_identifier"  # fails closed when a count equals an identifier


def test_a_refused_value_is_not_written(tmp_path):
    ctx = context(tmp_path, "e4-analysis")
    with pytest.raises(Refused):
        export.approve(ctx, "e4-analysis.json", {"stage": "e4-analysis", "units": [{"fingerprint": PRINT}]}, PRIVATE)
    assert not ctx.paths.approved.exists() or not list(ctx.paths.approved.iterdir())
    export.approve(ctx, "e4-analysis.json", AGGREGATE, PRIVATE)
    assert json.loads((ctx.paths.approved / "e4-analysis.json").read_text()) == AGGREGATE


def test_the_pipelines_guard_still_applies_behind_it(tmp_path):
    ctx = context(tmp_path, "e4-analysis")
    with pytest.raises(Refused, match="string_not_identifier"):
        export.approve(ctx, "e4-analysis.json", {"stage": "e4-analysis", "remark": "a sentence about a result"}, PRIVATE)
    with pytest.raises(Refused, match="forbidden_key"):
        export.approve(ctx, "e4-analysis.json", {"stage": "e4-analysis", "generation": 3}, PRIVATE)
    assert not ctx.paths.approved.exists() or not list(ctx.paths.approved.iterdir())
