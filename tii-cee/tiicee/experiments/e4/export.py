"""The one way an E4 aggregate leaves a stage: `approve`, in front of the pipeline's export guard.

The guard (tiicee/pipeline/export_guard.py) refuses forbidden key names and free text, but it
cannot know what an admission is, and an admission's fingerprint is a hexadecimal name it accepts.
This check adds what an E4 stage knows, at every depth of the value:
  - no key that names a per-admission field of E4's private records (PRIVATE_KEYS);
  - no key or string equal to a fingerprint, or to a patient identifier written out, and no number
    of any type equal to a patient identifier, of any admission the stage handled (`private`);
  - no 64-digit hexadecimal string except under a key that names a digest ("...sha256" or
    "manifest_id"), so a fingerprint the stage did not list cannot pass as a value either;
  - no list longer than MAX_LIST and no object with more than MAX_KEYS keys: an aggregate runs
    over tests, strata, folds, policies or thresholds, never over admissions (the smallest cohort
    has 240).
A refusal names the rule, never the content, and nothing is written.
"""
from __future__ import annotations

import numbers
import re

from tiicee.pipeline.export_guard import Refused

PRIVATE_KEYS = frozenset({"fingerprint", "patient_id", "label", "provided", "readings", "imagined",
                          "v0_answer", "v1_answer", "draws"})
MAX_LIST, MAX_KEYS = 64, 64
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _check(value, private, key) -> None:
    if isinstance(value, dict):
        if len(value) > MAX_KEYS:
            raise Refused("too_many_keys")
        for name, item in value.items():
            if name in PRIVATE_KEYS:
                raise Refused("per_admission_key")
            if name in private or DIGEST.match(str(name)):
                raise Refused("admission_identifier")
            _check(item, private, name)
    elif isinstance(value, (list, tuple)):
        if len(value) > MAX_LIST:
            raise Refused("list_too_long")
        for item in value:
            _check(item, private, key)
    elif isinstance(value, str):
        names_digest = key is not None and (str(key).endswith("sha256") or key == "manifest_id")
        if value in private or (DIGEST.match(value) and not names_digest):
            raise Refused("admission_identifier")
    elif isinstance(value, numbers.Real) and not isinstance(value, bool) and value in private:
        raise Refused("admission_identifier")  # an int, a float equal to one, or a numpy number


def check(value, private=()) -> None:
    """Raise Refused unless `value` could be an aggregate; `private` holds the fingerprints and
    patient identifiers of the admissions the stage handled. A patient identifier is refused as a
    number and also written out, as a JSON key or a string would carry it."""
    private = frozenset(private)
    _check(value, private | {str(p) for p in private if isinstance(p, numbers.Integral)}, None)


def approve(ctx, name, value, private):
    """Check `value` as an E4 aggregate, then publish it through the pipeline's export guard."""
    check(value, private)
    return ctx.approve(name, value)
