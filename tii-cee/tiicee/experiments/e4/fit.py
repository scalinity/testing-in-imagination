"""Stage e4_fit (CPU): everything E4 fits on a training split, written once and bound by digest.

Manifest: roles "train_csv" (the training file of the policies this fit serves: E8's train.csv for
cohorts P, S and B, a fold's train.csv for a fold policy of cohort X), "lab_test_mapping",
"excluded_evaluated" (the split those policies are replayed on), "excluded_monitored" (the file
the policies monitored in training; for P, S and B the same validation file) and
"excluded_original_validation" (the dataset's original validation split, E8's val.csv, for every
fit); seed "fitting".

Outputs, all private (the index holds training result text; data flow F1):
  index.npz, records.jsonl, index.json   W3's retrieval index (tiicee/clinical/retrieval.py)
  reference.npz, reference.json          R3 and the B-held-out table (tiicee/clinical/reference.py)
  fit.json                               counts, and the training class counts the recall-aligned
                                         utility is built from (specification 5.6)
A replay binds this stage's output directory as role "fit_<policy>", so the digests of the
retrieval index and of every fitted table are in its manifest (specification 8.3).

Two different sets of training admissions, on purpose:
  - W3's index holds only admissions of the original training split. Data flow F1 authorizes
    reading training-split result text at inference and nothing else, and the retrieval model
    "never returns rows from the evaluated admission or from validation or test" (specification
    8.4; DATA_USE_CHECK.md, F1). A fold's training file of cohort X legitimately mixes original
    training and original validation admissions (E10 trains on both), so the original validation
    admissions in it are dropped from the index; the fold is not refused. fit.json records the
    index's size beside the training file's.
  - R3, the B-held-out table and the class counts use the whole training file. The policy was
    trained on every admission of it, a fitted table returns no row, and the retrieval clause of
    8.4 does not cover fitted tables; the scored admissions are in neither set.

Information boundary (specification 8.4): only the training file is read for content. The three
excluded files are read for fingerprints alone. A training admission among the evaluated or
monitored ones is a refusal. The test split is never opened: a role that resolves to it is refused.
Approved for export: counts, class counts and the budget table by test and stratum.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tiicee.clinical import admissions, bound, reference, results, retrieval, use_prior_studies
from tiicee.clinical.backbone import BACKBONES, compose
from tiicee.experiments.e4 import config, export
from tiicee.experiments.e4.cohorts import no_test_split
from tiicee.pipeline.stages import register


def dataset_of(split, mapping):
    """Upstream's dataset over one split file, with the recipe's test lists (hydra, pandas: cluster only)."""
    use_prior_studies()
    from src.dataset.mimic_cdm_dataset import MIMICCDMDataset
    d = compose(BACKBONES[config.SAMPLER_BACKBONE], None, None, 269).dataset
    return MIMICCDMDataset(data_file=str(split), lab_test_mapping_file=str(mapping), lab_tests=list(d.lab_tests),
                           imaging_tests=list(d.imaging_tests), other_tests=list(d.other_tests))


def fit(records, tests, excluded, seed, out, n_boot=config.N_BOOT, original_validation=frozenset()) -> dict:
    """Build and save the index and the reference; return the summary. `excluded` holds the
    fingerprints of the evaluated and monitored admissions, none of which may be a training record;
    `original_validation` those of the original validation split, which the index never holds."""
    if any(r.fingerprint in excluded for r in records):
        raise ValueError("the training file holds an evaluated or monitored admission")
    indexed = [r for r in records if r.fingerprint not in original_validation]
    retrieval.Index.build(indexed, tests, set(excluded) | set(original_validation)).save(out)
    fitted = reference.fit(records, tests, config.CLASSES, seed, n_boot)
    fitted.save(out)
    counts = Counter(r.label for r in records)
    summary = {"records": len(records), "index_records": len(indexed), "excluded": len(excluded), "tests": len(tests),
               "class_counts": {label: counts[label] for label in config.CLASSES}}
    (Path(out) / "fit.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    budget = [{"test": config.code(test), "cells": [{k: v for k, v in cell.items() if k != "test"}
                                                    for cell in fitted.cells if cell["test"] == test]} for test in tests]
    return {**summary, "budget": budget}


def _fingerprints(ctx, *roles) -> set:
    """The admissions of the files bound under these roles, by fingerprint; nothing else of them is kept."""
    return {a.fingerprint for role in roles for a in admissions.read(Path(bound(ctx, role)).read_bytes()).admissions}


@register("e4_fit")
def run(ctx):
    no_test_split(ctx)
    train = Path(bound(ctx, "train_csv"))
    data = train.read_bytes()
    dataset = dataset_of(train, bound(ctx, "lab_test_mapping"))
    excluded = _fingerprints(ctx, "excluded_evaluated", "excluded_monitored")
    original = _fingerprints(ctx, "excluded_original_validation")
    records = results.records(data, dataset)
    summary = fit(records, list(dataset.all_tests), excluded, ctx.manifest["seeds"]["fitting"], ctx.out_dir, config.N_BOOT,
                  original_validation=original)
    private = {value for r in records for value in (r.fingerprint, r.patient_id)} | excluded | original
    export.approve(ctx, ctx.stage_id + ".json", {"stage": ctx.stage_id, **summary}, private)
