"""The card's exact enumeration for one reader: what each patient needs, scored once per distinct history.

At every step t of a patient's path, under each rendering and each selector:

    now        the belief at the history
    reads      the belief after each of the five findings and UNAVAILABLE, for every test not yet requested
    w4         the reader's own distribution over those six outcomes, for every test not yet requested (W4)
    again      the belief after the last result is shown a second time, t >= 1: the re-exposure probe
    reversed   the belief at the history with its items in reverse order, t >= 2: the order sensitivity

Each of these is a belief at some history, or an outcome distribution at some (history, test). A
reader is deterministic and sees the rendered history only, so a history is scored once per
rendering however many patients, steps or selectors reach it; the first step's 73 prompts are the
same for every patient. All the histories a group of patients still needs go into one call per
rendering, where their shared prompt prefixes are computed once (tiicee.lm.trie).

run_reader is one reader's whole run: patients in groups, each patient's arrays written to its own
file and then marked done under its case number and fingerprint, so a stopped run resumes at the
first patient not yet done. A run may take several parts, each a new process, and a part may be
killed outright. What the run's record states is therefore kept where a kill cannot separate it
from the work it describes:

    unread          verbalized readout: for each of a patient's distinct histories, in every rendering,
                    whether the stated answer could not be read. It is written in the patient's own file,
                    so the run's share of unread answers (summary) is found from the files and the paths
                    alone: an answer several patients rest on counts once, and no stop, kill or split
                    into parts changes the share.
    beliefs, distributions, seconds (COUNTS)   reader calls made and time spent, added up over the parts
                    and saved after every group of patients. They describe the work, not the result: a new
                    part scores again the histories it shares with earlier ones, so they can exceed
                    workload(), the distinct count, and a part that is killed loses those of the group it
                    was in.

Arrays of one patient: now [template, selector, step, class]; reads [.., step, test, outcome, class];
w4 [.., step, test, outcome]; again and reversed [.., step, class]. Entries that do not exist (a
requested test, the first steps of the two probes) are NaN. Outcomes are in the twin's order,
UNAVAILABLE last.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from tiicee.experiments.e2 import paths, prompts
from tiicee.lm.reader import LMReader, LMWorldModel
from tiicee.lm.verbalized import VerbalizedReader

FIELDS = ("now", "reads", "w4", "again", "reversed")
COUNTS = ("seconds", "beliefs", "distributions")    # per run, added up over its parts


def _steps(model, path):
    """(step, history before it, tests not yet requested) along one path."""
    for t in range(len(path)):
        history = tuple(path[:t])
        asked = {test for test, _ in history}
        yield t, history, [test for test in model.tests if test not in asked]


def needs(model, path) -> tuple:
    """(histories whose belief is needed, (history, test) pairs whose outcome distribution is needed) for one path."""
    histories, items = [], []
    for t, history, remaining in _steps(model, path):
        histories.append(history)
        for test in remaining:
            items.append((history, test))
            histories.extend(history + ((test, outcome),) for outcome in model.outcomes)
        if t >= 1:
            histories.append(history + (history[-1],))
        if t >= 2:
            histories.append(history[::-1])
    return histories, items


def distinct(cfg, model, patient: dict) -> list:
    """One patient's distinct histories over its selectors' paths, in the order its unread flags are stored in."""
    return list(dict.fromkeys(h for selector in cfg.selectors for h in needs(model, patient[selector])[0]))


def assemble(model, path, belief: dict, w4: dict) -> dict:
    """One path's arrays, from beliefs by history and outcome distributions by (history, test)."""
    steps, tests, outcomes, classes = len(path), len(model.tests), len(model.outcomes), len(model.classes)
    out = {"now": np.full((steps, classes), np.nan), "reads": np.full((steps, tests, outcomes, classes), np.nan),
           "w4": np.full((steps, tests, outcomes), np.nan), "again": np.full((steps, classes), np.nan),
           "reversed": np.full((steps, classes), np.nan)}
    for t, history, remaining in _steps(model, path):
        out["now"][t] = belief[history]
        for test in remaining:
            a = model.tests.index(test)
            out["w4"][t, a] = w4[(history, test)]
            for o, outcome in enumerate(model.outcomes):
                out["reads"][t, a, o] = belief[history + ((test, outcome),)]
        if t >= 1:
            out["again"][t] = belief[history + (history[-1],)]
        if t >= 2:
            out["reversed"][t] = belief[history[::-1]]
    return out


class Collector:
    """Scores what patients need and remembers every answer, per rendering.

    readers maps a rendering to an object with beliefs(histories); worlds maps it to an object with
    exact_many(items): tiicee.lm's LMReader or VerbalizedReader, and LMWorldModel.
    """

    def __init__(self, cfg, model, readers: dict, worlds: dict):
        self.cfg, self.model, self.readers, self.worlds = cfg, model, readers, worlds
        self.belief = {template: {} for template in cfg.templates}
        self.w4 = {template: {} for template in cfg.templates}
        self.scored = {"beliefs": 0, "distributions": 0}        # reader calls made, for throughput and the record
        self.unread = {template: set() for template in cfg.templates}   # histories whose stated answer could not be read
        self._outcome = {name: o for o, name in enumerate(model.outcomes)}

    def _weights(self, predictive) -> np.ndarray:
        weights = np.zeros(len(self.model.outcomes))
        for outcome, weight in zip(predictive.outcomes, predictive.weights):
            weights[self._outcome[outcome]] += weight
        return weights

    def run(self, patients: list) -> list:
        """One dict of arrays per patient. patients holds, per patient, selector -> path."""
        wanted = [needs(self.model, paths[selector]) for paths in patients for selector in self.cfg.selectors]
        histories = list(dict.fromkeys(h for found, _ in wanted for h in found))
        items = list(dict.fromkeys(i for _, found in wanted for i in found))
        for template in self.cfg.templates:
            reader = self.readers[template]
            missing = [h for h in histories if h not in self.belief[template]]
            for history, belief in zip(missing, reader.beliefs(missing)):
                self.belief[template][history] = _checked(belief, len(self.model.classes))
            self.unread[template].update(h for h, unread in zip(missing, getattr(reader, "last_unread", ())) if unread)
            self.scored["beliefs"] += len(missing)
            missing = [i for i in items if i not in self.w4[template]]
            for item, predictive in zip(missing, self.worlds[template].exact_many(missing)):
                self.w4[template][item] = _checked(self._weights(predictive), len(self.model.outcomes))
            self.scored["distributions"] += len(missing)
        out = []
        for paths in patients:
            parts = [[assemble(self.model, paths[selector], self.belief[template], self.w4[template])
                      for selector in self.cfg.selectors] for template in self.cfg.templates]
            out.append({field: np.stack([np.stack([part[field] for part in row]) for row in parts]) for field in FIELDS})
        return out

    def unread_of(self, patient: dict) -> np.ndarray:
        """[rendering, the patient's distinct histories]: whether the stated answer there could not be read.
        patient is its selector -> path, after run() has scored it."""
        histories = distinct(self.cfg, self.model, patient)
        return np.array([[h in self.unread[template] for h in histories] for template in self.cfg.templates])


def _checked(vector, size: int) -> np.ndarray:
    """A reader's answer as an array; one that is not a distribution is refused here, not hours later in the analysis."""
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all() or (vector < 0).any() or abs(vector.sum() - 1.0) > 1e-6:
        raise ValueError("a reader returned something that is not a probability vector of the expected length")
    return vector


def patient_file(directory, index: int) -> Path:
    return Path(directory) / f"p{index:06d}.npz"


def save(directory, index: int, arrays: dict) -> Path:
    """Write one patient's arrays under a temporary name, then rename: a killed job leaves no half-written file."""
    path = patient_file(directory, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(partial, path)
    return path


def load(directory, n: int) -> dict:
    """Every patient's arrays stacked in case order: field -> [patient, template, selector, ...]."""
    stored = []
    for index in range(n):
        with np.load(patient_file(directory, index)) as arrays:
            stored.append({field: arrays[field] for field in FIELDS})
    return {field: np.stack([patient[field] for patient in stored]) for field in FIELDS}


# ---------------------------------------------------------------------------------------------
# One reader's run
# ---------------------------------------------------------------------------------------------
def readers_for(cfg, twin, scorer, readout: str) -> tuple:
    """(rendering -> reader, rendering -> W4) over one Scorer. W4 is always scored; the readout decides how a belief is read."""
    classes, model_id = twin.model.classes, scorer.model_id
    if readout == "logit":
        readers = {t: LMReader(scorer, classes, prompts.belief(twin, t, model_id), prompts.extend) for t in cfg.templates}
    elif readout == "verbalized":
        readers = {t: VerbalizedReader(scorer, classes, prompts.stated(twin, t, model_id), prompts.extend) for t in cfg.templates}
    else:
        raise ValueError(f"unknown readout {readout!r}")
    worlds = {t: LMWorldModel(scorer, prompts.outcome(twin, t, model_id), prompts.options(twin)) for t in cfg.templates}
    return readers, worlds


def workload(cfg, model, record: dict, n: int) -> dict:
    """How many distinct beliefs and outcome distributions the first n patients need, over every rendering."""
    histories, items = set(), set()
    for index in range(n):
        for path in paths.of_patient(record, index).values():
            found = needs(model, path)
            histories.update(found[0])
            items.update(found[1])
    return {"beliefs": len(histories) * len(cfg.templates), "distributions": len(items) * len(cfg.templates)}


def continued(earlier, identity: dict, recorded: bool) -> dict:
    """What a run's earlier parts left (its identity and COUNTS), after checking that this part continues them.

    earlier is what the run last saved, None before its first part; recorded says whether any patient is
    already stored. One run scores one set of prompts in one mode, so a part that would score another is
    refused, and so is one that finds patients with nothing to check itself against.
    """
    if earlier is None:
        if recorded:
            raise RuntimeError("patients are stored without the record of the part that scored them, so this part cannot be checked against it")
        return {"identity": identity, **dict.fromkeys(COUNTS, 0)}
    if earlier["identity"] != identity:
        raise RuntimeError("this part is not the reader, mode, wording, paths or patients of the earlier parts")
    return earlier


def run_reader(cfg, twin, record: dict, scorer, readout: str, directory, n: int = None, done=lambda key: False,
               mark=lambda key, result: None, stop=lambda: False, progress=lambda done, total, part: None) -> dict:
    """Score the first n patients (all of them by default) that are not done yet, cfg.chunk at a time.

    done(key) says whether a patient is already recorded; mark(key, result) records one after its file
    is written; stop() is asked before every group and ends the run early; progress(patients done, n,
    this call's COUNTS so far) is called after every group. Returns what this call did: complete,
    patients written, and its COUNTS.
    """
    n = cfg.n_patients if n is None else n
    readers, worlds = readers_for(cfg, twin, scorer, readout)
    collector = Collector(cfg, twin.model, readers, worlds)
    todo = [index for index in range(n) if not done(paths.key(record, index))]
    started, written = time.monotonic(), 0

    def part() -> dict:
        return {**collector.scored, "seconds": time.monotonic() - started}

    for start in range(0, len(todo), cfg.chunk):
        if stop():
            break
        group = todo[start:start + cfg.chunk]
        patients = [paths.of_patient(record, index) for index in group]
        for index, patient, arrays in zip(group, patients, collector.run(patients)):
            if readout == "verbalized":
                arrays = {**arrays, "unread": collector.unread_of(patient)}
            path = save(directory, index, arrays)
            mark(paths.key(record, index), {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        written += len(group)
        progress(n - len(todo) + written, n, part())
    return {"complete": written == len(todo), "written": written, "units": n, **part()}


def summary(cfg, model, record: dict, directory, n: int, readout: str) -> dict:
    """What a finished run's record states beside its COUNTS, from the paths and the patients' files: the distinct
    workload of its n patients, and for the verbalized readout the share of those distinct stated answers that
    could not be read (None for a readout that states nothing)."""
    work = workload(cfg, model, record, n)
    if readout != "verbalized":
        return {"workload": work, "unread_share": None}
    unread = set()
    for index in range(n):
        histories = distinct(cfg, model, paths.of_patient(record, index))
        with np.load(patient_file(directory, index)) as arrays:
            flags = arrays["unread"]
        unread.update((t, h) for t, row in enumerate(flags) for h, flag in zip(histories, row) if flag)
    return {"workload": work, "unread_share": len(unread) / work["beliefs"]}
