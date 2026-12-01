"""W3, the retrieval world model on charts (specification 6.2 and 8.4; data flow F1 of section 20.4).

For a history and a requested test, W3 returns that test's results from the K nearest training
admissions that have it, nearest first and equally weighted, so the first 8 or 16 of 32 draws are
the draws at K = 8 or 16. It is not class-conditional: no label is read, kept or used.

Declared features. An admission is compared field by field with the history: the patient history
summary, and each test the history has a result for. A field's features are its lower-cased
alphanumeric words and, for a laboratory panel, one token per power of two that each numeric item
reaches (so nearby values share tokens), hashed into DIM counts and weighted by inverse document
frequency over the training admissions. Similarity is the cosine between the history's summed
fields and the training admission's same fields; ties go to the smaller fingerprint.

Information boundaries (specification 8.4), each enforced here and tested:
  - the index is built from training records only: a record whose fingerprint is among the
    evaluated or validation admissions the caller names is refused, and so is a duplicate. E4's
    fit stage names the evaluated admissions, the policy's monitored ones and the whole original
    validation split, having first left the last out of what it indexes (experiments/e4/fit.py);
  - a query names the evaluated admission, which is never returned;
  - a query is a History, so nothing unrevealed about the evaluated admission can enter;
  - evidence identity (results.copy_observed): shared laboratory items are copied from the
    history, and a test the history determines is a point mass.

The index holds training result text: it is protected data and stays in private storage.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np

from tiicee.clinical import sha256
from tiicee.clinical.results import UNAVAILABLE_TEXT, copy_observed, fixed
from tiicee.interfaces import Predictive

DIM = 1 << 15
THRESHOLDS = range(-3, 15)  # a numeric laboratory value is compared with 2 ** j for each j
SUMMARY = "summary"         # the field every history has
FEATURES = "hashed words and laboratory thresholds, tf-idf, cosine over the history's fields"
NUMBER = re.compile(r"\s*(-?\d+(?:\.\d+)?)")


def tokens(text, items=()) -> list:
    """A field's tokens: its words, and for laboratory items the thresholds each numeric value reaches."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    for i, value in items:
        number = NUMBER.match(value)
        if number:
            found += [f"{i}>={j}" for j in THRESHOLDS if float(number.group(1)) >= 2.0 ** j]
    return found


def hashed(found, dim=DIM):
    """(columns, counts) of a token list under a hash that does not change between processes."""
    columns = np.array([zlib.crc32(token.encode()) % dim for token in found], dtype=np.int64)
    return np.unique(columns, return_counts=True)


def fields_of(history) -> dict:
    """field -> (columns, counts) for what a history shows."""
    labs = dict(history.labs)
    found = {SUMMARY: hashed(tokens(history.summary))}
    for test, text in history.provided:
        found[test] = hashed(tokens(text, labs.get(test, ())))
    return found


class Index:
    def __init__(self, tests, fingerprints, results, labs, idf, fields):
        self.tests, self.fingerprints, self.results, self.labs = tuple(tests), list(fingerprints), results, labs
        self.idf, self.fields, self._norms = idf, fields, {}
        self.rank = np.argsort(np.argsort(self.fingerprints))  # the tie rule: the smaller fingerprint first

    @classmethod
    def build(cls, records, tests, excluded=()) -> "Index":
        """The index over training records. `excluded` holds the fingerprints of the admissions the
        index must not contain: the evaluated ones and the policy's validation admissions."""
        prints = [r.fingerprint for r in records]
        if len(set(prints)) != len(prints):
            raise ValueError("a training admission appears more than once")
        if set(prints) & set(excluded):
            raise ValueError("the retrieval index would hold an evaluated or validation admission")
        parts = {field: ([], [], []) for field in (SUMMARY, *tests)}
        document_frequency = np.zeros(DIM)
        for n, record in enumerate(records):
            seen = set()
            for field, (columns, counts) in fields_of(record.at([t for t in tests if record.available(t)])).items():
                for part, array in zip(parts[field], (np.full(len(columns), n), columns, counts.astype(float))):
                    part.append(array)
                seen.update(columns.tolist())
            document_frequency[sorted(seen)] += 1
        idf = np.log((1 + len(records)) / (1 + document_frequency)) + 1
        fields = {}
        for field, (rows, columns, counts) in parts.items():
            rows, columns = (np.concatenate(part).astype(np.int64) if part else np.zeros(0, dtype=np.int64) for part in (rows, columns))
            fields[field] = (rows, columns, (np.concatenate(counts) if counts else np.zeros(0)) * idf[columns])
        return cls(tests, prints, [dict(r.results) for r in records], [dict(r.labs) for r in records], idf, fields)

    def holds(self, fingerprint) -> bool:
        return fingerprint in self.fingerprints

    def _similarity(self, history):
        """Cosine between the history's fields and each training admission's same fields."""
        shown, query = fields_of(history), np.zeros(DIM)
        names = tuple(sorted(shown))
        for columns, counts in shown.values():
            query[columns] += counts * self.idf[columns]
        n = len(self.fingerprints)
        if names not in self._norms:  # a training admission's norm depends on the fields compared, not on the query
            r, c, v = (np.concatenate([self.fields[name][k] for name in names]) for k in range(3))
            cells, inverse = np.unique(r * DIM + c, return_inverse=True)
            self._norms[names] = np.sqrt(np.bincount(cells // DIM, weights=np.bincount(inverse, weights=v) ** 2, minlength=n))
        dots = sum(np.bincount(self.fields[name][0], weights=self.fields[name][2] * query[self.fields[name][1]], minlength=n)
                   for name in names)
        norms = self._norms[names]
        return np.divide(dots, norms, out=np.zeros(n), where=norms > 0)

    def outcomes(self, history, test, k, panels, exclude=None) -> Predictive:
        """P_hat(o | h, test) as the texts of at most k results, nearest first, equally weighted."""
        if test not in self.tests:
            raise ValueError("the index does not know this test")
        if fixed(panels, history, test):
            if test not in panels.ids:
                raise ValueError("a provided test is never imagined again")
            items = copy_observed(panels, history, test, {})  # the same whatever is drawn: a point mass
            texts = [panels.render(items)] * k if items else []
        else:
            similarity, texts = self._similarity(history), []
            for n in np.lexsort((self.rank, -similarity)):
                if len(texts) == k:
                    break
                if self.fingerprints[n] == exclude:
                    continue  # the evaluated admission is never returned
                if test in panels.ids:  # a training admission whose chart lacks the panel has no result to give
                    items = copy_observed(panels, history, test, dict(self.labs[n][test])) if self.labs[n][test] else ()
                    if items:
                        texts.append(panels.render(items))
                elif self.results[n][test] != UNAVAILABLE_TEXT:
                    texts.append(self.results[n][test])
        return Predictive(tuple(texts), np.full(len(texts), 1.0 / len(texts)) if texts else np.zeros(0), merged=False)

    def save(self, directory) -> None:
        directory = Path(directory)
        arrays = {"idf": self.idf}
        for number, field in enumerate((SUMMARY, *self.tests)):
            for part, array in zip(("rows", "columns", "values"), self.fields[field]):
                arrays[f"{part}_{number}"] = array
        np.savez(directory / "index.npz", **arrays)
        lines = [json.dumps({"fingerprint": f, "results": r, "labs": {panel: [list(item) for item in items] for panel, items in l.items()}},
                            sort_keys=True) + "\n" for f, r, l in zip(self.fingerprints, self.results, self.labs)]
        (directory / "records.jsonl").write_text("".join(lines))
        (directory / "index.json").write_text(json.dumps({
            "tests": list(self.tests), "dim": DIM, "records": len(self.fingerprints), "features": FEATURES,
            "fingerprints_sha256": sha256("\n".join(sorted(self.fingerprints)).encode())}, sort_keys=True, indent=2) + "\n")

    @classmethod
    def load(cls, directory) -> "Index":
        directory = Path(directory)
        described = json.loads((directory / "index.json").read_text())
        if described["dim"] != DIM:
            raise ValueError("the index was built with another feature size")
        with np.load(directory / "index.npz") as arrays:
            idf = arrays["idf"]
            fields = {field: tuple(arrays[f"{part}_{number}"] for part in ("rows", "columns", "values"))
                      for number, field in enumerate((SUMMARY, *described["tests"]))}
        with open(directory / "records.jsonl") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        labs = [{panel: tuple((int(i), value) for i, value in items) for panel, items in line["labs"].items()} for line in lines]
        return cls(described["tests"], [line["fingerprint"] for line in lines], [line["results"] for line in lines], labs, idf, fields)
