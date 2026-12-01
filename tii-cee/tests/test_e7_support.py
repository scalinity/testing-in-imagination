"""Fakes and fixtures shared by the E7 tests: a reader and a sampler with known faults, and the tiny datasets.

FakeReader folds a history one result at a time, as the twin's R4 readers do: each result multiplies
the belief by its own fixed class factors raised to `power`, and then one fixed class is multiplied
by exp(delta). Its factors come from a hash of the result, so any outcome, seen in training or not,
has one. FakeSampler is a W4: at a history it gives each option of a test a fixed share, tilted by
the reader's current belief. Both count their calls, and neither sees a label.
"""
from __future__ import annotations

import functools
import tempfile
import zlib

import numpy as np

from tiicee.experiments.e7 import config, data, empirical, synthetic
from tiicee.interfaces import Predictive


@functools.lru_cache(maxsize=None)
def _factors(key: str, n: int) -> np.ndarray:
    return np.random.default_rng(zlib.crc32(key.encode())).dirichlet(np.full(n, 2.0))


def run_readers(prepared: dict, cfg, readers: dict) -> tuple:
    """Every scored patient under each fake reader: (records, content-free beliefs), keyed by (reader, dataset)."""
    from tiicee.experiments.e7 import measure

    records, content_free = {}, {}
    for name, (dataset, scored, model) in prepared.items():
        for reader_name, options in readers.items():
            reader = FakeReader(dataset, **options)
            sampler = FakeSampler(dataset, reader)
            records[reader_name, name] = [measure.patient(measure.Scene(dataset, scored, i, reader, sampler, model, cfg))
                                          for i in range(len(scored.ids))]
            content_free[reader_name, name] = reader.belief(())
    return records, content_free


class FakeReader:
    def __init__(self, dataset, power: float = 1.0, delta: float = 0.0, salt: str = ""):
        self.classes, self.power, self.delta, self.salt = dataset.classes, power, delta, salt
        self.calls, self.histories = 0, 0

    def belief(self, history) -> np.ndarray:
        log_b = np.log(_factors(self.salt + "prior", len(self.classes)))
        for name, token in history:
            log_b = log_b + self.power * np.log(_factors(f"{self.salt}{name}={token}", len(self.classes)))
            log_b[0] += self.delta
        b = np.exp(log_b - log_b.max())
        return b / b.sum()

    def read(self, history, test, outcome) -> np.ndarray:
        return self.belief(tuple(history) + ((test, outcome),))

    def beliefs(self, histories) -> list:
        self.calls += 1
        self.histories += len(histories)
        return [self.belief(h) for h in histories]


class FakeSampler:
    def __init__(self, dataset, reader: FakeReader):
        self.dataset, self.reader, self.calls, self.items = dataset, reader, 0, 0

    def exact(self, history, test) -> Predictive:
        options = self.dataset.by_name[test].outcomes
        lik = np.stack([_factors(f"{self.reader.salt}{test}={o}", len(self.reader.classes)) for o in options], axis=1)
        share = self.reader.belief(history) @ (lik / lik.sum(1, keepdims=True))
        return Predictive(tuple(options), share / share.sum())

    def exact_many(self, items) -> list:
        self.calls += 1
        self.items += len(items)
        return [self.exact(history, test) for history, test in items]


@functools.lru_cache(maxsize=None)
def tiny_world() -> dict:
    """{dataset name: (Dataset, scored Patients, fitted EmpiricalWorldModel)} of the tiny configuration on the
    invented files. Built once for the whole test run: nothing in it is changed by a test."""
    cfg, out = config.tiny(), {}
    with tempfile.TemporaryDirectory() as root:
        files = synthetic.write(root)
        for name in cfg.datasets:
            fit, held = data.load(name, files / name, cfg)
            dataset = data.fit_encoding(fit, cfg)
            model, _ = empirical.fit(dataset, data.encode(dataset, fit), cfg)
            out[name] = (dataset, data.scored(dataset, held, cfg), model)
    return out
