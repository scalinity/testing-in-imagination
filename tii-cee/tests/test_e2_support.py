"""Shared stand-ins for the E2 tests.

Twin readers and world models behind the collector's two calls: the analysis is held to readers
whose regime is known, so the twin's Bayes reader and its simulated R4 readers go through the same
collection and the same stored arrays as a language model would. A twin reader does not look at the
rendering, so its three renderings are identical.

For the stages: a stage context over a temporary storage root, a stand-in for the GPU Scorer, and a
stand-in for the model hub. Nothing here downloads or loads a model.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from tiicee.experiments.e2 import collect, config, paths, run
from tiicee.lm.fake import FakeScorer
from tiicee.pipeline.paths import Paths
from tiicee.pipeline.stage import Context
from tiicee.twin import world_models
from tiicee.twin.env import ImpossibleHistory
from tiicee.twin.readers import BayesReader, SimulatedReader

SMALL = config.tiny(n_patients=8, horizon=3)
REPOSITORY = Path(__file__).resolve().parents[2]
CLASSES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")


class TwinReader:
    """beliefs(histories) for a twin reader. The last item of a history may be an imagined result the
    truth rules out; a reader's read() says what it does then, so that item goes through read()."""

    def __init__(self, reader):
        self.reader, self.calls = reader, []

    def beliefs(self, histories) -> list:
        self.calls.append(len(histories))
        out = []
        for history in histories:
            try:
                out.append(self.reader.belief(history))
            except ImpossibleHistory:
                out.append(self.reader.read(history[:-1], *history[-1]))
        return out


class TwinWorld:
    """exact_many(items) for a twin world model."""

    def __init__(self, world):
        self.world, self.calls = world, []

    def exact_many(self, items) -> list:
        self.calls.append(len(items))
        return [self.world.outcomes(history, test) for history, test in items]


class Fixed:
    """A reader that holds one belief whatever it reads."""

    def __init__(self, belief):
        self.belief_vector = np.asarray(belief, dtype=float)

    def beliefs(self, histories) -> list:
        return [self.belief_vector.copy() for _ in histories]


def twin_reader(twin, name: str):
    """R0, or an R4 reader by its options."""
    options = {"r0": None, "over": dict(power=2.0), "under": dict(power=0.5), "fixed": dict(drift="fixed"),
               "entrench": dict(drift="entrench"), "independence": {}}[name]
    return BayesReader(twin) if options is None else SimulatedReader(twin, **options)


def collected(cfg, reader, world=None) -> dict:
    """The stored arrays of one reader over a configuration's patients: field -> [patient, template, selector, ...].

    reader has beliefs(histories); world has exact_many(items) and defaults to W0 of the twin.
    """
    found = paths.trajectories(cfg)
    twin = paths.context(cfg).twin("full")
    record = paths.build(cfg, found)
    world = world or TwinWorld(world_models.w0(twin))
    collector = collect.Collector(cfg, twin.model, {t: reader for t in cfg.templates}, {t: world for t in cfg.templates})
    patients = [paths.of_patient(record, i) for i in range(cfg.n_patients)]
    arrays = [a for start in range(0, len(patients), cfg.chunk) for a in collector.run(patients[start:start + cfg.chunk])]
    return {field: np.stack([a[field] for a in arrays]) for field in collect.FIELDS}


# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------
def context(tmp_path, stage_id, args=(), bound=None) -> Context:
    """A real stage context over a temporary storage root, as run_stage would build it."""
    stage_paths = Paths(root=tmp_path / "tii", code=REPOSITORY)
    stage_paths.stage_dir(stage_id).mkdir(parents=True, exist_ok=True)
    manifest = {"manifest_id": "manifest-" + stage_id, "seeds": {},
                "bound": {role: {"path": str(path)} for role, path in (bound or {}).items()}}
    ctx = Context(stage_paths, {"id": stage_id, "command": ["stage", *args]}, manifest)
    ctx.out_dir.mkdir(exist_ok=True)
    return ctx


def approved(ctx, name=None) -> dict:
    return json.loads((ctx.paths.approved / (name or ctx.stage_id + ".json")).read_text())


def unanswered(prompt: str, one_in: int) -> bool:
    """Whether a StubScorer told to leave one answer in `one_in` unreadable does so for this prompt: a fixed
    function of the prompt, so a test can say in advance which answers a run could not read."""
    return bool(one_in) and hashlib.sha256(prompt.encode()).digest()[-1] % one_in == 0


class StubScorer(FakeScorer):
    """A fake Scorer with what the stages ask of the GPU one: a mode, facts and a token count.

    tree_shift moves every score in tree mode and plain_shift in plain mode (NaN or inf for scores that
    are not finite); tree_error is raised in tree mode and plain_error in plain mode; clock says the
    chat prompt depends on the clock (None: it cannot be told); template stands for the chat template's
    text; unreadable leaves one generated answer in that many without a number (see unanswered).
    """

    def __init__(self, entry, mode="tree", tree_shift=0.0, tree_error=None, plain_error=None, clock=False, template="template",
                 plain_shift=0.0, unreadable=0):
        super().__init__(model_id=entry.model_id, revision=entry.revision, respond=run.fake_scorer(CLASSES).respond)
        self.mode, self.tree_shift, self.tree_error, self.clock, self.template = mode, tree_shift, tree_error, clock, template
        self.plain_error, self.forwarded, self.systems = plain_error, 0, set()
        self.plain_shift, self.unreadable = plain_shift, unreadable

    def chat(self, system, user):
        self.systems.add(system)
        return super().chat(system, user)

    def score(self, requests):
        error = self.tree_error if self.mode == "tree" else self.plain_error
        if error is not None:
            raise error
        self.forwarded += len(requests)
        return [scores + (self.tree_shift if self.mode == "tree" else self.plain_shift) for scores in super().score(requests)]

    def generate(self, prompts, max_new_tokens):
        self.forwarded += len(prompts)
        return ["I cannot tell." if unanswered(prompt, self.unreadable) else answer
                for prompt, answer in zip(prompts, super().generate(prompts, max_new_tokens))]

    def facts(self) -> dict:
        def sha256(text):
            return hashlib.sha256(text.encode()).hexdigest()

        return {"model_id": self.model_id, "revision": self.revision, "dtype": "bfloat16", "parameters": 1000, "vocabulary": 100,
                "chat_template_sha256": sha256(self.template), "chat_probe_sha256": sha256(self.template + FakeScorer.chat(self, "system", "user")),
                "clock_changes": self.clock, "mode": self.mode, "tree_tokens": 4096, "batch_tokens": 8192}


def stub_loader(monkeypatch, stages, **by_number):
    """Put StubScorers in place of the GPU Scorer. by_number maps "m4" to StubScorer options, or to an
    exception to raise on load. Returns the list of (number, mode) loaded and the list of models released."""
    loaded, released = [], []

    def load(entry, mode="tree"):
        options = by_number.get(f"m{entry.number}", {})
        if isinstance(options, Exception):
            raise options
        loaded.append((entry.number, mode))
        return StubScorer(entry, mode, **options)

    monkeypatch.setattr(stages, "load_scorer", load)
    monkeypatch.setattr(stages, "release_scorer", lambda scorer: released.append(scorer.model_id))
    return loaded, released


class Gated(Exception):
    pass


class Missing(Exception):
    pass


class Revision(Exception):
    pass


def stub_hub(monkeypatch, refuse=None, fail=None) -> list:
    """Put a stand-in huggingface_hub in place: it records what is asked for, refuses the model ids in
    `refuse` (id -> exception class) and fails with ConnectionError for those in `fail`."""
    calls = []

    def snapshot_download(repo_id, revision=None, ignore_patterns=None, **rest):
        calls.append((repo_id, revision, tuple(ignore_patterns or ())))
        if repo_id in (refuse or {}):
            raise refuse[repo_id]("refused")
        if repo_id in (fail or ()):
            raise ConnectionError("no route")
        return "/cache/" + repo_id

    hub, errors = ModuleType("huggingface_hub"), ModuleType("huggingface_hub.errors")
    hub.snapshot_download, hub.errors = snapshot_download, errors
    errors.GatedRepoError, errors.RepositoryNotFoundError, errors.RevisionNotFoundError = Gated, Missing, Revision
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return calls
