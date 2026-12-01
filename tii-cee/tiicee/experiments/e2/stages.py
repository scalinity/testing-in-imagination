"""The pipeline stages of E2 (tiicee.pipeline.stages registry; list this module under "stage_modules").

    e2_paths      CPU   the patients and their selector paths, once for every reader         -> paths.json
    e2_fetch      CPU   the panel's files at their pinned revisions, into the model cache     -> fetch.json
    e2_bench      GPU   per model: load, chat template, tree against plain, throughput        -> bench.json
    e2_reader     GPU   one reader's exact enumeration, checkpointed per patient              -> patients/, reader.json
    e2_analysis   CPU   each reader's record, then the panel's verdicts with the kill rule    -> <reader>.json, verdicts.json

Every stage takes --config card|tiny, and reads its inputs through the roles its manifest binds, so
what it consumes is what the pipeline hashed before it began: "paths" (e2_bench, e2_reader,
e2_analysis), "fetch" (e2_bench), "bench" (e2_reader), "reader_<key>" (e2_analysis, one per reader).

A model that cannot be had (gated, removed, or one that will not load) is a finding, not a failure:
e2_fetch and e2_bench record it as unavailable and complete, its own reader stage then fails at once,
and the rest of the panel proceeds. The GPU stages run with HF_HUB_OFFLINE=1 (their "env" in the
graph), so only e2_fetch touches the network.

e2_bench (at most 3 GPU-hours for the nine models) replaces the card's estimate. Per model it
measures, on whole paths of the first patients, the seconds one fresh belief costs with its share of
W4, and multiplies by the run's exact count of distinct beliefs (collect.workload). It also scores a
sample in both modes of tiicee.lm.hf: a reader stage uses the trie only for a model whose tree scores
agree with its plain scores within MEAN_GAP on average and MAX_GAP at worst, in nats. bf16 rounds
logits to steps of up to about 0.1, so the two modes differ a little; a wrong context differs by
whole nats on most continuations.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from tiicee.experiments.e2 import collect, config, paths, prompts, report
from tiicee.lm import panel
from tiicee.lm.scoring import ScoreRequest, normalized
from tiicee.pipeline.manifest import resolve
from tiicee.pipeline.stages import StageInterrupted, register

IGNORED = ("*.gguf", "*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot")    # formats no stage loads
MEAN_GAP, MAX_GAP = 0.05, 0.5       # nats: what tree and plain scores may differ by
SAMPLE = (40, 8)                    # beliefs and outcome distributions per rendering in the comparison
SECONDS = 120.0                     # throughput sample per model and readout
GROUP_SECONDS = 180.0               # what one group of patients may take: well inside Slurm's ten-minute warning


def load_scorer(entry, mode: str = "tree"):
    """The GPU Scorer of one panel model at its pinned revision. Tests put a fake in its place."""
    from tiicee.lm.hf import HFScorer

    return HFScorer.load(entry.model_id, entry.revision, mode=mode)


def release_scorer(scorer) -> None:
    """Give the GPU back before the next model is loaded."""
    import gc

    import torch

    scorer.model = None
    gc.collect()
    torch.cuda.empty_cache()


def _options(ctx, name: str, **arguments) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=name)
    parser.add_argument("--config", choices=("card", "tiny"), default="card")
    for flag, options in arguments.items():
        parser.add_argument("--" + flag.replace("_", "-"), **options)
    found = parser.parse_args(ctx.args)
    found.cfg = config.card() if found.config == "card" else config.tiny()
    return found


def _bound(ctx, role: str) -> Path:
    return resolve(ctx.paths, ctx.manifest["bound"][role]["path"])


def _read(path) -> dict:
    return json.loads(Path(path).read_text())


def _write(path, value: dict) -> None:
    Path(path).write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def _setting(ctx, cfg):
    """(the twin, the stored paths, checked against this configuration and code)."""
    return paths.context(cfg).twin("full"), paths.verified(_read(_bound(ctx, "paths")), cfg)


# ---------------------------------------------------------------------------------------------
# CPU: paths, and the panel's files
# ---------------------------------------------------------------------------------------------
@register("e2_paths")
def paths_stage(ctx):
    cfg = _options(ctx, "e2_paths").cfg
    found = paths.trajectories(cfg)
    record = paths.build(cfg, found)
    model = next(iter(found.values())).model
    _write(ctx.out_dir / "paths.json", record)
    first = {selector: sorted({model.tests.index(path[0][0]) for path in record["selectors"][selector]}) for selector in cfg.selectors}
    ctx.approve(ctx.stage_id + ".json", {
        "stage": ctx.stage_id, "config": cfg.name, "units": cfg.n_patients, "horizon": cfg.horizon, "split": cfg.split,
        "random_order": cfg.random_order, "sha256": paths.digest(record), "first_tests": first,
        **collect.workload(cfg, model, record, cfg.n_patients)})
    ctx.progress(1, 1, "item")


@register("e2_fetch")
def fetch_stage(ctx):
    """Download each model at its pinned revision. A model the hub refuses is recorded; any other error fails the stage."""
    options = _options(ctx, "e2_fetch")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError

    numbers = config.models(options.cfg)
    for position, number in enumerate(numbers):
        entry = panel.model(number)
        if ctx.is_done(f"m{number}"):
            continue
        if ctx.stop:
            raise StageInterrupted()
        try:
            snapshot_download(entry.model_id, revision=entry.revision, ignore_patterns=list(IGNORED))
            found = {"available": True, "reason": None}
        except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError) as refused:
            found = {"available": False, "reason": type(refused).__name__}
        ctx.mark_done(f"m{number}", {"model": entry.model_id, "revision": entry.revision, **found})
        ctx.progress(position + 1, len(numbers), "model")
    record = {"experiment": "E2", "models": ctx.results()}
    _write(ctx.out_dir / "fetch.json", record)
    ctx.approve(ctx.stage_id + ".json", {"stage": ctx.stage_id, **record})


# ---------------------------------------------------------------------------------------------
# GPU: the bench
# ---------------------------------------------------------------------------------------------
def conformance(cfg, twin, record: dict, scorer) -> dict:
    """Tree scores against plain scores for a sample of the first patient's requests, in every rendering."""
    m = twin.model
    histories, items = collect.needs(m, paths.of_patient(record, 0)[cfg.selectors[-1]])
    histories = histories[::max(1, len(histories) // SAMPLE[0])]
    items = items[::max(1, len(items) // SAMPLE[1])]
    requests = []
    for template in cfg.templates:
        render, options = prompts.belief(twin, template, scorer.model_id), prompts.options(twin)
        ask = prompts.outcome(twin, template, scorer.model_id)
        requests += [ScoreRequest(scorer.chat(*render(history)), m.classes) for history in histories]
        requests += [ScoreRequest(scorer.chat(*ask(history, test)), tuple(text for _, text in options(test))) for history, test in items]
    scorer.mode = "plain"
    reference = scorer.score(requests)
    if not np.isfinite(np.concatenate(reference)).all():      # nothing to hold the tree against, and nothing a reader could use
        raise FloatingPointError("the plain scores are not finite")
    scorer.mode = "tree"
    try:
        found = scorer.score(requests)
    except Exception as error:          # a model the tree cannot be run on is scored plainly; the reason is kept
        return {"conforms": False, "error": type(error).__name__, "requests": len(requests)}
    if not np.isfinite(np.concatenate(found)).all():           # the tree's mask can overflow where the plain pass does not
        return {"conforms": False, "error": "NonFiniteTreeScores", "requests": len(requests)}
    gaps = np.abs(np.concatenate(found) - np.concatenate(reference))
    moved = [0.5 * float(np.abs(normalized(a) - normalized(b)).sum()) for a, b in zip(found, reference)]
    return {"conforms": bool(gaps.mean() <= MEAN_GAP and gaps.max() <= MAX_GAP), "error": None, "requests": len(requests),
            "mean_gap": float(gaps.mean()), "max_gap": float(gaps.max()),
            "mean_belief_tv": float(np.mean(moved)), "max_belief_tv": float(np.max(moved))}


def throughput(cfg, twin, record: dict, scorer, readout: str, seconds: float) -> dict:
    """Whole paths of the first patients, one path in one rendering per call, until `seconds` have passed.

    Nothing is kept between calls, so the rate is that of work not done before, which is what a run's
    count of distinct beliefs measures. For the verbalized readout it also reports the share of answers
    that could not be read, so a model that answers in a form the parser misses shows here, before a
    reader's run is spent on uniform beliefs.
    """
    readers, worlds = collect.readers_for(cfg, twin, scorer, readout)
    started, tokens = time.monotonic(), getattr(scorer, "forwarded", 0)
    beliefs = distributions = 0
    work = ((path, template) for index in range(cfg.n_patients) for path in paths.of_patient(record, index).values()
            for template in cfg.templates)
    for path, template in work:
        histories, items = collect.needs(twin.model, path)
        readers[template].beliefs(histories)
        worlds[template].exact_many(items)
        beliefs, distributions = beliefs + len(histories), distributions + len(items)
        if time.monotonic() - started >= seconds:
            break
    elapsed = time.monotonic() - started
    found = {"seconds": elapsed, "beliefs": beliefs, "distributions": distributions,
             "tokens": getattr(scorer, "forwarded", 0) - tokens, "seconds_per_belief": elapsed / beliefs}
    if readout == "verbalized":
        asked, unread = (sum(getattr(reader, name) for reader in readers.values()) for name in ("asked", "unread"))
        found.update(asked=asked, unread=unread, unread_share=unread / asked)
    return found


def bench_model(cfg, twin, record: dict, entry, fetched: dict, readouts: tuple, total: dict, seconds: float) -> dict:
    """Everything the bench learns about one model. One that cannot be loaded or measured is reported unavailable."""
    identity = {"model": entry.model_id, "revision": entry.revision}
    if not fetched["available"]:
        return {"available": False, "reason": fetched["reason"], **identity}
    started, scorer = time.monotonic(), None
    try:
        scorer = load_scorer(entry)
        loading = time.monotonic() - started
        checked = conformance(cfg, twin, record, scorer)
        scorer.mode = "tree" if checked["conforms"] else "plain"       # set before facts(), which records the mode
        found = {"available": True, "reason": None, **identity, "load_seconds": loading, "facts": scorer.facts(),
                 "conformance": checked, "throughput": {}, "estimate_gpu_hours": {}, "scoring": scorer.mode}
        for readout in readouts:
            measured = throughput(cfg, twin, record, scorer, readout, seconds)
            found["throughput"][readout] = measured
            found["estimate_gpu_hours"][readout] = (loading + measured["seconds_per_belief"] * total["beliefs"]) / 3600.0
    except Exception as error:          # whatever stops one model, the rest of the panel proceeds; the reason is kept for its BLOCKED item
        return {"available": False, "reason": type(error).__name__, **identity}
    finally:
        if scorer is not None:
            release_scorer(scorer)
    return found


@register("e2_bench")
def bench_stage(ctx):
    options = _options(ctx, "e2_bench", seconds=dict(type=float, default=SECONDS))
    cfg = options.cfg
    twin, record = _setting(ctx, cfg)
    fetched = _read(_bound(ctx, "fetch"))["models"]
    total = collect.workload(cfg, twin.model, record, cfg.n_patients)
    numbers = config.models(cfg)
    for position, number in enumerate(numbers):
        key = f"m{number}"
        if ctx.is_done(key):
            continue
        if ctx.stop:
            raise StageInterrupted()
        readouts = tuple(readout for readout in config.READOUTS if any(config.reader(r) == (number, readout) for r in cfg.readers))
        ctx.mark_done(key, bench_model(cfg, twin, record, panel.model(number), fetched[key], readouts, total, options.seconds))
        ctx.progress(position + 1, len(numbers), "model")
    found = {"experiment": "E2", "config": cfg.name, "paths_sha256": paths.digest(record), "workload": total,
             "limits": {"mean_gap": MEAN_GAP, "max_gap": MAX_GAP}, "models": ctx.results()}
    _write(ctx.out_dir / "bench.json", found)
    ctx.approve(ctx.stage_id + ".json", {"stage": ctx.stage_id, **found})


# ---------------------------------------------------------------------------------------------
# GPU: one reader
# ---------------------------------------------------------------------------------------------
@register("e2_reader")
def reader_stage(ctx):
    options = _options(ctx, "e2_reader", reader=dict(required=True), patients=dict(type=int),
                       scoring=dict(choices=("bench", "tree", "plain"), default="bench"))
    cfg, key = options.cfg, options.reader
    number, readout = config.reader(key)
    if key not in cfg.readers:
        raise ValueError(f"{key!r} is not a reader of this configuration")
    twin, record = _setting(ctx, cfg)
    benched = _read(_bound(ctx, "bench"))["models"][f"m{number}"]
    if not benched["available"]:
        raise RuntimeError(f"model {number} is unavailable ({benched['reason']}): a BLOCKED item, and the rest of the panel proceeds")
    units = cfg.n_patients if options.patients is None else options.patients
    if not 1 <= units <= cfg.n_patients:
        raise ValueError("--patients is a number of the configuration's first patients")
    entry = panel.model(number)
    scorer = load_scorer(entry, benched["scoring"] if options.scoring == "bench" else options.scoring)
    facts = scorer.facts()
    identity = {"reader": key, "model": entry.model_id, "revision": entry.revision, "readout": readout, "scoring": scorer.mode,
                "units": units,
                "paths_sha256": paths.digest(record), "wording_sha256": prompts.digest(), "dtype": facts["dtype"],
                "chat_template_sha256": facts["chat_template_sha256"], "chat_probe_sha256": facts["chat_probe_sha256"]}
    # One run scores one set of prompts: not on a template that reads the clock, or whose clock cannot be
    # checked, and not across a change of template between the bench and this part. collect.continued holds
    # this part to the earlier ones. What they are held to is saved before the first patient is scored, so a
    # part that is killed outright still leaves it.
    if facts["clock_changes"] is not False or facts["chat_probe_sha256"] != benched["facts"]["chat_probe_sha256"]:
        raise RuntimeError("the prompts of this part are not those of the bench")
    state = collect.continued(ctx.load_checkpoint(), identity, bool(ctx.results()))
    ctx.save_checkpoint(state)

    def group_done(count, total, part):
        """After every group, once its patients are recorded: what the run has done so far, this part included."""
        ctx.save_checkpoint({**state, **{name: state[name] + part[name] for name in collect.COUNTS}})
        ctx.progress(count, total, "case")

    # The stop flag is read between groups of patients, so a group is sized from the bench's rate to end in time.
    one_patient = collect.workload(cfg, twin.model, record, 1)["beliefs"]
    group = max(1, min(cfg.chunk, int(GROUP_SECONDS // (benched["throughput"][readout]["seconds_per_belief"] * one_patient))))
    done = collect.run_reader(dataclasses.replace(cfg, chunk=group), twin, record, scorer, readout, ctx.out_dir / "patients", units,
                              ctx.is_done, ctx.mark_done, lambda: ctx.stop, group_done)
    for name in collect.COUNTS:
        state[name] += done[name]
    ctx.save_checkpoint(state)
    if not done["complete"]:
        raise StageInterrupted()
    found = {**identity, **{name: state[name] for name in collect.COUNTS},
             **collect.summary(cfg, twin.model, record, ctx.out_dir / "patients", units, readout)}
    _write(ctx.out_dir / "reader.json", found)
    ctx.approve(ctx.stage_id + ".json", {"stage": ctx.stage_id, **found})


# ---------------------------------------------------------------------------------------------
# CPU: the analysis
# ---------------------------------------------------------------------------------------------
@register("e2_analysis")
def analysis_stage(ctx):
    options = _options(ctx, "e2_analysis", readers=dict(nargs="+", required=True))
    cfg = options.cfg
    _, record = _setting(ctx, cfg)
    for position, key in enumerate(options.readers):
        if not ctx.is_done(key):
            if ctx.stop:
                raise StageInterrupted()
            found = report.analyze(cfg, record, _bound(ctx, "reader_" + key))
            if found["reader"] != key:              # report.analyze has already refused outputs that follow other paths
                raise ValueError(f"the outputs bound for {key} are another reader's")
            _write(ctx.out_dir / f"{key}.json", found)
            ctx.approve(f"E2/{key}.json", found)
            ctx.mark_done(key, {"distinguishable": found["distinguishable"]})
        ctx.progress(position + 1, len(options.readers), "reader")
    verdicts = report.verdicts(cfg, {key: _read(ctx.out_dir / f"{key}.json") for key in options.readers})
    _write(ctx.out_dir / "verdicts.json", verdicts)
    ctx.approve("E2/verdicts.json", verdicts)
