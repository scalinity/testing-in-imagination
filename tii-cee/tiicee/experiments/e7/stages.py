"""The steps of E7, and the pipeline stages that run them on HiPerGator (graph_e7_bench.json, graph_e7_main.json).

Steps, each a plain function over folders, used by the stages and by the command line alike:

    download(dest)                       the official files of data.SOURCES, with each one's SHA-256
    prepare(cfg, files, out)             splits, encodings, scored patients with their orders and folds,
                                         and the fitted empirical model, per dataset
    collect(cfg, prepared, out, scorer)  every scored patient under one reader, one file per patient
    bench(cfg, prepared, scorer, ...)    the measurement and the rollouts timed apart, what each would cost,
                                         and how much of a state's prompts is shared
    analyze(cfg, prepared, records, out) cells.json and verdict.json

Stages (registered names; arguments in the graph):

    e7_download                          CPU, needs the network. Output: the files and downloads.json
    e7_prepare                           CPU. Binds `downloads`
    e7_bench --reader R [--minutes M]    GPU, about M minutes of scoring per dataset (it stops between two
                                         states). Binds `prepared`
    e7_main --reader R                   GPU. Binds `prepared`. A patient is one completed item, so a job that
                                         is stopped continues with the next patient; Slurm's warning stops it
                                         between two states of a patient, which is then started again
    e7_analysis                          CPU. Binds `prepared` and one `records_<reader>` per reader

A reader R is a panel name of config.READERS, loaded by tiicee.lm at its pinned revision, or a name
starting with "fake", which is tiicee.lm's FakeScorer. tiicee.lm, and with it torch and
transformers, is imported only inside scorer() and build().

Scored patients (amendment A4). prepare() lists every patient it prepared, DDXPlus's in ascending
position in the official test file. Where the configuration names a number for a dataset
(config.n_scored: DDXPlus, 200), the first that many of the list are scored and no reader sees the
others. load_prepared() makes the cut, so collect, bench and analyze see the same patients. A kept
patient keeps its place in the list, and with it its order, its fold and its draws. prepare() and
what it writes are as they were: n_scored in prepare.json counts the patients prepared.

Everything approved for export holds names, counts and numbers only (the export guard): a patient
record never leaves the stage's private folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from tiicee.experiments.e7 import analysis, config, data, empirical, manifest, measure, render
from tiicee.experiments.e7.config import READERS, Config
from tiicee.pipeline.stages import StageInterrupted, register

CONFIGS = {"card": config.card, "tiny": config.tiny}
AGENT = "tiicee-e7"         # what the download says it is; it sends nothing else


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------------
def download(dest, datasets=config.DATASETS) -> list:
    """Fetch each official file to dest/<dataset>/<name>: [{"dataset", "name", "url", "sha256", "bytes"}].

    A file whose size or MD5 differs from what its official record states is refused.
    """
    found = []
    for name in datasets:
        for entry in data.SOURCES[name]:
            target = Path(dest) / name / entry["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            digest, md5, size = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
            request = urllib.request.Request(entry["url"], headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=600) as response, open(part, "wb") as handle:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    handle.write(chunk)
                    digest.update(chunk)
                    md5.update(chunk)
                    size += len(chunk)
            if entry.get("size", size) != size or entry.get("md5", md5.hexdigest()) != md5.hexdigest():
                os.remove(part)
                raise ValueError(f"{entry['name']} is not the file its official record describes")
            os.replace(part, target)
            found.append({"dataset": name, "name": entry["name"], "url": entry["url"], "sha256": digest.hexdigest(), "bytes": size})
    return found


def prepare(cfg: Config, files, out) -> dict:
    """Write out/<dataset>/{spec.json, patients.json, empirical.npz}; return (and write) the counts of each dataset.

    set_tests lists each multi-choice test with the number of distinct sets its training records show
    (its option list: the reader's own weights are exact on at most K sets, and K draws from a longer
    list) and the number of values those sets are made of.
    """
    summary = {}
    for name in cfg.datasets:
        fit_table, held = data.load(name, Path(files) / name, cfg)
        dataset = data.fit_encoding(fit_table, cfg)
        model, info = empirical.fit(dataset, data.encode(dataset, fit_table), cfg)
        folder = Path(out) / name
        write_json(folder / "spec.json", dataset.as_dict())
        write_json(folder / "patients.json", data.scored(dataset, held, cfg).as_dict())
        empirical.save(model, folder / "empirical.npz")
        options = [len(feature.outcomes) for feature in dataset.tests]
        summary[name] = {
            "n_fit": len(fit_table.ids), "n_scored": len(held.ids), "n_tests": len(dataset.tests), "n_classes": len(dataset.classes),
            "horizon": dataset.horizon, "options_max": max(options), "options_total": sum(options),
            "drawn_tests": sum(feature.kind == "set" or len(feature.outcomes) > cfg.k for feature in dataset.tests),
            "set_tests": [{"index": j, "name": feature.name, "options": len(feature.outcomes), "values": len(feature.members)}
                          for j, feature in enumerate(dataset.tests) if feature.kind == "set"],
            "units": model.layout.n_units, "cost_source": data.COST_SOURCE, **info,
            "files": [{"name": entry["name"], "sha256": sha256(Path(files) / name / entry["name"])} for entry in data.SOURCES[name]]}
    write_json(Path(out) / "prepare.json", summary)
    return summary


def load_prepared(prepared, name: str, cfg: Config) -> tuple:
    """(Dataset, scored Patients, EmpiricalWorldModel) of one dataset, as prepare() left them. The scored patients
    are the first cfg.scored() of those prepare() listed, in its order: all of them unless cfg.n_scored names the dataset."""
    folder = Path(prepared) / name
    dataset = data.Dataset.from_dict(read_json(folder / "spec.json"))
    listed = read_json(folder / "patients.json")
    kept = cfg.scored(name, len(listed["ids"]))
    patients = data.Patients.from_dict({key: per_patient[:kept] for key, per_patient in listed.items()})
    return dataset, patients, empirical.load(dataset, folder / "empirical.npz")


def scorer(reader: str):
    """The Scorer of one reader: a panel model on the GPU, or tiicee.lm's fake for a name starting with "fake"."""
    if reader.startswith("fake"):
        from tiicee.lm.fake import FakeScorer
        return FakeScorer(model_id=reader)
    from tiicee.lm import hf, panel
    model = panel.model(READERS[reader])
    return hf.HFScorer.load(model.model_id, model.revision)


def build(scorer, dataset, cfg: Config) -> tuple:
    """(the reader, its W4 sampler) of one dataset over a Scorer: tiicee.lm's logit readout and reader-as-sampler."""
    from tiicee.lm.reader import LMReader, LMWorldModel
    return (LMReader(scorer, dataset.classes, render.belief(dataset), render.extend),
            LMWorldModel(scorer, render.question(dataset, cfg.k), render.options(dataset)))


def _save(path: Path, record: dict) -> None:
    """Write under another name, then rename: a file that exists is whole, however the job ended."""
    part = path.with_name("." + path.name)              # numpy keeps a name that already ends in .npz
    np.savez_compressed(part, **record)
    os.replace(part, path)


def collect(cfg: Config, prepared, out, scorer, done=None, mark=None, halt=None) -> bool:
    """Every scored patient of every dataset under one reader: out/<dataset>/<patient id>.npz, and the reader's
    belief at the empty history in out/<dataset>/content_free.npz.

    done(key) says a patient is already complete (by default: its file exists); mark(key, counts) is
    told of each completed one. A patient that is complete but whose file is gone is scored again and
    not marked again. Returns False if `halt` stopped it; the patient in hand is not kept.
    """
    for name in cfg.datasets:
        dataset, patients, model = load_prepared(prepared, name, cfg)
        reader, w4 = build(scorer, dataset, cfg)
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "content_free.npz").exists():
            _save(folder / "content_free.npz", {"belief": np.asarray(reader.beliefs([()])[0], dtype=float)})
        for i, patient in enumerate(patients.ids):
            key, path = f"{name}-{patient}", folder / f"{patient}.npz"
            marked = bool(done and done(key))
            if path.exists() and (marked or not done):
                continue
            scene = measure.Scene(dataset, patients, i, reader, w4, model, cfg, halt)
            try:
                record = measure.patient(scene)
            except measure.OutOfTime:
                return False
            _save(path, record)
            if mark and not marked:
                mark(key, dict(scene.calls))
    return True


PHASES = (("measurement", measure.measure), ("rollouts", measure.rollouts))


def prompt_sharing(scorer, dataset, cfg: Config, history, state) -> dict:
    """How much of one state's prompts is shared: per kind of request, the length of the prefix common to
    every prompt, and what differs after it, in the scorer's tokens (characters if it has no tokenizer).

    `reads` are the belief prompts of the state's imagined results, `sampler` its W4 questions.
    `longest` is the longest prompt of its kind: tiicee.lm needs a prompt and its longest
    continuation to fit one row of 4,096 tokens. class_continuations is the length of the class
    names scored after every read, each tokenized alone; sampler_continuations is the same for every
    option scored after the state's sampler questions, a multi-choice test's whole list of sets included.
    """
    chat = getattr(scorer, "chat", lambda system, user: f"{system}\n{user}")
    tokenizer = getattr(scorer, "tokenizer", None)
    pieces = list if tokenizer is None else (lambda text: tokenizer(text, add_special_tokens=False)["input_ids"])
    belief, question, options = render.belief(dataset), render.question(dataset, cfg.k), render.options(dataset)
    prompts = {"reads": [chat(*belief(render.extend(history, dataset.tests[j].name, o)))
                         for j, read in zip(state.tests, state.outcomes) for o in read],
               "sampler": [chat(*question(history, dataset.tests[j].name)) for j in state.tests]}
    out = {"unit": "characters" if tokenizer is None else "tokens",
           "class_continuations": sum(len(pieces(name)) for name in dataset.classes),
           "sampler_continuations": sum(len(pieces(text)) for j in state.tests for _, text in options(dataset.tests[j].name))}
    for kind, texts in prompts.items():
        split = [pieces(text) for text in texts]
        shared = 0
        for column in zip(*split):
            if len(set(column)) > 1:
                break
            shared += 1
        differing = [len(found) - shared for found in split]
        out[kind] = {"requests": len(split), "shared": shared, "differing_total": int(sum(differing)),
                     "differing_mean": float(np.mean(differing)), "longest": max(len(found) for found in split)}
    return out


def bench(cfg: Config, prepared, scorer, minutes: float, clock=time.monotonic, stop=None) -> dict:
    """Per dataset: what `minutes` of the main stage's own code took, and the GPU-hours the configuration would take.

    The first scored patients are run as the main stage runs them, the measurement along the order and
    then the rollouts, and the two are timed and projected separately, so that each can be decided on
    by itself. A phase's projection is the mean seconds of the patients that completed it, times the
    scored patients. If none completed it, it is seconds per state times the most states a patient
    can need: `horizon` for the measurement; for the rollouts four reader-driven ones of horizon - 1
    states each after the shared first state, at the measurement's rate if no rollout state was timed.
    `basis` says which. Loading the model is not counted. stop() ends the bench early (Slurm's warning);
    the datasets are timed last to first, DDXPlus and nearly all of the cost before the tabular sets, so
    that a job whose time runs out has timed what decides the estimate.
    """
    counted = hasattr(scorer, "forwarded")
    report = {}
    for name in reversed(cfg.datasets):
        dataset, patients, model = load_prepared(prepared, name, cfg)
        reader, w4 = build(scorer, dataset, cfg)
        deadline = clock() + 60.0 * minutes
        over = lambda: clock() > deadline or (stop is not None and stop())
        spent = {phase: {"seconds": 0.0, "states": 0, "requests": 0, "tokens": 0, "done": []} for phase, _ in PHASES}
        sharing = None
        for i in range(len(patients.ids)):
            scene = measure.Scene(dataset, patients, i, reader, w4, model, cfg, over)
            for phase, step in PHASES:
                began, calls, tokens = clock(), dict(scene.calls), scorer.forwarded if counted else 0
                try:
                    step(scene)
                    complete = True
                except measure.OutOfTime:
                    complete = False
                entry, seconds = spent[phase], clock() - began
                entry["seconds"] += seconds
                entry["states"] += scene.calls["states"] - calls["states"]
                entry["requests"] += scene.calls["requests"] - calls["requests"]
                entry["tokens"] += (scorer.forwarded if counted else 0) - tokens
                if not complete:
                    break
                entry["done"].append((seconds, scene.calls["states"] - calls["states"]))
            if sharing is None and scene.start in scene.states:
                sharing = prompt_sharing(scorer, dataset, cfg, scene.start, scene.states[scene.start])
            if over():
                break
        bound = {"measurement": dataset.horizon, "rollouts": 4 * (dataset.horizon - 1)}
        rate = {phase: entry["seconds"] / entry["states"] if entry["states"] else None for phase, entry in spent.items()}
        found = {"n_scored": len(patients.ids), "horizon": dataset.horizon, "prefix_sharing": sharing}     # the guard refuses "prompt" in a key
        for phase, entry in spent.items():
            done, per_state = entry["done"], rate[phase] if rate[phase] is not None else rate["measurement"]
            if done:
                hours, basis = float(np.mean([seconds for seconds, _ in done])) * len(patients.ids) / 3600.0, "completed_units"
            elif per_state is not None:
                hours, basis = per_state * bound[phase] * len(patients.ids) / 3600.0, "states_bound"
            else:
                hours, basis = None, "nothing_timed"
            found[phase] = {
                "units_completed": len(done), "states": entry["states"], "requests": entry["requests"], "seconds": entry["seconds"],
                "seconds_per_state": rate[phase], "states_per_unit": float(np.mean([states for _, states in done])) if done else None,
                "states_per_unit_bound": bound[phase],
                "tokens_per_second": entry["tokens"] / entry["seconds"] if counted and entry["seconds"] > 0 else None,
                "projected_gpu_hours": hours, "basis": basis}
        hours = [found[phase]["projected_gpu_hours"] for phase, _ in PHASES]
        found["projected_gpu_hours"] = sum(hours) if None not in hours else None
        found["rollout_share"] = hours[1] / sum(hours) if None not in hours and sum(hours) > 0 else None
        report[name] = found
    for key in ("measurement", "rollouts"):
        hours = [report[name][key]["projected_gpu_hours"] for name in cfg.datasets]
        report[f"projected_{key}_gpu_hours"] = float(sum(hours)) if None not in hours else None
    total = [report[name]["projected_gpu_hours"] for name in cfg.datasets]
    report["projected_gpu_hours"] = float(sum(total)) if None not in total else None
    return report


def load_records(folder, patients) -> list:
    """A reader's records of one dataset in the patients' order, or None unless every scored patient has one."""
    paths = [Path(folder) / f"{patient}.npz" for patient in patients.ids]
    if not all(path.exists() for path in paths) or not (Path(folder) / "content_free.npz").exists():
        return None
    out = []
    for path in paths:
        with np.load(path) as stored:
            out.append({key: stored[key] for key in stored.files})
    return out


def analyze(cfg: Config, prepared, records: dict, out) -> tuple:
    """cells.json and verdict.json under `out`, from each reader's records folder ({reader: folder}).

    A reader's dataset whose records are not all there is left out; the verdict counts its cells.
    """
    datasets, found, content_free = {}, {}, {}
    for name in cfg.datasets:
        dataset, patients, _ = load_prepared(prepared, name, cfg)
        datasets[name] = (dataset, patients)
        for reader, folder in records.items():
            loaded = load_records(Path(folder) / name, patients)
            if loaded is not None:
                found[reader, name] = loaded
                with np.load(Path(folder) / name / "content_free.npz") as stored:
                    content_free[reader, name] = stored["belief"]
    cells, verdict = analysis.run(cfg, datasets, found, content_free)
    write_json(Path(out) / "cells.json", {"cells": cells})
    write_json(Path(out) / "verdict.json", verdict)
    return cells, verdict


# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------
def _options(ctx, name: str, reader: bool = False):
    parser = argparse.ArgumentParser(prog=name)
    parser.add_argument("--config", choices=tuple(CONFIGS), default="card")
    if reader:
        parser.add_argument("--reader", required=True)
        parser.add_argument("--minutes", type=float, default=6.0)
    options = parser.parse_args(ctx.args)
    return options, CONFIGS[options.config]()


def _bound(ctx, role: str) -> Path:
    """An input the stage's manifest binds: what the pipeline hashed before the stage began."""
    from tiicee.pipeline.manifest import resolve
    return resolve(ctx.paths, ctx.manifest["bound"][role]["path"])


@register("e7_download")
def download_stage(ctx):
    found = download(ctx.out_dir)
    write_json(ctx.out_dir / "downloads.json", found)
    ctx.approve("E7/downloads.json", {"files": [{key: value for key, value in entry.items() if key != "url"} for entry in found]})
    ctx.progress(len(found), len(found), "file")


@register("e7_prepare")
def prepare_stage(ctx):
    _, cfg = _options(ctx, "e7_prepare")
    downloads = _bound(ctx, "downloads")
    recorded = {(entry["dataset"], entry["name"]): entry["sha256"] for entry in read_json(downloads / "downloads.json")}
    for name in cfg.datasets:                                   # every file prepare() reads, before anything is fitted on it
        for entry in data.SOURCES[name]:
            if sha256(downloads / name / entry["name"]) != recorded.get((name, entry["name"])):
                raise ValueError(f"{entry['name']} of {name} is not the file the download stage recorded")
    summary = prepare(cfg, downloads, ctx.out_dir)
    ctx.approve("E7/prepare.json", manifest.clean(summary))     # a test's name is exported only if it is a plain identifier
    ctx.progress(len(summary), len(summary), "dataset")


@register("e7_bench")
def bench_stage(ctx):
    options, cfg = _options(ctx, "e7_bench", reader=True)
    model = scorer(options.reader)
    report = {"reader": options.reader, "minutes": options.minutes,
              "datasets": bench(cfg, _bound(ctx, "prepared"), model, options.minutes, stop=lambda: ctx.stop)}
    report["model"] = manifest.clean(model.facts()) if hasattr(model, "facts") else {"model_id": model.model_id, "revision": model.revision}
    write_json(ctx.out_dir / "bench.json", report)
    ctx.approve(f"E7/bench_{options.reader}.json", report)
    ctx.progress(1, 1, "reader")


@register("e7_main")
def main_stage(ctx):
    options, cfg = _options(ctx, "e7_main", reader=True)
    prepared = _bound(ctx, "prepared")
    total = sum(cfg.scored(name, entry["n_scored"]) for name, entry in read_json(prepared / "prepare.json").items())
    model = scorer(options.reader)

    def mark(key, counts):
        ctx.mark_done(key, counts)
        ctx.progress(len(ctx.results()), total, "patient")

    if not collect(cfg, prepared, ctx.out_dir, model, ctx.is_done, mark, lambda: ctx.stop):
        ctx.save_checkpoint({"completed": len(ctx.results()), "total": total})
        raise StageInterrupted()
    counts = list(ctx.results().values())
    summary = {"reader": options.reader, "n_units": len(counts), "states": sum(c["states"] for c in counts),
               "requests": sum(c["requests"] for c in counts),
               "model": manifest.clean(model.facts()) if hasattr(model, "facts") else {"model_id": model.model_id, "revision": model.revision}}
    write_json(ctx.out_dir / "reader.json", summary)
    ctx.approve(f"E7/reader_{options.reader}.json", summary)


@register("e7_analysis")
def analysis_stage(ctx):
    _, cfg = _options(ctx, "e7_analysis")
    prepared = _bound(ctx, "prepared")
    records = {role[len("records_"):]: _bound(ctx, role) for role in ctx.manifest["bound"] if role.startswith("records_")}
    cells, verdict = analyze(cfg, prepared, records, ctx.out_dir)
    written = manifest.build(cfg, ["e7_analysis", *ctx.args], ctx.out_dir, prepared, records, ctx.paths.code,
                             {"stage_manifest": ctx.manifest["manifest_id"], "stage_code": manifest.clean(ctx.manifest["code"])})
    write_json(ctx.out_dir / "manifest.json", written)
    for name, value in (("cells", {"cells": cells}), ("verdict", verdict), ("manifest", manifest.clean(written))):
        ctx.approve(f"E7/{name}.json", value)
    ctx.progress(len(cells), verdict["n_expected_cells"], "cell")
