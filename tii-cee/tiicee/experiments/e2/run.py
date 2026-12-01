"""Command line of E2.

    python -m tiicee.experiments.e2.run paths    --out DIR
    python -m tiicee.experiments.e2.run collect  --out DIR --reader m4 [--scorer hf|fake] [--scoring tree|plain]
    python -m tiicee.experiments.e2.run analyze  --out DIR [--readers m1 m4 ...]
    python -m tiicee.experiments.e2.run rules    --out DIR
    python -m tiicee.experiments.e2.run manifest --out DIR [--phase NAME]
    python -m tiicee.experiments.e2.run graph    [--phase bench|main] [--bench FILE] [--drop KEY ...] [--write FILE]

On the cluster the pipeline's stages do the first three steps (stages.py). This command line is the
same code for a local run and for the last steps on results copied back: `rules` and `manifest`
need only DIR/analysis/<reader>.json, which is what the analysis stage approves for export as E2/<reader>.json.

DIR holds paths.json; readers/<key>/patients/, readers/<key>/checkpoint.json and readers/<key>/reader.json;
analysis/<key>.json; verdicts.json; manifest.json. Common option: --config card|tiny. `collect` may be
stopped and started again: a patient whose file exists is not scored again, and a start under another
model, mode, wording or set of paths than the one that wrote those files is refused. The tiny
configuration is for tests and never produces a result; it runs end to end on a fake Scorer:

    for reader in m1 m4 m4v; do python -m tiicee.experiments.e2.run collect --config tiny --out DIR --reader $reader --scorer fake; done
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from tiicee.experiments.e2 import collect, config, graph, manifest, paths, prompts, report
from tiicee.lm import panel
from tiicee.lm.fake import FakeScorer
from tiicee.pipeline.util import read_json, write_json


def fake_scorer(classes) -> FakeScorer:
    """A fake Scorer that also states a percentage per class, for the tiny configuration and for tests."""
    def respond(prompt):
        digest = hashlib.sha256(prompt.encode()).digest()
        return ", ".join(f"{name}: {1 + digest[i] % 60}%" for i, name in enumerate(classes))

    return FakeScorer(respond=respond)


def stored_paths(cfg, out: Path) -> dict:
    return paths.verified(json.loads((out / "paths.json").read_text()), cfg)


def collect_reader(cfg, out: Path, key: str, scorer_name: str, scoring: str) -> tuple:
    """Score one reader over every patient not yet on disk: (the record that names the run, what this call did).

    checkpoint.json is what a reader stage's checkpoint is: what every part of the run is held to, written
    before the first patient, and what the parts have done so far, written after every group. Its paths_sha256
    covers every patient's fingerprint, so a file found under it is that patient's.
    """
    record, twin = stored_paths(cfg, out), paths.context(cfg).twin("full")
    number, readout = config.reader(key)
    entry = panel.model(number)
    if scorer_name == "fake":
        scorer = fake_scorer(twin.model.classes)
    else:
        from tiicee.lm.hf import HFScorer

        scorer = HFScorer.load(entry.model_id, entry.revision, mode=scoring)
    directory = out / "readers" / key
    patients, checkpoint = directory / "patients", directory / "checkpoint.json"
    identity = {"reader": key, "model": scorer.model_id, "revision": scorer.revision, "readout": readout,
                "scoring": getattr(scorer, "mode", scorer_name), "units": cfg.n_patients, "paths_sha256": paths.digest(record),
                "wording_sha256": prompts.digest()}
    state = collect.continued(read_json(checkpoint), identity, any(patients.glob("p*.npz")))
    write_json(checkpoint, state)
    done = collect.run_reader(
        cfg, twin, record, scorer, readout, patients, done=lambda name: collect.patient_file(patients, int(name[:6])).exists(),
        progress=lambda count, total, part: write_json(checkpoint, {**state, **{name: state[name] + part[name] for name in collect.COUNTS}}))
    for name in collect.COUNTS:
        state[name] += done[name]
    write_json(checkpoint, state)
    found = {**identity, **{name: state[name] for name in collect.COUNTS},
             **collect.summary(cfg, twin.model, record, patients, cfg.n_patients, readout)}
    (directory / "reader.json").write_text(json.dumps(found, indent=1) + "\n")
    return found, done


def analyze(cfg, out: Path, readers=None) -> list:
    """Write analysis/<key>.json for the named readers, or for every reader that has been collected."""
    record = stored_paths(cfg, out)
    readers = readers or [key for key in cfg.readers if (out / "readers" / key / "reader.json").exists()]
    (out / "analysis").mkdir(exist_ok=True)
    for key in readers:
        found = report.analyze(cfg, record, out / "readers" / key)
        (out / "analysis" / f"{key}.json").write_text(json.dumps(found, indent=1, allow_nan=False) + "\n")
    return readers


def rules(cfg, out: Path) -> dict:
    """verdicts.json from every reader's record under analysis/."""
    reports = {path.stem: json.loads(path.read_text()) for path in sorted((out / "analysis").glob("*.json"))}
    found = report.verdicts(cfg, reports)
    (out / "verdicts.json").write_text(json.dumps(found, indent=1, allow_nan=False) + "\n")
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E2, the language-model reader panel on twin text")
    parser.add_argument("stage", choices=("paths", "collect", "analyze", "rules", "manifest", "graph"))
    parser.add_argument("--config", choices=("card", "tiny"), default="card")
    parser.add_argument("--out")
    parser.add_argument("--reader")
    parser.add_argument("--readers", nargs="*")
    parser.add_argument("--scorer", choices=("hf", "fake"), default="hf")
    parser.add_argument("--scoring", choices=("tree", "plain"), default="tree")
    parser.add_argument("--phase", default=None)
    parser.add_argument("--bench")
    parser.add_argument("--drop", nargs="*", default=[])
    parser.add_argument("--write")
    args = parser.parse_args(argv)
    cfg = config.card() if args.config == "card" else config.tiny()
    command = "python -m tiicee.experiments.e2.run " + " ".join(sys.argv[1:] if argv is None else argv)
    if args.stage == "graph":
        bench = json.loads(Path(args.bench).read_text()) if args.bench else None
        text = json.dumps(graph.build(cfg, bench, args.phase or "main", args.drop), indent=1) + "\n"
        if args.write:
            Path(args.write).write_text(text)
            print(f"  wrote {args.write}")
        else:
            print(text, end="")
        return 0
    if not args.out:
        parser.error("--out is required")
    out = Path(args.out)
    if args.stage == "paths":
        out.mkdir(parents=True, exist_ok=True)
        record = paths.build(cfg)
        (out / "paths.json").write_text(json.dumps(record) + "\n")
        print(f"  {cfg.n_patients} patients, {len(cfg.selectors)} selectors, horizon {cfg.horizon}; sha256 {paths.digest(record)}")
    elif args.stage == "collect":
        if not args.reader:
            parser.error("collect needs --reader")
        _, done = collect_reader(cfg, out, args.reader, args.scorer, args.scoring)
        print(f"  {args.reader}: {done['beliefs']} beliefs and {done['distributions']} outcome distributions scored in {done['seconds']:.0f} s")
    elif args.stage == "analyze":
        for key in analyze(cfg, out, args.readers):
            print(f"  wrote {out / 'analysis' / (key + '.json')}")
    elif args.stage == "rules":
        found = rules(cfg, out)
        for key, reader in found["readers"].items():
            print(f"  {key}: " + "; ".join(f"{world} " + ", ".join(f"{call} {verdict}" for call, verdict in calls.items())
                                           for world, calls in reader["regimes"].items()))
        print(f"  kill rule: {found['kill']['status']}, killed {found['kill']['killed']}, missing {found['kill']['missing']}")
    elif args.stage == "manifest":
        manifest.write(manifest.build(cfg, out, args.phase or "phase 2: full run", command), out / "manifest.json")
        print(f"  wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
