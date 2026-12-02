"""Command line of E7.

    python -m tiicee.experiments.e7.run synthetic --data DIR
    python -m tiicee.experiments.e7.run download  --data DIR
    python -m tiicee.experiments.e7.run prepare   --data DIR --work DIR
    python -m tiicee.experiments.e7.run bench     --work DIR --reader R [--minutes M]
    python -m tiicee.experiments.e7.run measure   --work DIR --reader R
    python -m tiicee.experiments.e7.run analyze   --work DIR --out DIR
    python -m tiicee.experiments.e7.run manifest  --work DIR --out DIR

Order of a run: download (or synthetic), prepare, measure once per reader, analyze, manifest. Common
option: --config card|tiny. On HiPerGator the same steps run as pipeline stages (stages.py); this
command line is for the tiny configuration and for looking at one step by hand.

`synthetic` writes invented files in the official formats, which is what --config tiny runs on.
`download` needs the network. A reader R is a panel name (m1, m2, m4, m6, m8, m9: a GPU and
tiicee.lm's models) or a name starting with "fake" (tiicee.lm's FakeScorer). `measure` skips a
patient whose file exists, so it can be stopped and started again.

    DIR/prepared/<dataset>/   spec.json, patients.json, empirical.npz
    DIR/records/<reader>/     one folder per dataset, one file per patient; reader.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tiicee.experiments.e7 import manifest, stages, synthetic


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E7, the public complete-record datasets")
    parser.add_argument("step", choices=("synthetic", "download", "prepare", "bench", "measure", "analyze", "manifest"))
    parser.add_argument("--config", choices=tuple(stages.CONFIGS), default="card")
    parser.add_argument("--data")
    parser.add_argument("--work")
    parser.add_argument("--out")
    parser.add_argument("--reader")
    parser.add_argument("--minutes", type=float, default=6.0)
    args = parser.parse_args(argv)
    cfg = stages.CONFIGS[args.config]()
    need = {"synthetic": ("data",), "download": ("data",), "prepare": ("data", "work"), "bench": ("work", "reader"),
            "measure": ("work", "reader"), "analyze": ("work", "out"), "manifest": ("work", "out")}[args.step]
    missing = [name for name in need if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.step} needs " + ", ".join("--" + name for name in missing))
    work = Path(args.work) if args.work else None
    command = ["python", "-m", "tiicee.experiments.e7.run", *(sys.argv[1:] if argv is None else argv)]

    if args.step == "synthetic":
        print(f"  wrote invented files under {synthetic.write(args.data)}")
    elif args.step == "download":
        found = stages.download(args.data)
        stages.write_json(Path(args.data) / "downloads.json", found)
        for entry in found:
            print(f"  {entry['dataset']}/{entry['name']}: {entry['bytes']} bytes, SHA-256 {entry['sha256']}")
    elif args.step == "prepare":
        for name, entry in stages.prepare(cfg, args.data, work / "prepared").items():
            print(f"  {name}: {entry['n_fit']} fitted on, {entry['n_scored']} prepared, {cfg.scored(name, entry['n_scored'])} scored, {entry['n_tests']} tests, "
                  f"{entry['drawn_tests']} of them drawn, {entry['options_max']} options at most")
    elif args.step == "bench":
        report = stages.bench(cfg, work / "prepared", stages.scorer(args.reader), args.minutes)
        stages.write_json(work / "bench" / f"{args.reader}.json", report)
        print(json.dumps(report, indent=1))
    elif args.step == "measure":
        folder, model = work / "records" / args.reader, stages.scorer(args.reader)
        stages.collect(cfg, work / "prepared", folder, model, mark=lambda key, counts: print(f"  {key}: {counts['states']} states", flush=True))
        stages.write_json(folder / "reader.json", {"reader": args.reader, "model": manifest.clean(model.facts()) if hasattr(model, "facts")
                                                   else {"model_id": model.model_id, "revision": model.revision}})
    else:
        records = {folder.name: folder for folder in sorted((work / "records").iterdir()) if folder.is_dir()}
        if args.step == "analyze":
            cells, verdict = stages.analyze(cfg, work / "prepared", records, args.out)
            print(f"  {verdict['n_cells']} of {verdict['n_expected_cells']} cells; rank correlation {verdict['rank_correlation']}; "
                  f"sign agreement {verdict['sign']}; verdict: {verdict['verdict']}")
        else:
            stages.write_json(Path(args.out) / "manifest.json", manifest.build(cfg, command, args.out, work / "prepared", records))
            print(f"  wrote {Path(args.out) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
