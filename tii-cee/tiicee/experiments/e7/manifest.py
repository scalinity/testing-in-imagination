"""The manifest of an E7 analysis: what was run, on which files, from which code, under which card and authorization.

It follows E1's manifest. E7 runs on HiPerGator, so the manifest reaches the repository through the
export guard, which passes names, numbers and digests only: build() gives the whole manifest, kept
in the analysis stage's own folder, and clean() gives the copy that is exported. The prose behind
the unit costs, the paper's sentence and what its code repository was found to hold, is in the whole
manifest and in data.COST_CITATION; the exported copy keeps the paper, the section, the repository,
the commit that was read and the fact that it was checked.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from tiicee.experiments.e7 import data
from tiicee.experiments.e7.config import Config
from tiicee.pipeline import export_guard

REPOSITORY = Path(__file__).resolve().parents[4]
STUDY = "reports/research-advancement"
CARD = STUDY + "/EXPERIMENT_CARDS/E7.md"
AUTHORIZATION = (STUDY + "/AUTHORIZATION.md", STUDY + "/AUTHORIZATION_ADDENDUM_1.md")
BOUND = ("tiicee/experiments/e7", "tiicee/lm", "tiicee/cee", "tiicee/stats", "tiicee/interfaces.py")   # under tii-cee/
_DROPPED = object()


def clean(value):
    """The part of a value the export guard accepts: an entry whose key or text it would refuse is left out."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            try:
                export_guard.check_aggregate({key: 0})
            except export_guard.Refused:
                continue
            item = clean(item)
            if item is not _DROPPED:
                out[key] = item
        return out
    if isinstance(value, (list, tuple)):
        return [item for item in map(clean, value) if item is not _DROPPED]
    if isinstance(value, str):
        return value if export_guard.NAME.match(value) else _DROPPED
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256(path):
    """A file's SHA-256, or None if it is not there."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def now() -> str:
    """The current time in US Eastern, ISO 8601."""
    return datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def _git(code: Path, *args):
    try:
        done = subprocess.run(["git", "-C", str(code), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def bound_files(code: Path) -> list:
    """SHA-256 of every source file an E7 run executes, by path under tii-cee/."""
    package, files = Path(code) / "tii-cee", []
    for entry in BOUND:
        root = package / entry
        paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".md"))
        files += [{"file": path.relative_to(package).as_posix(), "sha256": sha256(path)} for path in paths]
    return files


def build(cfg: Config, command: list, out, prepared, records: dict, code=REPOSITORY, extra: dict = None) -> dict:
    """The whole manifest of the analysis whose cells.json and verdict.json are under `out`; clean() of it is exported."""
    code, out = Path(code), Path(out)
    status = _git(code, "status", "--porcelain", "--", *[f"tii-cee/{entry}" for entry in BOUND])
    readers = {}
    for reader, folder in sorted(records.items()):
        path = Path(folder) / "reader.json"
        readers[reader] = json.loads(path.read_text()) if path.exists() else None
    summary = json.loads((Path(prepared) / "prepare.json").read_text())
    written = {
        "study_id": "TII-CEE-1", "experiment_id": "E7", "kind": "new_intervention_measurement", "amendments": ["A1", "A2", "A3", "A4"],
        "written_at": now(), "command": [str(part) for part in command], "config": cfg.as_dict(),
        "seeds": {"seed": cfg.seed, "analysis_seed": cfg.analysis_seed},
        "decisions": {"track": "stateful", "scale_layer": "skipped_g2c_not_met", "cost_source": data.COST_SOURCE,
                      "cell": "reader_pairing_dataset", "folds": cfg.folds},
        "costs": {"source": data.COST_SOURCE, "normalized": "sum_to_one_per_dataset", **data.COST_CITATION},
        "code": {"commit": _git(code, "rev-parse", "HEAD"), "bound_paths_clean": None if status is None else status == ""},
        "bound_files": bound_files(code),
        "card": {"file": CARD, "sha256": sha256(code / CARD)},
        "authorization": [{"file": name, "sha256": sha256(code / name)} for name in AUTHORIZATION],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": re.sub(r"\s+", "_", platform.platform())},
        # data is prepare()'s own summary, whose n_scored counts the patients prepared; n_scored here is how many
        # of them this configuration scores (amendment A4)
        "data": summary,
        "n_scored": {name: cfg.scored(name, entry["n_scored"]) for name, entry in summary.items()},
        "readers": readers,
        "outputs": [{"file": name, "sha256": sha256(out / name), "bytes": (out / name).stat().st_size}
                    for name in ("cells.json", "verdict.json") if (out / name).exists()],
    }
    written.update(extra or {})
    return written
