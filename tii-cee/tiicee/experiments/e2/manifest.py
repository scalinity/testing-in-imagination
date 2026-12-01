"""The manifest of an E2 result directory: what was run, on what, from which code, under which card and authorization.

In E1's style (tiicee.experiments.e1.manifest), with what E2 adds: the panel at its pinned
revisions, the digest of the prompts, the layers E1 chose and the file that records them, and each
reader's identity as its run wrote it.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from tiicee.experiments.e1.manifest import now, sha256
from tiicee.experiments.e2 import prompts
from tiicee.experiments.e2.config import Config
from tiicee.lm import panel
from tiicee.twin import source

PACKAGE = Path(__file__).resolve().parents[3]           # tii-cee/
REPOSITORY = PACKAGE.parent
STUDY = REPOSITORY / "reports" / "research-advancement"
CARD = STUDY / "EXPERIMENT_CARDS" / "E2.md"
AUTHORIZATION = [STUDY / name for name in ("AUTHORIZATION.md", "AUTHORIZATION_ADDENDUM_1.md")]
E1_VERDICTS = PACKAGE / "results" / "E1" / "verdicts.json"
BOUND = ("tiicee/experiments/e2", "tiicee/experiments/e1", "tiicee/lm", "tiicee/twin", "tiicee/cee", "tiicee/stats",
         "tiicee/interfaces.py", "tiicee/regime_extension.py", "tiicee/regime_check.py", "vendor/synthetic_df467ea")

SEEDS_BY_PURPOSE = {
    "generation": "patients: stream(seed, generation, <split>, case index), cases 0..n_patients-1",
    "behavior": "the random selector's orders, one per patient (amendment A2): stream(seed, behavior, <split>, number of tests, 1)",
    "montecarlo": "W4's K draws: stream(seed, montecarlo, <split>, selector, step); bootstrap of every interval: "
                  "stream(analysis_seed, montecarlo, <split>, CRC-32 of the interval's name)",
    "fitting": "not used: nothing is fitted in E2",
    "corruption": "not used",
}


def _git(*args):
    """A read-only git query; --no-optional-locks keeps even `status` from touching the index."""
    try:
        done = subprocess.run(["git", "--no-optional-locks", "-C", str(REPOSITORY), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def bound_files() -> dict:
    """SHA-256 of every source file a run executes or reads, by path relative to tii-cee/."""
    files = {}
    for entry in BOUND:
        root = PACKAGE / entry
        found = [root] if root.is_file() else sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json", "") and "__pycache__" not in p.parts)
        for path in found:
            files[path.relative_to(PACKAGE).as_posix()] = sha256(path)
    return files


def code_identity() -> dict:
    """The commit, and whether the bound paths differ from it (read-only git; None where git cannot say)."""
    paths = [f"tii-cee/{entry}" for entry in BOUND]
    status = _git("status", "--porcelain", "--", *paths)
    return {"commit": _git("rev-parse", "HEAD"), "bound_paths_commit": _git("log", "-1", "--format=%H", "--", *paths),
            "bound_paths_clean": status == "" if status is not None else None, "uncommitted": status.splitlines() if status else []}


def build(cfg: Config, out: Path, phase: str, command: str) -> dict:
    out = Path(out)
    files = {path.relative_to(out).as_posix(): sha256(path) for path in sorted(out.rglob("*.json")) if path.name != "manifest.json"}
    readers = {path.parent.name: json.loads(path.read_text()) for path in sorted(out.glob("readers/*/reader.json"))}
    verdicts = json.loads(E1_VERDICTS.read_text())
    return {
        "study_id": "TII-CEE-1",
        "experiment_id": "E2",
        "phase": phase,
        "kind": "new intervention, measurement; evaluation provenance: exact (twin) for the references, readers zero-shot; GPU, no patient data",
        "written_at": now(),
        "command": command,
        "config": cfg.as_dict(),
        "seeds_by_purpose": {"seed": cfg.seed, "analysis_seed": cfg.analysis_seed, **SEEDS_BY_PURPOSE},
        "snapshot": {"digest": source.snapshot_digest(), "commit": source.SNAPSHOT_COMMIT, "author": source.SNAPSHOT_AUTHOR},
        "code": code_identity(),
        "bound_files": bound_files(),
        "card": {"path": CARD.relative_to(REPOSITORY).as_posix(), "sha256": sha256(CARD), "amendments": ["A1", "A2"]},
        "authorization": {path.name: sha256(path) for path in AUTHORIZATION},
        "layers_from_e1": {"path": E1_VERDICTS.relative_to(REPOSITORY).as_posix(), "sha256": sha256(E1_VERDICTS),
                           "track": verdicts["track_selection"]["verdict"], "scale_variant": verdicts["variant_selection"]["verdict"]},
        "panel": [{"number": m.number, "model": m.model_id, "revision": m.revision} for m in panel.PANEL],
        "prompts_sha256": prompts.digest(),
        "readers": readers,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "files": files,
        "notes": [
            "Every exact reference (W0's predictive, the exact budget, R0, the true joint) is recomputed by the analysis from the twin.",
            "Reader outputs (readers/<key>/patients) are per-patient arrays of beliefs and outcome distributions; they hold no patient data.",
            "Replayed utilities (the regret section) are realized on the patients, so Monte Carlo over patients; everything else is exact "
            "at each decision point.",
            "A regime map drawn from these results states the coordinate's limit: it cannot see a distortion that depends on the history, "
            "and for one that depends on the result it follows the outcome frequencies (RESEARCH_LEDGER.md, D-REGIME extension).",
        ],
    }


def write(manifest: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")
