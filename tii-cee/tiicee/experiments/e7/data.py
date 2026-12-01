"""E7's three public datasets: the official file formats, the splits, and records as tests and outcomes.

Sources (DATA_USE_CHECK.md section 5; each is CC BY 4.0 and is used with attribution):

    ckd       Chronic Kidney Disease, UCI 336 (Rubini, Soundarapandian, Eswaran, 2015; DOI 10.24432/C5G020).
              Read from the CSV that UCI serves for the dataset (static/public/336/data.csv, the file its own
              Python client reads) or from the donated ARFF file inside Chronic_Kidney_Disease.rar
    hcv       HCV data, UCI 571 (Lichtinghagen, Klawonn, Hoffmann, 2020; DOI 10.24432/C5D612): hcvdat0.csv,
              alone or inside the dataset's zip
    ddxplus   DDXPlus, figshare 20043374 version 15 (Fansi Tchango, Goel, Wen, Martel, Ghosn, 2022; the
              original release, with French names): release_evidences.json, release_conditions.json and
              one zipped CSV of patients per split. English text comes from the release's own
              question_en, value_meaning.en and cond-name-eng entries. The patient files name a
              pathology in English (cond-name-eng); a class is labelled by its condition_name

A loader returns a Table: the records of one official file as the file states them. A value is a
float (numeric), a string (categorical), a tuple of strings (a multi-choice answer) or None (missing
from the record). A loader refuses a file whose columns are not the documented ones; it never guesses.

Encoding (the card, "Tests"), fitted on the training records only:
- every feature (tabular) or evidence question (DDXPlus) is one test. DDXPlus's age and sex are not
  evidence questions: they are context, known from the start and encoded the same way
- a numeric value falls into one of at most five quantile bins: a bin holds the values above one
  edge up to and including the next, and an edge that would leave a bin without a training record is
  dropped, so a value most records share (the 0 of a scale few report) keeps a bin of its own; a
  category keeps its name; a multi-choice answer is the set of its values, written "a|b" in sorted
  order, with the release's default value standing for the empty set; a missing value is UNAVAILABLE
- a test's option list (Feature.outcomes) is every outcome the training records show, in a fixed order
- costs are unit costs, normalized so that a dataset's tests sum to one (the twin's convention):
  ACTMED's paper publishes no per-feature cost ("we use uniform costs across tasks"), and its code
  has none (amendment A3; COST_CITATION)

Patients are the unit. A tabular set is split 70/30 by class; DDXPlus keeps its official splits and
draws its scored patients, and the patients the empirical model is fitted on, without replacement.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import zipfile
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from tiicee.experiments.e7.config import DATASETS, Config, stream
from tiicee.interfaces import UNAVAILABLE

UCI = "https://archive.ics.uci.edu/static/public/"
FIGSHARE = "https://ndownloader.figshare.com/files/"
SOURCES = {     # the official files E7 reads; md5 and size as the figshare record of version 15 gives them
    "ckd": [{"name": "data.csv", "url": UCI + "336/data.csv"}],
    "hcv": [{"name": "hcv+data.zip", "url": UCI + "571/hcv+data.zip"}],
    "ddxplus": [
        {"name": "release_evidences.json", "url": FIGSHARE + "40495562", "md5": "7a179f8885b2c54677d934b35eaa9ba5", "size": 198524},
        {"name": "release_conditions.json", "url": FIGSHARE + "62657140", "md5": "8bfa78b9bd3e1f8fba359fd663b0f637", "size": 26793},
        {"name": "release_train_patients.zip", "url": FIGSHARE + "40495568", "md5": "f75a78420ccb061951daa4db2d62139b", "size": 140923730},
        {"name": "release_test_patients.zip", "url": FIGSHARE + "40495565", "md5": "6fd53d331cf19ed4439bf4f46b92ee94", "size": 18986243},
    ],
}
COST_SOURCE = "unit"        # the card's amendment A3: neither ACTMED's paper nor its code publishes a per-feature cost
COST_CITATION = {           # ACTMED's own statement, and what the study lead found in its code repository at the commit read
    "paper": "arXiv:2510.18988", "section": "4.2",
    "quote": "Although our framework can accommodate arbitrary test cost functions, we use uniform costs across tasks to "
             "maintain consistency, as defining task-specific costs would require expert clinical input.",
    "code_repository": "https://github.com/Sr933/actmed", "code_repository_checked": True,
    "code_repository_commit": "e16a7b59b1fd17f1615f3f51343eeb209cf45fc8",
    "code_repository_finding": "No per-feature cost anywhere in lib/ or src/: tests are chosen by np.argmax over KL divergences "
                               "(lib/bed.py:96), with no cost term.",
}
MISSING = ("", "?", "NA", "NaN", "nan")
SEPARATOR = "|"             # between the values of a multi-choice answer

CKD_LABELS = {      # UCI 336, "Additional Variable Information", in the page's order
    "age": "Age (years)", "bp": "Blood pressure (mm/Hg)", "sg": "Specific gravity", "al": "Albumin", "su": "Sugar",
    "rbc": "Red blood cells", "pc": "Pus cell", "pcc": "Pus cell clumps", "ba": "Bacteria",
    "bgr": "Blood glucose random (mgs/dl)", "bu": "Blood urea (mgs/dl)", "sc": "Serum creatinine (mgs/dl)",
    "sod": "Sodium (mEq/L)", "pot": "Potassium (mEq/L)", "hemo": "Hemoglobin (gms)", "pcv": "Packed cell volume",
    "wc": "White blood cell count (cells/cumm)", "rc": "Red blood cell count (millions/cmm)", "htn": "Hypertension",
    "dm": "Diabetes mellitus", "cad": "Coronary artery disease", "appet": "Appetite", "pe": "Pedal edema", "ane": "Anemia",
}
CKD_NUMERIC = ("age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc")
CKD_ALIASES = {"wbcc": "wc", "rbcc": "rc"}      # the ARFF file's names for two columns
CKD_CLASSES = {"ckd": "chronic kidney disease", "notckd": "no chronic kidney disease"}

HCV_LABELS = {      # UCI 571 gives the laboratory attributes by abbreviation only; no unit is stated there
    "Age": "Age (years)", "Sex": "Sex", "ALB": "ALB (albumin)", "ALP": "ALP (alkaline phosphatase)",
    "ALT": "ALT (alanine aminotransferase)", "AST": "AST (aspartate aminotransferase)", "BIL": "BIL (bilirubin)",
    "CHE": "CHE (cholinesterase)", "CHOL": "CHOL (cholesterol)", "CREA": "CREA (creatinine)",
    "GGT": "GGT (gamma-glutamyl transferase)", "PROT": "PROT (total protein)",
}
HCV_CLASSES = ("0=Blood Donor", "0s=suspect Blood Donor", "1=Hepatitis", "2=Fibrosis", "3=Cirrhosis")
SEX = {"m": "male", "f": "female", "M": "male", "F": "female"}


@dataclass(frozen=True)
class Table:
    """The records of one official file, before any encoding."""

    name: str
    features: tuple     # names, context first
    kinds: tuple        # "numeric", "categorical" or "set", one per feature
    context: tuple      # names of the features known from the start
    classes: tuple      # every class the source names, in a fixed order
    ids: tuple          # each record's position in its official file
    labels: tuple       # each record's class, as the file names it
    values: tuple       # one tuple of values per record
    text: dict          # {"features": {name: label}, "values": {name: {value: text}}, "classes": {class: name}}
    defaults: dict      # set features: the value that stands for "none of them"

    def take(self, rows) -> "Table":
        rows = [int(r) for r in rows]
        return replace(self, ids=tuple(self.ids[r] for r in rows), labels=tuple(self.labels[r] for r in rows),
                       values=tuple(self.values[r] for r in rows))


# ---------------------------------------------------------------------------------------------
# Official file formats
# ---------------------------------------------------------------------------------------------
def _csv(text: str):
    """(header, records) of a CSV file; a record whose field count differs from the header's is refused."""
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    for number, row in enumerate(rows[1:], 2):
        if len(row) != len(rows[0]):
            raise ValueError(f"record {number} has {len(row)} fields, the header has {len(rows[0])}")
    return rows[0], rows[1:]


def _arff(text: str):
    """(attribute names, records) of an ARFF file. Trailing empty fields are dropped; nothing else is repaired."""
    names, rows, in_data = [], [], False
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            if line.lower().startswith("@attribute"):
                names.append(line.split(None, 2)[1].strip("'\""))
            in_data = line.lower().startswith("@data")
            continue
        fields = [field.strip() for field in line.split(",")]
        while len(fields) > len(names) and fields[-1] == "":
            fields.pop()
        if len(fields) != len(names):
            raise ValueError(f"line {number} has {len(fields)} fields, the file declares {len(names)} attributes")
        rows.append(fields)
    return names, rows


def _value(field: str, numeric: bool):
    field = field.strip()
    if field in MISSING:
        return None
    if numeric:
        return float(field)
    try:                            # a category written as a number: one spelling, whatever the file's
        return "%g" % float(field)
    except ValueError:
        return field


def _table(name, features, kinds, classes, labels, values, text, context=(), defaults=None, ids=None) -> Table:
    return Table(name, tuple(features), tuple(kinds), tuple(context), tuple(classes),
                 tuple(range(len(labels))) if ids is None else tuple(ids), tuple(labels), tuple(values), text, defaults or {})


def load_ckd(path) -> Table:
    """Chronic Kidney Disease from UCI's CSV or from the donated ARFF file: 24 features and the class."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    header, rows = _arff(text) if "@data" in text.lower() else _csv(text)
    names = [CKD_ALIASES.get(name.strip().lower(), name.strip().lower()) for name in header]
    if sorted(names) != sorted([*CKD_LABELS, "class"]):
        raise ValueError(f"not the columns of UCI 336: {names}")
    at = {name: names.index(name) for name in names}
    labels = [row[at["class"]].strip() for row in rows]
    if not set(labels) <= set(CKD_CLASSES):
        raise ValueError(f"not the classes of UCI 336: {sorted(set(labels))}")
    values = [tuple(_value(row[at[name]], name in CKD_NUMERIC) for name in CKD_LABELS) for row in rows]
    kinds = ["numeric" if name in CKD_NUMERIC else "categorical" for name in CKD_LABELS]
    text = {"features": CKD_LABELS, "values": {"pcc": {"notpresent": "not present"}, "ba": {"notpresent": "not present"}},
            "classes": CKD_CLASSES}
    return _table("ckd", CKD_LABELS, kinds, sorted(CKD_CLASSES), labels, values, text)


def _member(archive: zipfile.ZipFile, suffix: str = "") -> str:
    """The one file of an archive, or the one ending in `suffix`."""
    names = [n for n in archive.namelist() if not n.endswith("/") and not n.startswith("__MACOSX") and n.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"expected one file ending in {suffix!r} in the archive, found {names}")
    return names[0]


def load_hcv(path) -> Table:
    """HCV data from hcvdat0.csv, alone or inside UCI's zip: an unnamed record number, Category, and 12 features."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            text = archive.read(_member(archive, ".csv")).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    header, rows = _csv(text)
    if sorted(header[1:]) != sorted([*HCV_LABELS, "Category"]):
        raise ValueError(f"not the columns of UCI 571: {header}")
    at = {name: header.index(name) for name in header[1:]}
    labels = [row[at["Category"]].strip() for row in rows]
    if not set(labels) <= set(HCV_CLASSES):
        raise ValueError(f"not the classes of UCI 571: {sorted(set(labels))}")
    values = [tuple(_value(row[at[name]], name != "Sex") for name in HCV_LABELS) for row in rows]
    kinds = ["categorical" if name == "Sex" else "numeric" for name in HCV_LABELS]
    text = {"features": HCV_LABELS, "values": {"Sex": SEX},
            "classes": {label: label.split("=", 1)[1].lower() for label in HCV_CLASSES}}
    return _table("hcv", HCV_LABELS, kinds, HCV_CLASSES, labels, values, text)


def _named(loaded, key: str) -> dict:
    """A release file's entries by name, whether the file is an object keyed by name or a list."""
    entries = loaded.values() if isinstance(loaded, dict) else loaded
    return {entry[key]: entry for entry in entries}


def _is_number(value) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def load_ddxplus(folder, split: str, n: int, rng: np.random.Generator) -> Table:
    """n patients of one official split, drawn without replacement (the whole split when it has no more).

    Binary evidence becomes yes or no; categorical evidence its value, or a number when every possible
    value is one; multi-choice evidence the tuple of its values. Evidence absent from a patient's list
    has the release's default value. Age and sex are context. A patient's pathology is labelled by
    its condition_name, whichever of the condition's two names the patient file gives.
    """
    folder = Path(folder)
    evidences = _named(json.loads((folder / "release_evidences.json").read_text(encoding="utf-8")), "name")
    conditions = _named(json.loads((folder / "release_conditions.json").read_text(encoding="utf-8")), "condition_name")
    english = {}                            # English name -> the conditions that carry it
    for name, entry in conditions.items():
        english.setdefault(entry["cond-name-eng"], set()).add(name)

    def condition(found: str) -> str:
        """The condition_name of the pathology a patient file names. The files give cond-name-eng, which for a few
        conditions is also their condition_name. A name that is no condition's, or that two conditions answer to, is refused."""
        named = ({found} & conditions.keys()) | english.get(found, set())
        if len(named) != 1:
            raise ValueError("a patient's pathology is not in release_conditions.json" if not named
                             else "a patient's pathology names two conditions of release_conditions.json")
        return next(iter(named))

    features, kinds, defaults = ["AGE", "SEX"], ["numeric", "categorical"], {}
    text = {"features": {"AGE": "Age (years)", "SEX": "Sex"}, "values": {"SEX": SEX},
            "classes": {name: entry["cond-name-eng"] for name, entry in conditions.items()}}
    for name, entry in evidences.items():
        kind = {"B": "categorical", "M": "set"}.get(entry["data_type"])
        if kind is None:                    # no listed value is no sign of a number
            kind = "numeric" if entry["possible-values"] and all(_is_number(v) for v in entry["possible-values"]) else "categorical"
        features.append(name)
        kinds.append(kind)
        defaults[name] = "no" if entry["data_type"] == "B" else str(entry["default_value"])
        text["features"][name] = entry["question_en"]
        text["values"][name] = {str(value): meaning["en"] for value, meaning in entry.get("value_meaning", {}).items()}
        if any(SEPARATOR in str(value) for value in entry.get("possible-values", [])):
            raise ValueError(f"evidence {name} has a value containing {SEPARATOR!r}")

    def record(row: dict) -> tuple:
        given = {}
        for item in ast.literal_eval(row["EVIDENCES"]):
            name, _, value = item.partition("_@_")
            if name not in evidences:
                raise ValueError(f"a patient lists evidence {name!r}, which release_evidences.json does not describe")
            given.setdefault(name, []).append(value if value else "yes")
        out = [float(row["AGE"]), row["SEX"].strip()]
        for name, kind in zip(features[2:], kinds[2:]):
            found = given.get(name, [defaults[name]])
            if kind != "set" and len(found) != 1:
                raise ValueError(f"a patient gives {len(found)} values for evidence {name!r}, which takes one")
            out.append(tuple(sorted(found)) if kind == "set" else float(found[0]) if kind == "numeric" else found[0])
        return tuple(out)

    with zipfile.ZipFile(folder / f"release_{split}_patients.zip") as archive:
        member = _member(archive)
        with archive.open(member) as handle:
            total = sum(1 for _ in csv.reader(io.TextIOWrapper(handle, encoding="utf-8", newline=""))) - 1
        keep = set(range(total)) if n >= total else set(rng.choice(total, size=n, replace=False).tolist())
        ids, labels, values = [], [], []
        with archive.open(member) as handle:
            for position, row in enumerate(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8", newline=""))):
                if position in keep:
                    ids.append(position)
                    labels.append(condition(row["PATHOLOGY"]))
                    values.append(record(row))
    return _table("ddxplus", features, kinds, sorted(conditions), labels, values, text, ("AGE", "SEX"), defaults, ids)


def split(table: Table, cfg: Config) -> tuple:
    """(fitting records, scored records) of a tabular set: 70/30 within each class, by the split stream."""
    rng = stream(cfg.seed, "split", DATASETS.index(table.name))
    fit, held = [], []
    for label in table.classes:
        rows = rng.permutation([i for i, found in enumerate(table.labels) if found == label])
        cut = int(np.floor(cfg.train_fraction * len(rows) + 0.5))
        cut = min(max(cut, 1), len(rows) - 1) if len(rows) > 1 else len(rows)
        fit += rows[:cut].tolist()
        held += rows[cut:].tolist()
    return table.take(sorted(fit)), table.take(sorted(held))


def load(name: str, folder, cfg: Config) -> tuple:
    """(fitting records, scored records) of one dataset, from the files of SOURCES under `folder`."""
    folder, index = Path(folder), DATASETS.index(name)
    if name == "ddxplus":
        return (load_ddxplus(folder, "train", cfg.n_fit[name], stream(cfg.seed, "split", index, 0)),
                load_ddxplus(folder, "test", cfg.n_eval[name], stream(cfg.seed, "split", index, 1)))
    return split(load_ckd(folder / "data.csv") if name == "ckd" else load_hcv(folder / "hcv+data.zip"), cfg)


# ---------------------------------------------------------------------------------------------
# Records as tests and outcomes
# ---------------------------------------------------------------------------------------------
def _plain(number: float) -> str:
    return "%g" % number


@dataclass(frozen=True)
class Feature:
    """One test, or one context feature, with the encoding fitted on the training records."""

    name: str
    kind: str           # "numeric", "categorical" or "set"
    label: str          # how a reader is told what was measured or asked
    edges: tuple        # numeric: the quantile edges kept; bin k holds edges[k - 1] < value <= edges[k]
    outcomes: tuple     # the option list: every outcome the training records show, in a fixed order
    members: tuple      # set: the values, other than the default, that the training records show
    default: str        # set: the value that stands for "none of them"
    values: dict        # value -> its text, where the source gives one

    def token(self, value) -> str:
        """The outcome a recorded value is."""
        if value is None:
            return UNAVAILABLE
        if self.kind == "numeric":
            return "bin%d" % int(np.searchsorted(self.edges, value, side="left"))
        if self.kind == "set":
            return SEPARATOR.join(sorted(set(value) - {self.default})) or self.default
        return str(value)

    def text(self, token: str) -> str:
        """An outcome as a reader sees it."""
        if token == UNAVAILABLE:
            return "not available"
        if self.kind == "numeric":
            k = int(token[3:])
            if not self.edges:
                return "recorded"
            if k == 0:
                return _plain(self.edges[0]) + " or below"
            if k == len(self.edges):
                return "above " + _plain(self.edges[-1])
            return "above %s to %s" % (_plain(self.edges[k - 1]), _plain(self.edges[k]))
        if self.kind == "set":
            return ", ".join(self.values.get(v) or v for v in token.split(SEPARATOR))
        return self.values.get(token) or token              # the value itself where the source gives no text for it


@dataclass(frozen=True)
class Dataset:
    """One dataset as E7 runs it: classes, context features, tests, costs and the horizon."""

    name: str
    classes: tuple          # class names as a reader sees them, in class-index order
    class_labels: tuple     # the same classes as the source names them
    context: tuple          # Features known from the start
    tests: tuple            # Features that are tests
    cost: tuple             # normalized cost of each test
    horizon: int

    @cached_property
    def by_name(self) -> dict:
        return {feature.name: feature for feature in self.context + self.tests}

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Dataset":
        features = {key: tuple(Feature(**{**f, "edges": tuple(f["edges"]), "outcomes": tuple(f["outcomes"]),
                                          "members": tuple(f["members"])}) for f in d[key]) for key in ("context", "tests")}
        return Dataset(d["name"], tuple(d["classes"]), tuple(d["class_labels"]), features["context"], features["tests"],
                       tuple(d["cost"]), int(d["horizon"]))


@dataclass(frozen=True)
class Patients:
    """Encoded records. orders and folds are set for scored patients only."""

    ids: tuple
    y: tuple            # class index
    context: tuple      # per patient, one outcome per context feature
    tokens: tuple       # per patient, one outcome per test
    orders: tuple = ()  # per patient, a permutation of the test indices
    folds: tuple = ()

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Patients":
        return Patients(*(tuple(tuple(row) if isinstance(row, list) else row for row in d[key])
                          for key in ("ids", "y", "context", "tokens", "orders", "folds")))


def fit_encoding(table: Table, cfg: Config) -> Dataset:
    """The encoding of one dataset, from its training records."""
    features = []
    for j, (name, kind) in enumerate(zip(table.features, table.kinds)):
        column = [row[j] for row in table.values]
        known = [v for v in column if v is not None]
        edges = ()
        if kind == "numeric" and known:
            values, kept, below = np.sort(known), [], 0
            for edge in np.unique(np.quantile(values, np.arange(1, cfg.n_bins) / cfg.n_bins)):
                count = int(np.searchsorted(values, edge, side="right"))        # training records at or below the edge
                if below < count < len(values):                                 # records in the bin it closes, and records above it
                    kept, below = kept + [float(edge)], count
            if not kept and values[0] < values[-1]:                             # nearly every record at the largest value
                kept = [float(values[values < values[-1]][-1])]
            edges = tuple(kept)
        default = table.defaults.get(name, "")
        draft = Feature(name, kind, table.text["features"][name], edges, (), (), default, dict(table.text["values"].get(name, {})))
        seen = {draft.token(v) for v in column}
        order = sorted(seen - {UNAVAILABLE}, key=(lambda t: int(t[3:])) if kind == "numeric" else None)
        members = tuple(sorted({v for value in known for v in value if v != default})) if kind == "set" else ()
        features.append(replace(draft, outcomes=tuple(order) + ((UNAVAILABLE,) if UNAVAILABLE in seen else ()), members=members))
    names = [table.text["classes"][c] for c in table.classes]
    if len(set(names)) != len(names):
        raise ValueError("two classes share one name")
    context = tuple(f for f in features if f.name in table.context)
    tests = tuple(f for f in features if f.name not in table.context)
    return Dataset(table.name, tuple(names), tuple(table.classes), context, tests,
                   tuple(1.0 / len(tests) for _ in tests), min(cfg.horizon[table.name], len(tests)))


def encode(dataset: Dataset, table: Table) -> Patients:
    """A table's records as outcomes of the dataset's context features and tests."""
    at = {name: j for j, name in enumerate(table.features)}
    rows = lambda features: tuple(tuple(f.token(row[at[f.name]]) for f in features) for row in table.values)
    return Patients(tuple(table.ids), tuple(dataset.class_labels.index(label) for label in table.labels),
                    rows(dataset.context), rows(dataset.tests))


def scored(dataset: Dataset, table: Table, cfg: Config) -> Patients:
    """The scored patients: encoded, each with its one random order of the tests and its fold."""
    patients, index = encode(dataset, table), DATASETS.index(dataset.name)
    orders = tuple(tuple(int(t) for t in stream(cfg.seed, "behavior", index, i).permutation(len(dataset.tests)))
                   for i in range(len(patients.ids)))
    rng, folds, start = stream(cfg.seed, "fitting", index), [0] * len(patients.ids), 0
    for label in range(len(dataset.classes)):       # stratified: each class is dealt round the folds in turn
        members = rng.permutation([i for i, y in enumerate(patients.y) if y == label])
        for position, i in enumerate(members):
            folds[int(i)] = (start + position) % cfg.folds
        start += len(members)
    return replace(patients, orders=orders, folds=tuple(folds))
