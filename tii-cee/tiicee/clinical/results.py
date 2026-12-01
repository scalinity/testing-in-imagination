"""Results of an admission as the environment shows them, histories, and evidence identity
(specification 5.9; EXPERIMENT_CARDS/E4.md, "evidence identity: items already observed are copied").

A Record is one admission of a split file: the patient history summary, every test's result text
exactly as upstream's dataset renders it, and each laboratory panel as items (item id, value). A
History is what a reader has legitimately observed: the summary and the results provided so far,
in order. Readers and world models are given a History, never a Record, so an unrevealed result
or a label cannot reach them (specification 8.4).

Evidence identity lives with the world models (W3 in retrieval.py, W4 in sampler.py) and both use
`copy_observed`: an imagined laboratory panel takes the value the history already shows for an item
it shares with a provided panel, leaves out an item a provided panel covers and did not report,
and takes every other item from the draw. A panel whose items are all covered is therefore a point
mass (`fixed`). Imaging and the physical examination have no items; identity for them is the test
itself, and a provided test is never imagined again.

Nothing here prints or logs. Standard library only; pandas and upstream's dataset are reached
through the `dataset` object a caller passes in.
"""
from __future__ import annotations

import ast
import csv
import io
import re
from dataclasses import dataclass

from tiicee.clinical import admissions

UNAVAILABLE_TEXT = "not available.\n"  # upstream MIMICCDMDataset's text for a test the chart lacks
LABS_COLUMN = "Laboratory Tests"
VALUE_END = re.compile(r"\n|;|,(?!\d{3}(?!\d))")  # a line end, a semicolon, or a comma that is not inside a number ("1,200")


@dataclass(frozen=True)
class Panels:
    """The laboratory panels as upstream's dataset resolves them from the lab mapping."""

    ids: dict    # panel -> item ids, in the order the dataset renders them
    names: dict  # item id -> the name the dataset renders

    @classmethod
    def of(cls, dataset) -> "Panels":
        return cls({panel: tuple(ids) for panel, ids in dataset.test_ids.items()}, dict(dataset.id_to_name))

    def render(self, items) -> str:
        """Items as the dataset writes a panel: "Name: value, Name: value" and a newline."""
        if not items:
            return UNAVAILABLE_TEXT
        return ", ".join(f"{self.names[i]}: {value}" for i, value in items) + "\n"

    def _named(self, text) -> list:
        """Every place `text` names an item of any panel ("Name:"), the longest known name first, as
        matches; "begins" is None where the name does not begin a measurement."""
        known = sorted({self.names[i].lower() for ids in self.ids.values() for i in ids}, key=len, reverse=True)
        pattern = r"(?:(?P<begins>^|[,;\n])[ \t]*)?(?<![a-z0-9])(?P<name>%s)[ \t]*:" % "|".join(map(re.escape, known))
        return list(re.finditer(pattern, text, re.IGNORECASE)) if known else []

    def names_an_item(self, text) -> bool:
        """Whether `text` names an item of any panel, wherever the name stands and whatever follows it."""
        return bool(self._named(text))

    def parse(self, panel, text) -> dict:
        """item id -> value for each "Name: value" of a written panel result that names an item the
        panel can report; anything else in the text is left out. A measurement is found by its name,
        the longest known name first, so a name may itself hold a comma ("Bilirubin, Total"). It
        begins the text or follows a comma, a semicolon or a line end, and its value ends at the
        next of those, or where any panel's item is named again: a value never carries another
        item's measurement. A name two items share goes to them in the panel's order."""
        by_name = {}
        for i in self.ids[panel]:
            by_name.setdefault(self.names[i].lower(), []).append(i)
        text = text.strip()
        named = self._named(text)
        found = {}
        for n, match in enumerate(named):
            end = named[n + 1].start() if n + 1 < len(named) else len(text)
            value = VALUE_END.split(text[match.end():end], maxsplit=1)[0].strip()
            free = [i for i in by_name.get(match["name"].lower(), ()) if i not in found]
            if match["begins"] is not None and free and value:
                found[free[0]] = value
        return found


@dataclass(frozen=True)
class History:
    """What has been observed: the summary and the provided results, in the order provided."""

    summary: str
    provided: tuple = ()  # ((test, result text), ...)
    labs: tuple = ()      # ((panel, ((item id, value), ...)), ...) for the provided laboratory panels

    def then(self, test, text, items=None) -> "History":
        labs = self.labs if items is None else self.labs + ((test, tuple(items)),)
        return History(self.summary, self.provided + ((test, text),), labs)


@dataclass(frozen=True)
class Record:
    fingerprint: str
    patient_id: int
    label: str
    summary: str
    results: dict  # test -> result text; UNAVAILABLE_TEXT where the chart has none
    labs: dict     # laboratory panel -> ((item id, value), ...), empty where the chart has none

    def available(self, test) -> bool:
        return self.results[test] != UNAVAILABLE_TEXT

    def at(self, provided) -> History:
        """The history after these tests' results, in this order."""
        history = History(self.summary)
        for test in provided:
            history = history.then(test, self.results[test], self.labs.get(test))
        return history


def copy_observed(panels, history, panel, drawn) -> tuple:
    """The items of an imagined `panel` result under evidence identity. drawn: item id -> value."""
    seen = {i: value for _, items in history.labs for i, value in items}
    covered = {i for provided, _ in history.labs for i in panels.ids[provided]}
    return tuple((i, seen[i] if i in seen else drawn[i]) for i in panels.ids[panel]
                 if i in seen or (i not in covered and i in drawn))


def fixed(panels, history, test) -> bool:
    """Whether the history already determines this test's result: a panel all of whose items the
    provided panels cover, or a test already provided."""
    if any(test == provided for provided, _ in history.provided):
        return True
    if test not in panels.ids:
        return False
    covered = {i for provided, _ in history.labs for i in panels.ids[provided]}
    return all(i in covered for i in panels.ids[test])


def records(data: bytes, dataset) -> list:
    """One Record per admission of a split file, in file order. `dataset` is upstream's dataset over
    the same file: texts are taken from it unchanged, and each panel's items, read from the file's
    laboratory column, must render to the dataset's own text byte for byte."""
    members = admissions.read(data).admissions
    admissions.require_unique(members)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    items = {int(dataset[k]["patient_id"]): dataset[k] for k in range(len(dataset))}
    if not len(rows) == len(members) == len(items) == len(dataset):
        raise ValueError("the dataset and the split file do not hold the same admissions")
    panels, found = Panels.of(dataset), []
    for member, row in zip(members, rows):
        item = items.get(member.patient_id)
        if item is None or row[admissions.ID_COLUMN].strip() != str(member.patient_id) or item["condition"] != member.label:
            raise ValueError("the dataset and the split file do not hold the same admissions")
        # A cell pandas read as missing is not text; the environment could not show it either.
        results = {test: text if isinstance(text, str) else UNAVAILABLE_TEXT for test, text in item["test_results"].items()}
        try:
            raw = ast.literal_eval(row[LABS_COLUMN])
        except (ValueError, SyntaxError):
            raise ValueError("a laboratory cell cannot be read") from None  # the parser's own message would quote the cell
        labs = {panel: tuple((i, raw[i]) for i in ids if i in raw) for panel, ids in panels.ids.items()}
        if any(panels.render(labs[panel]) != results[panel] for panel in panels.ids):
            raise ValueError("a laboratory panel's items do not render to the dataset's text")
        found.append(Record(member.fingerprint, member.patient_id, member.label, item["patient_history"], results, labs))
    return found
