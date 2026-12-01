"""Records, histories and evidence identity (tiicee/clinical/results.py), on invented charts."""
import dataclasses

import pytest

from test_e4_support import ID_TO_NAME, TEST_IDS, UNAVAILABLE, Dataset, charts, records_of, split_bytes
from tiicee.clinical import results

PANELS = results.Panels({panel: tuple(ids) for panel, ids in TEST_IDS.items()}, dict(ID_TO_NAME))
BMP, CMP, CBC = "Basic Metabolic Panel", "Comprehensive Metabolic Panel", "Complete Blood Count"


def test_records_carry_the_datasets_texts_and_each_panels_items():
    admissions = charts(12)
    found = records_of(admissions)
    assert [r.patient_id for r in found] == [a["patient_id"] for a in admissions]
    assert len({r.fingerprint for r in found}) == 12
    for record, a in zip(found, admissions):
        assert record.results == a["results"] and record.summary == a["summary"] and record.label == a["label"]
        for panel, ids in TEST_IDS.items():
            assert record.labs[panel] == tuple((i, a["labs"][i]) for i in ids if i in a["labs"])
            assert PANELS.render(record.labs[panel]) == a["results"][panel]  # the dataset's grammar, byte for byte
            assert record.available(panel) == bool(record.labs[panel])
    assert any(not r.available("CT") for r in found) and any(r.available("CT") for r in found)


def test_items_that_do_not_render_to_the_datasets_text_are_refused():
    admissions = charts(4)
    admissions[1]["results"][CBC] = "White Blood Cells: 99.0 K/uL\n"  # the dataset shows another value than the file holds
    with pytest.raises(ValueError, match="do not render"):
        records_of(admissions)


def test_a_dataset_over_other_admissions_is_refused():
    admissions = charts(4)
    with pytest.raises(ValueError, match="same admissions"):
        results.records(split_bytes(admissions), Dataset(admissions[:3]))
    other = [dict(a, label="pancreatitis") for a in admissions]
    with pytest.raises(ValueError, match="same admissions"):
        results.records(split_bytes(admissions), Dataset(other))


def test_a_cell_that_is_not_text_reads_as_unavailable():
    admissions = charts(2)
    admissions[0]["results"]["Physical Examination"] = float("nan")  # what pandas gives for an empty cell
    assert records_of(admissions)[0].results["Physical Examination"] == UNAVAILABLE


def test_a_history_holds_only_what_was_provided():
    record = records_of(charts(3))[1]
    history = record.at(["CT", CBC])
    assert history.provided == (("CT", record.results["CT"]), (CBC, record.results[CBC]))
    assert history.labs == ((CBC, record.labs[CBC]),)
    assert {f.name for f in dataclasses.fields(history)} == {"summary", "provided", "labs"}  # no label, no other result
    assert record.at([]) == results.History(record.summary)
    longer = history.then("Ultrasound", "imagined")
    assert longer.provided[-1] == ("Ultrasound", "imagined") and history.provided[-1][0] == CBC  # the original is unchanged


def test_an_imagined_panel_copies_what_the_history_shows():
    history = results.History("s").then(BMP, "x", ((50983, "140 mEq/L"),))  # sodium shown; potassium covered and absent
    drawn = {50983: "128 mEq/L", 50971: "5.9 mEq/L", 50861: "44 IU/L"}
    composed = results.copy_observed(PANELS, history, CMP, drawn)
    assert composed == ((50983, "140 mEq/L"), (50861, "44 IU/L"))  # copied; left out; the draw's own
    assert results.copy_observed(PANELS, results.History("s"), CMP, drawn) == tuple(drawn.items())  # nothing observed
    assert results.copy_observed(PANELS, history, CMP, {}) == ((50983, "140 mEq/L"),)


def test_a_panel_the_history_covers_is_fixed_whatever_is_drawn():
    history = results.History("s").then(CMP, "x", ((50983, "140 mEq/L"), (50861, "30 IU/L")))
    assert results.fixed(PANELS, history, BMP) and results.fixed(PANELS, history, CMP)
    assert not results.fixed(PANELS, history, CBC) and not results.fixed(PANELS, history, "CT")
    first = results.copy_observed(PANELS, history, BMP, {50983: "1", 50971: "2"})
    assert first == results.copy_observed(PANELS, history, BMP, {50971: "9"}) == ((50983, "140 mEq/L"),)
    assert results.fixed(PANELS, results.History("s").then("CT", "a report"), "CT")  # a provided test is never imagined anew


def test_a_written_panel_is_parsed_by_the_names_the_panel_can_report():
    text = " Sodium: 139 mEq/L, potassium: 4.1, Lipase: 900, Sodium: 150, nonsense, Alanine Aminotransferase: \n"
    assert PANELS.parse(CMP, text) == {50983: "139 mEq/L", 50971: "4.1"}
    assert PANELS.parse(CBC, "I cannot write this result.") == {}
    twice = results.Panels({"P": (1, 2)}, {1: "Glucose", 2: "Glucose"})
    assert twice.parse("P", "Glucose: 90, Glucose: 110") == {1: "90", 2: "110"}
    assert PANELS.render(()) == UNAVAILABLE


LIVER = results.Panels({"Liver": (1, 2, 3, 4), "Electrolytes": (5,)},
                       {1: "Bilirubin, Total", 2: "Bilirubin", 3: "Alanine Aminotransferase", 4: "Lipase", 5: "Sodium"})


def test_a_name_that_holds_a_comma_is_read_whole_and_the_longest_name_first():
    assert LIVER.parse("Liver", "Bilirubin, Total: 2.1 mg/dL, Alanine Aminotransferase: 44 IU/L") == {1: "2.1 mg/dL", 3: "44 IU/L"}
    assert LIVER.parse("Liver", "Bilirubin: NEG, Bilirubin, Total: 0.4") == {2: "NEG", 1: "0.4"}
    assert LIVER.parse("Liver", LIVER.render(((1, "2.1 mg/dL"), (2, "NEG"), (4, "30 IU/L")))) == {1: "2.1 mg/dL", 2: "NEG", 4: "30 IU/L"}
    assert LIVER.parse("Liver", "Bilirubin, Direct: 0.3, Total: 2.1") == {}  # neither is a name the panel can report


def test_a_panel_written_one_measurement_to_a_line_is_read_line_by_line():
    written = "Alanine Aminotransferase: 44 IU/L\nBilirubin, Total: 2.1 mg/dL\nLipase: 1,200 IU/L"
    assert LIVER.parse("Liver", written) == {3: "44 IU/L", 1: "2.1 mg/dL", 4: "1,200 IU/L"}
    assert LIVER.parse("Liver", "Lipase:\nBilirubin: NEG") == {2: "NEG"}  # a value never runs on into the next line


def test_a_comma_inside_a_number_does_not_end_the_value():
    assert LIVER.parse("Liver", "Lipase: 1,200 IU/L, Bilirubin: NEG") == {4: "1,200 IU/L", 2: "NEG"}
    assert LIVER.parse("Liver", "Lipase: 1,200,000 IU/L; Bilirubin: NEG,Alanine Aminotransferase: 7") == {4: "1,200,000 IU/L", 2: "NEG", 3: "7"}


def test_a_value_never_carries_another_items_measurement():
    """Evidence identity is enforced on the items a draw is parsed into, so no value may hold a second one."""
    assert LIVER.parse("Liver", "Lipase: 300 Sodium: 128") == {4: "300"}       # an item of another panel, with no separator
    assert LIVER.parse("Liver", "Lipase: 300 Bilirubin: NEG") == {4: "300"}    # the panel's own: it does not begin a measurement
    assert LIVER.parse("Liver", "Direct Bilirubin: 0.3") == {}                 # a longer name the panel does not know


def test_an_item_is_seen_to_be_named_wherever_it_stands():
    assert LIVER.names_an_item("Sodium: 128") and LIVER.names_an_item("Lipase:") and LIVER.names_an_item("The bilirubin : NEG, as before")
    assert LIVER.names_an_item("Findings.\nBilirubin, Total: 2.1")
    assert not LIVER.names_an_item("The panel was unremarkable.") and not LIVER.names_an_item("Sodium was 128; time: noon")
    assert not results.Panels({"P": ()}, {}).names_an_item("Sodium: 128")  # no panel reports an item


def test_a_laboratory_cell_that_cannot_be_read_is_refused_without_quoting_it():
    admissions = charts(3)
    data = split_bytes(admissions).replace(repr(admissions[1]["labs"]).encode(), b"{51301: 'SECRET VALUE' oops}")
    with pytest.raises(ValueError, match="cannot be read") as caught:
        results.records(data, Dataset(admissions))
    assert "SECRET" not in str(caught.value) and caught.value.__cause__ is None and caught.value.__suppress_context__
