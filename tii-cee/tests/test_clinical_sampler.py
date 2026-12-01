"""W4, the generative sampler (tiicee/clinical/sampler.py): what it is asked, how draws are seeded, and
what a written draw becomes, on invented charts."""
import dataclasses

import pytest

from test_e4_support import ID_TO_NAME, TEST_IDS, Engine, Sampling, charts, records_of
from tiicee.clinical import results, sampler

PANELS = results.Panels({panel: tuple(ids) for panel, ids in TEST_IDS.items()}, dict(ID_TO_NAME))
BMP, CMP, CBC = "Basic Metabolic Panel", "Comprehensive Metabolic Panel", "Complete Blood Count"


def w4(engine=None, limit=4352, seed=5):
    engine = engine or Engine()
    return sampler.W4(engine, Sampling(temperature=0.0, stop=["Observation:"]), "fixed system message", PANELS, limit, seed), engine


def test_the_request_shows_the_history_the_test_and_a_panels_names_and_nothing_else():
    record = records_of(charts(4))[1]
    history = record.at(["CT"])
    text = sampler.content(history, CMP, PANELS)
    assert text.startswith(sampler.INSTRUCTION + f"Patient History: {record.summary}\n\nCT: {record.results['CT']}")
    assert f"\n\nRequested test: {CMP}\n" in text
    assert text.endswith("using only these names: Sodium; Potassium; Alanine Aminotransferase.\n")
    liver = results.Panels({"Liver": (1, 2, 3)}, {1: "Bilirubin, Total", 2: "Alanine Aminotransferase", 3: "Alanine Aminotransferase"})
    assert sampler.content(history, "Liver", liver).endswith(  # a name that holds a comma reads as one name; a shared name is given once
        "using only these names: Bilirubin, Total; Alanine Aminotransferase.\n")
    assert "names" not in sampler.content(history, "Ultrasound", PANELS)
    assert record.label not in text and record.results["Ultrasound"] not in text  # no label, no unrevealed result
    model, engine = w4()
    assert model.prompt(history, CMP) == f"<system>fixed system message</system><user>{text}</user><assistant>"


def test_an_unrevealed_result_or_the_diagnosis_cannot_change_what_is_asked():
    record = records_of(charts(4))[1]
    changed = dataclasses.replace(record, label="pancreatitis", results={**record.results, "Ultrasound": "Something else.\n"})
    assert sampler.content(record.at(["CT"]), "Ultrasound", PANELS) == sampler.content(changed.at(["CT"]), "Ultrasound", PANELS)


def test_each_draw_has_its_own_reconstructable_seed():
    seeds = [sampler.draw_seed(5, "print", 1, "CT", n) for n in range(32)]
    assert len(set(seeds)) == 32 and all(0 <= s < 2 ** 32 for s in seeds)
    assert seeds == [sampler.draw_seed(5, "print", 1, "CT", n) for n in range(32)]
    others = [sampler.draw_seed(*key) for key in ((6, "print", 1, "CT", 0), (5, "other", 1, "CT", 0),
                                                  (5, "print", 2, "CT", 0), (5, "print", 1, "MRI", 0))]
    assert seeds[0] not in others and len(set(others)) == 4


def test_draws_are_sampled_one_request_each_and_fewer_are_a_prefix_of_more():
    record = records_of(charts(4))[1]
    jobs = [(record.fingerprint, record.at([]), "CT"), (record.fingerprint, record.at(["CT"]), "Ultrasound")]
    model, engine = w4()
    most = model.draw(jobs, 32)
    assert engine.calls == 1 and len(engine.sampled) == 64
    assert [seed for _, seed in engine.sampled[:32]] == [sampler.draw_seed(5, record.fingerprint, 0, "CT", n) for n in range(32)]
    assert all(found["plain"] == 32 and len(found["texts"]) == 32 and None not in found["texts"] for found in most)
    assert all(text.endswith(".\n") for found in most for text in found["texts"])
    fewer = w4()[0].draw(jobs, 8)
    assert [found["texts"] for found in fewer] == [found["texts"][:8] for found in most]
    params = model.params(temperature=1.0, top_p=1.0, n=1, max_tokens=sampler.MAX_TOKENS, seed=0)
    assert isinstance(params, Sampling) and params.max_tokens == 256  # the stage's own parameters, not the rollout's stops


def test_a_written_panel_is_parsed_copied_and_rendered_as_the_dataset_writes_it():
    history = results.History("s").then(BMP, "x", ((50983, "140 mEq/L"),))
    written = " Sodium: 128 mEq/L, Potassium: 5.9 mEq/L, Alanine Aminotransferase: 44 IU/L, Lipase: 3\n"
    assert sampler.result(PANELS, history, CMP, written) == ("Sodium: 140 mEq/L, Alanine Aminotransferase: 44 IU/L\n", "parsed")
    assert sampler.result(PANELS, history, CMP, "The panel was unremarkable.") == ("The panel was unremarkable.\n", "unparsed")
    assert sampler.result(PANELS, history, "CT", "  A report.  ") == ("A report.\n", "plain")
    assert sampler.result(PANELS, history, "CT", " \n") == (None, "empty")


def test_a_panel_written_line_by_line_cannot_contradict_the_history():
    """Evidence identity whatever the layout: sodium is shown (copied), potassium is covered and absent (left out)."""
    history = results.History("s").then(BMP, "x", ((50983, "140 mEq/L"),))
    composed = ("Sodium: 140 mEq/L, Alanine Aminotransferase: 1,200 IU/L\n", "parsed")
    assert sampler.result(PANELS, history, CMP, "Alanine Aminotransferase: 1,200 IU/L\nSodium: 128 mEq/L\nPotassium: 5.9 mEq/L") == composed
    assert sampler.result(PANELS, history, CMP, "Sodium: 128 mEq/L\nPotassium: 5.9 mEq/L\nAlanine Aminotransferase: 1,200 IU/L\n") == composed
    text, _ = sampler.result(PANELS, history, CMP, "Alanine Aminotransferase: 44 IU/L Potassium: 5.9 mEq/L; Sodium: 128")
    assert text == "Sodium: 140 mEq/L, Alanine Aminotransferase: 44 IU/L\n" and "5.9" not in text and "128" not in text


def test_a_name_that_holds_a_comma_is_composed_like_any_other():
    liver = results.Panels({"Liver": (1, 2), "Bilirubin": (1,)}, {1: "Bilirubin, Total", 2: "Alanine Aminotransferase"})
    history = results.History("s").then("Bilirubin", "x", ((1, "0.4 mg/dL"),))
    written = "Bilirubin, Total: 2.1 mg/dL, Alanine Aminotransferase: 44 IU/L"
    assert sampler.result(liver, history, "Liver", written) == ("Bilirubin, Total: 0.4 mg/dL, Alanine Aminotransferase: 44 IU/L\n", "parsed")
    assert sampler.result(liver, results.History("s"), "Liver", written) == (written + "\n", "parsed")


def test_a_draw_of_which_evidence_identity_leaves_nothing_gives_no_result():
    """The written text is not handed on as "unparsed": it reports an item the history shows to be absent."""
    panels = results.Panels({"A": (1, 2), "B": (2, 3)}, {1: "Sodium", 2: "Potassium", 3: "Chloride"})
    history = results.History("s").then("A", "x", ((1, "140 mEq/L"),))  # panel A covered potassium and did not report it
    assert sampler.result(panels, history, "B", "Potassium: 5.9 mEq/L") == (None, "empty")
    assert sampler.result(panels, history, "B", "Potassium: 5.9 mEq/L, Chloride: 101 mEq/L") == ("Chloride: 101 mEq/L\n", "parsed")
    assert sampler.result(panels, history, "B", "Nothing was measured.") == ("Nothing was measured.\n", "unparsed")


def test_a_written_panel_that_names_an_item_is_composed_or_gives_no_result():
    """Nothing that states a measurement reaches the reader uncomposed: kept as written, it could contradict the history."""
    history = results.History("s").then(BMP, "x", ((50983, "140 mEq/L"),))
    assert sampler.result(PANELS, history, CBC, "Sodium: 128 mEq/L") == (None, "empty")             # only another panel's item
    assert sampler.result(PANELS, results.History("s"), CBC, "Sodium: 128 mEq/L") == (None, "empty")  # whatever the history shows
    assert sampler.result(PANELS, history, CMP, "The Sodium: 128 mEq/L") == (None, "empty")         # the panel's own, not as a measurement
    assert sampler.result(PANELS, history, CMP, "Sodium:") == (None, "empty")                       # named, with no value
    assert sampler.result(PANELS, history, CBC, "White Blood Cells: 9.0 K/uL, Sodium: 128 mEq/L") == ("White Blood Cells: 9.0 K/uL\n", "parsed")
    assert sampler.result(PANELS, history, CBC, "Sodium was not measured.") == ("Sodium was not measured.\n", "unparsed")  # no item is given a value


def test_kinds_are_counted_and_an_empty_draw_keeps_its_place():
    script = iter(["Sodium: 139, Potassium: 4.0", "no measurements here", "", "Potassium: 3.9", "Alanine Aminotransferase: 44"])
    model, _ = w4(Engine(write=lambda prompt, seed: next(script)))
    (found,) = model.draw([("print", results.History("s"), BMP)], 5)
    assert found["texts"] == ["Sodium: 139, Potassium: 4.0\n", "no measurements here\n", None, "Potassium: 3.9\n", None]
    assert {key: found[key] for key in ("parsed", "unparsed", "empty", "plain", "too_long")} == \
        {"parsed": 2, "unparsed": 1, "empty": 2, "plain": 0, "too_long": 0}  # every draw has one kind: they sum to the draws


def test_a_request_that_would_not_fit_is_not_sent():
    record = records_of(charts(4))[1]
    model, engine = w4(limit=sampler.MAX_TOKENS + 5)
    (found,) = model.draw([(record.fingerprint, record.at(["CT"]), "Ultrasound")], 8)
    assert found["too_long"] == 1 and found["texts"] == [None] * 8 and engine.sampled == [] and engine.calls == 0


def test_an_engine_that_returns_too_few_outputs_is_an_error():
    class Short(Engine):
        def generate(self, requests, sampling_params=None, use_tqdm=False):
            return super().generate(requests[:-1], sampling_params[:-1], use_tqdm)

    with pytest.raises(RuntimeError, match="different number"):
        w4(Short())[0].draw([("print", results.History("s"), "CT")], 4)
