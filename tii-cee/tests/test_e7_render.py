"""E7's rendering of histories and questions as text."""
from __future__ import annotations

import pytest

from tiicee.experiments.e7 import config, data, render, synthetic
from tiicee.interfaces import UNAVAILABLE

CFG = config.tiny()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    files = synthetic.write(tmp_path_factory.mktemp("e7-render"))
    out = {}
    for name in config.DATASETS:
        fit, held = data.load(name, files / name, CFG)
        dataset = data.fit_encoding(fit, CFG)
        out[name] = (dataset, data.scored(dataset, held, CFG))
    return out


def test_a_history_reads_as_a_list_of_findings(prepared):
    dataset, _ = prepared["ckd"]
    assert render.findings(dataset, ()) == "Patient findings so far: none are known yet."
    age, pcc = dataset.by_name["age"], dataset.by_name["pcc"]
    history = (("age", "bin0"), ("pcc", "notpresent"), ("sc", UNAVAILABLE))
    assert render.findings(dataset, history).splitlines() == [
        "Patient findings so far:",
        "- Age (years): %g or below" % age.edges[0],
        "- Pus cell clumps: not present",
        "- Serum creatinine (mgs/dl): not available",
    ]
    assert pcc.text("notpresent") == "not present"
    ddx, _ = prepared["ddxplus"]
    lines = render.findings(ddx, (("SEX", "F"), ("fievre", "yes"), ("douleurxx_carac", "lourd|vive"), ("trav1", "N"))).splitlines()
    assert lines[1:] == ["- Sex: female", "- Do you have a fever? yes", "- How would you describe the pain? heavy, sharp",
                         "- Have you traveled out of the country in the last 4 weeks? no"]


def test_the_belief_prompt_names_the_classes_and_nothing_about_the_label(prepared):
    dataset, patients = prepared["hcv"]
    system, user = render.belief(dataset)((("Sex", "m"),))
    assert system == render.SYSTEM
    assert user.splitlines() == ["Possible diagnoses: blood donor; suspect blood donor; hepatitis; fibrosis; cirrhosis.",
                                 "Patient findings so far:", "- Sex: male",
                                 "Which of the possible diagnoses is the most likely? Answer with the diagnosis only."]
    assert render.belief(dataset)(()) == render.belief(dataset)(())                       # deterministic
    # what the reads of one step share comes first: two imagined results differ only after the shared history
    one, two = (render.belief(dataset)(render.extend((("Sex", "m"),), "Age", token))[1] for token in ("bin0", "bin1"))
    shared = user[:user.index("\nWhich")]
    assert one.startswith(shared + "\n- Age (years): ") and two.startswith(shared + "\n- Age (years): ") and one != two


def test_the_question_prompt_offers_the_option_list_when_it_is_short(prepared):
    dataset, _ = prepared["ddxplus"]
    ask = render.question(dataset, 4)
    _, user = ask((("fievre", "no"),), "trav1")
    assert user.splitlines()[-3:] == ["The next item to be recorded: Have you traveled out of the country in the last 4 weeks?",
                                      "Possible results: Africa; Asia; no.", "Which result is the most likely? Answer with the result only."]
    assert len(dataset.by_name["lesions_peau_couleur"].outcomes) == 4                     # exactly k options are still spelled out
    assert "Possible results: NA; pale; pink; red." in ask((), "lesions_peau_couleur")[1]
    assert "Possible results" not in render.question(dataset, 3)((), "lesions_peau_couleur")[1]
    _, long_list = ask((), "douleurxx_carac")                                             # seven combinations, more than k = 4
    assert "Possible results" not in long_list and long_list.splitlines()[1] == "The next item to be recorded: How would you describe the pain?"
    options = render.options(dataset)
    assert options("trav1") == [("Afrique", "Africa"), ("Asie", "Asia"), ("N", "no")]
    assert [token for token, _ in options("douleurxx_carac")] == list(dataset.by_name["douleurxx_carac"].outcomes)
    kidney, _ = prepared["ckd"]
    assert render.options(kidney)("htn") == [("no", "no"), ("yes", "yes"), (UNAVAILABLE, "not available")]


def test_reading_an_imagined_outcome_extends_a_copy(prepared):
    dataset, patients = prepared["ddxplus"]
    start = render.start(dataset, patients, 0)
    assert start == (("AGE", patients.context[0][0]), ("SEX", patients.context[0][1]))
    longer = render.extend(start, "fievre", "yes")
    assert longer == start + (("fievre", "yes"),) and len(start) == 2
    assert render.start(*prepared["ckd"], 0) == ()                                        # a tabular set has no context
    assert render.extend([("a", "b")], "c", "d") == (("a", "b"), ("c", "d"))
