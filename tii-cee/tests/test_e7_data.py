"""E7's loaders on invented files in the official formats, the splits, and the encoding of records as outcomes."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tiicee.experiments.e7 import config, data, synthetic
from tiicee.interfaces import UNAVAILABLE

STUDY = Path(__file__).resolve().parents[2] / "reports" / "research-advancement"
CFG = config.tiny()


# ---- Chronic Kidney Disease -------------------------------------------------------------------
def kidney_rows():
    """Three invented records in the page's column order, with the donated file's quirks."""
    return [
        ["48", "80", "1.020", "1", "0", "?", "normal", "notpresent", "notpresent", "121", "36", "1.2", "?", "?", "15.4",
         "44", "7800", "5.2", "yes", "\tno", "no", "good", "no", "no", "ckd"],
        ["7", "50", "1.005", "4", "0", "?", "abnormal", "present", "notpresent", "?", "18", "0.8", "?", "?", "11.3",
         "38", "6000", "?", "no", " yes", "no", "poor", "no", "yes", "ckd\t"],
        ["40", "80", "1.025", "0", "0", "normal", "normal", "notpresent", "notpresent", "140", "10", "1.2", "135", "5.0",
         "15.0", "48", "10400", "4.5", "no", "no", "no", "good", "no", "no", "notckd"],
    ]


def test_kidney_csv_and_arff_give_the_same_records(tmp_path):
    (tmp_path / "data.csv").write_text(synthetic.ckd_csv(kidney_rows()))
    (tmp_path / "ckd.arff").write_text(synthetic.ckd_arff(kidney_rows()))
    table, arff = data.load_ckd(tmp_path / "data.csv"), data.load_ckd(tmp_path / "ckd.arff")
    assert table == arff
    assert table.features == tuple(data.CKD_LABELS) and len(table.features) == 24
    assert table.kinds.count("numeric") == 11 and table.kinds.count("categorical") == 13   # sg, al, su are nominal on the page
    assert table.labels == ("ckd", "ckd", "notckd") and table.classes == ("ckd", "notckd") and table.ids == (0, 1, 2)
    first = dict(zip(table.features, table.values[0]))
    assert first["age"] == 48.0 and first["sc"] == 1.2 and first["rbc"] is None and first["sod"] is None
    assert first["sg"] == "1.02" and first["al"] == "1"            # one spelling for a category written as a number
    assert first["dm"] == "no" and dict(zip(table.features, table.values[1]))["dm"] == "yes"   # whitespace stripped
    assert table.context == () and table.text["classes"]["notckd"] == "no chronic kidney disease"


def test_kidney_loader_refuses_what_it_cannot_read_exactly(tmp_path):
    rows = kidney_rows()
    path = tmp_path / "file"
    path.write_text(synthetic.ckd_csv(rows).replace("age,bp", "years,bp"))
    with pytest.raises(ValueError, match="not the columns of UCI 336"):
        data.load_ckd(path)
    path.write_text(synthetic.ckd_csv([rows[0][:-1] + ["maybe"]]))
    with pytest.raises(ValueError, match="not the classes of UCI 336"):
        data.load_ckd(path)
    broken = synthetic.ckd_arff(rows).replace("7,50,1.005", "7,,50,1.005")      # one field too many, mid-record
    path.write_text(broken)
    with pytest.raises(ValueError, match=r"line \d+ has 26 fields"):
        data.load_ckd(path)
    path.write_text(synthetic.ckd_arff(rows).replace("notckd\n", "notckd,\n"))  # a trailing comma is not a field
    assert data.load_ckd(path).labels == ("ckd", "ckd", "notckd")
    path.write_text(synthetic.ckd_csv(rows).replace(",ckd\n", "\n", 1))
    with pytest.raises(ValueError, match="record 2 has 24 fields"):
        data.load_ckd(path)


# ---- HCV --------------------------------------------------------------------------------------
HCV_FILE = (
    '"","Category","Age","Sex","ALB","ALP","ALT","AST","BIL","CHE","CHOL","CREA","GGT","PROT"\n'
    '"1","0=Blood Donor",32,"m",38.5,52.5,7.7,22.1,7.5,6.93,3.23,106,12.1,69\n'
    '"2","0s=suspect Blood Donor",47,"m",22.5,124,79.5,46.7,2.3,6.83,4.3,170,345.6,58.6\n'
    '"3","1=Hepatitis",38,"f",45,56.3,NA,33.1,7,9.58,6,77.9,18.9,63\n'
    '"4","3=Cirrhosis",59,"f",39,NA,3.5,110.3,50,5.57,NA,111,91,71.3\n'
)


def test_hepatitis_file_loads_alone_and_from_its_zip(tmp_path):
    (tmp_path / "hcvdat0.csv").write_text(HCV_FILE)
    with zipfile.ZipFile(tmp_path / "hcv+data.zip", "w") as archive:
        archive.writestr("hcvdat0.csv", HCV_FILE)
    table = data.load_hcv(tmp_path / "hcv+data.zip")
    assert table == data.load_hcv(tmp_path / "hcvdat0.csv")
    assert table.features == ("Age", "Sex", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT")
    assert table.kinds == ("numeric", "categorical") + ("numeric",) * 10
    assert table.labels == ("0=Blood Donor", "0s=suspect Blood Donor", "1=Hepatitis", "3=Cirrhosis")
    assert table.classes == data.HCV_CLASSES                       # all five, though this file shows four
    assert [table.text["classes"][c] for c in table.classes] == ["blood donor", "suspect blood donor", "hepatitis", "fibrosis", "cirrhosis"]
    third = dict(zip(table.features, table.values[2]))
    assert third == {"Age": 38.0, "Sex": "f", "ALB": 45.0, "ALP": 56.3, "ALT": None, "AST": 33.1, "BIL": 7.0, "CHE": 9.58,
                     "CHOL": 6.0, "CREA": 77.9, "GGT": 18.9, "PROT": 63.0}
    assert table.values[3][3] is None and table.values[3][8] is None


def test_hepatitis_loader_refuses_other_columns_and_classes(tmp_path):
    path = tmp_path / "hcvdat0.csv"
    path.write_text(HCV_FILE.replace('"GGT"', '"CGT"'))
    with pytest.raises(ValueError, match="not the columns of UCI 571"):
        data.load_hcv(path)
    path.write_text(HCV_FILE.replace("1=Hepatitis", "1=Hepatitis C"))
    with pytest.raises(ValueError, match="not the classes of UCI 571"):
        data.load_hcv(path)
    with zipfile.ZipFile(tmp_path / "two.zip", "w") as archive:
        archive.writestr("a.csv", HCV_FILE)
        archive.writestr("b.csv", HCV_FILE)
    with pytest.raises(ValueError, match="expected one file"):
        data.load_hcv(tmp_path / "two.zip")


# ---- DDXPlus ----------------------------------------------------------------------------------
EVIDENCES = {
    "fievre": {"name": "fievre", "code_question": "fievre", "question_fr": "Avez-vous de la fièvre?", "question_en": "Do you have a fever?",
               "is_antecedent": False, "default_value": False, "value_meaning": {}, "possible-values": [], "data_type": "B"},
    "douleurxx_intens": {"name": "douleurxx_intens", "code_question": "douleurxx", "question_fr": "", "question_en": "How intense is the pain?",
                         "is_antecedent": False, "default_value": 0, "value_meaning": {}, "possible-values": list(range(11)), "data_type": "C"},
    "lesions_peau_couleur": {"name": "lesions_peau_couleur", "code_question": "lesions_peau", "question_fr": "", "question_en": "What color is the rash?",
                             "is_antecedent": False, "default_value": "NA",
                             "value_meaning": {"NA": {"fr": "NA", "en": "NA"}, "rose": {"fr": "rose", "en": "pink"}, "rouge": {"fr": "rouge", "en": "red"}},
                             "possible-values": ["NA", "rose", "rouge"], "data_type": "C"},
    "douleurxx_endroitducorps": {"name": "douleurxx_endroitducorps", "code_question": "douleurxx", "question_fr": "",
                                 "question_en": "Do you feel pain somewhere?", "is_antecedent": False, "default_value": "nulle_part",
                                 "value_meaning": {"nulle_part": {"fr": "nulle part", "en": "nowhere"}, "front": {"fr": "front", "en": "forehead"},
                                                   "joue_D_": {"fr": "joue(D)", "en": "cheek(R)"}, "tempe_G_": {"fr": "tempe(G)", "en": "temple(L)"}},
                                 "possible-values": ["nulle_part", "front", "joue_D_", "tempe_G_"], "data_type": "M"},
}
CONDITIONS = {      # keyed by condition_name, as the release is; Croup has the same name in English
    "IVRS ou virémie": {"condition_name": "IVRS ou virémie", "cond-name-fr": "IVRS ou virémie", "cond-name-eng": "URTI", "icd10-id": "j06.9",
                        "symptoms": {}, "antecedents": {}, "severity": 5},
    "Bronchite": {"condition_name": "Bronchite", "cond-name-fr": "Bronchite", "cond-name-eng": "Bronchitis", "icd10-id": "j20.9",
                  "symptoms": {}, "antecedents": {}, "severity": 4},
    "Croup": {"condition_name": "Croup", "cond-name-fr": "Croup", "cond-name-eng": "Croup", "icd10-id": "j05.0",
              "symptoms": {}, "antecedents": {}, "severity": 1},
}
PATIENTS = (        # the release's patient files name a pathology in English
    "AGE,DIFFERENTIAL_DIAGNOSIS,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE\n"
    "18,\"[['Bronchitis', 0.6], ['URTI', 0.4]]\",M,URTI,"
    "\"['douleurxx_endroitducorps_@_front', 'douleurxx_endroitducorps_@_tempe_G_', 'douleurxx_intens_@_4', 'fievre', 'lesions_peau_couleur_@_rose']\",fievre\n"
    "55,\"[['Bronchitis', 1.0]]\",F,Bronchitis,\"['douleurxx_endroitducorps_@_nulle_part', 'lesions_peau_couleur_@_NA']\",fievre\n"
    "71,\"[['Croup', 1.0]]\",F,Croup,\"['fievre']\",fievre\n"
)


def release(folder, evidences=EVIDENCES, patients=PATIENTS, as_list=False, conditions=CONDITIONS):
    folder.mkdir(exist_ok=True)
    (folder / "release_evidences.json").write_text(json.dumps(list(evidences.values()) if as_list else evidences, ensure_ascii=False), encoding="utf-8")
    (folder / "release_conditions.json").write_text(json.dumps(conditions, ensure_ascii=False), encoding="utf-8")
    for split in ("train", "test"):
        with zipfile.ZipFile(folder / f"release_{split}_patients.zip", "w") as archive:
            archive.writestr(f"release_{split}_patients", patients.encode("utf-8"))
    return folder


def test_ddxplus_evidence_becomes_one_value_per_question(tmp_path):
    table = data.load_ddxplus(release(tmp_path / "r"), "test", 10, np.random.default_rng(0))
    assert table.features == ("AGE", "SEX", "fievre", "douleurxx_intens", "lesions_peau_couleur", "douleurxx_endroitducorps")
    assert table.kinds == ("numeric", "categorical", "categorical", "numeric", "categorical", "set")    # all-number values are numeric
    assert table.context == ("AGE", "SEX") and table.classes == ("Bronchite", "Croup", "IVRS ou virémie")
    assert table.values[0] == (18.0, "M", "yes", 4.0, "rose", ("front", "tempe_G_"))
    assert table.values[1] == (55.0, "F", "no", 0.0, "NA", ("nulle_part",))        # defaults given explicitly
    assert table.values[2] == (71.0, "F", "yes", 0.0, "NA", ("nulle_part",))       # defaults left out
    assert table.labels == ("IVRS ou virémie", "Bronchite", "Croup") and table.ids == (0, 1, 2)   # by condition_name
    assert table.text["classes"] == {"IVRS ou virémie": "URTI", "Bronchite": "Bronchitis", "Croup": "Croup"}
    assert table.text["features"]["lesions_peau_couleur"] == "What color is the rash?"
    assert table.text["values"]["douleurxx_endroitducorps"]["joue_D_"] == "cheek(R)"
    assert table == data.load_ddxplus(release(tmp_path / "as_list", as_list=True), "test", 10, np.random.default_rng(0))
    unlisted = {**EVIDENCES, "teint": dict(EVIDENCES["lesions_peau_couleur"], name="teint", **{"possible-values": []})}
    bare = data.load_ddxplus(release(tmp_path / "unlisted", evidences=unlisted), "test", 10, np.random.default_rng(0))
    assert bare.kinds[-1] == "categorical" and bare.values[0][-1] == "NA"         # no listed value is no sign of a number


def test_a_ddxplus_pathology_is_labelled_by_its_condition_name_whichever_name_the_patients_give(tmp_path):
    """The release's patient files name a pathology by cond-name-eng; release_conditions.json is keyed by condition_name."""
    load = lambda folder: data.load_ddxplus(folder, "test", 10, np.random.default_rng(0))
    english = load(release(tmp_path / "english"))
    assert english.labels == ("IVRS ou virémie", "Bronchite", "Croup")            # the file says URTI, Bronchitis, Croup
    by_key = PATIENTS.replace(",URTI,", ",IVRS ou virémie,").replace(",Bronchitis,", ",Bronchite,")
    assert by_key.count("IVRS ou virémie") == by_key.count(",Bronchite,") == 1 and load(release(tmp_path / "by_key", patients=by_key)) == english
    twin = {"Bronchite aigue": dict(CONDITIONS["Bronchite"], condition_name="Bronchite aigue")}          # two conditions share an English name
    crossed = {"Bronchitis": dict(CONDITIONS["Croup"], condition_name="Bronchitis", **{"cond-name-eng": "Acute bronchitis"})}   # one's key, another's English name
    for name, extra in (("twin", twin), ("crossed", crossed)):
        with pytest.raises(ValueError, match="pathology names two conditions"):
            load(release(tmp_path / name, conditions={**CONDITIONS, **extra}))
    with pytest.raises(ValueError, match="pathology is not in release_conditions.json"):
        load(release(tmp_path / "unknown", patients=PATIENTS.replace(",Croup,", ",Grippe,")))


def test_ddxplus_sample_is_a_seeded_draw_without_replacement(tmp_path):
    folder = synthetic.write(tmp_path / "files") / "ddxplus"
    everyone = data.load_ddxplus(folder, "test", 10 ** 6, np.random.default_rng(0))
    assert everyone.ids == tuple(range(40))
    assert set(everyone.labels) == {key for key, _ in synthetic.CONDITIONS} == set(everyone.classes)   # keys, from English names in the file
    drawn = data.load_ddxplus(folder, "test", 12, np.random.default_rng(5))
    again = data.load_ddxplus(folder, "test", 12, np.random.default_rng(5))
    other = data.load_ddxplus(folder, "test", 12, np.random.default_rng(6))
    assert drawn == again and drawn.ids != other.ids
    assert len(set(drawn.ids)) == 12 and list(drawn.ids) == sorted(drawn.ids)
    assert all(drawn.values[i] == everyone.values[row] for i, row in enumerate(drawn.ids))


def test_ddxplus_loader_refuses_a_broken_release(tmp_path):
    unknown = PATIENTS.replace("'fievre', 'lesions", "'toux', 'lesions")
    with pytest.raises(ValueError, match="does not describe"):
        data.load_ddxplus(release(tmp_path / "a", patients=unknown), "test", 10, np.random.default_rng(0))
    twice = PATIENTS.replace("'lesions_peau_couleur_@_rose'", "'lesions_peau_couleur_@_rose', 'lesions_peau_couleur_@_rouge'")
    with pytest.raises(ValueError, match="takes one"):
        data.load_ddxplus(release(tmp_path / "b", patients=twice), "test", 10, np.random.default_rng(0))
    with pytest.raises(ValueError, match="pathology"):
        data.load_ddxplus(release(tmp_path / "c", patients=PATIENTS.replace(",Bronchitis,", ",Grippe,", 1)), "test", 10, np.random.default_rng(0))
    piped = json.loads(json.dumps(EVIDENCES))
    piped["douleurxx_endroitducorps"]["possible-values"].append("a|b")
    with pytest.raises(ValueError, match="containing"):
        data.load_ddxplus(release(tmp_path / "d", evidences=piped), "test", 10, np.random.default_rng(0))


def test_sources_are_the_official_files_on_record():
    assert set(data.SOURCES) == set(config.DATASETS)
    assert all(entry["url"].startswith("https://archive.ics.uci.edu/static/public/") for name in ("ckd", "hcv") for entry in data.SOURCES[name])
    saved = STUDY / "sources" / "figshare_ddxplus_20043374_record.json.md"
    if not saved.exists():
        pytest.skip("the saved figshare record is kept outside the repository")
    record = json.loads(saved.read_text().split("-->", 1)[1])
    assert record["version"] == 15 and record["license"]["name"] == "CC BY 4.0"
    official = {f["name"]: f for f in record["files"]}
    for entry in data.SOURCES["ddxplus"]:
        found = official[entry["name"]]
        assert (entry["url"], entry["md5"], entry["size"]) == (found["download_url"], found["computed_md5"], found["size"])
    assert "release_validate_patients.zip" not in {entry["name"] for entry in data.SOURCES["ddxplus"]}     # never read


def test_the_cost_citation_is_what_the_saved_copy_of_the_paper_says():
    assert data.COST_SOURCE == "unit" and data.COST_CITATION["code_repository_checked"] is True
    commit = data.COST_CITATION["code_repository_commit"]                                 # amendment A3: the repository, as read
    assert re.fullmatch(r"[0-9a-f]{40}", commit) and "no cost term" in data.COST_CITATION["code_repository_finding"]
    card = (STUDY / "EXPERIMENT_CARDS" / "E7.md").read_text()
    amendment = " ".join(card[card.index("- A3, "):].split())                             # however its lines are broken
    assert "Costs: unit cost" in amendment and "github.com/Sr933/actmed, commit " + commit[:7] in amendment
    saved = STUDY / "sources" / "arxiv_2510.18988_actmed.md"
    if not saved.exists():
        pytest.skip("the saved copy of the paper is kept outside the repository")
    text = saved.read_text()
    lines = ["Although our framework can accommodate arbitrary", "test cost functions, we use uniform costs across tasks to",
             "maintain consistency, as defining task-specific costs would", "require expert clinical input."]
    assert " ".join(lines) == data.COST_CITATION["quote"]                                 # the sentence, as the two-column page breaks it
    at = [text.index(line) for line in lines]
    assert at == sorted(at) and at[-1] - at[0] < 3000
    section = text.index("4.2    LLM-based BED improves diagnostic accuracy and efficiency")
    assert section < at[0] < text.index("4.4    KL-Based Stopping") and data.COST_CITATION["section"] == "4.2"
    assert "arxiv.org/pdf/2510.18988" in (STUDY / "sources" / "SOURCES_REPORT.md").read_text() and data.COST_CITATION["paper"] == "arXiv:2510.18988"
    assert data.COST_CITATION["code_repository"].split("github.com/")[1] in text.replace("\n", "")


def test_readers_are_the_six_panel_models_the_authorization_names_for_e7():
    line = next(line for line in (STUDY / "AUTHORIZATION.md").read_text().splitlines() if line.startswith("| Readers for E7 |"))
    numbers = [int(n) for n in re.findall(r"\d+", line.split("|")[2])]
    assert numbers == [1, 2, 4, 6, 8, 9] == list(config.READERS.values())
    assert config.card().readers == tuple(config.READERS) == tuple("m%d" % n for n in numbers)


# ---- splits and encoding ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return synthetic.write(tmp_path_factory.mktemp("e7-files"))


def test_tabular_split_is_70_30_within_each_class_and_seeded(files):
    for name, loader, path in (("ckd", data.load_ckd, "data.csv"), ("hcv", data.load_hcv, "hcv+data.zip")):
        table = loader(files / name / path)
        fit, held = data.split(table, CFG)
        assert sorted(fit.ids + held.ids) == list(table.ids) and not set(fit.ids) & set(held.ids)
        for label in set(table.labels):
            n = table.labels.count(label)
            assert fit.labels.count(label) == int(np.floor(0.7 * n + 0.5)) and held.labels.count(label) >= 1
        assert (fit, held) == data.split(table, CFG) == data.load(name, files / name, CFG)
        assert fit.ids != data.split(table, config.tiny(seed=1))[0].ids
        assert all(held.values[i] == table.values[row] for i, row in enumerate(held.ids))


def test_ddxplus_keeps_its_official_splits(files):
    fit, held = data.load("ddxplus", files / "ddxplus", CFG)
    train = data.load_ddxplus(files / "ddxplus", "train", 10 ** 6, np.random.default_rng(0))
    test = data.load_ddxplus(files / "ddxplus", "test", 10 ** 6, np.random.default_rng(0))
    assert len(fit.ids) == CFG.n_fit["ddxplus"] == 60 and len(held.ids) == CFG.n_eval["ddxplus"] == 12
    assert all(fit.values[i] == train.values[row] for i, row in enumerate(fit.ids))
    assert all(held.values[i] == test.values[row] for i, row in enumerate(held.ids))


def table_of(values, kind, name="x", defaults=None, labels=None):
    labels = labels or ["a"] * len(values)
    text = {"features": {name: "X"}, "values": {name: {"p": "P text"}}, "classes": {"a": "class a", "b": "class b"}}
    return data.Table("ckd", (name,), (kind,), (), ("a", "b"), tuple(range(len(values))), tuple(labels),
                      tuple((v,) for v in values), text, defaults or {})


def test_numeric_values_fall_into_at_most_five_quantile_bins_of_the_training_records():
    train = table_of([float(v) for v in range(1, 11)] + [None], "numeric")
    feature = data.fit_encoding(train, CFG).tests[0]
    assert feature.edges == pytest.approx((2.8, 4.6, 6.4, 8.2))                 # the 20, 40, 60, 80% points of 1..10
    assert feature.outcomes == ("bin0", "bin1", "bin2", "bin3", "bin4", UNAVAILABLE)
    assert [feature.token(v) for v in (1.0, 2.0, 3.0, 4.59, 8.0, 9.0, 1000.0, -5.0, None)] == [
        "bin0", "bin0", "bin1", "bin1", "bin3", "bin4", "bin4", "bin0", UNAVAILABLE]
    assert feature.token(feature.edges[0]) == "bin0" and feature.token(feature.edges[-1]) == "bin3"   # an edge closes its bin
    assert [feature.text(t) for t in feature.outcomes] == ["2.8 or below", "above 2.8 to 4.6", "above 4.6 to 6.4", "above 6.4 to 8.2",
                                                           "above 8.2", "not available"]
    empty = data.fit_encoding(table_of([None, None], "numeric"), CFG).tests[0]
    assert empty.outcomes == (UNAVAILABLE,) and empty.token(3.0) == "bin0" and empty.text("bin0") == "recorded"


def test_a_value_most_training_records_share_keeps_a_bin_of_its_own():
    """A 0 to 10 scale that few patients report: every quantile edge is 0, and 0 must still part from the rest."""
    for zeros, rest in ((9, [10.0]), (8, [3.0, 7.0])):
        scale = data.fit_encoding(table_of([0.0] * zeros + rest, "numeric"), CFG).tests[0]
        assert scale.edges == (0.0,) and scale.outcomes == ("bin0", "bin1")       # an edge no record lies under is dropped
        assert scale.token(0.0) == "bin0" and {scale.token(v) for v in rest} == {"bin1"}
        assert (scale.text("bin0"), scale.text("bin1")) == ("0 or below", "above 0") and UNAVAILABLE not in scale.outcomes
    top = data.fit_encoding(table_of([4.0] + [10.0] * 9, "numeric"), CFG).tests[0]           # the same at the largest value
    assert top.edges == (4.0,) and top.outcomes == ("bin0", "bin1") and (top.token(4.0), top.token(10.0)) == ("bin0", "bin1")
    few = data.fit_encoding(table_of([1.0, 2.0, 3.0], "numeric"), CFG).tests[0]              # fewer values than bins
    assert few.edges == pytest.approx((1.4, 2.2)) and few.outcomes == ("bin0", "bin1", "bin2")
    assert all(few.token(v) in few.outcomes for v in (-5.0, 1.5, 1.7, 2.5, 99.0))            # a held-out value always has a bin
    flat = data.fit_encoding(table_of([5.0] * 4, "numeric"), CFG).tests[0]
    assert flat.edges == () and flat.outcomes == ("bin0",) and flat.text("bin0") == "recorded"


def test_categories_keep_their_names_and_a_multi_choice_answer_is_its_set():
    feature = data.fit_encoding(table_of(["q", "p", "q", None], "categorical"), CFG).tests[0]
    assert feature.outcomes == ("p", "q", UNAVAILABLE) and feature.token("z") == "z"          # an unseen category keeps its name
    assert feature.text("p") == "P text" and feature.text("q") == "q" and feature.text(UNAVAILABLE) == "not available"
    from dataclasses import replace
    assert replace(feature, values={"p": ""}).text("p") == "p"                              # an empty text is no continuation
    answers = [("none",), ("b", "a"), ("a",), ("a", "b"), ("none",)]
    chosen = data.fit_encoding(table_of(answers, "set", defaults={"x": "none"}), CFG).tests[0]
    assert chosen.outcomes == ("a", "a|b", "none") and chosen.members == ("a", "b") and chosen.default == "none"
    assert chosen.token(("b", "a")) == "a|b" and chosen.token(("none",)) == "none" and chosen.token(("c", "none", "a")) == "a|c"
    assert chosen.token(("a", "b", "a")) == "a|b"                                           # a value given twice is in the set once
    assert chosen.text("a|p") == "a, P text"


def test_a_dataset_carries_classes_unit_costs_and_its_horizon(files):
    for name, n_tests, context in (("ckd", 24, ()), ("hcv", 12, ()), ("ddxplus", 8, ("AGE", "SEX"))):
        fit, held = data.load(name, files / name, CFG)
        dataset = data.fit_encoding(fit, CFG)
        assert len(dataset.tests) == n_tests and tuple(f.name for f in dataset.context) == context
        assert dataset.cost == pytest.approx([1 / n_tests] * n_tests) and sum(dataset.cost) == pytest.approx(1.0)
        assert dataset.horizon == CFG.horizon[name]
        assert data.Dataset.from_dict(json.loads(json.dumps(dataset.as_dict()))) == dataset
        assert all(set(f.outcomes) == {f.token(row[fit.features.index(f.name)]) for row in fit.values} for f in dataset.tests)
    assert data.fit_encoding(fit, config.tiny(horizon={"ddxplus": 99})).horizon == 8          # never more steps than tests
    assert dataset.classes == ("Anemia", "Bronchitis", "URTI", "Pneumothorax")                # English names, in the source's sorted order
    assert dataset.class_labels == ("Anémie", "Bronchite", "IVRS ou virémie", "Pneumothorax")  # each labelled by its condition_name
    assert dataset.by_name["douleurxx_carac"].kind == "set"


def test_scored_patients_have_one_seeded_order_and_a_stratified_fold(files):
    fit, held = data.load("hcv", files / "hcv", CFG)
    dataset = data.fit_encoding(fit, CFG)
    patients = data.scored(dataset, held, CFG)
    assert patients == data.scored(dataset, held, CFG)
    assert patients.ids == held.ids and [dataset.class_labels[y] for y in patients.y] == list(held.labels)
    assert all(sorted(order) == list(range(12)) for order in patients.orders) and len(set(patients.orders)) > 1
    assert patients.orders != data.scored(dataset, held, config.tiny(seed=3)).orders
    assert set(patients.folds) == set(range(CFG.folds))
    sizes = np.bincount(patients.folds)
    assert sizes.max() - sizes.min() <= 1                                                    # classes are dealt round the folds in turn
    for label in set(patients.y):
        own = np.bincount([f for f, y in zip(patients.folds, patients.y) if y == label], minlength=CFG.folds)
        assert own.max() - own.min() <= 1
    assert patients.tokens[0] == tuple(f.token(v) for f, v in zip(dataset.tests, held.values[0]))
    assert data.Patients.from_dict(json.loads(json.dumps(patients.as_dict()))) == patients


def test_streams_are_separate_by_purpose_and_key():
    draws = {(p, k): config.stream(0, p, *k).random() for p in config.PURPOSES for k in ((), (0,), (1,), (0, 0))}
    assert len(set(draws.values())) == len(draws)
    assert config.stream(0, "behavior", 2, 5).random() == config.stream(0, "behavior", 2, 5).random()
    with pytest.raises(ValueError):
        config.stream(0, "generation")
