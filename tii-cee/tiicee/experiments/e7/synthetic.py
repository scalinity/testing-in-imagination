"""Small invented files in the three official formats, for the tiny configuration and the tests.

Every value is drawn here from a seeded generator; nothing is copied from a real record. The files
have the layout the download stage leaves (one folder per dataset, the official file names) and the
quirks the loaders must survive: stray whitespace and "?" in the kidney file, quoted fields and NA
in the hepatitis file, default values given explicitly or left out in the DDXPlus patient lists, and
DDXPlus pathologies named in English by the patients and by condition_name in release_conditions.json.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from tiicee.experiments.e7.data import CKD_LABELS, CKD_NUMERIC, HCV_CLASSES, HCV_LABELS

CKD_CATEGORIES = {"sg": ("1.005", "1.010", "1.015", "1.020", "1.025"), "al": ("0", "1", "2", "3", "4", "5"),
                  "su": ("0", "1", "2", "3", "4", "5"), "rbc": ("normal", "abnormal"), "pc": ("normal", "abnormal"),
                  "pcc": ("present", "notpresent"), "ba": ("present", "notpresent"), "htn": ("yes", "no"), "dm": ("yes", "no"),
                  "cad": ("yes", "no"), "appet": ("good", "poor"), "pe": ("yes", "no"), "ane": ("yes", "no")}
EVIDENCES = [       # (name, data_type, question_en, possible values with English meaning, default)
    ("fievre", "B", "Do you have a fever?", {}, False),
    ("toux", "B", "Do you have a cough?", {}, False),
    ("fatigue", "B", "Do you feel unusually tired?", {}, False),
    ("douleurxx", "B", "Do you have pain somewhere?", {}, False),
    ("douleurxx_intens", "C", "How intense is the pain, from 0 to 10?", {v: None for v in range(11)}, 0),
    ("douleurxx_carac", "M", "How would you describe the pain?",
     {"NA": "NA", "sensible": "tender", "lourd": "heavy", "vive": "sharp"}, "NA"),
    ("lesions_peau_couleur", "C", "What color is the rash?", {"NA": "NA", "pale": "pale", "rose": "pink", "rouge": "red"}, "NA"),
    ("trav1", "C", "Have you traveled out of the country in the last 4 weeks?", {"N": "no", "Afrique": "Africa", "Asie": "Asia"}, "N"),
]
HCV_CYCLE = (0, 0, 2, 3, 4, 0, 1, 2, 3, 4)          # class index of successive records: donors most often
# (condition_name, cond-name-eng). The patient files name a pathology in English, and one name is the same in both.
CONDITIONS = [("IVRS ou virémie", "URTI"), ("Pneumothorax", "Pneumothorax"), ("Bronchite", "Bronchitis"), ("Anémie", "Anemia")]


def _ckd_records(rng, n: int) -> list:
    rows = []
    for i in range(n):
        sick = i % 2 == 0
        row = []
        for j, name in enumerate(CKD_LABELS):
            if rng.random() < 0.12:
                row.append("?")
            elif name in CKD_NUMERIC:
                row.append("%.1f" % (50 + 3 * j + (12 if sick else 0) + 8 * rng.standard_normal()))
            else:
                options = CKD_CATEGORIES[name]
                p = np.linspace(2.0, 1.0, len(options)) if sick else np.linspace(1.0, 2.0, len(options))
                row.append(options[int(rng.choice(len(options), p=p / p.sum()))])
        rows.append(row + ["ckd" if sick else "notckd"])
    rows[3][list(CKD_LABELS).index("dm")] = "\tno"          # the stray whitespace of the donated file
    rows[4][list(CKD_LABELS).index("dm")] = " yes"
    rows[5][-1] = "ckd\t" if rows[5][-1] == "ckd" else "notckd\t"
    return rows


def ckd_csv(rows: list) -> str:
    """The records as UCI's CSV: a header, missing values left empty."""
    lines = [",".join([*CKD_LABELS, "class"])]
    return "\n".join(lines + [",".join("" if field == "?" else field for field in row) for row in rows]) + "\n"


def ckd_arff(rows: list) -> str:
    """The same records as the donated ARFF file: wbcc and rbcc for two columns, "?" for missing."""
    names = ["wbcc" if n == "wc" else "rbcc" if n == "rc" else n for n in CKD_LABELS]
    head = ["@relation Chronic_Kidney_Disease", ""]
    head += ["@attribute '%s' %s" % (alias, "numeric" if name in CKD_NUMERIC else "{%s}" % ",".join(CKD_CATEGORIES[name]))
             for alias, name in zip(names, CKD_LABELS)]
    return "\n".join(head + ["@attribute 'class' {ckd,notckd}", "", "@data"] + [",".join(row) for row in rows]) + "\n"


def hcv_csv(rng, n: int) -> str:
    lines = ['"","Category","Age","Sex",' + ",".join('"%s"' % name for name in list(HCV_LABELS)[2:])]
    for i in range(n):
        shift = HCV_CYCLE[i % len(HCV_CYCLE)]
        label = HCV_CLASSES[shift]
        labs = ["NA" if rng.random() < 0.08 else "%.1f" % (30 + 4 * j + 6 * shift + 5 * rng.standard_normal()) for j in range(10)]
        lines.append('"%d","%s",%d,"%s",%s' % (i + 1, label, 25 + int(rng.integers(0, 45)), "mf"[i % 2], ",".join(labs)))
    return "\n".join(lines) + "\n"


def _ddxplus_patients(rng, n: int) -> str:
    lines = ["AGE,DIFFERENTIAL_DIAGNOSIS,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE"]
    for i in range(n):
        k = i % len(CONDITIONS)
        found = [name for j, name in enumerate(("fievre", "toux", "fatigue")) if rng.random() < (0.8 if (j + k) % 3 == 0 else 0.2)]
        if rng.random() < (0.7 if k in (1, 2) else 0.2):
            kinds = sorted(set(rng.choice(["sensible", "lourd", "vive"], size=1 + int(rng.integers(0, 2))).tolist()))
            found += ["douleurxx", "douleurxx_intens_@_%d" % int(rng.integers(1 + 2 * k, 5 + 2 * k))]
            found += ["douleurxx_carac_@_%s" % kind for kind in kinds]
        elif i % 3 == 0:
            found.append("douleurxx_carac_@_NA")              # a default value given explicitly
        if rng.random() < 0.3:
            found.append("lesions_peau_couleur_@_%s" % rng.choice(["pale", "rose", "rouge"]))
        found.append("trav1_@_%s" % rng.choice(["N", "Afrique", "Asie"], p=[0.7, 0.15, 0.15]))
        name = CONDITIONS[k][1]                                 # as the release's patient files do: the English name
        fields = [str(18 + int(rng.integers(0, 60))), '"%s"' % json.dumps([[name, 1.0]], ensure_ascii=False).replace('"', "'"),
                  "MF"[i % 2], name, '"%s"' % repr(found), found[0]]
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


def _zipped(path: Path, member: str, text: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo(member, date_time=(2026, 1, 1, 0, 0, 0)), text.encode("utf-8"))
    path.write_bytes(buffer.getvalue())


def write(root, seed: int = 0, n_ckd: int = 60, n_hcv: int = 60, n_train: int = 80, n_test: int = 40) -> Path:
    """Write the three datasets' files under root/<dataset>/, as the download stage lays them out."""
    root, rng = Path(root), np.random.default_rng(seed)
    for name in ("ckd", "hcv", "ddxplus"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "ckd" / "data.csv").write_text(ckd_csv(_ckd_records(rng, n_ckd)))
    _zipped(root / "hcv" / "hcv+data.zip", "hcvdat0.csv", hcv_csv(rng, n_hcv))
    evidences = {name: {"name": name, "code_question": name.split("_")[0], "question_fr": "", "question_en": question,
                        "is_antecedent": name == "trav1", "default_value": default, "data_type": kind,
                        "value_meaning": {str(v): {"fr": str(v), "en": en} for v, en in values.items() if en is not None},
                        "possible-values": list(values)}
                 for name, kind, question, values, default in EVIDENCES}
    conditions = {fr: {"condition_name": fr, "cond-name-fr": fr, "cond-name-eng": en, "icd10-id": "", "symptoms": {},
                       "antecedents": {}, "severity": 3} for fr, en in CONDITIONS}
    (root / "ddxplus" / "release_evidences.json").write_text(json.dumps(evidences, ensure_ascii=False), encoding="utf-8")
    (root / "ddxplus" / "release_conditions.json").write_text(json.dumps(conditions, ensure_ascii=False), encoding="utf-8")
    _zipped(root / "ddxplus" / "release_train_patients.zip", "release_train_patients", _ddxplus_patients(rng, n_train))
    _zipped(root / "ddxplus" / "release_test_patients.zip", "release_test_patients", _ddxplus_patients(rng, n_test))
    return root
