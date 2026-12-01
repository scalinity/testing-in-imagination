"""Shared stand-ins for the E4 tests. Everything here is invented; no patient data exists locally.

A small chart world in the formats the real one has: six tests (three laboratory panels, two of
which share items, two imaging tests and the physical examination), four diagnoses, a split file
with the real column names, and a stand-in for upstream's dataset over it. The engine stand-in
scores the four canonical continuations from cue words in the prompt, causally, as vLLM's prompt
log probabilities would be laid out, and writes sampler results from a seeded generator.
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
import re
from types import SimpleNamespace

CLASSES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")
LAB_TESTS = ("Complete Blood Count", "Basic Metabolic Panel", "Comprehensive Metabolic Panel")
IMAGING_TESTS = ("CT", "Ultrasound")
OTHER_TESTS = ("Physical Examination",)
TESTS = LAB_TESTS + IMAGING_TESTS + OTHER_TESTS
TEST_IDS = {"Complete Blood Count": [51301], "Basic Metabolic Panel": [50983, 50971],
            "Comprehensive Metabolic Panel": [50983, 50971, 50861]}
ID_TO_NAME = {51301: "White Blood Cells", 50983: "Sodium", 50971: "Potassium", 50861: "Alanine Aminotransferase"}
CUES = {"appendicitis": "mcburney", "cholecystitis": "murphy", "diverticulitis": "sigmoid", "pancreatitis": "lipase"}
COSTS = {"complete blood count": 0.01, "basic metabolic panel": 0.03, "comprehensive metabolic panel": 0.06,
         "ct": 0.13, "ultrasound": 0.12, "physical examination": 0.03}
COLUMNS = ["Patient ID", "Patient History", "Patient History Summary", "Physical Examination",
           "Laboratory Tests", "Radiology", "Label"]
UNAVAILABLE = "not available.\n"
HYPOTHESIS_TEMPLATE = "You hypothesise.\nHere is the available information on the patient:\n{provided_test_results}"


def chart(index, first_id=1000, seed=0) -> dict:
    """One invented admission: its file columns and the texts the dataset would render."""
    rng = random.Random(f"{seed}:{first_id}:{index}")
    label = CLASSES[index % 4]
    cue = CUES[label] if rng.random() < 0.8 else CUES[rng.choice(CLASSES)]
    labs = {}
    if index % 5 != 0:
        labs[51301] = f"{8 + 4 * CLASSES.index(label) + rng.randint(0, 2)}.0 K/uL"
    if index % 3 != 0:
        labs[50983], labs[50971] = f"{135 + rng.randint(0, 9)} mEq/L", f"{3 + rng.randint(0, 2)}.{rng.randint(0, 9)} mEq/L"
    if index % 4 != 3:
        labs[50861] = f"{20 * (1 + CLASSES.index(label)) + rng.randint(0, 9)} IU/L"
    results = {}
    for panel in LAB_TESTS:
        items = [(i, labs[i]) for i in TEST_IDS[panel] if i in labs]
        results[panel] = ", ".join(f"{ID_TO_NAME[i]}: {value}" for i, value in items) + "\n" if items else UNAVAILABLE
    results["CT"] = UNAVAILABLE if index % 6 == 5 else f"Invented findings with a {cue} sign, case {index}.\n"
    results["Ultrasound"] = UNAVAILABLE if index % 2 else f"Invented sonography, {cue} noted.\n"
    results["Physical Examination"] = f"Invented examination {first_id + index}, tender near the {cue if rng.random() < 0.5 else 'abdomen'}.\n"
    return {"patient_id": first_id + index, "label": label, "labs": labs, "results": results,
            "summary": f"Invented history {first_id + index}, pain for {1 + index % 5} days."}


def charts(count, first_id=1000, seed=0) -> list:
    return [chart(i, first_id, seed) for i in range(count)]


def split_bytes(admissions) -> bytes:
    """A split file as pandas writes one, holding these admissions."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for a in admissions:
        writer.writerow([a["patient_id"], "Invented history", a["summary"], a["results"]["Physical Examination"],
                         repr(a["labs"]), "[]", a["label"]])
    return buffer.getvalue().encode("utf-8")


class Dataset:
    """Upstream's MIMICCDMDataset as far as E4 reads it: items, test_ids, id_to_name, all_tests."""

    test_ids, id_to_name, all_tests = TEST_IDS, ID_TO_NAME, list(TESTS)

    def __init__(self, admissions):
        self.admissions = list(admissions)

    def __len__(self):
        return len(self.admissions)

    def __getitem__(self, index):
        a = self.admissions[index]
        return {"patient_id": a["patient_id"], "patient_history": a["summary"], "condition": a["label"],
                "test_results": dict(a["results"])}


def records_of(admissions) -> list:
    from tiicee.clinical import results
    return results.records(split_bytes(admissions), Dataset(admissions))


class Tokenizer:
    """One token per word or newline, reversible enough for digests; `special` adds a leading 0."""

    eos_token, eos_token_id = "<eos>", 1

    def encode(self, text, add_special_tokens=True):
        ids = [2 + int(hashlib.sha256(word.encode()).hexdigest()[:7], 16) for word in re.findall(r"\S+|\n", text)]
        return ([0] if add_special_tokens else []) + ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def cue_scores(prompt) -> dict:
    """The stand-in policy's log score of each diagnosis for a prompt: more for each of its cue words."""
    return {d: -3.0 + 1.5 * prompt.lower().count(CUES[d]) - 0.1 * len(d) / 14 for d in CLASSES}


class Engine:
    """vLLM's part: prompt log probabilities for scoring requests, seeded text for sampling requests.

    Scoring is causal: a position's log probability depends only on the tokens before it. The
    prompt's own text is looked up from its token ids, which the stand-in keeps as it encodes.
    """

    def __init__(self, scores=cue_scores, write=None):
        self.tokenizer, self.scores, self.write = Tokenizer(), scores, write or self._write
        self.texts, self.scored, self.sampled, self.calls = {}, [], [], 0
        encode = self.tokenizer.encode

        def remembering(text, add_special_tokens=True):
            ids = encode(text, add_special_tokens)
            self.texts[tuple(ids)] = text
            return ids

        self.tokenizer.encode = remembering
        self.continuation = {d: encode(f"Hypothesis: {d}", False) for d in CLASSES}

    def get_tokenizer(self):
        return self.tokenizer

    @staticmethod
    def _write(prompt, seed):
        rng = random.Random(seed)
        test = prompt.rsplit("Requested test: ", 1)[1].split("\n", 1)[0]
        if test in TEST_IDS:
            return ", ".join(f"{ID_TO_NAME[i]}: {rng.randint(1, 99)} units" for i in TEST_IDS[test])
        return f"Invented result with a {CUES[rng.choice(CLASSES)]} sign."

    def generate(self, requests, sampling_params=None, use_tqdm=False):
        self.calls += 1
        outputs = []
        for position, request in enumerate(requests):
            if isinstance(request, dict):  # scoring: prompt ids followed by one continuation
                ids = request["prompt_token_ids"]
                (disease, tail), = [(d, c) for d, c in self.continuation.items() if ids[-len(c):] == c]
                prompt = self.texts[tuple(ids[:-len(tail)])]
                self.scored.append(prompt)
                start = len(ids) - len(tail)
                outputs.append(SimpleNamespace(prompt_logprobs=[None] + [
                    {token: SimpleNamespace(logprob=0.0 if j < start else -0.25 if j == start
                                            else self.scores(prompt)[disease] + 0.25)}
                    for j, token in enumerate(ids) if j > 0]))
            else:  # sampling: one written result per request, from its own seed
                params = sampling_params[position] if isinstance(sampling_params, list) else sampling_params
                self.sampled.append((request, params.seed))
                text = self.write(request, params.seed)
                outputs.append(SimpleNamespace(prompt=request, prompt_token_ids=self.tokenizer.encode(request),
                                               outputs=[SimpleNamespace(text=text, token_ids=tuple(self.tokenizer.encode(text, False)),
                                                                        finish_reason="stop", stop_reason=None)]))
        return outputs


class Sampling:
    """vLLM's SamplingParams as far as the stages build it."""

    def __init__(self, **options):
        self.__dict__.update(options)

    def __eq__(self, other):
        return isinstance(other, Sampling) and self.__dict__ == other.__dict__


class Environment:
    """Upstream's Environment._generate_hypothesis as far as the prompt goes: the same string
    assembly over a trajectory's provided tests, the chat template, one generation call."""

    def __init__(self, system="fixed system message"):
        self.hypothesis_prompt_template, self.system = HYPOTHESIS_TEMPLATE, system
        self.ha_prompt_ids, self.generate_confidence_calibration = [], True

    def _generate_hypothesis(self, trajectories, model, sampling_params, processing_class):
        prompts = []
        for t in trajectories:
            text = f"Patient History: {t.patient_history}\n\n"
            text += "\n\n".join(f"{t.test_results_lower_to_original[test]}: {t.test_results[test]}" for test in t.provided_tests)
            prompts.append(processing_class.apply_chat_template(
                [{"role": "system", "content": self.system},
                 {"role": "user", "content": self.hypothesis_prompt_template.format(provided_test_results=text)}],
                tokenize=False, add_generation_prompt=True))
        outputs = model.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
        for t, output in zip(trajectories, outputs):
            t.hypothesis.append("unknown")
            t.hypothesis_prompt.append(output.prompt)
        self.ha_prompt_ids.extend(output.prompt_token_ids for output in outputs)
        return [t.text for t in trajectories]


class Trajectory:
    """Upstream's Trajectory as far as the hypothesis prompt reads it."""

    def __init__(self, text, test_results, patient_history):
        self.text, self.patient_history, self.error = text, patient_history, False
        self.test_results = {k.lower(): v for k, v in test_results.items()}
        self.test_results_lower_to_original = {k.lower(): k for k in test_results}
        self.provided_tests, self.hypothesis, self.hypothesis_prompt, self.confidence = [], [], [], []


def digest(ids) -> str:
    return hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()


def reader(engine=None, limit=4352):
    """An R1 over the stand-ins: (reader, engine, environment)."""
    from tiicee.clinical.reader import R1
    engine, environment = engine or Engine(), Environment()
    return R1(engine, environment, Trajectory, CLASSES, Sampling(temperature=0.0), limit), engine, environment


# ---- an invented unguarded rollout in the formats tiicee.clinical.rollout and .probe write ----

NEMOTRON, GRANITE = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "ibm-granite/granite-3.3-8b-instruct"
VERDICTS = {"track_selection": {"verdict": "stateful"}, "variant_selection": {"verdict": "shrink-only"},
            "repair_present": {"verdict": True}, "usable_outside": {"verdict": False}}
DATA_USE = "# check\n\nF1 PASSES. Every answer is read.\n\nF2 PASSES. Every answer is read.\n"


def write_lines(path, values):
    import json
    path.write_text("".join(json.dumps(value, sort_keys=True) + "\n" for value in values))


def script(index, record) -> list:
    """The tests an invented policy requests for an admission, in order: none to three, any of them
    possibly unavailable."""
    return [TESTS[(index + step * 5) % len(TESTS)] for step in range(index % 4)]


def rollout(directory, admissions, policy, special=False, answer=None, tolerance=True):
    """Write a policy's invented rollout and probe outputs under `directory`; return its roles."""
    import json
    from tiicee.clinical import sha256
    from tiicee.pipeline.util import tree_digest
    directory.mkdir(parents=True, exist_ok=True)
    r1, engine, _ = reader()
    records, data = records_of(admissions), split_bytes(admissions)
    (directory / "adapter").mkdir()
    (directory / "adapter" / "adapter_config.json").write_text(json.dumps({"policy": policy.name}))
    entries, rows, scores = [], [], []
    for index, record in enumerate(records):
        steps, provided, requested, hypotheses, error = [], [], [], [], False

        def log(role, prompt, text):
            steps.append({"index": len(steps), "turn": sum(s["role"] == "decision" for s in steps), "role": role, "prompt": prompt,
                          "prompt_sha256": sha256(prompt.encode()), "prompt_tokens": len(engine.tokenizer.encode(prompt, special)),
                          "prompt_ids_sha256": digest(engine.tokenizer.encode(prompt, special)),
                          "token_ids": engine.tokenizer.encode(text, False), "text": text, "finish_reason": "stop", "stop_reason": None})

        for test in [*script(index, record), None]:
            if not error:
                (prompt,) = r1.prompts([record.at(provided)])
                found = cue_scores(prompt)
                hypotheses.append(max(CLASSES, key=found.get))
                scores.append({"patient_id": record.patient_id, "index": len(steps), "stored": hypotheses[-1], "logprobs": found,
                               "canonical": True, "too_long": False})
                log("hypothesis", prompt, f"Hypothesis: {hypotheses[-1]}\nConfidence: 7")
            log("decision", f"You decide. Context: {record.summary} turn {len(requested)}", "Thought: x\nAction: y")
            if test is not None:
                requested.append(test)
                error = not record.available(test) or test in provided
                if record.available(test) and test not in provided:
                    provided.append(test)
        prediction = None if index % 7 == 3 else (answer(index, record, hypotheses) if answer else hypotheses[-1])
        rows.append({"patient_id": record.patient_id, "label": record.label, "prediction": prediction, "raw_prediction": prediction,
                     "provided_tests": [t.lower() for t in provided], "requested_tests": [t.lower() for t in requested],
                     "unavailable_requests": [t.lower() for t in requested if not record.available(t)],
                     "hypotheses": hypotheses, "confidences": [0.7] * len(hypotheses), "variant": "V0",
                     "termination": "diagnosis" if prediction else "malformed", "n_turns": len(requested) + 1})
        entries.append({"fingerprint": record.fingerprint, "patient_id": record.patient_id, "steps": steps})
    (directory / "split.csv").write_bytes(data)
    (directory / "lab_test_mapping.csv").write_text("itemid,label,corresponding_ids\n")
    write_lines(directory / "steps.jsonl", entries)
    write_lines(directory / "rows.jsonl", rows)
    write_lines(directory / "v1_rows.jsonl", [{**row, "variant": "V1", "prediction": row["prediction"] or row["hypotheses"][-1]} for row in rows])
    write_lines(directory / "scores.jsonl", scores)
    (directory / "rollout.json").write_text(json.dumps({
        "split_sha256": sha256(data), "adapter_sha256": tree_digest(directory / "adapter")[0], "seed": policy.seed,
        "backbone": {"nemotron": NEMOTRON, "granite": GRANITE}[policy.backbone]}))
    total = sum(len(entry["steps"]) for entry in entries)
    report = {"stage": "probe", "backbone": policy.backbone, "seed": policy.seed, "admissions": len(records), "steps": total,
              "replayed": total, "rebuilt_identical": total, "confidence_other_pair": 0, "token_digests_identical": total,
              "v0_identical": len(records), "admissions_with_unused_steps": 0, "hypothesis_steps": len(scores),
              "aligned": len(scores), "matched": len(scores), "rate": 1.0, "canonical_tokens": len(scores),
              "unscoreable_length": 0, "outcome": "conforms"}
    if tolerance:
        report["tolerance_nats"] = 0.001
    (directory / "probe.json").write_text(json.dumps(report))
    files = {"split": "split.csv", "lab_test_mapping": "lab_test_mapping.csv", "adapter": "adapter", "steps": "steps.jsonl",
             "v0_rows": "rows.jsonl", "v1_rows": "v1_rows.jsonl", "probe_report": "probe.json", "probe_scores": "scores.jsonl"}
    return {policy.role(role): directory / name for role, name in files.items()}


def study_roles(directory) -> dict:
    import json
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "E4.md").write_text("# E4: clinical evidence replay\n")
    (directory / "DATA_USE_CHECK.md").write_text(DATA_USE)
    (directory / "verdicts.json").write_text(json.dumps(VERDICTS))
    return {"card": directory / "E4.md", "data_use_check": directory / "DATA_USE_CHECK.md", "e1_verdicts": directory / "verdicts.json"}


# ---- a replay stage over the stand-ins ----

def recipe_cfg():
    """The composed configuration as far as the replay reads it."""
    return SimpleNamespace(
        environment=SimpleNamespace(system_prompt="fixed system message", max_length=4096),
        training=SimpleNamespace(max_completion_length=256), dataset=SimpleNamespace(disease_list=list(CLASSES)),
        reward_function=SimpleNamespace(reward_functions=[
            {"_target_": "src.reward_function.diagnosis_reward.DiagnosisReward"},
            {"_target_": "src.reward_function.test_cost_reward.TestCostReward", "test_cost": {t: -c for t, c in COSTS.items()}}]),
        evaluation=SimpleNamespace(test_costs_usd={t: round(c * 10000) for t, c in COSTS.items()}))


class Engines:
    """Stands in for replay.with_engine: one new Engine per call, as each call is one process's engine."""

    def __init__(self, charts_of, on_admission=None):
        self.charts_of, self.calls, self.engines = charts_of, [], []

    def __call__(self, ctx, policy, backbone, adapter, seed, evaluator):
        engine = Engine()
        self.calls.append((policy.name, backbone.key, None if adapter is None else str(adapter)))
        self.engines.append(engine)
        evaluator(recipe_cfg(), Dataset(self.charts_of[policy.name]), engine, Sampling(temperature=0.0))


def cohort_stage(tmp_path, monkeypatch, cohort="P", sizes=10, train=48, stage_id=None, args=None, data_use=None):
    """Everything a replay stage of `cohort` binds, over invented charts: (make_ctx, engines, charts_of, roles)."""
    from test_clinical_support import context, rollout_environment
    from tiicee.clinical import reference
    from tiicee.experiments.e4 import config, fit, replay
    rollout_environment(monkeypatch)
    monkeypatch.setattr(reference, "DIM", 64)
    monkeypatch.setattr(reference, "MAX_ITER", 40)
    training = records_of(charts(train, first_id=1000))
    roles, charts_of = study_roles(tmp_path / "study"), {}
    if data_use is not None:
        roles["data_use_check"].write_text(data_use)
    for number, policy in enumerate(config.policies(cohort)):
        charts_of[policy.name] = charts(sizes, first_id=50000 + (1000 * number if cohort == "X" else 0), seed=3)
        roles.update(rollout(tmp_path / policy.name, charts_of[policy.name], policy))
        fit_dir = tmp_path / policy.name / "fit"
        fit_dir.mkdir()
        fit.fit(training, TESTS, set(), 7, fit_dir, n_boot=50)
        roles[policy.role("fit")] = fit_dir
    if cohort == "B":
        roles["backbone_overlay"] = "tii-cee/clinical_configs/backbone/granite_3_3_8b.yaml"
    engines = Engines(charts_of)
    monkeypatch.setattr(replay, "with_engine", engines)
    monkeypatch.setattr(replay, "environment_of", lambda cfg: (Environment(), Trajectory))
    stage_id = stage_id or f"e4-replay-{cohort.lower()}"

    def make_ctx():
        return context(tmp_path, stage_id, args or ["--cohort", cohort], roles, {"sampler": 3})

    return make_ctx, engines, charts_of, roles
