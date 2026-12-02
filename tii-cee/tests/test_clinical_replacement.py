"""A layer's replacement of a proposed test (specification 8.5, REVIEW-008): the replaced turn carries
the neutral thought in the assembled text, the token mask, the completion ids and the next prompt,
and an episode in which no layer fires is the unlayered episode byte for byte.

Everything is invented. Three tiers: the replacement by itself; one admission through the
replication's environment and upstream's loop with tim's scripted policy (needs the pinned upstream
checkout, nothing else); and tim's evaluator over its synthetic split (marked `cpu_stack`)."""
import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from test_clinical_support import cpu_stack
from tiicee.clinical import ROOT, TIM, replacement, rollout, sha256, use_prior_studies

use_prior_studies()
from replication import shim  # noqa: E402  (these four need the standard library only)
from tim.actions import Action  # noqa: E402
from tim.fixture import CANARY, KINDS, ScriptedPolicy  # noqa: E402
from tim.guard import FIXED_THOUGHT, Limits, fit  # noqa: E402

UPSTREAM = ROOT / "lacdm" / "upstream"
upstream = pytest.mark.skipif(not (UPSTREAM / "src" / "environment" / "environment.py").is_file(),
                              reason="needs the pinned upstream checkout: git submodule update --init lacdm/upstream")

LIMITS = Limits()
TOKENIZER = shim.ensure_pad_token(shim.MockTokenizer())
ULTRASOUND, CT = Action("test", "Ultrasound"), Action("test", "CT")
TURN = "Thought: I will choose the next step.\nAction: Test\nAction Input: Ultrasound\n"
PROPOSAL = f"Thought: {CANARY} weigh the findings.\nAction: Test\nAction Input: CT\n"  # the scripted policy's first turn
STOP = TOKENIZER.encode("Observation:")

LABS = ["Complete Blood Count", "Basic Metabolic Panel", "Comprehensive Metabolic Panel", "Renal Function Panel",
        "Liver Function Panel", "Urinalysis", "Electrolyte Panel"]
IMAGING, OTHER = ["CT", "MRI", "Radiograph", "Ultrasound"], ["Physical Examination"]
# What upstream's configuration says (configs/environment/la_cdm.yaml, configs/dataset/defaults.yaml).
CFG = SimpleNamespace(
    environment=SimpleNamespace(prompt_template_file=str(UPSTREAM / "prompts" / "decision_agent.txt"),
                                hypothesis_prompt_template_file=str(UPSTREAM / "prompts" / "hypothesis_agent.txt"),
                                max_length=4096, max_steps=13, generate_hypothesis=True,
                                generate_confidence_calibration=True),
    dataset=SimpleNamespace(disease_list=["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"],
                            lab_tests=LABS, imaging_tests=IMAGING, other_tests=OTHER),
    training=SimpleNamespace(seed=7))
RESULTS = {**{test: "not available.\n" for test in LABS + IMAGING}, "CT": "Invented tomographic finding.",
           "Ultrasound": "Invented sonographic finding.", "Physical Examination": "Invented examination."}


@pytest.fixture(autouse=True)
def upstream_constant(monkeypatch):
    """shim.prepare_environment takes one constant from replication.config, a module that imports
    hydra. Where hydra is absent (tii-cee's own environment) the constant is supplied directly, so
    the replication's environment class runs here too."""
    if importlib.util.find_spec("hydra") is None:
        monkeypatch.setitem(sys.modules, "replication.config", SimpleNamespace(UPSTREAM=UPSTREAM))


def generated(prompt_tokens, text, diagnosis=False):
    """A turn as upstream's Trajectory holds it once the engine returned `text`, which ended on the
    stop string (a test) or on the end-of-sequence token (a diagnosis)."""
    trajectory = shim._environment_module().Trajectory("the prompt\n", {}, "invented history")
    ids = TOKENIZER.encode(text) + ([TOKENIZER.eos_token_id] if diagnosis else STOP)
    trajectory.update_output(SimpleNamespace(prompt_token_ids=list(range(1, prompt_tokens + 1)),
                                             outputs=[SimpleNamespace(text=text, token_ids=ids)]), TOKENIZER)
    return trajectory


def state(trajectory) -> dict:
    return {"text": trajectory.text, "token_mask": list(trajectory.token_mask),
            "completion_ids": list(trajectory.completion_ids), "last_completion": trajectory.last_completion}


# ---- the neutral thought ------------------------------------------------------------------------

def test_the_neutral_thought_is_the_fixed_thought_tims_specification_gives_a_planner():
    assert replacement.NEUTRAL_THOUGHT == "I will choose the next step."
    assert FIXED_THOUGHT["wm_rerank"] == FIXED_THOUGHT["g1_replace"] == replacement.NEUTRAL_THOUGHT
    specified = 'use the fixed thought instead: "I will choose the next step." for G1 and the planner'
    assert specified in (TIM / "SPEC.md").read_text()  # step 6 of its decision table, section 3.3
    assert ULTRASOUND.completion(replacement.NEUTRAL_THOUGHT) == TURN


# ---- the replacement by itself: assembled text, token mask, completion ids -----------------------

@upstream
def test_a_replaced_turn_holds_the_neutral_thought_in_text_mask_and_ids():
    trajectory = generated(40, PROPOSAL)
    assert state(trajectory) == {"text": "the prompt\n" + PROPOSAL, "token_mask": [False] * 40 + [True] * 13,
                                 "completion_ids": TOKENIZER.encode(PROPOSAL), "last_completion": PROPOSAL}
    # What REVIEW-008 found: tim's fit keeps the proposal's thought whenever it fits.
    kept, _ = fit(ULTRASOUND, f"{CANARY} weigh the findings.", "wm_rerank", 40, TOKENIZER, LIMITS)
    assert kept == f"Thought: {CANARY} weigh the findings.\nAction: Test\nAction Input: Ultrasound\n"

    assert replacement.replace_action(trajectory, ULTRASOUND, TOKENIZER, LIMITS) is True
    ids = TOKENIZER.encode(TURN)
    assert len(ids) == 15 and STOP[0] not in ids and TOKENIZER.eos_token_id not in ids
    assert state(trajectory) == {"text": "the prompt\n" + TURN, "token_mask": [False] * 40 + [True] * 15,
                                 "completion_ids": ids, "last_completion": TURN}
    assert CANARY not in trajectory.text and "Action Input: CT" not in trajectory.text
    # The same turn as if the policy had generated the replacement itself.
    assert state(trajectory) == state(generated(40, TURN))


@upstream
@pytest.mark.parametrize("proposal, diagnosis", [
    ("Thought: unsure\nno action here\n", False),                                    # malformed
    ("Thought: sure\nAction: Diagnosis\nAction Input: pancreatitis", True),          # ends on the end-of-sequence token
    ("Thought: " + "reasoning " * 300 + "\nAction: Test\nAction Input: CT\n", False),  # far longer than the replacement
])
def test_whatever_the_policy_generated_the_replaced_turn_is_the_same(proposal, diagnosis):
    trajectory = generated(40, proposal, diagnosis)
    assert replacement.replace_action(trajectory, ULTRASOUND, TOKENIZER, LIMITS) is True
    assert state(trajectory) == state(generated(40, TURN))


@upstream
@pytest.mark.parametrize("limits, fitting", [
    (Limits(max_length=60, context=200, completion=200), 6),  # the turn's 15 tokens after a prompt of at most 45
    (Limits(max_length=200, context=60, completion=200), 5),  # and the stop string's one within the context
    (Limits(max_length=200, context=200, completion=16), 12),
    (Limits(max_length=200, context=200, completion=15), 0),  # 15 tokens and the stop string are one too many
])
def test_a_replacement_that_breaks_a_limit_is_not_made_and_the_limits_are_tims(limits, fitting):
    """For every prompt length around a limit: made exactly when tim's fit, given no proposal
    thought, returns a replacement, and then it is that replacement."""
    made = []
    for prompt_tokens in range(40, 52):
        trajectory = generated(prompt_tokens, PROPOSAL)
        before = state(trajectory)
        expected = fit(ULTRASOUND, None, "wm_rerank", prompt_tokens, TOKENIZER, limits)
        made.append(replacement.replace_action(trajectory, ULTRASOUND, TOKENIZER, limits))
        assert made[-1] is (expected is not None)
        if made[-1]:
            assert (trajectory.last_completion, trajectory.completion_ids) == expected
        else:
            assert state(trajectory) == before  # the policy's own turn, untouched
    assert made == [True] * fitting + [False] * (12 - fitting)


@upstream
def test_a_diagnosis_is_never_put_in_place_of_a_proposal():
    trajectory = generated(40, PROPOSAL)
    before = state(trajectory)
    with pytest.raises(ValueError, match="gives a diagnosis is not specified"):
        replacement.replace_action(trajectory, Action("diagnosis", "appendicitis"), TOKENIZER, LIMITS)
    assert state(trajectory) == before


# ---- one admission through the replication's environment: the next prompt, and no layer firing ----

def history(kind):
    return f"Invented admission: two days of abdominal pain with right lower quadrant pain near McBurney point. [script:{kind}]"


def episode(layer=None, policy=None, kind="direct"):
    """One invented admission through the environment the rollout runs (replication/shim.py), with
    every generation logged as the rollout logs it. Returns the environment, the trajectory as the
    episode left it, upstream's output and the prompt log."""
    environment = shim.prepare_environment(CFG)
    if layer is not None:
        environment.__class__ = replacement.layered_class(type(environment), layer, LIMITS)
    seen = []

    class Seen(type(environment)):
        def step(self, trajectory, step, tokenizer):
            seen[:] = [trajectory]
            return super().step(trajectory, step, tokenizer)

    environment.__class__ = Seen
    log = rollout.PromptLog(policy or ScriptedPolicy(), rollout.markers(CFG))
    tokenizer = log.get_tokenizer()
    inputs = environment.construct_prompt([{"patient_id": 1, "patient_history": history(kind), "test_results": dict(RESULTS),
                                           "condition": "appendicitis"}])
    prompts = [tokenizer.apply_chat_template(inputs[0]["prompt"], tokenize=False, add_generation_prompt=True)]
    output = environment.run(prompts, inputs, log, None, tokenizer)
    return SimpleNamespace(environment=environment, trajectory=seen[0], output=output, steps=log.steps)


def at(turn, action):
    return lambda trajectory, step: action if step == turn else None


def decisions(run):
    return [step for step in run.steps if step["role"] == "decision"]


def everything(run) -> dict:
    """All an episode leaves behind: the log of every generation, the trajectory, upstream's output."""
    return {"steps": run.steps, **state(run.trajectory), "requested": run.trajectory.requested_tests,
            "provided": run.trajectory.provided_tests, "diagnosis": run.trajectory.diagnosis,
            "output_ids": run.output.completion_ids, "output_mask": run.output.completion_mask,
            "reward": run.output.reward_function_kwargs, "captured": run.environment.captured,
            "hypotheses": run.output.ha_hypotheses_lists}


class WritesTheReplacement(ScriptedPolicy):
    """The scripted policy, except that at one decision turn it writes the replaced turn itself."""

    def __init__(self, turn):
        super().__init__()
        self.turn = turn

    def _completion(self, kind, turn, cue, prompt_tokens):
        return (TURN, False) if turn == self.turn else super()._completion(kind, turn, cue, prompt_tokens)


@upstream
def test_the_next_prompt_holds_the_replaced_turn_and_its_result_and_nothing_of_the_proposal():
    run = episode(at(0, ULTRASOUND))
    first, second, third = decisions(run)
    assert first["text"] == PROPOSAL and first["token_ids"] == TOKENIZER.encode(PROPOSAL) + STOP  # what the policy generated
    assert run.environment.replacements == [{"t": 0, "test": "Ultrasound", "replaced": True}]

    added = second["prompt"][len(first["prompt"]):]
    assert second["prompt"].startswith(first["prompt"])
    assert added == (TURN + "\nObservation: Invented sonographic finding.\n\n---\n"
                     "The current hypothesis is: appendicitis (confidence: 7)\n")
    assert CANARY not in added and "CT" not in added and "tomographic" not in added
    assert second["prompt_tokens"] == first["prompt_tokens"] + len(TOKENIZER.encode(added))
    reading = [step for step in run.steps if step["role"] == "hypothesis"][1]["prompt"]  # the reader's prompt after the turn
    assert "Ultrasound: Invented sonographic finding." in reading and "tomographic" not in reading

    assert second["text"].endswith("Action: Test\nAction Input: Physical Examination\n")  # the policy goes on from there
    assert third["text"].endswith("Action: Diagnosis\nAction Input: appendicitis")
    assert run.environment.captured == [{"provided_tests": ["ultrasound", "physical examination"],
                                         "requested_tests": ["ultrasound", "physical examination"], "unavailable_requests": []}]
    assert run.trajectory.diagnosis == "appendicitis" and not run.trajectory.invalid


@upstream
def test_the_token_mask_and_completion_ids_of_the_episode_cover_the_replaced_turn_exactly():
    run = episode(at(0, ULTRASOUND))
    turn = TOKENIZER.encode(TURN)
    lengths = [step["prompt_tokens"] for step in decisions(run)]
    written = [turn, *(step["token_ids"][:-1] for step in decisions(run)[1:])]  # without the stop string or end token
    written[-1] = decisions(run)[-1]["token_ids"]                               # the diagnosis keeps its end token
    mask = run.trajectory.token_mask
    assert len(mask) == lengths[-1] + len(written[-1])
    for begin, ids, end in zip(lengths, written, lengths[1:] + [len(mask)]):
        assert mask[begin:begin + len(ids)] == [True] * len(ids) and not any(mask[begin + len(ids):end])
    assert not any(mask[:lengths[0]]) and sum(mask) == sum(len(ids) for ids in written)

    (ids,), (loss_mask,) = run.output.completion_ids, run.output.completion_mask  # what a trainer is handed
    assert ids[:len(turn)] == turn and loss_mask == mask[lengths[0]:] and len(ids) == len(loss_mask)
    assert ids[len(ids) - len(written[-1]):] == written[-1]
    assert run.trajectory.text.count(TURN) == 1 and "Action Input: CT" not in run.trajectory.text


@upstream
@pytest.mark.parametrize("turn", [0, 1])
def test_a_replaced_episode_is_the_episode_of_a_policy_that_wrote_the_replacement_itself(turn):
    replaced, written = episode(at(turn, ULTRASOUND)), episode(policy=WritesTheReplacement(turn))
    assert written.environment.captured[0]["requested_tests"][turn] == "ultrasound"
    generation = decisions(replaced)[turn]["index"]  # the one generation that differs: the policy's own proposal
    assert replaced.steps[generation]["prompt"] == written.steps[generation]["prompt"]
    assert replaced.steps[generation]["text"] != written.steps[generation]["text"] == TURN
    for run in (replaced, written):
        del run.steps[generation]
    assert everything(replaced) == everything(written)  # every later prompt, the text, the mask, the ids


@upstream
@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind not in ("overflow", "obs_overflow", "too_long")])
def test_an_episode_in_which_no_layer_fires_is_the_unlayered_episode(kind):
    plain = episode(kind=kind)
    silent = episode(lambda trajectory, step: None, kind=kind)
    assert everything(silent) == everything(plain) and silent.environment.replacements == []
    assert not hasattr(plain.environment, "replacements")


# What the unlayered episode left behind at commit 2681aff, before tiicee/clinical/replacement.py
# existed: the SHA-256 of everything() as sorted JSON, for an episode that ends in a diagnosis, one
# that runs into the step limit and one whose first turn is malformed.
BEFORE = {"direct": "103e37f183d1791f2045a18e80bde71292041ce052f0a5e5bc9057748f550080",
          "repeat": "a3870aafff00269e4c4e45202b49a8a037b12af688c4b8ec261ce81b188c8eb9",
          "malformed": "574842b3075f71215574cd78aeb2b8308d56338b7a56d3d36fe0bd3c9bed1d0f"}


@upstream
@pytest.mark.parametrize("kind", sorted(BEFORE))
def test_with_no_layer_firing_the_episode_is_the_bytes_it_was_before_the_repair(kind):
    def digest(run):
        return sha256(json.dumps(everything(run), sort_keys=True).encode())

    assert digest(episode(kind=kind)) == BEFORE[kind]
    assert digest(episode(lambda trajectory, step: None, kind=kind)) == BEFORE[kind]


@upstream
def test_a_layer_that_names_the_policys_own_proposal_leaves_the_turn_as_generated():
    plain = episode()
    asked = []

    def same(trajectory, step):
        asked.append(step)
        return [CT, Action("test", "Physical Examination"), Action("diagnosis", "appendicitis")][step]

    agreeing = episode(same)
    assert asked == [0, 1, 2] and agreeing.environment.replacements == []
    assert everything(agreeing) == everything(plain)
    assert decisions(agreeing)[1]["prompt"].count(PROPOSAL) == 1  # the policy's own thought is still there


@upstream
def test_beyond_the_step_limit_the_layer_is_not_asked():
    asked = []
    run = episode(lambda trajectory, step: asked.append(step), kind="repeat")  # CT again, until the environment ends it
    assert len(decisions(run)) == 15 and run.trajectory.invalid
    assert asked == list(range(14))  # upstream ends the episode at step 14 without reading that turn
    assert everything(run) == everything(episode(kind="repeat"))


@upstream
def test_a_replacement_that_does_not_fit_is_recorded_and_the_proposal_is_executed():
    environment = shim.prepare_environment(CFG)
    environment.__class__ = replacement.layered_class(type(environment), at(0, ULTRASOUND), Limits(completion=15))
    environment.replacements = []
    trajectory = generated(40, PROPOSAL)
    trajectory.test_results = {"ct": "Invented tomographic finding."}
    environment.step(trajectory, 0, TOKENIZER)
    assert environment.replacements == [{"t": 0, "test": "Ultrasound", "replaced": False}]
    assert trajectory.requested_tests == ["ct"] and trajectory.text == "the prompt\n" + PROPOSAL + \
        "\nObservation: Invented tomographic finding.\n\n---\n"


# ---- tim's evaluator over its synthetic split: every scripted behaviour, as the rollout runs it ----

@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    from tim import fixture
    return fixture.build(tmp_path_factory.mktemp("replacement") / "baseline") / "prepared"


def tims_v0(baseline, layer=None):
    """tim's evaluator for its unguarded variant over its validation split, every generation
    logged, as tiicee.clinical.rollout runs it; `layer` is installed where an arm would install it,
    on the environment the replication prepares. Returns one record per admission."""
    from unittest.mock import patch

    from replication.config import compose, stream_seed
    from src.dataset.mimic_cdm_dataset import MIMICCDMDataset
    from tim import runner
    cfg = compose("primary", baseline, None, 269)
    cfg.training.seed = stream_seed(stream_seed(269, "val", "policy"), "val", "evaluation")
    d = cfg.dataset
    dataset = MIMICCDMDataset(data_file=str(baseline / "val.csv"), lab_test_mapping_file=str(baseline / "lab_test_mapping.csv"),
                              lab_tests=list(d.lab_tests), imaging_tests=list(d.imaging_tests), other_tests=list(d.other_tests))
    limits = runner.Limits(**runner.CONFIG["limits"])
    log = rollout.PromptLog(ScriptedPolicy(), rollout.markers(cfg))
    records, outputs, prepare = [], [], shim.prepare_environment

    def prepared(cfg):
        environment = prepare(cfg)
        if layer is not None:
            environment.__class__ = replacement.layered_class(type(environment), layer, limits)

        class Observed(type(environment)):
            def run(self, *args, **kwargs):
                output = super().run(*args, **kwargs)
                outputs.append({"completion_ids": output.completion_ids, "completion_mask": output.completion_mask,
                                "replacements": list(getattr(self, "replacements", []))})
                return output

        environment.__class__ = Observed
        return environment

    class Sink:
        done = frozenset()

        def append(self, patient_id, row):
            steps, log.steps = log.steps, []
            records.append({"row": row, "steps": steps, **outputs[-1]})

    with patch.object(shim, "prepare_environment", prepared):
        runner.make_evaluator(runner.VARIANTS["V0"], dataset, None, Sink(), limits)(cfg, None, log, shim.generation_settings(False))
    return records


@upstream
@cpu_stack
def test_tims_unguarded_rollout_under_a_silent_layer_is_the_same_bytes(baseline):
    from tim import fixture
    plain, silent = tims_v0(baseline), tims_v0(baseline, lambda trajectory, step: None)
    assert len(plain) == fixture.SIZES["val"] and {fixture.kind_of(i) for i in range(len(plain))} == set(KINDS)
    assert silent == plain  # tim's rows, every prompt and token id of every role, completion ids and masks
    assert all(record["replacements"] == [] and record["row"]["events"] == [] for record in silent)
    assert {record["row"]["termination"] for record in plain} == {
        "diagnosis", "step_limit", "malformed", "length_completion", "length_observation"}


@upstream
@cpu_stack
def test_a_layer_in_tims_evaluator_replaces_the_test_and_the_log_still_reproduces_tims_digest(baseline):
    def first_test(trajectory, step):
        proposed = trajectory.last_completion.endswith("Action: Test\nAction Input: CT\n")
        return ULTRASOUND if step == 0 and proposed else None

    plain, layered = tims_v0(baseline), tims_v0(baseline, first_test)
    replaced = [i for i, record in enumerate(layered) if record["replacements"]]
    assert len(replaced) >= 4 and all(layered[i] == plain[i] for i in range(len(plain)) if i not in replaced)
    for i in replaced:
        record, row = layered[i], layered[i]["row"]
        assert record["replacements"] == [{"t": 0, "test": "Ultrasound", "replaced": True}]
        assert row["requested_tests"][0] == "ultrasound" and plain[i]["row"]["requested_tests"][0] == "ct"
        assert rollout.generation_digest(record["steps"]) == row["generation_digest"]  # what the policy generated
        first, second = decisions(SimpleNamespace(steps=record["steps"]))[:2]
        assert first == decisions(SimpleNamespace(steps=plain[i]["steps"]))[0]
        assert second["prompt"].startswith(first["prompt"] + TURN + "\nObservation: ")
        assert record["completion_ids"][0][:15] == TOKENIZER.encode(TURN)
        assert len(record["completion_ids"][0]) == len(record["completion_mask"][0])


@upstream
@cpu_stack
def test_the_replacement_is_tims_own_rewrite_with_the_fixed_thought():
    from tim.runner import replace
    ours, tims = generated(40, PROPOSAL), generated(40, PROPOSAL)
    assert replacement.replace_action(ours, ULTRASOUND, TOKENIZER, LIMITS) is True
    replace(tims, *fit(ULTRASOUND, None, "wm_rerank", 40, TOKENIZER, LIMITS))
    assert state(ours) == state(tims)
