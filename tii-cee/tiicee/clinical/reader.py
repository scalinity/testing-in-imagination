"""R1, the trained policy as reader, in its primary form (specification 6.2 and 10.1;
RESEARCH_LEDGER.md, D-PROBE and its amendment A1; data flow F2 of specification 20.4).

The reading of a history is the hypothesis agent's log probability of each canonical continuation
"Hypothesis: d" after the hypothesis prompt of that history: the teacher-forced scoring the
conformance probe ran (probe.score, called here unchanged), on the engine the rollout used.

Prompts. Upstream's hypothesis prompt depends only on the patient history summary and on the
provided results in order. Every prompt here, with or without a substituted result, is built by
the environment's own `_generate_hypothesis`, over a trajectory that carries the history and with
a stand-in model that keeps the prompt and generates nothing. With nothing substituted the prompt
of a logged history must therefore equal the logged one byte for byte, and its token ids must
reproduce the logged digest (launch check 7.4a); `conforms` checks both for each admission and a
departure is an error, never a silently different reading. A substituted result takes its place
in the trajectory's provided results; nothing is written to any logged trajectory.

Readings are unnormalized log scores over the diagnoses, in the order given. The five-parameter
output calibration that turns them into a belief is fitted by cross-fitting in the analysis
(tiicee/experiments/e4/calibration.py), so this module returns scores, not beliefs.

A prompt that with its longest continuation and one generated token would exceed the engine's
context is not scored (None): it is never cut, since that would change it.
"""
from __future__ import annotations

from types import SimpleNamespace

from tiicee.clinical.probe import _ids_digest, score


class _Keep:
    """A model that keeps the prompts it is asked to complete and generates nothing."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        self.prompts = list(prompts)
        return [SimpleNamespace(prompt=prompt, prompt_token_ids=(), outputs=[SimpleNamespace(text="", token_ids=())])
                for prompt in prompts]


class R1:
    def __init__(self, model, environment, trajectory, diseases, sampling_params, limit):
        """`environment` is the environment the rollout ran (replication.shim.prepare_environment) and
        `trajectory` upstream's Trajectory class; `limit` is the engine's context in tokens."""
        self.model, self.environment, self.trajectory = model, environment, trajectory
        self.diseases, self.sampling_params, self.limit = list(diseases), sampling_params, limit
        self.tokenizer, self.special, self.cache = model.get_tokenizer(), None, {}

    def prompts(self, histories) -> list:
        """The hypothesis prompt of each history, built by the environment's own code."""
        trajectories = []
        for history in histories:
            shown = dict(history.provided)
            if any(shown[test] != text for test, text in history.provided):
                raise ValueError("a history shows two different results of one test")
            trajectory = self.trajectory("", shown, history.summary)
            trajectory.provided_tests = [test.lower() for test, _ in history.provided]
            trajectories.append(trajectory)
        keep = _Keep()
        self.environment._generate_hypothesis(trajectories, keep, None, self.tokenizer)
        self.environment.ha_prompt_ids.clear()  # the environment keeps these for training; nothing is trained here
        if len(keep.prompts) != len(trajectories):
            raise RuntimeError("the environment did not build one prompt per history")
        return keep.prompts

    def _ids(self, prompt) -> list:
        return list(self.tokenizer.encode(prompt, add_special_tokens=self.special))

    def conforms(self, logged, rebuilt) -> None:
        """Require that each logged hypothesis step of an admission is one of the prompts rebuilt
        for its real histories, the first of them first, and that its token ids reproduce the logged
        digest. The first admission also settles which of the tokenizer's two encodings the engine
        used; it must then hold for every other one."""
        steps = [step for step in logged if step["role"] == "hypothesis"]
        if not steps or steps[0]["prompt"] != rebuilt[0] or any(step["prompt"] not in rebuilt for step in steps):
            raise RuntimeError("the reader's prompts do not reproduce the rollout's")
        for step in steps:
            for special in ((False, True) if self.special is None else (self.special,)):
                if _ids_digest(self.tokenizer.encode(step["prompt"], add_special_tokens=special)) == step["prompt_ids_sha256"]:
                    self.special = special
                    break
            else:
                raise RuntimeError("the reader's token ids do not reproduce the rollout's")

    def scores(self, prompts) -> list:
        """Per prompt, the log probability of each diagnosis's continuation in `diseases` order, or
        None where the prompt cannot be scored whole. A prompt is scored once, however often asked."""
        if self.special is None:
            raise RuntimeError("the encoding is settled on logged prompts before anything is scored")
        new = [prompt for prompt in dict.fromkeys(prompts) if prompt not in self.cache]
        steps = [{"role": "hypothesis", "index": n, "prompt": prompt, "prompt_ids_sha256": _ids_digest(self._ids(prompt)),
                  "text": "", "token_ids": ()} for n, prompt in enumerate(new)]
        for prompt, record in zip(new, score(self.model, {None: steps}, self.diseases, self.sampling_params, self.limit)):
            found = record["logprobs"]
            self.cache[prompt] = None if found is None else [found[d] for d in self.diseases]
        return [self.cache[prompt] for prompt in prompts]

    def forget(self) -> None:
        """Drop the kept readings (after an admission: its prompts do not recur)."""
        self.cache.clear()
