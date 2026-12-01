"""W4, the generative sampler on charts (specification 6.2; EXPERIMENT_CARDS/E4.md): model 5, the
policy backbone without fine-tuning, writes K plausible results of the requested test given the
history. This is the published simulate-and-re-query recipe; every draw is written on HiPerGator
and is protected data.

The request. One chat turn: the fixed system message of the backbone's recipe, then INSTRUCTION,
what the history shows (laid out as the hypothesis agent sees it), the requested test and, for a
laboratory panel, the names the panel can report, with semicolons between them since a name may
hold a comma. Nothing else of the admission is given: the caller passes a History, so no
unrevealed result and no label can enter (specification 8.4).

The draws. Each of the K draws is its own request with its own seed, a function of the sampler
seed, the admission's fingerprint, the number of results already provided, the test and the
draw's number, so a draw can be reconstructed and the first 8 or 16 draws are the draws at K = 8
or 16. Sampling is at temperature 1 with at most MAX_TOKENS new tokens.

What a draw becomes (`result`):
  - a laboratory panel is parsed by the names the panel can report, composed under evidence
    identity (results.copy_observed) and rendered in the dataset's own grammar;
  - a written panel that names no laboratory item at all is kept as written and counted
    ("unparsed"): it states no measurement, so there is none for the history to contradict;
  - imaging and the physical examination are kept as written ("plain");
  - a draw is counted "empty" and gives no result (None), so a predictive can hold fewer than K,
    when nothing was written; when evidence identity leaves no item of a parsed panel (all it
    reports is covered by the history and absent there); and when a written panel names an item,
    of this or another panel, without any measurement of the requested panel being readable: kept
    as written it could state a value the history contradicts.
So a laboratory result reaches the reader composed under evidence identity, or naming no item.
A request that with MAX_TOKENS would exceed the engine's context is not sent ("too_long"): all of
its draws are None. Draws keep their numbers, so the first 8 are always draws 0 to 7.
"""
from __future__ import annotations

import hashlib

from tiicee.clinical.results import copy_observed

MAX_TOKENS = 256
INSTRUCTION = ("You are completing the chart of a patient admitted to the emergency department with abdominal symptoms. "
               "Below is what is known about the patient so far. Write one plausible result of the requested test for "
               "this patient, as it would appear in the chart. Write only the result, with no explanation.\n\n")
PANEL_FORMAT = ("Write the result as measurements separated by commas, each as \"Name: value\", "
                "using only these names: {names}.\n")


def content(history, test, panels) -> str:
    """The user message for one requested test at one history."""
    shown = f"Patient History: {history.summary}\n\n" + "\n\n".join(f"{name}: {text}" for name, text in history.provided)
    text = INSTRUCTION + shown + f"\n\nRequested test: {test}\n"
    if test in panels.ids:
        text += PANEL_FORMAT.format(names="; ".join(dict.fromkeys(panels.names[i] for i in panels.ids[test])))
    return text


def draw_seed(seed, fingerprint, provided, test, draw) -> int:
    key = f"{seed}\0w4\0{fingerprint}\0{provided}\0{test}\0{draw}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def result(panels, history, test, written):
    """(result text or None, kind) for one written draw; kind is parsed, unparsed, plain or empty."""
    written = written.strip()
    if not written:
        return None, "empty"
    if test not in panels.ids:
        return written + "\n", "plain"
    drawn = panels.parse(test, written)
    if not drawn:  # no measurement of the panel: free text is kept; a named item is not handed on uncomposed
        return (None, "empty") if panels.names_an_item(written) else (written + "\n", "unparsed")
    items = copy_observed(panels, history, test, drawn)
    return (panels.render(items), "parsed") if items else (None, "empty")  # never the written text: it contradicts the history


class W4:
    def __init__(self, model, sampling_params, system, panels, limit, seed):
        self.model, self.system, self.panels, self.limit, self.seed = model, system, panels, limit, seed
        self.tokenizer, self.params = model.get_tokenizer(), type(sampling_params)

    def prompt(self, history, test) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": content(history, test, self.panels)}],
            tokenize=False, add_generation_prompt=True)

    def draw(self, jobs, k) -> list:
        """For each job (fingerprint, history, test): {"texts": k results in draw order, None where a
        draw gave none, and the counts "parsed", "unparsed", "plain", "empty", "too_long"}. One engine
        call for all of them."""
        found = [{"texts": [None] * k, "parsed": 0, "unparsed": 0, "plain": 0, "empty": 0, "too_long": 0} for _ in jobs]
        prompts, params, owner = [], [], []
        for n, (fingerprint, history, test) in enumerate(jobs):
            prompt = self.prompt(history, test)
            if len(self.tokenizer.encode(prompt)) + MAX_TOKENS > self.limit:
                found[n]["too_long"] = 1
                continue
            for draw in range(k):
                prompts.append(prompt)
                params.append(self.params(temperature=1.0, top_p=1.0, n=1, max_tokens=MAX_TOKENS,
                                          seed=draw_seed(self.seed, fingerprint, len(history.provided), test, draw)))
                owner.append((n, draw))
        outputs = self.model.generate(prompts, sampling_params=params, use_tqdm=False) if prompts else []
        if len(outputs) != len(prompts):
            raise RuntimeError("the engine returned a different number of outputs than it was asked for")
        for (n, draw), output in zip(owner, outputs):
            found[n]["texts"][draw], kind = result(self.panels, jobs[n][1], jobs[n][2], output.outputs[0].text)
            found[n][kind] += 1
        return found
