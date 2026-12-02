"""Replacing the test a policy proposed (specification 8.5, REVIEW-008), for the arms whose layer
requests another test than the policy's (E5: A2, A3, A4).

A replaced action carries the neutral thought and no other. The turn a policy generates holds a
thought written for the action it proposed, and the next prompt embeds that turn, so a replacement
that kept the thought would hand the policy reasoning about a test it was never given. tim's guard
builds a replacement with tim/guard.py's fit, which tries the proposal's thought first and its
fixed thought only when that does not fit (tim's SPEC.md 3.3 step 6). Here the proposal's thought
is never a candidate: replace_action takes no thought.

NEUTRAL_THOUGHT is the fixed thought tim specifies for a planner's replacement: SPEC.md 3.3 step 6
of cdm-extension/daniel-escalante, and section 2.2 of the content specification that REVIEW-008
cites (SPEC_CONTENT_WM.md at commit acf5254). Which thought a replacement that gives a diagnosis
would carry is not specified (tim's guard has a second fixed thought, for its budget commit), so
replace_action refuses one.

layered_class is where a layer acts in the agent loop: before the environment reads a turn. A turn
the layer leaves alone is executed exactly as it was generated, so an episode in which no layer
fires is the unlayered episode byte for byte.

An action is a tim Action (tim/actions.py); limits are tim's Limits (tim/guard.py). Nothing of tim
or the replication is imported here, and neither is changed.
"""
from __future__ import annotations

NEUTRAL_THOUGHT = "I will choose the next step."


def replace_action(trajectory, action, tokenizer, limits) -> bool:
    """Make the turn the policy just generated a request for `action`, a test, under the neutral
    thought. The trajectory's text, token mask, completion ids and last completion become what
    they would be had the policy generated that completion itself (tim/runner.py's replace).
    Returns False, with the trajectory untouched, when the replacement breaks a limit: the three
    checks of tim/guard.py's fit, for the one thought there is."""
    if action.kind != "test":
        raise ValueError("the thought of a replacement that gives a diagnosis is not specified (specification 8.5)")
    text = action.completion(NEUTRAL_THOUGHT)
    ids = tokenizer.encode(text, add_special_tokens=False)
    prompt = len(trajectory.output.prompt_token_ids)
    generated = len(ids) + len(tokenizer.encode("Observation:", add_special_tokens=False))  # with the stop string
    if generated > limits.completion or prompt + len(ids) > limits.max_length or prompt + generated > limits.context:
        return False
    kept = len(trajectory.token_mask) - len(trajectory.completion_ids)
    trajectory.token_mask = trajectory.token_mask[:kept] + [True] * len(ids)
    trajectory.text = trajectory.text[:len(trajectory.text) - len(trajectory.last_completion)] + text
    trajectory.completion_ids, trajectory.last_completion = list(ids), text
    return True


def layered_class(base, layer, limits):
    """`base`, an environment class of the replication (replication/shim.py, prepare_environment),
    asking `layer(trajectory, step)` before it reads each turn. The layer returns the test to
    request, as a tim Action, or None.

    The turn stands as generated when the layer returns None or the action the policy itself
    proposed. Otherwise the proposal is replaced under the neutral thought, and the environment
    acts on the replacement. `replacements` lists those of the episode in progress, each
    {"t": step, "test": name, "replaced": bool}; where "replaced" is False the replacement did not
    fit and the policy's own proposal was executed."""

    class Layered(base):
        def run(self, *args, **kwargs):
            self.replacements = []
            return super().run(*args, **kwargs)

        def step(self, trajectory, step, tokenizer):
            # Beyond the step limit the environment ends the episode without reading the turn.
            action = layer(trajectory, step) if step <= self.max_steps else None
            if action is not None:
                valid, kind, name = self.parse_actions_and_check_validity(trajectory)
                if not (valid and (kind, name) == (action.kind, action.name.lower())):
                    self.replacements.append({"t": step, "test": action.name,
                                              "replaced": replace_action(trajectory, action, tokenizer, limits)})
            return super().step(trajectory, step, tokenizer)

    Layered.__name__ = Layered.__qualname__ = f"Layered{base.__name__}"
    return Layered
