"""The prefix-sharing plan against a model run one sequence at a time.

The toy model's next-token distribution is a fixed function of the whole context. A row is run the
way tiicee.lm.hf runs it: each token sees the tokens `visible` allows, ordered by their positions.
If the plan gave any token a wrong ancestor, a wrong position or a wrong target, the two would differ.
"""
import hashlib

import numpy as np
import pytest

from tiicee.lm import trie

VOCABULARY = 23


def toy(context) -> np.ndarray:
    """Log probabilities of the next token after a context of token ids."""
    seed = int.from_bytes(hashlib.sha256(",".join(map(str, context)).encode()).digest()[:8], "big")
    logits = np.random.default_rng(seed).normal(size=VOCABULARY)
    return logits - np.log(np.exp(logits).sum())


def one_at_a_time(prompts, continuations) -> np.ndarray:
    return np.array([sum(toy(list(prompt) + list(option[:k]))[option[k]] for k in range(len(option)))
                     for prompt, options in zip(prompts, continuations) for option in options])


def run(row: trie.Row) -> np.ndarray:
    """The row's targets, each read from the context its attention mask and positions define."""
    seen = trie.visible(row.parent)
    values = []
    for node, token in zip(row.node, row.token):
        context = np.flatnonzero(seen[node])
        assert sorted(row.position[context]) == list(range(len(context)))      # a path: one token per depth, none missing
        values.append(toy(row.tokens[context[np.argsort(row.position[context])]])[token])
    return np.array(values)


def planned(prompts, continuations, limit) -> np.ndarray:
    out = np.zeros(sum(len(options) for options in continuations))
    for row in trie.plan(prompts, continuations, limit):
        np.add.at(out, row.slot, run(row))
    return out


def random_requests(rng, n, stems=3):
    """Prompts that share stems of several lengths, with one to five continuations of one to four tokens."""
    roots = [list(rng.integers(0, VOCABULARY, size=rng.integers(3, 9))) for _ in range(stems)]
    prompts, continuations = [], []
    for _ in range(n):
        stem = roots[rng.integers(stems)]
        prompts.append(stem[:rng.integers(1, len(stem) + 1)] + list(rng.integers(0, VOCABULARY, size=rng.integers(0, 6))))
        continuations.append([list(rng.integers(0, VOCABULARY, size=rng.integers(1, 5))) for _ in range(rng.integers(1, 6))])
    return prompts, continuations


@pytest.mark.parametrize("limit", [16, 23, 64, 4096])
@pytest.mark.parametrize("seed", range(6))
def test_the_plan_scores_every_continuation_as_the_model_run_alone_would(seed, limit):
    prompts, continuations = random_requests(np.random.default_rng(seed), 40)
    assert np.allclose(planned(prompts, continuations, limit), one_at_a_time(prompts, continuations), atol=1e-12)


def test_rows_respect_the_limit_and_hold_every_tokens_ancestors():
    prompts, continuations = random_requests(np.random.default_rng(11), 200)
    rows = trie.plan(prompts, continuations, 32)
    assert len(rows) > 3 and max(len(row.tokens) for row in rows) <= 32
    for row in rows:
        assert len(row.tokens) == len(row.parent) == len(row.position)
        assert (row.parent < np.arange(len(row.parent))).all()                  # a parent comes before its child
        roots = row.parent < 0
        assert (row.position[roots] == 0).all() and (row.position[~roots] == row.position[row.parent[~roots]] + 1).all()
        assert len(row.node) == len(row.token) == len(row.slot) > 0
        seen = trie.visible(row.parent)
        assert (seen.sum(1) == row.position + 1).all() and not np.triu(seen, 1).any()


def test_shared_prefixes_are_computed_once():
    prefix = list(range(12))
    prompts = [prefix + [13 + i] for i in range(8)]                              # eight variants of one history
    continuations = [[[1, 2, 3], [1, 2, 4], [5]] for _ in prompts]
    rows = trie.plan(prompts, continuations, 4096)
    assert len(rows) == 1
    # 12 shared tokens, then per variant its own token and the two inner tokens [1, 2] that two continuations share
    assert len(rows[0].tokens) == 12 + 8 * (1 + 2)
    alone = sum(len(p) + len(c) - 1 for p, options in zip(prompts, continuations) for c in options)
    assert alone == 8 * (13 * 3 + 2 + 2 + 0) and len(rows[0].tokens) < alone / 8
    assert np.allclose(planned(prompts, continuations, 4096), one_at_a_time(prompts, continuations))


def test_identical_requests_several_roots_and_single_token_continuations():
    prompts = [[3, 4], [3, 4], [9], [9, 3, 4]]
    continuations = [[[7], [8]], [[7], [8]], [[7, 7, 7]], [[2]]]
    found = planned(prompts, continuations, 5)
    assert np.allclose(found, one_at_a_time(prompts, continuations)) and np.allclose(found[:2], found[2:4])
    rows = trie.plan(prompts, continuations, 4096)
    assert sum(len(row.tokens) for row in rows) == 2 + 1 + 2 + 2                # [3, 4]; [9]; its [7, 7]; its [3, 4]


def test_a_row_without_anything_to_read_is_left_out():
    """Every path ends in something to read unless its request has no continuation at all."""
    prompts, continuations = [[1, 2, 3], [7, 8, 9]], [[[4]], []]
    rows = trie.plan(prompts, continuations, 3)                                  # one row per prompt; the second reads nothing
    assert len(rows) == 1 and list(rows[0].tokens) == [1, 2, 3] and list(rows[0].node) == [2]
    assert trie.plan([[7, 8, 9]], [[]], 3) == []


def test_requests_the_plan_cannot_score_are_refused():
    with pytest.raises(ValueError, match="does not fit"):
        trie.plan([list(range(10))], [[[1, 2]]], 10)                             # eleven tokens on one path
    with pytest.raises(ValueError, match="no tokens"):
        trie.plan([[]], [[[1]]], 8)
    with pytest.raises(ValueError, match="no tokens"):
        trie.plan([[1]], [[[]]], 8)
    with pytest.raises(ValueError, match="one list"):
        trie.plan([[1]], [], 8)
    assert trie.plan([], [], 8) == []
