"""How one score call shares prompt prefixes: a token trie, packed into rows. Numpy only.

Every request contributes the token path of its prompt and, below it, the path of each continuation
without its last token. Paths that begin alike share their nodes, so a token that many prompts begin
with is computed once: across a prompt's continuations, across a history's outcome variants, across
histories. A node's context is the path from the root down to it, whatever else shares its row.

The trie is cut into rows of at most `limit` tokens, in depth-first order. A row opens with the
ancestors of its first node, recomputed there as context, so every node finds its whole path inside
its row. A row is run in one forward pass in which each token attends to its ancestors and itself and
carries its depth as its position (tiicee.lm.hf does this on a GPU; the tests do it with a toy model).

A target is one token of one continuation: the log probability of `token` after the context that
ends at `node`, added to the output entry `slot`. Slots number the continuations of all requests in
order. A request with several continuations reads the first token of each at the same node.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Row:
    tokens: np.ndarray      # [T] token ids
    parent: np.ndarray      # [T] position in this row of each token's parent; -1 for the first token of a sequence
    position: np.ndarray    # [T] depth of each token in its sequence, from 0
    node: np.ndarray        # [M] the row position each target is read at
    token: np.ndarray       # [M] the token whose log probability is read there
    slot: np.ndarray        # [M] the output entry it is added to


def visible(parent) -> np.ndarray:
    """[T, T] booleans: token i may attend to token j when j is i or an ancestor of i."""
    seen = np.zeros((len(parent), len(parent)), dtype=bool)
    for i, p in enumerate(parent):
        if p >= 0:
            seen[i] = seen[p]
        seen[i, i] = True
    return seen


def _trie(prompts, continuations):
    """(token of every node, parent of every node, targets as (node, token, slot) rows)."""
    child, tokens, parents, targets, slot = {}, [], [], [], 0

    def step(node, token):
        found = child.get((node, token))
        if found is None:
            found = child[(node, token)] = len(tokens)
            tokens.append(token)
            parents.append(node)
        return found

    if len(prompts) != len(continuations):
        raise ValueError("one list of continuations per prompt")
    for prompt, options in zip(prompts, continuations):
        if not len(prompt):
            raise ValueError("a prompt has no tokens, so its continuations have no context")
        end = -1
        for token in prompt:
            end = step(end, int(token))
        for option in options:
            if not len(option):
                raise ValueError("a continuation has no tokens")
            node = end
            for k, token in enumerate(option):
                targets.append((node, int(token), slot))
                if k < len(option) - 1:
                    node = step(node, int(token))
            slot += 1
    return tokens, parents, np.array(targets, dtype=np.int64).reshape(-1, 3)


def _depth_first(parents) -> list:
    """Nodes in depth-first order: a node before its descendants, and every subtree in one run."""
    children, roots = [[] for _ in parents], []
    for node, parent in enumerate(parents):
        (children[parent] if parent >= 0 else roots).append(node)
    order, stack = [], roots[::-1]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(children[node][::-1])
    return order


def plan(prompts, continuations, limit: int) -> list:
    """The rows that score these requests, each at most `limit` tokens. Rows with nothing to read are left out.

    prompts holds the token ids of each request's prompt; continuations holds, per request, the token
    ids of each of its continuations.
    """
    tokens, parents, targets = _trie(prompts, continuations)
    depth = [0] * len(tokens)
    for node, parent in enumerate(parents):                     # a parent is always made before its children
        depth[node] = depth[parent] + 1 if parent >= 0 else 0
    row_of, place = np.full(len(tokens), -1), np.zeros(len(tokens), dtype=np.int64)
    rows, members, above, local = [], [], [], {}
    for node in _depth_first(parents):
        if not members or len(members) >= limit:                # open a row with this node's ancestors as context
            if depth[node] + 1 > limit:
                raise ValueError(f"a sequence of {depth[node] + 1} tokens does not fit a row of {limit}")
            chain, ancestor = [], parents[node]
            while ancestor >= 0:
                chain.append(ancestor)
                ancestor = parents[ancestor]
            members = chain[::-1]
            above = list(range(-1, len(members) - 1))           # along the chain each token's parent is the one before it
            local = {member: i for i, member in enumerate(members)}
            rows.append((members, above))
        # The parent is in this row: it came earlier in it, or it is one of the ancestors the row opened with.
        above.append(local[parents[node]] if parents[node] >= 0 else -1)
        local[node] = place[node] = len(members)
        row_of[node] = len(rows) - 1
        members.append(node)
    tokens, depth = np.array(tokens, dtype=np.int64), np.array(depth, dtype=np.int64)
    target_row = row_of[targets[:, 0]]
    out = []
    for r, (members, above) in enumerate(rows):
        here = targets[target_row == r]
        if len(here):
            out.append(Row(tokens[members], np.array(above, dtype=np.int64), depth[members],
                           place[here[:, 0]], here[:, 1], here[:, 2]))
    return out
