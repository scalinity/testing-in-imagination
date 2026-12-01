"""The GPU Scorer: a Hugging Face causal language model run by transformers on torch.

Backend. The cluster's GPU runtime (replication-of-original/daniel-escalante/runtime-blackwell) holds
vLLM 0.9.2 and transformers 4.51.1 on torch 2.7.0, and nothing can be installed there. vLLM gives a
continuation's log probability only through prompt_logprobs: every prompt position is recomputed
for every request, a dictionary is built per position, and no prefix is reused. Scoring needs a
forward pass and nothing else, so the model is loaded with transformers, in bf16 at its pinned
revision, and run directly. Nothing is sampled: scoring is a forward pass, generation is greedy.

Two ways to score, equal up to floating point:
  tree    the prefix-sharing plan of tiicee.lm.trie. A row is one forward pass with a
          four-dimensional attention mask (a token attends to its ancestors and itself) and explicit
          position ids (a token's depth). No cache object is carried between passes.
  plain   one right-padded sequence per continuation, the model's ordinary causal pass, slower by
          what the trie saves. It is the reference the E2 bench holds the tree against on every
          model, and the fallback for a model whose tree scores do not agree with it.
Rows stay at 4096 tokens or fewer: attention grows with the square of a row, and a row longer than
a model's native context could change how it scales positions.

Logits are those of the model's own forward call, so whatever it applies after its output layer is
kept (Granite divides its logits by a constant). They are bf16, so a log probability carries bf16's
rounding of the logits; the softmax itself is taken in float32.

A chat prompt must not depend on the day it is rendered, or the parts of one run would score
different prompts. Templates that print a date are given DATE_STRING, and facts() reports whether
the clock still changes a prompt, as tiicee.clinical.backbone does for the training track.
"""
from __future__ import annotations

import hashlib
import re
from unittest.mock import patch

import numpy as np

from tiicee.lm import trie

DATE_STRING = "26 Jul 2024"     # Llama 3.1's own fixed default; templates without a date ignore it
ROW_TOKENS = 4096               # tokens in one tree row
BATCH_TOKENS = 8192             # sequences x longest length in one plain or generation batch
MODES = ("tree", "plain")


def _batches(lengths, budget):
    """Indices, longest first, grouped so that the number of sequences times the longest stays within the budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    start = 0
    while start < len(order):
        count = max(1, budget // max(lengths[order[start]], 1))
        yield order[start:start + count]
        start += count


def clock_changes(render):
    """Whether a rendered prompt depends on the clock, found by rendering it with the chat templates'
    clock moved. None when transformers does not keep that clock where 4.51 does."""
    try:
        from transformers.utils import chat_template_utils as module
    except ImportError:
        return None
    clock = getattr(module, "datetime", None)
    if not isinstance(clock, type):
        return None

    class Moved(clock):
        @classmethod
        def now(cls, tz=None):
            return cls(2001, 2, 3, 4, 5, 6)

    with patch.object(module, "datetime", Moved):
        moved = render()
    return moved != render()


class HFScorer:
    """Satisfies tiicee.lm.scoring.Scorer; generate() adds greedy text for readouts that parse an answer."""

    def __init__(self, model, tokenizer, model_id, revision, mode="tree", row_tokens=ROW_TOKENS, batch_tokens=BATCH_TOKENS):
        import torch

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self._torch = torch
        self.model, self.tokenizer = model, tokenizer
        self.model_id, self.revision, self.mode = model_id, revision, mode
        self.row_tokens, self.batch_tokens = int(row_tokens), int(batch_tokens)
        self.forwarded = 0              # tokens run through the model so far, for throughput
        pad, end = tokenizer.pad_token_id, tokenizer.eos_token_id
        self._pad = pad if pad is not None else end if end is not None else 0

    @classmethod
    def load(cls, model_id, revision, **options):
        """The model and its tokenizer at the pinned revision, in bf16, placed shard by shard on the GPU."""
        import torch
        import transformers

        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("a model is loaded at a full commit, never at a branch or tag")
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, device_map={"": 0})
        return cls(model.eval(), tokenizer, model_id, revision, **options)

    def chat(self, system, user) -> str:
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": user})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, date_string=DATE_STRING)

    # ------------------------------------------------------------------------------ scoring
    def _encode(self, requests):
        """(prompt token ids, per request the token ids of each continuation).

        A continuation's tokens are what joining it to the prompt adds, so they are the tokens the
        model would be scored on. The chat template has already written its special tokens.
        """
        ids = self.tokenizer([r.prompt for r in requests], add_special_tokens=False)["input_ids"]
        joined = [r.prompt + c for r in requests for c in r.continuations]
        joined = self.tokenizer(joined, add_special_tokens=False)["input_ids"] if joined else []
        continuations, at = [], 0
        for i, (request, prompt) in enumerate(zip(requests, ids)):
            found = []
            for _ in request.continuations:
                whole, at = joined[at], at + 1
                if not prompt or whole[:len(prompt)] != prompt or len(whole) == len(prompt):
                    raise ValueError(f"request {i}: a continuation adds no token, or changes how its prompt is tokenized")
                found.append(whole[len(prompt):])
            continuations.append(found)
        return ids, continuations

    def score(self, requests) -> list:
        requests = list(requests)
        if not requests:
            return []
        prompts, continuations = self._encode(requests)
        sizes = [len(found) for found in continuations]
        out = np.zeros(sum(sizes))
        if self.mode == "tree":
            for row in trie.plan(prompts, continuations, self.row_tokens):
                np.add.at(out, row.slot, self._tree(row))
        else:
            self._plain(prompts, continuations, out)
        return np.split(out, np.cumsum(sizes)[:-1])

    def _tree(self, row) -> np.ndarray:
        """The log probability of every target of one row, from one forward pass."""
        torch, device, dtype = self._torch, self.model.device, self.model.dtype
        seen = torch.from_numpy(trie.visible(row.parent)).to(device)
        mask = torch.zeros(seen.shape, dtype=dtype, device=device).masked_fill_(~seen, torch.finfo(dtype).min)
        nodes, which = np.unique(row.node, return_inverse=True)        # a node's distribution is computed once
        with torch.inference_mode():
            logits = self.model(input_ids=torch.from_numpy(row.tokens)[None].to(device), attention_mask=mask[None, None],
                                position_ids=torch.from_numpy(row.position)[None].to(device), use_cache=False).logits[0]
            log_probabilities = torch.log_softmax(logits[torch.from_numpy(nodes).to(device)].float(), dim=-1)
            values = log_probabilities[torch.from_numpy(which).to(device), torch.from_numpy(row.token).to(device)]
        self.forwarded += len(row.tokens)
        return values.double().cpu().numpy()

    def _plain(self, prompts, continuations, out) -> None:
        """Every continuation as its own sequence. Padding sits on the right, where no real token attends to it."""
        torch, device = self._torch, self.model.device
        sequences = [(prompt + option, len(prompt)) for prompt, found in zip(prompts, continuations) for option in found]
        for batch in _batches([len(tokens) for tokens, _ in sequences], self.batch_tokens):
            ids = torch.full((len(batch), len(sequences[batch[0]][0])), self._pad, dtype=torch.long)
            for b, slot in enumerate(batch):
                ids[b, :len(sequences[slot][0])] = torch.tensor(sequences[slot][0])
            with torch.inference_mode():
                logits = self.model(input_ids=ids.to(device), use_cache=False).logits
                for b, slot in enumerate(batch):
                    tokens, start = sequences[slot]
                    at = torch.arange(start - 1, len(tokens) - 1, device=device)   # the position before each continuation token
                    log_probabilities = torch.log_softmax(logits[b, at].float(), dim=-1)
                    out[slot] = float(log_probabilities[torch.arange(len(at), device=device),
                                                        torch.tensor(tokens[start:], device=device)].double().sum())
            self.forwarded += sum(len(sequences[slot][0]) for slot in batch)

    # ------------------------------------------------------------------------------ generation
    def generate(self, prompts, max_new_tokens) -> list:
        """The model's greedy answer to each chat prompt, as text without special tokens."""
        torch, device = self._torch, self.model.device
        prompts = list(prompts)
        if not prompts:
            return []
        encoded = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        answers = [None] * len(prompts)
        for batch in _batches([len(ids) + max_new_tokens for ids in encoded], self.batch_tokens):
            width = len(encoded[batch[0]])
            ids = torch.full((len(batch), width), self._pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for b, i in enumerate(batch):                   # padded on the left, so every prompt ends where its answer begins
                ids[b, width - len(encoded[i]):] = torch.tensor(encoded[i])
                mask[b, width - len(encoded[i]):] = 1
            with torch.inference_mode():
                generated = self.model.generate(
                    input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=False, temperature=None,
                    top_p=None, top_k=None, max_new_tokens=max_new_tokens, pad_token_id=self._pad)
            for b, i in enumerate(batch):
                answers[i] = self.tokenizer.decode(generated[b, width:], skip_special_tokens=True)
            self.forwarded += int(mask.sum()) + (generated.shape[1] - width) * len(batch)
        return answers

    # ------------------------------------------------------------------------------ identity
    def facts(self) -> dict:
        """What a run records about the loaded model: size, precision, chat template, and the clock.
        Names and numbers only, in keys the pipeline's export guard accepts."""
        def probe():
            return self.chat("system", "user")

        def sha256(text):
            return hashlib.sha256(str(text).encode()).hexdigest()

        return {"model_id": self.model_id, "revision": self.revision,
                "dtype": str(self.model.dtype).replace("torch.", ""),
                "parameters": int(sum(p.numel() for p in self.model.parameters())),
                "vocabulary": len(self.tokenizer), "chat_template_sha256": sha256(self.tokenizer.chat_template),
                "chat_probe_sha256": sha256(probe()), "clock_changes": clock_changes(probe),
                "mode": self.mode, "tree_tokens": self.row_tokens, "batch_tokens": self.batch_tokens}
