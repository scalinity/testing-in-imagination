"""HFScorer on real transformers code, with tiny randomly initialized models and a tokenizer built in memory.

Needs torch, transformers and tokenizers, which tii-cee's own environment does not have: there these
tests are skipped. Nothing is downloaded. The four architectures of the panel are each run once
(Llama for SmolLM2 and Nemotron, Granite, OLMo-2, Phi-3 for both Phi-4 models). The models are float32 on
the CPU; on the cluster the same comparison of tree against plain runs in the E2 bench, on every model
of the panel in bf16.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from tiicee.lm import hf, trie  # noqa: E402
from tiicee.lm.hf import HFScorer  # noqa: E402
from tiicee.lm.scoring import ScoreRequest  # noqa: E402

SPECIAL = ["<pad>", "<s>", "<unk>", "<|system|>", "<|user|>", "<|assistant|>"]
WORDS = ("alpha beta gamma delta one two three four five six seven the result of test is system user "
         "ct mri blood count points to nonspecific unavailable first next record").split()
TEMPLATE = ("<s>{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")
REVISION = "a" * 40
KINDS = ("llama", "granite", "olmo2", "phi3")


def tokenizer(template=TEMPLATE):
    vocabulary = {word: i for i, word in enumerate(SPECIAL + WORDS)}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=core, pad_token="<pad>", bos_token="<s>", eos_token="<s>",
                                                unk_token="<unk>", additional_special_tokens=SPECIAL[3:])
    fast.chat_template = template
    return fast


def model(kind):
    """A two-layer model whose weights are large enough that the context decides the next token."""
    common = dict(vocab_size=len(SPECIAL) + len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=1,
                  initializer_range=0.4)
    config = {"llama": lambda: transformers.LlamaConfig(num_key_value_heads=2, **common),
              "granite": lambda: transformers.GraniteConfig(num_key_value_heads=2, logits_scaling=3.0, **common),
              "olmo2": lambda: transformers.Olmo2Config(**common),
              "phi3": lambda: transformers.Phi3Config(**common)}[kind]()
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(config).eval()


def scorer(kind="llama", mode="tree", **options):
    return HFScorer(model(kind), tokenizer(), "tiny/" + kind, REVISION, mode=mode, **options)


def requests(found):
    """A history's variants: one record, several last lines, the same four class continuations each."""
    record = "the record : first ct points to alpha next mri is unavailable"
    lines = ["next blood count points to beta", "next blood count is nonspecific", "next test is unavailable", ""]
    classes = ("alpha", "beta beta", "gamma delta one", "delta")
    out = [ScoreRequest(found.chat("system", f"{record} {line}".strip()), classes) for line in lines]
    out.append(ScoreRequest(found.chat(None, "the result of ct"), ("points to alpha", "points to beta", "nonspecific")))
    return out


def alone(found, items) -> list:
    """Every continuation scored by itself, with nothing batched, padded or shared."""
    out = []
    for item in items:
        prompt = found.tokenizer(item.prompt, add_special_tokens=False)["input_ids"]
        totals = []
        for continuation in item.continuations:
            whole = found.tokenizer(item.prompt + continuation, add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                logits = found.model(input_ids=torch.tensor([whole])).logits[0].double()
            log_probabilities = torch.log_softmax(logits, dim=-1)
            totals.append(sum(float(log_probabilities[k - 1, whole[k]]) for k in range(len(prompt), len(whole))))
        out.append(np.array(totals))
    return out


def largest_gap(a, b) -> float:
    return max(float(np.abs(x - y).max()) for x, y in zip(a, b))


@pytest.mark.parametrize("kind", KINDS)
def test_tree_and_plain_score_as_the_model_run_alone(kind):
    tree, plain = scorer(kind, "tree"), scorer(kind, "plain")
    items = requests(tree)
    reference = alone(tree, items)
    found_tree, found_plain = tree.score(items), plain.score(items)
    assert [len(x) for x in found_tree] == [4, 4, 4, 4, 3] and found_tree[0].dtype == np.float64
    assert largest_gap(found_tree, reference) < 1e-4 and largest_gap(found_plain, reference) < 1e-4
    assert np.concatenate(reference).std() > 0.5                    # the scores do depend on what is scored
    assert 0 < tree.forwarded < plain.forwarded / 3                  # and the shared record was computed once


@pytest.mark.parametrize("kind", KINDS)
def test_rows_and_batches_of_any_size_give_the_same_scores(kind):
    wide = scorer(kind, "tree")
    items = requests(wide)
    reference = wide.score(items)
    longest = max(len(wide.tokenizer(item.prompt + c, add_special_tokens=False)["input_ids"]) for item in items for c in item.continuations)
    narrow = scorer(kind, "tree", row_tokens=longest)                # a new row for almost every continuation
    assert len(trie.plan(*narrow._encode(items), narrow.row_tokens)) > 4
    assert largest_gap(narrow.score(items), reference) < 1e-4
    assert largest_gap(scorer(kind, "plain", batch_tokens=1).score(items), reference) < 1e-4     # one sequence per batch
    assert scorer(kind).score([]) == []


def test_the_comparison_would_catch_a_wrong_mask_or_wrong_positions(monkeypatch):
    found = scorer("llama")
    items = requests(found)
    reference = found.score(items)
    monkeypatch.setattr(trie, "visible", lambda parent: np.tril(np.ones((len(parent), len(parent)), dtype=bool)))
    assert largest_gap(found.score(items), reference) > 0.05         # every earlier token of the row, not the ancestors
    monkeypatch.undo()

    real = trie.plan
    def shifted(*args):
        return [trie.Row(row.tokens, row.parent, np.arange(len(row.tokens)), row.node, row.token, row.slot) for row in real(*args)]
    monkeypatch.setattr(trie, "plan", shifted)
    assert largest_gap(found.score(items), reference) > 0.05         # a token's place in its row, not its depth


def test_chat_is_one_user_turn_ending_where_the_answer_begins():
    found = scorer()
    assert found.chat("be brief", "the result") == "<s><|system|> be brief <|user|> the result <|assistant|>"
    assert found.chat(None, "the result") == "<s><|user|> the result <|assistant|>"
    assert found.model_id == "tiny/llama" and found.revision == REVISION


def test_a_template_that_prints_a_date_is_given_a_fixed_one():
    dated = ("{% if not date_string is defined %}{% set date_string = strftime_now('%d %b %Y') %}{% endif %}"
             "<s>Today Date: {{ date_string }} " + TEMPLATE[3:])
    fixed = HFScorer(model("llama"), tokenizer(dated), "tiny/llama", REVISION)
    assert hf.DATE_STRING in fixed.chat(None, "x") and fixed.facts()["clock_changes"] is False
    clocked = HFScorer(model("llama"), tokenizer("{{ strftime_now('%Y-%m-%d') }} " + TEMPLATE), "tiny/llama", REVISION)
    assert clocked.facts()["clock_changes"] is True                  # a template that reads the clock whatever it is given


def test_facts_name_the_model_and_its_template():
    found = scorer("granite", "plain")
    facts = found.facts()
    assert facts["model_id"] == "tiny/granite" and facts["revision"] == REVISION and facts["mode"] == "plain"
    assert facts["dtype"] == "float32" and facts["vocabulary"] == len(SPECIAL) + len(WORDS) and facts["parameters"] > 1000
    assert facts["clock_changes"] is False and len(facts["chat_template_sha256"]) == 64
    assert facts["chat_template_sha256"] != HFScorer(found.model, tokenizer(TEMPLATE + " "), "m", REVISION).facts()["chat_template_sha256"]


@pytest.mark.parametrize("kind", KINDS)
def test_generation_is_greedy_and_padding_does_not_change_an_answer(kind):
    found = scorer(kind)
    prompts = [found.chat("system", "the record : first ct points to alpha next mri is unavailable"), found.chat(None, "ct")]
    together = found.generate(prompts, 5)
    assert together == [found.generate([prompt], 5)[0] for prompt in prompts]       # alone, a prompt has no padding
    assert together == found.generate(prompts, 5) and all(len(answer.split()) <= 5 for answer in together)
    first = found.tokenizer(prompts[1], add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        greedy = int(found.model(input_ids=torch.tensor([first])).logits[0, -1].argmax())
    assert (together[1].split() or [""])[0] == (found.tokenizer.decode([greedy], skip_special_tokens=True))
    assert found.generate([], 5) == []


def test_what_cannot_be_scored_or_loaded_is_refused():
    found = scorer()
    with pytest.raises(ValueError, match="changes how its prompt is tokenized"):
        found.score([ScoreRequest("<s><|user|> alp", ("ha",))])       # "alp" + "ha" is the one token "alpha"
    with pytest.raises(ValueError, match="adds no token"):
        found.score([ScoreRequest("<s><|user|> alpha", ("",))])
    with pytest.raises(ValueError, match="mode"):
        scorer(mode="cached")
    with pytest.raises(ValueError, match="full commit"):
        HFScorer.load("tiny/llama", "main")                          # refused before anything is fetched
