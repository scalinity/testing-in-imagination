"""Language-model readers of study TII-CEE-1 (specification 6.2: R5 and W4), shared by E2 and E7.

    panel       the nine models of AUTHORIZATION.md section 5, at their pinned revisions
    scoring     ScoreRequest and the Scorer protocol: a chat template and continuation log probabilities
    reader      LMReader, the logit readout over class names, and LMWorldModel, the reader as its own sampler (W4)
    verbalized  the secondary readout: the probabilities a model states in text
    fake        a deterministic Scorer for tests and tiny configurations
    trie        how one score call shares prompt prefixes: a token trie packed into rows (numpy only)
    hf          the GPU Scorer: transformers on torch in bf16, for HiPerGator

Nothing here imports torch or transformers at module level, so `tiicee` stays importable with numpy alone.
"""
