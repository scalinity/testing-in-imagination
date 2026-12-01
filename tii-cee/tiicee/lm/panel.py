"""The reader panel: the nine permitted models of AUTHORIZATION.md section 5, at their pinned revisions.

That section is the single source. This table mirrors it, and tests/test_lm_panel.py parses the
section and holds every row here to it. A model is loaded only at its revision; one that has become
gated or relicensed is a BLOCKED item, and the rest of the panel proceeds.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    number: int             # the row of AUTHORIZATION.md section 5
    model_id: str           # Hugging Face id
    revision: str           # pinned commit
    family: str
    billions: float         # parameters, in billions, as that table gives them


PANEL = (
    Model(1, "HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674", "SmolLM", 1.7),
    Model(2, "ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0", "Granite", 2.5),
    Model(3, "microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "Phi", 3.8),
    Model(4, "allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", "OLMo", 7.0),
    Model(5, "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "54641c1611fcff44fa4865626462445e0a153fc7", "Llama", 8.0),
    Model(6, "ibm-granite/granite-3.3-8b-instruct", "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b", "Granite", 8.0),
    Model(7, "allenai/OLMo-2-1124-13B-Instruct", "3a5c85baefbb1896a54d56fe2e76c0395627ddf4", "OLMo", 13.0),
    Model(8, "microsoft/phi-4", "2db69c1c3e91a05d2c64a3185acfbaf36f744e25", "Phi", 14.0),
    Model(9, "allenai/OLMo-2-0325-32B-Instruct", "b96024342a77a69aa0dda815c3454a671f477463", "OLMo", 32.0),
)


def model(number: int) -> Model:
    """The panel model of this number, 1 to 9."""
    for entry in PANEL:
        if entry.number == number:
            return entry
    raise ValueError(f"{number!r} is not a model of the panel")
