"""The panel in code against its single source, AUTHORIZATION.md section 5, parsed from the file."""
import re
from pathlib import Path

import pytest

from tiicee.lm import panel

AUTHORIZATION = Path(__file__).resolve().parents[2] / "reports" / "research-advancement" / "AUTHORIZATION.md"


def authorized() -> list:
    """Every numbered row of section 5's first table: (number, model id, billions, family, revision)."""
    text = AUTHORIZATION.read_text()
    section = text[text.index("## 5. Permitted models"):text.index("## 6. ")]
    rows = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 6 or not cells[0].isdigit():
            continue
        model_id = re.match(r"`([^`]+)`", cells[1]).group(1)
        billions = float(re.search(r"([\d.]+) B\Z", cells[2]).group(1))
        revision = re.match(r"`([0-9a-f]{40})`", cells[5]).group(1)
        rows.append((int(cells[0]), model_id, billions, cells[3].split(",")[0].strip(), revision))
    return rows


def test_the_panel_is_the_authorized_table_row_for_row():
    rows = authorized()
    assert [row[0] for row in rows] == list(range(1, 10))           # the parser found the nine rows, in order
    assert [(m.number, m.model_id, m.billions, m.family, m.revision) for m in panel.PANEL] == rows


def test_the_panel_is_what_the_authorization_counts():
    text = AUTHORIZATION.read_text()
    assert "Nine models, five families, sizes from 1.7 B to 32 B." in text
    assert "| Reader panel, E2 | Models 1 to 9 |" in text
    assert len(panel.PANEL) == 9 and len({m.family for m in panel.PANEL}) == 5
    assert (min(m.billions for m in panel.PANEL), max(m.billions for m in panel.PANEL)) == (1.7, 32.0)
    assert len({m.model_id for m in panel.PANEL}) == 9 and len({m.revision for m in panel.PANEL}) == 9


def test_no_banned_family_is_in_the_panel():
    banned = ("qwen", "deepseek", "yi-", "internlm")                 # AUTHORIZATION.md section 5, REPRODUCTION.md D-5
    assert not [m.model_id for m in panel.PANEL if any(name in m.model_id.lower() for name in banned)]


def test_a_model_is_found_by_its_number_and_nothing_else():
    assert panel.model(5).model_id == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"
    assert panel.model(9).revision == "b96024342a77a69aa0dda815c3454a671f477463"
    for unknown in (0, 10, "4"):
        with pytest.raises(ValueError):
            panel.model(unknown)
