"""The members' pages translate what the server refuses: by its exact words, so they must match."""

import re
from pathlib import Path

import pytest

API = Path(__file__).parents[1]
SERVER = "".join(p.read_text(encoding="utf-8") for p in (
    API / "app.py", API / "club_site.py", API.parent / "cv" / "review.py"))
SERVER = SERVER.replace("{MAX_RALLY_S:.0f}", "300")


@pytest.mark.parametrize("page", ["report.html", "review.html"])
def test_translated_refusals_are_the_servers_words(page):
    html = (API / "static" / page).read_text(encoding="utf-8")
    en, vi = (set(re.findall(r'"([^"]+)":\s*"', block))
              for block in re.findall(r"\brefused: \{(.*?)\}", html, re.DOTALL))
    assert vi and en <= vi
    for words in vi:
        assert f'"{words}"' in SERVER, words
