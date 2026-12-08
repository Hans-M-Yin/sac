"""Offline unit tests for rich HTML table/list parsing and Track A/B mining logic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.html_blocks import extract_wiki_blocks
from sac.schemas import SetMember
from sac.set_miner import (
    TrackACategoryMiner,
    TrackBArticleMiner,
    _guess_entity_column,
    make_natural_set_name,
    normalize_title_stem,
    verify_member_grounding,
)


SAMPLE_AWARD_HTML = """
<h2>Awards</h2>
<table class="wikitable sortable">
  <tr><th>Category</th><th>Film</th><th>Result</th></tr>
  <tr>
    <td rowspan="2"><a href="/wiki/Best_Picture">Best Picture</a></td>
    <td style="background:#FAEB86;"><b><a href="/wiki/Film_Alpha">Film Alpha</a> ‡</b></td>
    <td class="table-yes">Won</td>
  </tr>
  <tr>
    <td><a href="/wiki/Film_Beta">Film Beta</a></td>
    <td>Nominated</td>
  </tr>
  <tr><th colspan="3">Acting Awards</th></tr>
  <tr>
    <td><a href="/wiki/Best_Director">Best Director</a></td>
    <td style="background:#FAEB86;"><b><a href="/wiki/Director_One">Director One</a></b></td>
    <td class="table-yes">Won</td>
  </tr>
</table>
<h2>A–C</h2>
<ul><li><a href="/wiki/Alice">Alice</a></li></ul>
<h2>Le</h2>
<ul><li><a href="/wiki/Leakey">Leakey</a></li></ul>
<h2>Lists</h2>
<ul><li><a href="/wiki/List_of_things">List of things</a></li></ul>
<h2>References</h2>
<ul><li><a href="/wiki/Should_Be_Skipped">Ref item</a></li></ul>
"""


def test_rich_table_rowspan_and_highlight_extraction() -> None:
    blocks = extract_wiki_blocks(SAMPLE_AWARD_HTML, lang="en", page_title="Example Awards")
    assert len(blocks) == 1, f"Expected 1 block (A-C, Le, Lists, References skipped), got {len(blocks)}"
    tbl = blocks[0]
    assert tbl.block_id == "TABLE_1"
    assert tbl.headers == ["Category", "Film", "Result"]
    # Repeated mid-table <th> subheader row ("Acting Awards") must be stripped!
    assert tbl.row_count == 3
    # Rowspan expanded to row 1
    assert tbl.rows[0][0].text == "Best Picture"
    assert tbl.rows[1][0].text == "Best Picture"
    # Entity column guess must pick Film (col 1), NOT Category (col 0)!
    assert _guess_entity_column(tbl) == 1
    # Winner highlights & bold preserved
    assert tbl.rows[0][1].is_highlighted is True
    assert tbl.rows[0][1].is_bold is True
    assert tbl.rows[0][1].has_winner_symbol is True
    assert tbl.rows[0][1].links[0].url == "https://en.wikipedia.org/wiki/Film_Alpha"
    assert tbl.rows[1][1].is_highlighted is False
    assert tbl.highlight_row_count == 2

    # Grounding check catches hallucinated member
    members = [
        SetMember.create("Film Alpha", metadata={"row_idx": 0}),
        SetMember.create("Hallucinated Film", metadata={"row_idx": 1}),
    ]
    report = verify_member_grounding(tbl, members)
    assert report.grounded_count == 1
    assert report.ungrounded_names == ["Hallucinated Film"]


def test_natural_naming_and_closure_filters() -> None:
    assert make_natural_set_name("Category:Spacecraft that soft-landed on Mars") == "Spacecraft that soft-landed on Mars"
    assert make_natural_set_name("List of national parks of Argentina", section="National Parks") == "National parks of Argentina"
    assert make_natural_set_name("List of national parks in Africa", section="Kenya") == "National parks in Kenya"
    assert make_natural_set_name("5th Critics' Choice Super Awards", section="Most nominations") == "5th Critics' Choice Super Awards: Most nominations"

    assert TrackBArticleMiner.is_open_ended_title("List of artificial intelligence projects")
    assert TrackBArticleMiner.is_open_ended_title("List of biologists")
    assert TrackBArticleMiner.is_open_ended_title("List of free and open-source software packages")
    assert not TrackBArticleMiner.is_open_ended_title("List of national parks of Argentina")
    assert not TrackBArticleMiner.is_open_ended_title("5th Critics' Choice Super Awards")

    assert normalize_title_stem("List of radio stations in Florida") == normalize_title_stem("List of radio stations in Ohio")


def test_track_a_blacklist() -> None:
    assert TrackACategoryMiner.is_blacklisted_category("Category:Articles with short description")
    assert TrackACategoryMiner.is_blacklisted_category("Category:Living people")
    assert TrackACategoryMiner.is_blacklisted_category("Category:1992 births")
    assert TrackACategoryMiner.is_blacklisted_category("Category:Artificial intelligence industry in Canada")
    assert TrackACategoryMiner.is_blacklisted_category("Category:Hinton family")
    assert TrackACategoryMiner.is_blacklisted_category("Category:1954 suicides")
    assert TrackACategoryMiner.is_blacklisted_category("Category:LGBTQ mathematicians")
    assert not TrackACategoryMiner.is_blacklisted_category("Category:National parks of Norway")
    assert not TrackACategoryMiner.is_blacklisted_category("Category:Turing Award laureates")


if __name__ == "__main__":
    test_rich_table_rowspan_and_highlight_extraction()
    test_natural_naming_and_closure_filters()
    test_track_a_blacklist()
    print("html_blocks and set_miner offline tests passed")

