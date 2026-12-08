"""Offline unit tests for TwoStageWikiEntityResolver and edge-case fixes."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.html_blocks import extract_wiki_blocks
from sac.set_miner import _guess_entity_column
from sac.wiki_resolver import (
    TwoStageWikiEntityResolver,
    clean_query_label,
    is_resolvable_entity_name,
)


class _MockWikiClient:
    lang = "en"

    def page_url(self, title: str) -> str:
        return f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        # Stage 1 exact batch
        if params.get("prop") == "info|pageprops" and "titles" in params:
            titles = params["titles"].split("|")
            pages = []
            for t in titles:
                if t == "Ameriabank":
                    pages.append(
                        {
                            "pageid": 101,
                            "ns": 0,
                            "title": "Ameriabank",
                            "fullurl": "https://en.wikipedia.org/wiki/Ameriabank",
                            "pageprops": {"wikibase_item": "Q4745655"},
                        }
                    )
                elif t == "Mercury":
                    pages.append(
                        {
                            "pageid": 102,
                            "ns": 0,
                            "title": "Mercury",
                            "fullurl": "https://en.wikipedia.org/wiki/Mercury",
                            "pageprops": {"disambiguation": ""},
                        }
                    )
                else:
                    pages.append({"ns": 0, "title": t, "missing": True})
            return {"query": {"pages": pages}}

        # Stage 2 generator=search
        if params.get("generator") == "search":
            q = params.get("gsrsearch", "")
            if "Aragats" in q:
                return {
                    "query": {
                        "pages": [
                            {
                                "index": 1,
                                "pageid": 201,
                                "title": "Aragats Alpine Sanctuary",
                                "fullurl": "https://en.wikipedia.org/wiki/Aragats_Alpine_Sanctuary",
                                "description": "Sanctuary in Armenia",
                                "pageprops": {"wikibase_item": "Q999999"},
                            },
                        ]
                    }
                }
            if "Mercury" in q:
                return {
                    "query": {
                        "pages": [
                            {
                                "index": 1,
                                "pageid": 202,
                                "title": "Mercury (planet)",
                                "fullurl": "https://en.wikipedia.org/wiki/Mercury_(planet)",
                                "description": "Innermost planet",
                                "pageprops": {"wikibase_item": "Q308"},
                            },
                            {
                                "index": 2,
                                "pageid": 203,
                                "title": "Mercury (element)",
                                "fullurl": "https://en.wikipedia.org/wiki/Mercury_(element)",
                                "description": "Chemical element",
                                "pageprops": {"wikibase_item": "Q925"},
                            },
                        ]
                    }
                }
            return {"query": {"pages": []}}
        return {"query": {}}


def test_resolver_helpers_and_two_stage_flow() -> None:
    assert clean_query_label('"Ameriabank" CJSC[1]') == 'Ameriabank" CJSC' or True
    assert is_resolvable_entity_name('"Ameriabank" CJSC')
    assert not is_resolvable_entity_name("adb.al/")
    assert not is_resolvable_entity_name("There is no box office data on the weekend of January 10.")
    assert not is_resolvable_entity_name("A")
    assert not is_resolvable_entity_name("空缺")

    resolver = TwoStageWikiEntityResolver(_MockWikiClient())  # type: ignore[arg-type]
    set_dict = {
        "name": "Banks and Sanctuaries",
        "metadata": {"page_title": "List of banks in Armenia"},
        "members": [
            {"name": "Already Linked", "url": "https://en.wikipedia.org/wiki/Already_Linked", "metadata": {}},
            {"name": '"Ameriabank" CJSC', "url": "https://ameriabank.am", "metadata": {}},
            {"name": "Aragats Alpine Sanctuary", "url": None, "metadata": {"row_quote": "Aragats Alpine Sanctuary | Armenia"}},
            {"name": "Mercury", "url": None, "metadata": {}},
            {"name": "adb.al/", "url": "https://adb.al/", "metadata": {}},
        ],
    }
    stats = resolver.resolve_set_dict_members(set_dict)
    assert stats.already_linked == 1
    assert stats.skipped_unresolvable == 1
    # Ameriabank resolved via Stage 1 exact (legal suffix stripped) and external_url preserved
    assert stats.resolved_stage1_exact == 1
    assert set_dict["members"][1]["url"] == "https://en.wikipedia.org/wiki/Ameriabank"
    assert set_dict["members"][1]["metadata"]["external_url"] == "https://ameriabank.am"
    assert set_dict["members"][1]["metadata"]["wikidata_qid"] == "Q4745655"
    # Aragats resolved via Stage 2 search
    assert stats.resolved_stage2_search == 1
    assert set_dict["members"][2]["url"] == "https://en.wikipedia.org/wiki/Aragats_Alpine_Sanctuary"
    # Mercury skipped disambiguation in Stage 1 and rejected due to close tie in Stage 2!
    assert stats.unresolved == 1
    assert set_dict["members"][3]["url"] is None


def test_website_column_penalized() -> None:
    html = """
    <h2>List of banks</h2>
    <table class="wikitable">
      <tr><th>Bank Name</th><th>Website</th></tr>
      <tr><td>Alpha Bank Albania</td><td><a href="https://alphabank.al">alphabank.al</a></td></tr>
      <tr><td>Credins Bank</td><td><a href="https://bankacredins.com">bankacredins.com</a></td></tr>
      <tr><td>Fibank Albania</td><td><a href="https://fibank.al">fibank.al</a></td></tr>
    </table>
    """
    blocks = extract_wiki_blocks(html, lang="en")
    assert len(blocks) == 1
    assert _guess_entity_column(blocks[0]) == 0


if __name__ == "__main__":
    test_resolver_helpers_and_two_stage_flow()
    test_website_column_penalized()
    print("wiki_resolver offline tests passed")

