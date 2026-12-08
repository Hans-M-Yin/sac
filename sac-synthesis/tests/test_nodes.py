"""Offline unit tests for unified Node hierarchy (`nodes.py`) and `node_materializer.py`."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.node_materializer import materialize_set_graph, parse_wikipedia_article_html
from sac.nodes import (
    ArtifactNode,
    CategoryNode,
    EntityGroundingStatus,
    EntityNode,
    EntitySubtype,
    GraphNodeType,
    node_from_dict,
    read_nodes_jsonl,
    write_nodes_jsonl,
)


def test_unified_node_hierarchy_and_roundtrip() -> None:
    wiki_ent = EntityNode.from_wiki_article(
        title="Ameriabank",
        wiki_url="https://en.wikipedia.org/wiki/Ameriabank",
        wiki_lang="en",
        wikidata_qid="Q4745759",
        summary="Ameriabank is a commercial bank headquartered in Yerevan, Armenia.",
        official_url="https://ameriabank.am",
        attributes=[{"key": "founded", "value": "1910"}],
        related_entities=["Yerevan", "Central Bank of Armenia"],
        prose_word_count=520,
        run_id="test_run",
    )
    assert wiki_ent.to_dict()["node_type"] == GraphNodeType.ENTITY.value
    assert wiki_ent.subtype == EntitySubtype.WIKI_ARTICLE.value
    assert wiki_ent.has_wikipedia is True
    assert wiki_ent.canonical_id == "wikidata:Q4745759"
    assert wiki_ent.grounding_status == EntityGroundingStatus.WIKIPEDIA_CANONICAL.value

    mini_ent = EntityNode.from_mini_wiki(
        {
            "entity_name": "Armeconombank(AEB)",
            "evidence_status": "verified",
            "official_url": "https://www.aeb.am",
            "identity_anchor": {
                "doc_id": "doc_009",
                "resolved_url": "https://www.cba.am/en/licensed-banks",
                "verbatim_quote": '"ARMECONOMBANK" OJSC',
            },
            "summary": "Armeconombank is an Armenian commercial bank registered in 1991.",
            "summary_citations": [{"doc_id": "doc_005", "verbatim_quote": "registered on 26 August 1991"}],
            "attributes": [{"key": "license_number", "value": "1", "doc_id": "doc_005", "verbatim_quote": "License No. 1"}],
            "sections": [
                {
                    "heading": "History",
                    "facts": [
                        {
                            "statement": "Its predecessor originated in 1988 as the Armenian branch of Zhilsotsbank.",
                            "doc_id": "doc_005",
                            "verbatim_quote": "Armenian branch of the former USSR (Zhilsotsbank)",
                        }
                    ],
                }
            ],
            "related_entities": ["Central Bank of Armenia", "Zhilsotsbank"],
            "prose_word_count": 403,
            "notes": "Verified from official history.",
        },
        set_id="category_abc",
        set_name="Banks in Armenia",
        vault_docs_by_id={
            "doc_005": {"doc_id": "doc_005", "url": "https://www.aeb.am/en/history", "title": "AEB History", "sha256": "aaa", "local_path": "/tmp/doc_005.txt"},
            "doc_009": {"doc_id": "doc_009", "url": "https://www.cba.am/en/licensed-banks", "title": "CBA", "sha256": "bbb", "local_path": "/tmp/doc_009.txt"},
        },
        run_id="test_run",
    )
    assert mini_ent.subtype == EntitySubtype.MINI_WIKI.value
    assert mini_ent.has_wikipedia is False
    assert mini_ent.grounding_status == EntityGroundingStatus.VERIFIED_MINI_WIKI.value
    assert len(mini_ent.asset_refs) == 2
    assert mini_ent.prose_word_count == 403

    ungrounded = EntityNode.from_ungrounded(
        "Phantom Local Bank",
        set_id="category_abc",
        set_name="Banks in Armenia",
        notes="No verifiable sources found.",
    )
    assert ungrounded.subtype == EntitySubtype.INSUFFICIENT_WEB_EVIDENCE.value
    assert ungrounded.has_wikipedia is False
    assert ungrounded.grounding_status == EntityGroundingStatus.INSUFFICIENT_WEB_EVIDENCE.value

    cat = CategoryNode.from_set_record(
        {
            "set_id": "set_123",
            "name": "Banks in Armenia: Commercial banks",
            "source_type": "wikipedia_article_block",
            "source_url": "https://en.wikipedia.org/wiki/List_of_banks_in_Armenia",
            "definition": "Commercial banks licensed in Armenia",
            "metadata": {"block_type": "list"},
        },
        entities=[wiki_ent, mini_ent, ungrounded],
        closure_verified=True,
        run_id="test_run",
    )
    assert cat.to_dict()["node_type"] == GraphNodeType.CATEGORY.value
    assert cat.subtype == "wiki_article_list"
    assert len(cat.member_node_ids) == 3
    assert cat.coverage_stats == {
        "total_members": 3,
        "wiki_article_count": 1,
        "mini_wiki_count": 1,
        "insufficient_count": 1,
        "grounded_count": 2,
    }

    art = ArtifactNode.from_local_file(
        "/tmp/doc_005.txt",
        subtype="webpage",
        title="AEB History",
        original_url="https://www.aeb.am/en/history",
        sha256="aaa",
        doc_id="doc_005",
        char_count=3500,
    )
    assert art.to_dict()["node_type"] == GraphNodeType.ARTIFACT.value

    # Lossless JSONL round-trip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "nodes.jsonl"
        n_written = write_nodes_jsonl(p, [cat, wiki_ent, mini_ent, ungrounded, art])
        assert n_written == 5
        loaded = read_nodes_jsonl(p)
        assert len(loaded) == 5
        assert isinstance(loaded[0], CategoryNode)
        assert isinstance(loaded[1], EntityNode) and loaded[1].has_wikipedia is True
        assert isinstance(loaded[2], EntityNode) and loaded[2].subtype == "mini_wiki"
        assert isinstance(loaded[3], EntityNode) and loaded[3].subtype == "insufficient_web_evidence"
        assert isinstance(loaded[4], ArtifactNode) and loaded[4].sha256 == "aaa"
        assert node_from_dict(loaded[0].to_dict()).coverage_stats == cat.coverage_stats


def test_wikipedia_html_parser() -> None:
    html = """
    <div class="mw-parser-output">
      <table class="infobox vcard">
        <tr><th>Type</th><td>Closed Joint-Stock Company</td></tr>
        <tr><th>Founded</th><td>1910<sup class="reference">[1]</sup></td></tr>
        <tr><th>Headquarters</th><td>Yerevan, Armenia</td></tr>
        <tr><th>Website</th><td><a href="https://ameriabank.am/">ameriabank.am</a></td></tr>
      </table>
      <p><b>Ameriabank</b> is a universal bank in <a href="/wiki/Armenia" title="Armenia">Armenia</a> offering corporate and retail banking services.<sup class="reference">[2]</sup></p>
      <h2>History<span class="mw-editsection">[edit]</span></h2>
      <p>The bank traces its origins to <a href="/wiki/Yerevan" title="Yerevan">Yerevan</a> and was later acquired by <a href="/wiki/Bank_of_Georgia" title="Bank of Georgia">Bank of Georgia</a>.</p>
      <h2>References</h2>
      <div class="reflist"><div><p>Should not be included in body prose at all.</p></div></div>
      <div class="navbox"><div><p>Navbox text should be skipped completely.</p></div></div>
    </div>
    """
    parsed = parse_wikipedia_article_html(html)
    assert parsed["official_url"] == "https://ameriabank.am/"
    assert any(a["key"] == "founded" and a["value"] == "1910" for a in parsed["attributes"])
    assert "Ameriabank is a universal bank in Armenia" in parsed["summary"]
    assert "Should not be included" not in parsed["full_text"]
    assert "Navbox text" not in parsed["full_text"]
    assert "Armenia" in parsed["related_entities"]
    assert "Bank of Georgia" in parsed["related_entities"]
    assert parsed["prose_word_count"] >= 25


def test_offline_materializer_with_mixed_members() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mw_dir = tmp_path / "mini_run"
        (mw_dir / "docs").mkdir(parents=True)
        (mw_dir / "docs" / "doc_001.txt").write_text("Inecobank was founded in 1996.", encoding="utf-8")
        (mw_dir / "docs" / "docs_manifest.json").write_text(
            json.dumps(
                {
                    "docs": [
                        {
                            "doc_id": "doc_001",
                            "kind": "webpage",
                            "url": "https://example.org/ineco",
                            "title": "Ineco Profile",
                            "sha256": "deadbeef",
                            "char_count": 30,
                            "text_path": "docs/doc_001.txt",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (mw_dir / "mini_wikis_validated.json").write_text(
            json.dumps(
                {
                    "set_name": "Banks in Armenia",
                    "entities": [
                        {
                            "entity_name": "Inecobank",
                            "evidence_status": "verified",
                            "official_url": None,
                            "identity_anchor": {
                                "doc_id": "doc_001",
                                "resolved_url": "https://example.org/ineco",
                                "verbatim_quote": "Inecobank was founded in 1996.",
                            },
                            "summary": "Inecobank is an Armenian bank founded in 1996.",
                            "summary_citations": [{"doc_id": "doc_001", "verbatim_quote": "Inecobank was founded in 1996."}],
                            "attributes": [],
                            "sections": [],
                            "related_entities": ["Armenia"],
                            "prose_word_count": 8,
                            "notes": "",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        set_dict = {
            "set_id": "set_demo",
            "name": "Banks in Armenia: Commercial banks",
            "source_type": "wikipedia_article_block",
            "source_url": "https://en.wikipedia.org/wiki/List_of_banks_in_Armenia",
            "definition": "Commercial banks in Armenia",
            "metadata": {"block_type": "list"},
            "members": [
                {"name": "Ameriabank", "url": "https://en.wikipedia.org/wiki/Ameriabank", "metadata": {}},
                {"name": "Inecobank", "url": "https://inecobank.am", "metadata": {}},
                {"name": "Mystery Bank", "url": None, "metadata": {}},
            ],
        }
        res = materialize_set_graph(
            set_dict,
            out_dir=tmp_path / "out_graph",
            mini_wiki_dir=mw_dir,
            fetch_wikipedia_pages=False,
            run_id="offline_test",
        )
        assert res.category.coverage_stats["total_members"] == 3
        assert res.category.coverage_stats["wiki_article_count"] == 1
        assert res.category.coverage_stats["mini_wiki_count"] == 1
        assert res.category.coverage_stats["insufficient_count"] == 1
        assert res.nodes_jsonl_path.exists()
        assert res.summary_md_path.exists()
        assert (tmp_path / "out_graph" / "mini_wiki_docs" / "mini_inecobank.md").exists()


if __name__ == "__main__":
    test_unified_node_hierarchy_and_roundtrip()
    test_wikipedia_html_parser()
    test_offline_materializer_with_mixed_members()
    print("test_nodes offline tests passed")

