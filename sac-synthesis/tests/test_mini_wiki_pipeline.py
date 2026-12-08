"""Offline unit tests for upgraded EvidenceVault, MiniWikiValidator (v2), and Codex workspace."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.codex_researcher import CodexMiniWikiRunner, MINI_WIKI_OUTPUT_SCHEMA
from sac.evidence_store import EvidenceVault, html_to_clean_text
from sac.mini_wiki_validator import validate_mini_wiki_output


def test_v2_sections_cooccurrence_and_domain_official_url() -> None:
    html = """
    <html>
      <head><title>Inecobank Official</title><style>.x{color:red}</style></head>
      <body>
        <h1>About Inecobank</h1>
        <p>Inecobank CJSC is one of the leading commercial banks in Armenia, founded in 1996 in Yerevan.</p>
        <p>The bank serves over 500,000 retail and corporate customers across Armenia.</p>
        <script>console.log('ignore me')</script>
      </body>
    </html>
    """
    title, text = html_to_clean_text(html)
    assert title == "Inecobank Official"
    assert "founded in 1996 in Yerevan" in text
    assert "ignore me" not in text

    # Build a shared multi-entity directory with large separation between Bank A and Bank B
    filler = " regulatory compliance filing detail " * 30  # > 1000 chars gap
    shared_dir_text = (
        'Entry 1: "InecoBank" CJSC | license: 2/7/1996 | SWIFT: INJSAM22\n'
        + filler
        + '\nEntry 2: "ARARATBANK" OJSC | license: 9/20/1991 | SWIFT: ARMCAM22\n'
    )

    with tempfile.TemporaryDirectory() as tmp:
        vault = EvidenceVault(Path(tmp))
        # doc_001: entity official subpage
        vault.register_text(
            kind="webpage",
            url="https://www.inecobank.am/en/about",
            title=title,
            text=text,
        )
        # doc_002: shared regulator directory
        vault.register_text(
            kind="webpage",
            url="https://www.cba.am/en/licensed-banks",
            title="CBA Directory",
            text=shared_dir_text,
        )
        # doc_003: search snippet (must be rejected)
        vault.register_text(
            kind="search_results",
            url="search://ddg?q=Inecobank",
            title="Search: Inecobank",
            text="Inecobank CJSC is one of the leading commercial banks in Armenia",
        )

        raw_output = {
            "set_name": "Banks in Armenia",
            "shared_sources_used": ["doc_002"],
            "entities": [
                {
                    "entity_name": "Inecobank",
                    "evidence_status": "verified",
                    # Homepage URL should pass via domain match with archived /en/about!
                    "official_url": "https://www.inecobank.am/",
                    "identity_anchor": {
                        "doc_id": "doc_001",
                        "verbatim_quote": "Inecobank CJSC is one of the leading commercial banks in Armenia",
                    },
                    "summary": "Inecobank is an Armenian commercial bank founded in 1996 in Yerevan.",
                    "summary_citations": [
                        {"doc_id": "doc_001", "verbatim_quote": "founded in 1996 in Yerevan"}
                    ],
                    "attributes": [
                        {
                            "key": "banking_license_date",
                            "value": "1996-02-07",
                            "doc_id": "doc_002",
                            "verbatim_quote": "license: 2/7/1996",
                        },
                        {
                            # Row mix-up test! Copying Araratbank's SWIFT from >1000 chars away MUST FAIL!
                            "key": "wrong_row_swift",
                            "value": "ARMCAM22",
                            "doc_id": "doc_002",
                            "verbatim_quote": "SWIFT: ARMCAM22",
                        },
                    ],
                    "sections": [
                        {
                            "heading": "Operations",
                            "facts": [
                                {
                                    "statement": "Inecobank serves over 500,000 retail and corporate customers in Armenia.",
                                    "doc_id": "doc_001",
                                    "verbatim_quote": "serves over 500,000 retail and corporate customers across Armenia",
                                },
                                {
                                    "statement": "Hallucinated fact.",
                                    "doc_id": "doc_001",
                                    "verbatim_quote": "acquired three European banks in 2024",
                                },
                            ],
                        }
                    ],
                    "related_entities": ["Central Bank of Armenia", "Yerevan"],
                    "notes": "",
                },
                {
                    "entity_name": "BadCitationBank",
                    "evidence_status": "verified",
                    "official_url": "https://www.cba.am/en/licensed-banks",
                    "identity_anchor": {
                        "doc_id": "doc_003",  # search_results MUST fail
                        "verbatim_quote": "Inecobank CJSC is one of the leading commercial banks in Armenia",
                    },
                    "summary": "Should fail.",
                    "summary_citations": [],
                    "attributes": [],
                    "sections": [],
                    "related_entities": [],
                    "notes": "",
                },
                {
                    "entity_name": "GhostEntity",
                    "evidence_status": "insufficient_web_evidence",
                    "official_url": "",
                    "identity_anchor": {"doc_id": "", "verbatim_quote": ""},
                    "summary": "",
                    "summary_citations": [],
                    "attributes": [],
                    "sections": [],
                    "related_entities": [],
                    "notes": "No verifiable sources found.",
                },
            ],
        }

        report = validate_mini_wiki_output(raw_output, vault, set_name="Banks in Armenia")
        assert report.verified_count == 1
        assert report.failed_validation_count == 1
        assert report.insufficient_count == 1

        ineco = report.entities[0]
        assert ineco.evidence_status == "verified"
        assert ineco.official_url == "https://www.inecobank.am/"
        # Correct attribute kept, wrong-row attribute caught by co-occurrence guard!
        assert len(ineco.attributes) == 1
        assert ineco.attributes[0]["key"] == "banking_license_date"
        # 1 valid section fact kept, 1 hallucinated fact stripped!
        assert len(ineco.sections) == 1
        assert len(ineco.sections[0]["facts"]) == 1
        assert len(ineco.stripped_claims) == 2
        assert any(sc["reason"] == "quote_not_near_entity_in_shared_doc" for sc in ineco.stripped_claims)

        md = report.to_markdown()
        assert "### Infobox" in md and "### Operations" in md
        assert ineco.prose_word_count > 15
        assert f"~{ineco.prose_word_count} words" in md
        # Paragraph-style rendering with inline [doc_001]
        assert "`[doc_001]`" in md


def test_workspace_prep() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runner = CodexMiniWikiRunner(codex_bin="codex.cmd")
        schema_path, raw_out, prompt = runner.prepare_job_workspace(
            Path(tmp) / "job_test",
            set_name="Banks in Armenia",
            set_definition="Commercial banks licensed in Armenia",
            target_entities=[{"name": "Inecobank", "hint": ""}],
            peer_entities=["Ameriabank", "Ardshinbank"],
        )
        assert schema_path.exists()
        loaded = json.loads(schema_path.read_text(encoding="utf-8"))
        assert loaded == MINI_WIKI_OUTPUT_SCHEMA
        assert "batch_fetch" in prompt
        assert "400–600 words" in prompt
        assert raw_out.name == "raw_mini_wikis.json"


if __name__ == "__main__":
    test_v2_sections_cooccurrence_and_domain_official_url()
    test_workspace_prep()
    print("mini_wiki_pipeline v2 offline tests passed")

