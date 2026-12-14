"""Offline unit tests for v2 edges.py, low_salience_table.py, and heavy_edge_builder.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.edges import EdgeType, read_edges_jsonl
from sac.heavy_edge_builder import HeavyEdgeDiscoveryRunner
from sac.low_salience_table import (
    discover_heavy_edge_specs,
    spearman_rank_corr,
    validate_fact_table,
)
from sac.nodes import ArtifactNode, CategoryNode, EntityNode, write_nodes_jsonl
from sac.schemas import AssetRef, CandidateVerdict


def _make_synthetic_snapshot(tmp: Path) -> tuple[Path, dict]:
    corpus_dir = tmp / "snapshot_docs"
    corpus_dir.mkdir(parents=True)

    # 8 synthetic banks with BOTH non-numeric (form, region, card_networks [string_list], active_in_registry [bool])
    # AND quantitative/date attributes!
    bank_specs = [
        ("AlphaBank", "OJSC", "North", "Visa; Mastercard; ArCa", True, 1980, "1991-08-26", 1, 50, 800),
        ("BetaBank", "OJSC", "North", "Visa; Mastercard", True, 1988, "1991-09-20", 4, 65, 1100),
        ("GammaBank", "OJSC", "South", "Visa; ArCa", True, 1994, "1996-03-29", 70, 42, 600),
        ("DeltaBank", "OJSC", "South", "Mastercard; ArCa", False, 1920, "2003-02-27", 83, 90, 1900),
        ("EpsilonBank", "CJSC", "North", "Visa; Mastercard; ArCa", True, 1991, "1991-10-01", 9, 38, 520),
        ("ZetaBank", "CJSC", "North", "Visa; ArCa", True, 1993, "1993-12-20", 57, 55, 1400),
        ("EtaBank", "CJSC", "South", "Mastercard; ArCa", True, 1997, "1996-08-14", 75, 70, 950),
        ("ThetaBank", "CJSC", "South", "Visa; Mastercard", True, 2001, "2022-11-09", 87, 22, 310),
    ]

    entities: list[EntityNode] = []
    artifacts: list[ArtifactNode] = []
    raw_rows = []
    for idx, (name, form, region, cards, in_reg, fyear, ldate, lic, branches, emp) in enumerate(bank_specs, 1):
        txt = (
            f"{name} is a commercial bank organized as {form} operating in {region} region. "
            f"Supported payment networks: {cards}. "
            f"It was established in {fyear} and licensed on {ldate} under license number {lic}. "
            f"The bank operates {branches} branches and employs {emp} staff."
        )
        p = corpus_dir / f"bank_{idx:02d}.txt"
        p.write_text(txt, encoding="utf-8")
        ref = AssetRef(
            ref_type="wikipedia_article_text",
            uri=str(p),
            original_url=f"https://en.wikipedia.org/wiki/{name}",
            sha256=f"sha_{idx:02d}",
        )
        ent = EntityNode.from_wiki_article(
            title=name,
            wiki_url=f"https://en.wikipedia.org/wiki/{name}",
            summary=txt,
            attributes=[{"key": "founded", "value": str(fyear)}, {"key": "employees", "value": str(emp)}],
            asset_refs=[ref],
        )
        entities.append(ent)
        artifacts.append(
            ArtifactNode.from_local_file(
                p,
                subtype="wikipedia_page",
                title=name,
                original_url=f"https://en.wikipedia.org/wiki/{name}",
                sha256=f"sha_{idx:02d}",
                doc_id=f"src_{idx:03d}",
                char_count=len(txt),
            )
        )
        src_id = f"src_{idx:03d}"
        reg_cell = (
            {"column": "in_current_registry", "status": "known", "value": "true", "doc_id": "doc_001", "verbatim_quote": f"Licensed bank: {name}", "note": ""}
            if in_reg
            else {"column": "in_current_registry", "status": "known", "value": "false", "doc_id": "doc_001", "verbatim_quote": "Official Active Commercial Bank Registry", "note": "Absent from complete registry"}
        )
        raw_rows.append(
            {
                "entity_id": ent.node_id,
                "entity_name": name,
                "cells": [
                    {"column": "legal_form", "status": "known", "value": form, "doc_id": src_id, "verbatim_quote": f"organized as {form}", "note": ""},
                    {"column": "region", "status": "known", "value": region, "doc_id": src_id, "verbatim_quote": f"operating in {region} region", "note": ""},
                    {"column": "card_networks", "status": "known", "value": cards, "doc_id": src_id, "verbatim_quote": f"Supported payment networks: {cards}", "note": ""},
                    reg_cell,
                    {"column": "founded_year", "status": "known", "value": str(fyear), "doc_id": src_id, "verbatim_quote": f"established in {fyear}", "note": ""},
                    {"column": "license_date", "status": "known", "value": ldate, "doc_id": src_id, "verbatim_quote": f"licensed on {ldate}", "note": ""},
                    {"column": "license_number", "status": "known", "value": str(lic), "doc_id": src_id, "verbatim_quote": f"license number {lic}", "note": ""},
                    {"column": "branch_count", "status": "known", "value": str(branches), "doc_id": src_id, "verbatim_quote": f"operates {branches} branches", "note": ""},
                    {"column": "employee_count", "status": "known", "value": str(emp), "doc_id": src_id, "verbatim_quote": f"employs {emp} staff", "note": ""},
                ],
            }
        )

    noise_ent = EntityNode.from_ungrounded("legal successor", set_id="cat_tmp")
    entities.append(noise_ent)

    cat = CategoryNode.from_set_record(
        {
            "set_id": "set_test_banks",
            "name": "Synthetic Commercial Banks",
            "source_type": "wikipedia_article_block",
            "source_url": "https://en.wikipedia.org/wiki/Synthetic_Banks",
            "definition": "Synthetic commercial banks for unit testing",
            "metadata": {"block_type": "list"},
        },
        entities=entities,
    )
    snap_path = tmp / "nodes.jsonl"
    write_nodes_jsonl(snap_path, [cat, *entities, *artifacts])

    raw_table = {
        "category_title": "Synthetic Commercial Banks",
        "natural_set_phrase": "commercial banks in the synthetic registry",
        "temporal_anchor": "as of December 2026",
        "extraction_notes": "All 8 active banks verified.",
        "shared_sources_used": ["doc_001"],
        "excluded_noise_entities": [{"entity_name": "legal successor", "reason": "footnote link, not a bank"}],
        "columns": [
            {"name": "legal_form", "display_name": "corporate legal form", "col_type": "categorical", "description": "corporate form", "unit": "", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
            {"name": "region", "display_name": "operating region", "col_type": "categorical", "description": "coarse region", "unit": "", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
            {"name": "card_networks", "display_name": "supported payment networks", "col_type": "string_list", "description": "card networks", "unit": "", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
            {"name": "in_current_registry", "display_name": "current registry status", "col_type": "boolean", "description": "listed in active registry", "unit": "", "source_scope": "external_registry", "source_name": "Central Registry", "is_unique_identifier": False},
            {"name": "founded_year", "display_name": "founding year", "col_type": "date", "description": "founding year", "unit": "", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
            {"name": "license_date", "display_name": "banking license issuance date", "col_type": "date", "description": "license date", "unit": "", "source_scope": "external_registry", "source_name": "Central Registry", "is_unique_identifier": False},
            {"name": "license_number", "display_name": "banking license number", "col_type": "ordinal_id", "description": "sequential license id", "unit": "", "source_scope": "external_registry", "source_name": "Central Registry", "is_unique_identifier": False},
            {"name": "branch_count", "display_name": "number of branches", "col_type": "quantity", "description": "branch count", "unit": "branches", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
            {"name": "employee_count", "display_name": "number of employees", "col_type": "quantity", "description": "employee count", "unit": "employees", "source_scope": "entity_archive", "source_name": "Wikipedia", "is_unique_identifier": False},
        ],
        "rows": raw_rows,
    }
    return snap_path, raw_table


def test_v2_guards_ordinal_id_collinearity_and_date_delta() -> None:
    # Spearman sanity check
    assert abs(spearman_rank_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert abs(spearman_rank_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) + 1.0) < 1e-9

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        snap_path, raw_table = _make_synthetic_snapshot(tmp_path)

        runner = HeavyEdgeDiscoveryRunner(codex_bin="codex.cmd")
        job_dir = tmp_path / "job_v2"
        cat, ents, arts, doc_index, _, _, _ = runner.prepare_workspace(snap_path, job_dir)
        # Verify infobox_summary.json was generated
        assert (job_dir / "infobox_summary.json").exists()

        # Register archived complete external registry doc_001 (contains 7 banks, genuinely lacks DeltaBank!)
        from sac.evidence_store import EvidenceVault
        vault = EvidenceVault(job_dir)
        reg_text = (
            "Official Active Commercial Bank Registry\n"
            + "\n".join(
                f"Licensed bank: {nm}"
                for nm in ("AlphaBank", "BetaBank", "GammaBank", "EpsilonBank", "ZetaBank", "EtaBank", "ThetaBank")
            )
        )
        vault.register_text(
            kind="webpage",
            url="https://centralbank.example/registry",
            title="Active Commercial Bank Registry",
            text=reg_text,
        )

        vt, specs, struct_edges, heavy_edges, edges_path, report_path = runner.finalize_from_raw_table(
            job_dir=job_dir,
            category=cat,
            entities=ents,
            artifacts=arts,
            doc_index=doc_index,
            raw_table_json=raw_table,
            max_candidates=6,
            enable_computational_wrapping=True,
            max_wrapped=3,
            run_id="unit_test_v2",
        )
        assert len(vt.entity_ids) == 8
        assert vt.grounding_precision == 1.0
        assert len(heavy_edges) >= 4
        # Decoupled: probe_prompts.jsonl should NOT be emitted by default!
        assert not (job_dir / "probe_prompts.jsonl").exists()

        # MUST include BOTH pure non-numeric edges AND numeric edges!
        assert any(not s.is_numeric_edge for s in specs), "Expected pure non-numeric edges!"
        assert any(s.is_numeric_edge for s in specs), "Expected numeric edges!"
        # Closed-registry absence verified deterministically for DeltaBank -> should yield cross_source_discrepancy!
        delta_id = next(e.node_id for e in ents if e.title == "DeltaBank")
        assert vt.cells[delta_id]["in_current_registry"].status == "known"
        assert vt.cells[delta_id]["in_current_registry"].value is False
        assert any(s.operator_family == "cross_source_discrepancy" and s.dst_entity_name == "DeltaBank" for s in specs)
        # Strict bidirectional anonymity & no fingerprint check!
        for edge in heavy_edges:
            assert "synthetic commercial banks" not in edge.relation.lower()
            assert "central registry" not in edge.relation.lower()
            assert "this set" in edge.relation.lower()
            assert ".0," not in edge.relation and ".0 " not in edge.relation

        # Verify ordinal_id (`license_number`) is NEVER used in wrapped arithmetic operators!
        for s in specs:
            if s.wrapped:
                assert "license_number" not in s.columns_used, f"ordinal_id leaked into wrapped op: {s}"
            if s.operator_family == "composite_rank":
                rho = float(s.scope_and_criteria.get("spearman_rho", 0.0))
                assert abs(rho) <= 0.80, f"collinear columns leaked into composite_rank: rho={rho}"

        # Verify mixed YYYY (`founded_year`) + YYYY-MM-DD (`license_date`) delta produces clean `years`!
        all_specs = discover_heavy_edge_specs(vt, max_candidates=25, enable_computational_wrapping=True, max_wrapped=15)
        date_deltas = [
            s for s in all_specs
            if s.operator_family == "derived_metric_rank"
            and s.scope_and_criteria.get("delta_unit") == "years"
        ]
        assert len(date_deltas) >= 1, "Expected mixed YYYY + YYYY-MM-DD derived delta in years!"
        # DeltaBank (1920 -> 2003 = 83 years) should win max(|license_date - founded_year|)!
        assert any(s.dst_entity_name == "DeltaBank" for s in date_deltas)

        # Verify ZERO leakage of ANY entity name in relation_nl
        all_names = [e.title.lower() for e in ents if e.title]
        for edge in heavy_edges:
            for nm in all_names:
                if len(nm) >= 5 and nm != "legal successor":
                    assert nm not in edge.relation.lower()
            assert all(c.verdict != CandidateVerdict.INSUFFICIENT_EVIDENCE for c in edge.candidate_checks)

        loaded_edges = read_edges_jsonl(edges_path)
        assert sum(1 for e in loaded_edges if e.edge_type == EdgeType.HEAVY_RELATION) == len(heavy_edges)
        assert report_path.exists()

        # Verify wrapping remains strictly optional
        unwrapped_only = discover_heavy_edge_specs(vt, max_candidates=4, enable_computational_wrapping=False)
        assert len(unwrapped_only) >= 1 and all(not s.wrapped for s in unwrapped_only)


if __name__ == "__main__":
    test_v2_guards_ordinal_id_collinearity_and_date_delta()
    print("test_edges_and_heavy_discovery v2 offline tests passed")
