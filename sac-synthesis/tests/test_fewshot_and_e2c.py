"""Offline unit tests for Entity->Category edges and Few-Shot Heavy-Edge validation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.edges import Edge, EdgeType  # noqa: E402
from sac.entity_to_category import (  # noqa: E402
    build_e2c_writer_prompt,
    build_entity_to_category_edges,
    compose_two_hop_paths,
    extract_scope_anchor,
    select_e2c_candidates,
    validate_e2c_writer_output,
)
from sac.fewshot_heavy_edges import (  # noqa: E402
    build_fewshot_heavy_edge_prompt,
    extract_construction_trace_summary,
    render_fewshot_report,
    validate_fewshot_edges_output,
)
from sac.low_salience_table import DocTextIndex  # noqa: E402
from sac.nodes import CategoryNode, EntityNode  # noqa: E402
from sac.schemas import CandidateVerdict, RelationArchetype, VerificationStatus  # noqa: E402


class TestEntityToCategory(unittest.TestCase):
    def _make_category(self, title: str, url: str = "https://en.wikipedia.org/wiki/Test") -> CategoryNode:
        return CategoryNode(
            node_id=CategoryNode.make_id(title),
            title=title,
            definition=f"Members of {title}",
            source_url=url,
        )

    def test_extract_scope_anchor_cases(self) -> None:
        cat_am = self._make_category("Banks in Armenia: Commercial banks")
        res_am = extract_scope_anchor(cat_am)
        self.assertIsNotNone(res_am)
        anchor_am, rel_am = res_am  # type: ignore[misc]
        self.assertEqual(anchor_am.title, "Armenia")
        self.assertEqual(rel_am, "All commercial banks in this territory.")
        self.assertNotIn("armenia", rel_am.lower())

        cat_dz = self._make_category("National parks of Algeria")
        res_dz = extract_scope_anchor(cat_dz)
        self.assertIsNotNone(res_dz)
        anchor_dz, rel_dz = res_dz  # type: ignore[misc]
        self.assertEqual(anchor_dz.title, "Algeria")
        self.assertEqual(rel_dz, "All national parks of this territory.")
        self.assertNotIn("algeria", rel_dz.lower())

        cat_cr = self._make_category("Tributaries of Nescopeck Creek")
        res_cr = extract_scope_anchor(cat_cr)
        self.assertIsNotNone(res_cr)
        anchor_cr, rel_cr = res_cr  # type: ignore[misc]
        self.assertEqual(anchor_cr.title, "Nescopeck Creek")
        self.assertEqual(rel_cr, "All tributaries of this waterway.")
        self.assertNotIn("nescopeck", rel_cr.lower())

        cat_world = self._make_category("Largest power stations: Timeline of the largest power plants in the world")
        self.assertIsNone(extract_scope_anchor(cat_world))

    def test_build_e2c_and_compose_two_hop_no_self_cycle(self) -> None:
        cat = self._make_category("Banks in Armenia: Commercial banks")
        e1 = EntityNode.from_wiki_article(
            title="Ameriabank",
            wiki_url="https://en.wikipedia.org/wiki/Ameriabank",
            prose_word_count=500,
        )
        e2 = EntityNode.from_wiki_article(
            title="Ardshinbank",
            wiki_url="https://en.wikipedia.org/wiki/Ardshinbank",
            prose_word_count=450,
        )
        e3 = EntityNode.from_wiki_article(
            title="Unibank",
            wiki_url="https://en.wikipedia.org/wiki/Unibank",
            prose_word_count=400,
        )

        bundle = build_entity_to_category_edges(
            cat,
            [e1, e2, e3],
            natural_set_phrase="the commercial banks operating in Armenia",
            max_member_lifts=3,
            excluded_member_ids={e3.node_id},
        )
        # 1 anchor edge (Armenia -> cat) + 2 member lift edges (e1, e2 -> cat; e3 excluded)
        self.assertEqual(len(bundle.anchor_nodes), 1)
        self.assertEqual(len(bundle.edges), 3)
        for edge in bundle.edges:
            self.assertEqual(edge.edge_type, EdgeType.ENTITY_TO_CATEGORY)
            self.assertNotIn("of the ", edge.relation.lower())
            self.assertNotIn("ameriabank", edge.relation.lower())
            self.assertNotIn("ardshinbank", edge.relation.lower())
            self.assertNotIn("unibank", edge.relation.lower())
            if edge.metadata.get("e2c_pattern") == "anchor_defines_set":
                self.assertNotIn("armenia", edge.relation.lower())

        # Create a Heavy Edge targeting e1 (Ameriabank)
        heavy_e1 = Edge.create_heavy_relation(
            cat.node_id,
            e1.node_id,
            archetype=RelationArchetype.CANDIDATE_FUNNEL,
            relation_nl="Within this set, the unique member not listed in the current official registry.",
            scope_and_criteria={"relation_style": "cross_source_discrepancy"},
            candidate_checks=[],
            verification_status=VerificationStatus.VERIFIED,
            metadata={"dst_entity_name": e1.title, "relation_style": "cross_source_discrepancy"},
        )
        paths = compose_two_hop_paths(bundle.edges, [heavy_e1])
        # Armenia -> cat -> Ameriabank AND Ardshinbank -> cat -> Ameriabank
        # Ameriabank -> cat -> Ameriabank MUST be excluded (no self-cycle)!
        self.assertEqual(len(paths), 2)
        starts = {p["start_entity_name"] for p in paths}
        self.assertEqual(starts, {"Armenia", "Ardshinbank"})
        for p in paths:
            self.assertNotEqual(p["start_entity_id"], p["end_entity_id"])

    def test_llm_e2c_writer_validator_accepts_clean_and_rejects_leaks(self) -> None:
        cat = self._make_category("2026 FIFA World Cup squads: Mexico")
        e1 = EntityNode.from_wiki_article(
            title="Raúl Jiménez",
            wiki_url="https://en.wikipedia.org/wiki/Ra%C3%BAl_Jim%C3%A9nez",
            prose_word_count=2000,
        )
        e2 = EntityNode.from_wiki_article(
            title="Guillermo Ochoa",
            wiki_url="https://en.wikipedia.org/wiki/Guillermo_Ochoa",
            prose_word_count=1800,
        )
        anchor, cands = select_e2c_candidates(cat, [e1, e2], max_member_lifts=2)
        self.assertIsNotNone(anchor)
        self.assertEqual(anchor.title, "Mexico")  # type: ignore[union-attr]
        prompt = build_e2c_writer_prompt(cat, anchor, cands)
        self.assertIn("Mexico", prompt)
        self.assertIn("Raúl Jiménez", prompt)

        raw = {
            "category_title": cat.title,
            "edges": [
                # Valid anchor edge (hides Mexico)
                {
                    "src_entity_id": anchor.node_id,  # type: ignore[union-attr]
                    "src_entity_name": "Mexico",
                    "e2c_pattern": "anchor_defines_set",
                    "relation_nl": "The full squad of players selected to represent this nation at the 2026 FIFA World Cup.",
                    "disambiguation_note": "Uniquely pins the 2026 national squad.",
                },
                # Valid member lift edge (hides BOTH Raúl Jiménez AND Mexico!)
                {
                    "src_entity_id": e1.node_id,
                    "src_entity_name": "Raúl Jiménez",
                    "e2c_pattern": "member_lifts_to_set",
                    "relation_nl": "The national team roster selected alongside this player for the 2026 FIFA World Cup.",
                    "disambiguation_note": "Player uniquely pins his national squad.",
                },
                # Invalid: leaks country anchor "Mexico" inside member_lifts_to_set
                {
                    "src_entity_id": e2.node_id,
                    "src_entity_name": "Guillermo Ochoa",
                    "e2c_pattern": "member_lifts_to_set",
                    "relation_nl": "The squad of Mexico players selected alongside this goalkeeper for the 2026 FIFA World Cup.",
                    "disambiguation_note": "Leaks Mexico.",
                },
                # Invalid: hallucinated non-member entity
                {
                    "src_entity_id": "entity_fake_999",
                    "src_entity_name": "Lionel Messi",
                    "e2c_pattern": "member_lifts_to_set",
                    "relation_nl": "The national squad selected alongside this player for the 2026 FIFA World Cup.",
                    "disambiguation_note": "Not a member.",
                },
            ],
        }
        edges, audits = validate_e2c_writer_output(raw, cat, anchor, [e1, e2])
        self.assertEqual(len(edges), 2)
        self.assertEqual(len(audits), 4)
        self.assertTrue(audits[0].passed)
        self.assertTrue(audits[1].passed)
        self.assertFalse(audits[2].passed)
        self.assertTrue(any("anchor_token:Mexico" in r for r in audits[2].reject_reasons))
        self.assertFalse(audits[3].passed)
        self.assertTrue(any("entity_not_verified_member" in r for r in audits[3].reject_reasons))


class TestFewShotValidationAndTrace(unittest.TestCase):
    def _build_fixture(self) -> tuple[CategoryNode, list[EntityNode], DocTextIndex]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tdir = Path(tmp.name)

        cat = CategoryNode(
            node_id=CategoryNode.make_id("Banks in Armenia: Commercial banks"),
            title="Banks in Armenia: Commercial banks",
            definition="Commercial banks operating in Armenia",
            source_url="https://en.wikipedia.org/wiki/List_of_banks_in_Armenia",
        )
        e1 = EntityNode.from_wiki_article(title="Alpha Bank", wiki_url="https://example.org/alpha", prose_word_count=450)
        e2 = EntityNode.from_wiki_article(title="Beta Bank", wiki_url="https://example.org/beta", prose_word_count=450)
        e3 = EntityNode.from_wiki_article(title="Gamma Bank", wiki_url="https://example.org/gamma", prose_word_count=450)

        docs = [
            (
                "src_001",
                "Alpha Bank was founded in 1991 and operates as a state-owned bank with retail and corporate units.",
                "https://example.org/alpha",
                "entity_archive",
            ),
            (
                "src_002",
                "Beta Bank was founded in 1996 and operates as a closed joint-stock company serving retail clients.",
                "https://example.org/beta",
                "entity_archive",
            ),
            (
                "src_003",
                "Gamma Bank was founded in 2001 and operates as a closed joint-stock company in Yerevan.",
                "https://example.org/gamma",
                "entity_archive",
            ),
            (
                "doc_001",
                "Official Licensed Registry 2026: Active institutions include Alpha Bank (code 11500) and Beta Bank (code 16600).",
                "https://registry.example.org/banks",
                "external_webpage",
            ),
        ]
        idx = DocTextIndex()
        for did, text, url, kind in docs:
            p = tdir / f"{did}.txt"
            p.write_text(text, encoding="utf-8")
            idx.add_doc(doc_id=did, local_path=p, url=url, kind=kind)
        return cat, [e1, e2, e3], idx

    def test_valid_singleton_and_closed_registry_absence(self) -> None:
        cat, entities, idx = self._build_fixture()
        e1, e2, e3 = entities
        raw = {
            "category_title": cat.title,
            "natural_set_phrase": "commercial banks in Armenia",
            "temporal_anchor": "2026-12",
            "shared_sources_used": ["doc_001"],
            "excluded_noise_entities": [],
            "edges": [
                {
                    "relation_style": "singleton_category_outlier",
                    "archetype": "structured_artifact_slice",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member whose legal ownership type is not shared by any other member.",
                    "coding_suitability_rationale": "Requires scanning all members and counting legal form frequencies.",
                    "verification_script_summary": "Counter over legal_form yielded state-owned=1, CJSC=2.",
                    "candidate_checks": [
                        {
                            "entity_id": e1.node_id,
                            "entity_name": e1.title,
                            "verdict": "satisfied",
                            "extracted_value": "state-owned bank",
                            "doc_id": "src_001",
                            "verbatim_quote": "operates as a state-owned bank",
                            "is_closed_registry_absence": False,
                            "note": "unique ownership type",
                        },
                        {
                            "entity_id": e2.node_id,
                            "entity_name": e2.title,
                            "verdict": "not_satisfied",
                            "extracted_value": "closed joint-stock company",
                            "doc_id": "src_002",
                            "verbatim_quote": "operates as a closed joint-stock company",
                            "is_closed_registry_absence": False,
                            "note": "shared by 2 members",
                        },
                        {
                            "entity_id": e3.node_id,
                            "entity_name": e3.title,
                            "verdict": "not_satisfied",
                            "extracted_value": "closed joint-stock company",
                            "doc_id": "src_003",
                            "verbatim_quote": "operates as a closed joint-stock company",
                            "is_closed_registry_absence": False,
                            "note": "shared by 2 members",
                        },
                    ],
                },
                {
                    "relation_style": "cross_source_discrepancy",
                    "archetype": "cross_source_alignment",
                    "is_numeric_edge": False,
                    "dst_entity_id": e3.node_id,
                    "dst_entity_name": e3.title,
                    "relation_nl": "Within this set, the unique member not listed in the current official registry.",
                    "coding_suitability_rationale": "Requires cross-joining member set against external registry.",
                    "verification_script_summary": "Checked presence of all 3 entities in doc_001.",
                    "candidate_checks": [
                        {
                            "entity_id": e1.node_id,
                            "entity_name": e1.title,
                            "verdict": "not_satisfied",
                            "extracted_value": "listed",
                            "doc_id": "doc_001",
                            "verbatim_quote": "Alpha Bank (code 11500)",
                            "is_closed_registry_absence": False,
                            "note": "present in registry",
                        },
                        {
                            "entity_id": e2.node_id,
                            "entity_name": e2.title,
                            "verdict": "not_satisfied",
                            "extracted_value": "listed",
                            "doc_id": "doc_001",
                            "verbatim_quote": "Beta Bank (code 16600)",
                            "is_closed_registry_absence": False,
                            "note": "present in registry",
                        },
                        {
                            "entity_id": e3.node_id,
                            "entity_name": e3.title,
                            "verdict": "satisfied",
                            "extracted_value": "not_listed",
                            "doc_id": "doc_001",
                            "verbatim_quote": "Official Licensed Registry 2026: Active institutions",
                            "is_closed_registry_absence": True,
                            "note": "absent from archived registry",
                        },
                    ],
                },
            ],
        }
        edges, audits, active = validate_fewshot_edges_output(raw, idx, cat, entities)
        self.assertEqual(len(active), 3)
        self.assertEqual(len(audits), 2)
        self.assertTrue(all(a.passed for a in audits), f"Unexpected audit failures: {audits}")
        self.assertEqual(len(edges), 2)
        for edge in edges:
            self.assertEqual(edge.edge_type, EdgeType.HEAVY_RELATION)
            self.assertEqual(
                sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.SATISFIED),
                1,
            )
            self.assertEqual(
                sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.INSUFFICIENT_EVIDENCE),
                0,
            )

    def test_rejects_leakage_fingerprints_ungrounded_and_false_absence(self) -> None:
        cat, entities, idx = self._build_fixture()
        e1, e2, e3 = entities

        def _good_checks() -> list[dict]:
            return [
                {
                    "entity_id": e1.node_id,
                    "entity_name": e1.title,
                    "verdict": "satisfied",
                    "extracted_value": "state-owned",
                    "doc_id": "src_001",
                    "verbatim_quote": "operates as a state-owned bank",
                    "is_closed_registry_absence": False,
                    "note": "",
                },
                {
                    "entity_id": e2.node_id,
                    "entity_name": e2.title,
                    "verdict": "not_satisfied",
                    "extracted_value": "cjsc",
                    "doc_id": "src_002",
                    "verbatim_quote": "operates as a closed joint-stock company",
                    "is_closed_registry_absence": False,
                    "note": "",
                },
                {
                    "entity_id": e3.node_id,
                    "entity_name": e3.title,
                    "verdict": "not_satisfied",
                    "extracted_value": "cjsc",
                    "doc_id": "src_003",
                    "verbatim_quote": "operates as a closed joint-stock company",
                    "is_closed_registry_absence": False,
                    "note": "",
                },
            ]

        bad_quote_checks = _good_checks()
        bad_quote_checks[1]["verbatim_quote"] = "totally hallucinated quote that does not exist"

        false_absence_checks = _good_checks()
        false_absence_checks[0] = {
            "entity_id": e1.node_id,
            "entity_name": e1.title,
            "verdict": "satisfied",
            "extracted_value": "absent",
            "doc_id": "doc_001",
            "verbatim_quote": "Official Licensed Registry 2026: Active institutions",
            "is_closed_registry_absence": True,  # LIE! Alpha Bank IS in doc_001!
            "note": "falsely claims absent",
        }

        raw = {
            "category_title": cat.title,
            "natural_set_phrase": "commercial banks in Armenia",
            "temporal_anchor": "2026-12",
            "shared_sources_used": ["doc_001"],
            "excluded_noise_entities": [],
            "edges": [
                # 1. Leaks start Category proper noun "Armenia"
                {
                    "relation_style": "start_leak",
                    "archetype": "other",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Among banks in Armenia, the unique state-owned member.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
                # 2. Leaks destination entity name "Alpha Bank"
                {
                    "relation_style": "end_leak",
                    "archetype": "other",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member identical to Alpha Bank.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
                # 3. Exact YYYY-MM-DD date fingerprint
                {
                    "relation_style": "date_fingerprint",
                    "archetype": "candidate_funnel",
                    "is_numeric_edge": True,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member licensed on or before 1993-12-20.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
                # 4. Unrounded 5-digit bank code fingerprint 16600
                {
                    "relation_style": "code_fingerprint",
                    "archetype": "candidate_funnel",
                    "is_numeric_edge": True,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member with official code at least 16600.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
                # 5. Ungrounded verbatim quote -> downgraded to insufficient_evidence -> rejected
                {
                    "relation_style": "bad_quote",
                    "archetype": "other",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member whose legal type is unshared.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": bad_quote_checks,
                },
                # 6. False closed-registry absence claim (Alpha Bank IS actually in doc_001!)
                {
                    "relation_style": "false_absence",
                    "archetype": "cross_source_alignment",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Within this set, the unique member absent from the current official registry.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": false_absence_checks,
                },
                # 7. Meta-corpus / infobox wording leak
                {
                    "relation_style": "meta_artifact_leak",
                    "archetype": "other",
                    "is_numeric_edge": False,
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Among members of this set whose encyclopedia infoboxes list a founding year, the earliest.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
                # 8. Unanchored frozen_snapshot_metric
                {
                    "relation_style": "unanchored_dynamic",
                    "archetype": "computation_and_constraint",
                    "is_numeric_edge": True,
                    "stability_type": "frozen_snapshot_metric",
                    "runner_up_gap_note": "gap=5",
                    "dst_entity_id": e1.node_id,
                    "dst_entity_name": e1.title,
                    "relation_nl": "Among members of this set, the one whose career total is highest.",
                    "coding_suitability_rationale": "r",
                    "verification_script_summary": "s",
                    "candidate_checks": _good_checks(),
                },
            ],
        }
        edges, audits, _ = validate_fewshot_edges_output(raw, idx, cat, entities)
        self.assertEqual(len(edges), 0)
        self.assertEqual(len(audits), 8)
        self.assertTrue(all(not a.passed for a in audits))
        self.assertTrue(any("start_category_token:Armenia" in r for r in audits[0].reject_reasons))
        self.assertTrue(any("member:Alpha Bank" in r for r in audits[1].reject_reasons))
        self.assertTrue(any("exact_date_fingerprint:1993-12-20" in r for r in audits[2].reject_reasons))
        self.assertTrue(any("exact_number_fingerprint:16600" in r for r in audits[3].reject_reasons))
        self.assertTrue(any("incomplete_tristate_exclusions" in r for r in audits[4].reject_reasons))
        self.assertTrue(any("incomplete_tristate_exclusions" in r for r in audits[5].reject_reasons))
        self.assertTrue(any("meta_artifact_wording:infoboxes" in r for r in audits[6].reject_reasons))
        self.assertTrue(any("unanchored_frozen_snapshot_metric" in r for r in audits[7].reject_reasons))

    def test_extract_construction_trace_and_render_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev_path = Path(tmp) / "codex_events.jsonl"
            events = [
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "command": "python sac_tool.py fetch https://registry.example.org/banks",
                    },
                },
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "command": (
                            "python -c \"import re, statistics; from collections import Counter; "
                            "for f in sorted(glob('corpus/*.txt')): print(Counter(re.findall('x', f)))\""
                        ),
                    },
                },
                {
                    "type": "item.completed",
                    "item": {"type": "web_search", "query": "official bank registry"},
                },
            ]
            ev_path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
            trace = extract_construction_trace_summary(ev_path)
            self.assertEqual(trace["command_count"], 2)
            self.assertEqual(trace["python_command_count"], 2)
            self.assertEqual(trace["web_searches"], 1)
            for expected_op in (
                "batch_corpus_loop",
                "regex_or_text_parsing",
                "grouping_or_counter",
                "sorting_or_ranking",
                "math_or_statistics",
                "external_web_fetch",
            ):
                self.assertIn(expected_op, trace["detected_ops"])

            cat, entities, idx = self._build_fixture()
            md = render_fewshot_report(
                cat,
                heavy_edges=[],
                e2c_edges=[],
                two_hop_paths=[],
                audits=[],
                trace_summary=trace,
                natural_set_phrase="commercial banks in Armenia",
            )
            self.assertIn("Construction-Trace Coding Pre-Review", md)
            self.assertIn("batch_corpus_loop", md)

            # Verify independent dual prompt modes ("semantic" vs "compute") stay cleanly separated
            c_idx = [{"entity_id": e.node_id, "entity_name": e.title, "subtype": e.subtype, "local_doc_ids": ["src_001"]} for e in entities]
            p_sem = build_fewshot_heavy_edge_prompt(cat, c_idx, mode="semantic")
            p_cmp = build_fewshot_heavy_edge_prompt(cat, c_idx, mode="compute")
            self.assertIn("Pure Semantic & Relational Mode", p_sem)
            self.assertIn("NO math / date-arithmetic puzzles", p_sem)
            self.assertIn("Quantitative & Computational Mode", p_cmp)
            self.assertIn("Monotonous single-field collapse", p_cmp)
            with self.assertRaises(ValueError):
                build_fewshot_heavy_edge_prompt(cat, c_idx, mode="invalid_mode")


if __name__ == "__main__":
    unittest.main()
