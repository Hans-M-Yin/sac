"""Offline unit tests for Universal Blind Recoverability Audit."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.blind_leakage_audit import (  # noqa: E402
    category_guess_matches,
    entities_match,
    evaluate_e2c_blind_results,
    evaluate_heavy_blind_results,
    render_blind_audit_report,
)


class TestBlindLeakageAudit(unittest.TestCase):
    def test_entity_and_category_matchers(self) -> None:
        self.assertTrue(entities_match("Itaipu", "Itaipu Dam"))
        self.assertTrue(entities_match("Raul Jimenez", "Raúl Jiménez"))
        self.assertFalse(entities_match("Three Gorges Dam", "Itaipu Dam"))

        self.assertTrue(
            category_guess_matches(
                "Timeline of the largest power stations in the world",
                "Largest power stations: Timeline of the largest power plants in the world",
            )
        )
        # Missing year for year-specific festival -> must NOT falsely match!
        self.assertFalse(
            category_guess_matches(
                "Cannes Film Festival In Competition",
                "2025 Cannes Film Festival: In Competition",
            )
        )
        self.assertTrue(
            category_guess_matches(
                "2025 Cannes Film Festival In Competition",
                "2025 Cannes Film Festival: In Competition",
            )
        )

    def test_e2c_and_heavy_blind_evaluation(self) -> None:
        e2c_recs = [
            {
                "item_id": "e1",
                "src_entity_name": "Hoover Dam",
                "dst_category_title": "Largest power stations: Timeline of the largest power plants in the world",
                "natural_set_phrase": "power stations that have held the world record for generating capacity",
                "relation_nl": "The group of power stations that have held the world record for generating capacity.",
            },
            {
                "item_id": "e2",
                "src_entity_name": "Raúl Jiménez",
                "dst_category_title": "2026 FIFA World Cup squads: Mexico",
                "natural_set_phrase": "players in Mexico's 2026 FIFA World Cup squad",
                "relation_nl": "The complete national team roster that included this player for the 2026 FIFA World Cup.",
            },
        ]
        e2c_raw = {
            "results": [
                {
                    "item_id": "e1",
                    "can_uniquely_identify": True,
                    "guessed_target_set": "Timeline of the largest power plants in the world",
                    "missing_degree_of_freedom": "none",
                    "reasoning": "Globally unique timeline.",
                },
                {
                    "item_id": "e2",
                    "can_uniquely_identify": False,
                    "guessed_target_set": "",
                    "missing_degree_of_freedom": "country/team",
                    "reasoning": "48 teams participate.",
                },
            ]
        }
        e2c_res = evaluate_e2c_blind_results(e2c_recs, e2c_raw)
        self.assertTrue(e2c_res[0].leaked_target_set)
        self.assertFalse(e2c_res[1].leaked_target_set)

        heavy_recs = [
            {
                "item_id": "h1",
                "category_title": "Largest power stations: Timeline of the largest power plants in the world",
                "natural_set_phrase": "power stations that have held the world record for generating capacity",
                "dst_entity_name": "Itaipu Dam",
                "relation_style": "multivalue_set_property",
                "relation_nl": "Within this set, the unique member spanning multiple sovereign countries.",
            },
            {
                "item_id": "h2",
                "category_title": "2026 FIFA World Cup squads: Mexico",
                "natural_set_phrase": "players in Mexico's 2026 FIFA World Cup squad",
                "dst_entity_name": "Brian Gutiérrez",
                "relation_style": "semantic_profile_contrast",
                "relation_nl": "Within this set, the unique member who played senior international football for another country whose under-20 team he and another member both represented.",
            },
        ]
        anon_raw = {
            "results": [
                {
                    "item_id": "h1",
                    "confident_set_guess": False,
                    "guessed_set": "",
                    "confident_entity_guess": False,
                    "guessed_entity": "",
                    "reasoning": "Too generic.",
                },
                {
                    "item_id": "h2",
                    "confident_set_guess": False,
                    "guessed_set": "",
                    "confident_entity_guess": False,
                    "guessed_entity": "",
                    "reasoning": "Could be many national teams.",
                },
            ]
        }
        cb_raw = {
            "results": [
                {
                    "item_id": "h1",
                    "best_guess_entity": "Itaipu Dam",
                    "confidence": "high",
                    "reasoning": "Famous Brazil-Paraguay dam.",
                },
                {
                    "item_id": "h2",
                    "best_guess_entity": "Santiago Giménez",
                    "confidence": "low",
                    "reasoning": "Guessing.",
                },
            ]
        }
        h_res = evaluate_heavy_blind_results(heavy_recs, anon_raw, cb_raw)
        self.assertTrue(h_res[0].solved_closed_book)
        self.assertFalse(h_res[0].passed_all_blind_gates)
        self.assertIn("solved_closed_book", h_res[0].fail_flags)
        self.assertTrue(h_res[1].passed_all_blind_gates)

        md = render_blind_audit_report(e2c_res, h_res)
        self.assertIn("LEAKED_SET", md)
        self.assertIn("solved_closed_book", md)


if __name__ == "__main__":
    unittest.main()
