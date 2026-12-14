"""Counterexamples for grounding, rank ties and unnecessary filters."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sac.evidence_store import is_web_source
from sac.heavy_edge_builder import _format_value_for_nl, _check_zero_entity_leakage, _normalize_raw_fact_table
from sac.low_salience_table import (
    ColumnSpec, DocTextIndex, ValidatedCell, ValidatedFactTable,
    _discover_order_and_wrapped_specs, _quote_supports_value, discover_heavy_edge_specs,
    parse_typed_value, validate_fact_table,
)
from sac.schemas import ShortcutAudit


def table_for(order="ABCDEFGH", values=(1, 2, 3, 10, 10, 11, 12, 13)):
    vals = dict(zip("ABCDEFGH", values))
    cells = {k: {"metric": ValidatedCell(vals[k], float(vals[k]), "known")} for k in order}
    return ValidatedFactTable("cat", "schools", [ColumnSpec("metric", "quantity", "student count")],
                              list(order), {k: k for k in order}, cells, 8, 8)


class Facts(unittest.TestCase):
    def test_grounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.txt"
            quote = "Hill School was established in 1980."
            path.write_text(quote)
            index = DocTextIndex()
            for url, value, reason in [
                ("file:///tmp/a", "1980", "missing_web_source_url"),
                ("https://school.example", "2019", "value_not_supported_by_quote"),
                ("https://school.example", "1980", None),
            ]:
                index.add_doc(doc_id="x", local_path=path, url=url)
                cell = dict(status="known", value=value, doc_id="x", verbatim_quote=quote)
                row = dict(entity_id="a", entity_name="Hill School", cells={"year": cell})
                raw = dict(columns=[dict(name="year", col_type="date")], rows=[row])
                def validate():
                    return validate_fact_table(raw, index, [SimpleNamespace(title="Hill School", node_id="a")],
                                               category_node_id="cat", category_title="schools")
                tab = validate()
                self.assertEqual(tab.cells_grounded, int(reason is None))
                if reason:
                    self.assertEqual(tab.stripped_cells[0]["reason"], reason)
                raw["rows"].append(row)
                with self.assertRaises(ValueError):
                    validate()
                raw["rows"] = [dict(row, entity_name="Other School")]
                with self.assertRaises(ValueError):
                    validate()
        with self.assertRaises(ValueError):
            _normalize_raw_fact_table({"rows": [{"cells": [{"column": "year"}] * 2}]})

    def test_values(self):
        for raw in ["NaN", "1e1000", "1,2", "9007199254740993", "1e999999999999999999999"]:
            self.assertIsNone(parse_typed_value(raw, "quantity")[0])
        for raw in ["1980-02", "0000", "1980-02-31", "1980-01-01-11"]:
            self.assertIsNone(parse_typed_value(raw, "date")[0])
        self.assertTrue(_quote_supports_value(ColumnSpec("d", "date"), "1980-05-31", "May 31, 1980"))
        col = ColumnSpec("n", "quantity")
        self.assertTrue(_quote_supports_value(col, 1234.5, "Count: 1,234.50"))
        self.assertFalse(_quote_supports_value(col, 234, "Count: 1,234.50"))
        self.assertEqual(_format_value_for_nl(1.23456, "quantity"), "1.23456")
        for url in ["", "file:///x", "https://x:bad", "https://x y", "https://user:pass@x"]:
            self.assertFalse(is_web_source(url))
        self.assertTrue(_check_zero_entity_leakage("Who was at MIT?", ["MIT"]))

    def test_ties(self):
        for order in ("ABCDEFGH", "ABCEDFGH"):
            specs = _discover_order_and_wrapped_specs(table_for(order), [])
            self.assertNotIn("adjacent_gap", {s.operator_family for s in specs})
            tab = table_for(order, (1, 2, 3, 10, 11, 12, 13, 14))
            specs = _discover_order_and_wrapped_specs(tab, [])
            self.assertEqual([s.dst_entity_id for s in specs if s.operator_family == "adjacent_gap"], ["D"])

    def test_unnecessary_scope(self):
        tab = table_for(values=range(1, 9))
        tab.columns.append(ColumnSpec("kind", "categorical"))
        for k in tab.entity_ids:
            tab.cells[k]["kind"] = ValidatedCell("upper" if k > "D" else "lower", None, "known")
        specs = discover_heavy_edge_specs(tab, max_candidates=100, max_wrapped=50)
        self.assertTrue(specs)
        for s in specs:
            if s.scope_and_criteria["operator"] == "order_stat:maximum":
                self.assertNotEqual(s.dst_entity_id, "H")
            if s.scope_and_criteria["operator"] == "order_stat:minimum" and s.dst_entity_id == "A":
                self.assertIsNone(s.scope_and_criteria["scope_predicate"])

    def test_unknown_shortcut(self):
        self.assertIsNone(ShortcutAudit().has_shortcut)
        self.assertIsNone(ShortcutAudit(False, None).has_shortcut)
        self.assertIs(ShortcutAudit(False, False).has_shortcut, False)
        self.assertIs(ShortcutAudit(None, True).has_shortcut, True)


if __name__ == "__main__":
    unittest.main()
