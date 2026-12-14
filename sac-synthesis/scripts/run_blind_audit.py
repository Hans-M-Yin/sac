"""Run Universal Blind Recoverability Audit across existing E2C and Heavy-Edge outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.blind_leakage_audit import BlindLeakageAuditor, render_blind_audit_report
from sac.edges import EdgeType, read_edges_jsonl


def main() -> None:
    out_dir = ROOT / "runs" / "blind_audit_demo" / "cross_domain_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect representative E2C edges across 3 domains (Power Plants [0-DoF trap!], Cannes 2025, WC 2026 Mexico)
    e2c_sources = [
        ("pp", ROOT / "runs" / "fewshot_edges_demo" / "largest_power_plants_v1" / "edges.jsonl", 1),
        ("cannes", ROOT / "runs" / "e2c_demo" / "cannes_2025_competition_v1" / "e2c_edges.jsonl", 3),
        ("wc26", ROOT / "runs" / "e2c_demo" / "wc2026_mexico_squad_v1" / "e2c_edges.jsonl", 3),
    ]
    e2c_records: list[dict] = []
    for prefix, path, limit in e2c_sources:
        if not path.exists():
            continue
        edges = [e for e in read_edges_jsonl(path) if e.edge_type == EdgeType.ENTITY_TO_CATEGORY][:limit]
        for idx, e in enumerate(edges, 1):
            e2c_records.append(
                {
                    "item_id": f"e2c_{prefix}_{idx}",
                    "src_entity_name": e.metadata.get("src_entity_name", e.src_node_id),
                    "dst_category_title": e.metadata.get("dst_category_title", e.dst_node_id),
                    "natural_set_phrase": e.metadata.get("natural_set_phrase", ""),
                    "relation_nl": e.relation,
                }
            )

    # 2. Collect ALL Heavy Edges across Power Plants, Cannes 2025, WC 2026 Mexico v2 (compute) & v3 (semantic)
    heavy_sources = [
        ("pp", "Largest power stations: Timeline of the largest power plants in the world", ROOT / "runs" / "fewshot_edges_demo" / "largest_power_plants_v1" / "edges.jsonl"),
        ("cannes", "2025 Cannes Film Festival: In Competition", ROOT / "runs" / "fewshot_edges_demo" / "cannes_2025_competition_v1" / "edges.jsonl"),
        ("wc26_v2", "2026 FIFA World Cup squads: Mexico", ROOT / "runs" / "fewshot_edges_demo" / "wc2026_mexico_squad_v2" / "edges.jsonl"),
        ("wc26_v3", "2026 FIFA World Cup squads: Mexico", ROOT / "runs" / "fewshot_edges_demo" / "wc2026_mexico_squad_v3" / "edges.jsonl"),
    ]
    heavy_records: list[dict] = []
    for prefix, cat_title, path in heavy_sources:
        if not path.exists():
            continue
        edges = [e for e in read_edges_jsonl(path) if e.edge_type == EdgeType.HEAVY_RELATION]
        for idx, e in enumerate(edges, 1):
            heavy_records.append(
                {
                    "item_id": f"he_{prefix}_{idx}",
                    "category_title": cat_title,
                    "natural_set_phrase": e.metadata.get("start_set_phrase", cat_title),
                    "dst_entity_name": e.metadata.get("dst_entity_name", e.dst_node_id),
                    "relation_style": e.metadata.get("relation_style", ""),
                    "relation_nl": e.relation,
                }
            )

    auditor = BlindLeakageAuditor(timeout_s=240)
    print(f"Auditing {len(e2c_records)} E2C edges and {len(heavy_records)} Heavy Edges (strictly serial, zero-tool)...", flush=True)
    e2c_res, e2c_usage, e2c_t = auditor.audit_e2c(e2c_records, work_dir=out_dir)
    heavy_res, heavy_usage, heavy_t = auditor.audit_heavy_edges(heavy_records, work_dir=out_dir)

    report = render_blind_audit_report(e2c_res, heavy_res)
    report_path = out_dir / "blind_audit_report.md"
    report_path.write_text(report, encoding="utf-8")
    (out_dir / "blind_audit_summary.json").write_text(
        json.dumps(
            {
                "e2c_elapsed_s": e2c_t,
                "heavy_elapsed_s": heavy_t,
                "e2c_usage": e2c_usage,
                "heavy_usage": heavy_usage,
                "e2c_passed": sum(1 for x in e2c_res if not x.leaked_target_set),
                "e2c_total": len(e2c_res),
                "heavy_passed": sum(1 for x in heavy_res if x.passed_all_blind_gates),
                "heavy_total": len(heavy_res),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done! E2C elapsed={e2c_t}s ({sum(1 for x in e2c_res if not x.leaked_target_set)}/{len(e2c_res)} passed)", flush=True)
    print(f"Heavy elapsed={heavy_t}s ({sum(1 for x in heavy_res if x.passed_all_blind_gates)}/{len(heavy_res)} passed)", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
