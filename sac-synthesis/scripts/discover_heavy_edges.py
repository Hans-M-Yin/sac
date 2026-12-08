"""CLI script to discover grounded Heavy-Edge relationships over a materialized Category snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.heavy_edge_builder import HeavyEdgeDiscoveryRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot-nodes",
        type=Path,
        default=ROOT / "runs" / "graph_snapshots" / "armenian_banks_v1" / "nodes.jsonl",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=ROOT / "runs" / "heavy_edges_demo" / "armenian_banks_v2",
    )
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--max-wrapped", type=int, default=2)
    parser.add_argument("--no-wrapping", action="store_true")
    parser.add_argument("--timeout", type=int, default=480)
    args = parser.parse_args()

    runner = HeavyEdgeDiscoveryRunner(timeout_s=args.timeout)
    res = runner.run(
        snapshot_nodes_jsonl=args.snapshot_nodes,
        job_dir=args.job_dir,
        max_candidates=args.max_candidates,
        enable_computational_wrapping=not args.no_wrapping,
        max_wrapped=args.max_wrapped,
        run_id=args.job_dir.name,
    )
    print(f"Codex finished: exit_code={res.exit_code}, elapsed={res.elapsed_s}s", flush=True)
    print(f"Usage: {json.dumps(res.usage, ensure_ascii=False)}", flush=True)
    if res.validated_table:
        vt = res.validated_table
        print(
            f"Fact Table: {vt.cells_grounded}/{vt.total_cells_checked} grounded ({vt.grounding_precision:.1%}), "
            f"stripped={len(vt.stripped_cells)}, noise_excluded={len(vt.excluded_noise_entities)}",
            flush=True,
        )
        print(
            f"Edges: structural={len(res.structural_edges)}, heavy={len(res.heavy_edges)} "
            f"(wrapped={sum(1 for s in res.selected_specs if s.wrapped)}, "
            f"unwrapped={sum(1 for s in res.selected_specs if not s.wrapped)})",
            flush=True,
        )
        print(f"Report: {res.report_md_path}", flush=True)
        print(f"Edges JSONL: {res.edges_jsonl_path}", flush=True)
    else:
        print(f"No validated table produced! stderr:\n{res.stderr_preview}", flush=True)


if __name__ == "__main__":
    main()
