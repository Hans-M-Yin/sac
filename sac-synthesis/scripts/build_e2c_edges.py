"""CLI script to generate natural, endpoint-anonymous Entity -> Category edges from an existing snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.edges import EdgeType, read_edges_jsonl
from sac.entity_to_category import EntityToCategoryWriterRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot-nodes",
        type=Path,
        default=ROOT / "runs" / "graph_snapshots" / "wc2026_mexico_squad_v1" / "nodes.jsonl",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=ROOT / "runs" / "e2c_demo" / "wc2026_mexico_squad_v1",
    )
    parser.add_argument("--max-member-lifts", type=int, default=4)
    parser.add_argument("--heavy-edges-jsonl", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    heavy_edges = []
    if args.heavy_edges_jsonl and args.heavy_edges_jsonl.exists():
        heavy_edges = [
            e for e in read_edges_jsonl(args.heavy_edges_jsonl)
            if e.edge_type == EdgeType.HEAVY_RELATION
        ]

    runner = EntityToCategoryWriterRunner(timeout_s=args.timeout)
    res = runner.run(
        snapshot_nodes_jsonl=args.snapshot_nodes,
        job_dir=args.job_dir,
        max_member_lifts=args.max_member_lifts,
        heavy_edges=heavy_edges,
        run_id=args.job_dir.name,
    )
    print(f"Codex finished: exit_code={res.exit_code}, elapsed={res.elapsed_s}s", flush=True)
    print(f"Usage: {json.dumps(res.usage, ensure_ascii=False)}", flush=True)
    print(f"Accepted E2C Edges: {len(res.edges)}/{len(res.audits)}", flush=True)
    print(f"Report: {res.report_md_path}", flush=True)


if __name__ == "__main__":
    main()
