"""CLI script to run Few-Shot Open Heavy-Edge + Entity->Category bidirectional graph construction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.fewshot_heavy_edges import FewShotHeavyEdgeRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot-nodes",
        type=Path,
        default=ROOT / "runs" / "graph_snapshots" / "largest_power_plants_v1" / "nodes.jsonl",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=ROOT / "runs" / "fewshot_edges_demo" / "largest_power_plants_v1",
    )
    parser.add_argument("--target-edges", type=int, default=4)
    parser.add_argument("--mode", choices=["semantic", "compute"], default="semantic")
    parser.add_argument("--timeout", type=int, default=540)
    args = parser.parse_args()

    runner = FewShotHeavyEdgeRunner(timeout_s=args.timeout)
    res = runner.run(
        snapshot_nodes_jsonl=args.snapshot_nodes,
        job_dir=args.job_dir,
        target_edge_count=args.target_edges,
        mode=args.mode,
        run_id=args.job_dir.name,
    )
    print(f"Codex finished: exit_code={res.exit_code}, elapsed={res.elapsed_s}s", flush=True)
    print(f"Usage: {json.dumps(res.usage, ensure_ascii=False)}", flush=True)
    print(
        f"Accepted Heavy Edges: {len(res.heavy_edges)}/{len(res.audits)} | "
        f"E2C Edges: {len(res.e2c_edges)} | 2-Hop Paths: {len(res.two_hop_paths)}",
        flush=True,
    )
    print(f"Trace Pre-Review: {json.dumps(res.trace_summary.get('detected_ops', []))}", flush=True)
    print(f"Report: {res.report_md_path}", flush=True)


if __name__ == "__main__":
    main()
