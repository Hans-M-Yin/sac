"""Materialize a resolved SetNode + validated MiniWikis into unified CategoryNode/EntityNode/ArtifactNode graph."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.node_materializer import materialize_set_graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sets-jsonl",
        type=Path,
        default=ROOT / "runs" / "broad_discovery_v1" / "sets_resolved.jsonl",
    )
    parser.add_argument("--set-query", type=str, default="Banks in Armenia: Commercial banks")
    parser.add_argument(
        "--mini-wiki-dir",
        type=Path,
        default=ROOT / "runs" / "mini_wiki_demo" / "armenian_banks_v3",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "graph_snapshots" / "armenian_banks_v1",
    )
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--run-id", type=str, default="materialize_armenian_banks_v1")
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.sets_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_set = None
    for rec in records:
        if args.set_query.lower() in str(rec.get("name", "")).lower():
            if rec.get("metadata", {}).get("block_type") == "list" or target_set is None:
                target_set = rec

    if target_set is None:
        raise SystemExit(f"No set matching {args.set_query!r} found in {args.sets_jsonl}")

    print(f"Materializing Set: {target_set['name']} (members={target_set['member_count']})", flush=True)
    res = materialize_set_graph(
        target_set,
        out_dir=args.out_dir,
        mini_wiki_dir=args.mini_wiki_dir if args.mini_wiki_dir.exists() else None,
        lang=args.lang,
        run_id=args.run_id,
        fetch_wikipedia_pages=True,
    )
    cs = res.category.coverage_stats
    print(
        f"Done! CategoryNode={res.category.node_id} | "
        f"Entities={cs['total_members']} (wiki={cs['wiki_article_count']}, "
        f"mini_wiki={cs['mini_wiki_count']}, insufficient={cs['insufficient_count']}) | "
        f"Artifacts={len(res.artifacts)} | Total Nodes={len(res.all_nodes)}",
        flush=True,
    )
    print(f"Nodes JSONL: {res.nodes_jsonl_path}", flush=True)
    print(f"Summary MD:  {res.summary_md_path}", flush=True)


if __name__ == "__main__":
    main()
