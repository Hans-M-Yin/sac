"""Live smoke test for dual-track SetNode mining (Track B + Track A).

Runs zero-LLM deterministic discovery + rich HTML parsing against live Wikipedia
MediaWiki API (both English and Chinese) and outputs a human-readable Markdown
report plus sets.jsonl under runs/mine_smoke/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.set_miner import (
    TrackACategoryMiner,
    TrackBArticleMiner,
    save_jsonl,
)
from sac.wiki_api import MediaWikiClient


def run_smoke(out_dir: Path, *, max_per_channel: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    en_wiki = MediaWikiClient(lang="en", timeout_s=20.0, min_interval_s=0.15)
    zh_wiki = MediaWikiClient(lang="zh", timeout_s=20.0, min_interval_s=0.15)

    report_lines: list[str] = [
        "# Dual-Track SetNode Mining Smoke Report",
        "",
    ]
    all_set_dicts: list[dict] = []

    # ============================================================
    # 1. Track B (English) — 3 zero-memory discovery channels
    # ============================================================
    b_miner_en = TrackBArticleMiner(
        en_wiki,
        min_rows=10,
        max_rows=120,
        min_link_density=0.45,
        assets_dir=assets_dir,
    )

    print("[Track B - EN] Discovering candidate pages via 3 zero-memory channels...")
    ch_template = b_miner_en.discover_from_templates(
        ["Template:Won"],
        limit_per_template=15,
        title_keywords=["Awards", "Festival"],
    )
    ch_meta = b_miner_en.discover_from_meta_categories(
        ["Category:2024 film awards", "Category:Lists of national parks"],
        depth=0,
        limit_per_cat=12,
    )
    ch_backlinks = b_miner_en.discover_from_entity_backlinks(
        ["Oppenheimer (film)", "James Webb Space Telescope", "Geoffrey Hinton"],
        limit_per_entity=80,
        max_kept_per_entity=5,
    )

    report_lines.extend([
        "## 1. Track B (English Wikipedia — Zero-Memory Discovery)",
        f"- Channel 1 (Entity Backlinks) candidates found: **{len(ch_backlinks)}**",
        f"- Channel 2 (`Template:Won`) candidates found: **{len(ch_template)}**",
        f"- Channel 3 (Meta-Categories) candidates found: **{len(ch_meta)}**",
        "",
    ])

    track_b_results = []
    seen_titles: set[str] = set()
    for channel_name, items in [
        ("Entity Backlinks", ch_backlinks),
        ("Template:Won", ch_template),
        ("Meta-Categories", ch_meta),
    ]:
        kept = 0
        for title, tag in items:
            if kept >= max_per_channel or title in seen_titles:
                continue
            seen_titles.add(title)
            try:
                cand = b_miner_en.inspect_and_mine_page(title, discovery_channel=tag)
            except Exception as exc:
                print(f"  [skip] {title}: {exc}")
                continue
            if cand is None:
                continue
            kept += 1
            track_b_results.append(cand)
            for sn in cand.extracted_sets:
                all_set_dicts.append(sn.to_dict())
            print(
                f"  [OK][{channel_name}] {cand.page_title} -> "
                f"{len(cand.extracted_sets)} set(s), blocks={len(cand.qualifying_blocks)}"
            )

    for cand in track_b_results:
        report_lines.append(f"### [Track B] {cand.page_title}")
        report_lines.append(f"- Discovery: `{cand.discovery_channel}` | URL: {cand.page_url} | ext_links: {cand.external_link_count}")
        for sn, gr in zip(cand.extracted_sets, cand.grounding_reports):
            sample_names = [m.name for m in sn.members[:8]]
            report_lines.append(
                f"- **Set**: `{sn.name}` | count=**{sn.member_count}** | filter=`{sn.metadata.get('row_filter')}` | "
                f"grounding=**{gr.grounding_rate:.0%}** ({gr.grounded_count}/{gr.total_extracted})"
            )
            report_lines.append(f"  - Sample members: {', '.join(sample_names)}")
        report_lines.append("")

    # ============================================================
    # 2. Track B (Chinese) — Meta-Category + Backlinks (e.g. 金鸡奖)
    # ============================================================
    print("[Track B - ZH] Testing Chinese Wikipedia meta-category & award table...")
    b_miner_zh = TrackBArticleMiner(
        zh_wiki,
        min_rows=8,
        max_rows=120,
        min_link_density=0.35,
        assets_dir=assets_dir,
    )
    zh_meta = b_miner_zh.discover_from_meta_categories(
        ["Category:历届金鸡奖"],
        depth=0,
        limit_per_cat=12,
    )
    report_lines.extend([
        "## 2. Track B (Chinese Wikipedia — `Category:历届金鸡奖` Meta-Category)",
        f"- Candidates found: **{len(zh_meta)}**",
        "",
    ])
    zh_kept = 0
    for title, tag in zh_meta:
        if zh_kept >= 3:
            break
        if "第" not in title:
            continue
        try:
            cand = b_miner_zh.inspect_and_mine_page(title, discovery_channel=tag)
        except Exception as exc:
            print(f"  [skip zh] {title}: {exc}")
            continue
        if cand is None:
            continue
        zh_kept += 1
        for sn, gr in zip(cand.extracted_sets, cand.grounding_reports):
            all_set_dicts.append(sn.to_dict())
            sample_names = [m.name for m in sn.members[:8]]
            report_lines.append(f"### [Track B - ZH] {cand.page_title}")
            report_lines.append(f"- Discovery: `{tag}` | URL: {cand.page_url}")
            report_lines.append(
                f"- **Set**: `{sn.name}` | count=**{sn.member_count}** | filter=`{sn.metadata.get('row_filter')}` | "
                f"grounding=**{gr.grounding_rate:.0%}**"
            )
            report_lines.append(f"  - Sample members: {', '.join(sample_names)}")
            report_lines.append("")
        print(f"  [OK][ZH] {cand.page_title} -> {len(cand.extracted_sets)} set(s)")

    # ============================================================
    # 3. Track A (English) — True-Leaf Category Miner
    # ============================================================
    print("[Track A - EN] Mining true-leaf categories (subcats=0, 12..60 members)...")
    a_miner = TrackACategoryMiner(
        en_wiki,
        min_members=12,
        max_members=60,
        max_subcats=0,
    )
    a_from_entities = a_miner.discover_from_entities(
        [
            "Jotunheimen National Park",
            "Geoffrey Hinton",
            "James Webb Space Telescope",
            "Golden Gate Bridge",
            "CERN",
            "CRISPR",
        ]
    )
    a_from_roots = a_miner.discover_from_root_categories(
        ["Category:National parks by country", "Category:Science and technology awards"],
        max_depth=1,
        max_subcats_per_node=20,
        max_candidates=60,
    )
    a_cands = a_miner.filter_and_build(a_from_entities + a_from_roots, limit=10)
    report_lines.extend([
        "## 3. Track A (English Wikipedia — True-Leaf Categories, `subcats == 0`)",
        f"- Raw candidates inspected: entity_upward={len(a_from_entities)}, root_bfs={len(a_from_roots)}",
        f"- Passed strict leaf + size + homogeneity gates: **{len(a_cands)}**",
        "",
    ])
    for ac in a_cands:
        all_set_dicts.append(ac.set_node.to_dict())
        sample_names = [m.name for m in ac.set_node.members[:8]]
        report_lines.append(f"### [Track A] {ac.set_node.name}")
        report_lines.append(
            f"- Discovery: `{ac.discovery_source}` | pages=**{ac.category_info.pages}** | subcats=**{ac.category_info.subcats}** | "
            f"qid_cov={ac.qid_coverage:.0%} | closure_hints={ac.closure_hints}"
        )
        report_lines.append(f"- Sample members: {', '.join(sample_names)}")
        if ac.sample_descriptions:
            report_lines.append(f"- Sample descriptions: {'; '.join(ac.sample_descriptions[:3])}")
        report_lines.append("")
        print(f"  [OK][Track A] {ac.set_node.name} (pages={ac.category_info.pages}, subcats={ac.category_info.subcats})")

    report_lines.extend([
        "---",
        f"Total API requests: en={en_wiki.request_count}, zh={zh_wiki.request_count} | Total SetNodes saved: **{len(all_set_dicts)}**",
    ])

    save_jsonl(all_set_dicts, out_dir / "sets.jsonl")
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nDone! Saved {len(all_set_dicts)} SetNodes to {out_dir / 'sets.jsonl'}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "mine_smoke")
    parser.add_argument("--max-per-channel", type=int, default=4)
    args = parser.parse_args()
    run_smoke(args.out_dir, max_per_channel=args.max_per_channel)
