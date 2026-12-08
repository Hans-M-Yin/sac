"""Multi-domain batch evaluation v2 for Dual-Track Category / SetNode Discovery.

Upgrades over v1:
- Blacklists Dynamic/Incomplete/Expand list templates & open-ended "List of <profession/project>" pages
- Strips alphabetical pagination slices (A, N, Le, Fo-Fu)
- Natural set names (no Category:, List of, redundant sections, or (Item)/(Col2) artifacts)
- Round-robin diversity caps across seeds & title stems
- Parallel HTTP fetching via ThreadPoolExecutor (6-8x faster) with live flushed logs
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.set_miner import (
    SimpleOpenAIClient,
    TrackACategoryMiner,
    TrackBArticleMiner,
    save_jsonl,
)
from sac.wiki_api import MediaWikiClient


EN_SEED_ENTITIES = [
    # Science & Space
    "CRISPR",
    "Large Hadron Collider",
    "Curiosity (rover)",
    "James Webb Space Telescope",
    "Alan Turing",
    "Geoffrey Hinton",
    # Tech & Open Source
    "PostgreSQL",
    "Rust (programming language)",
    "Kubernetes",
    # Infrastructure & Geography
    "Banff National Park",
    "Channel Tunnel",
    "Golden Gate Bridge",
    "Shinkansen",
    # Awards & Culture
    "Fields Medal",
    "Pritzker Architecture Prize",
    "Oppenheimer (film)",
    "Venice Film Festival",
    # Sports & Orgs
    "European Space Agency",
    "Tour de France",
]

EN_TRACK_A_ROOTS = [
    "Category:National parks by country",
    "Category:Science and technology awards",
    "Category:Spacecraft by launch vehicle",
    "Category:Bridges by country",
]

# Closed/inherently enumerable meta-categories for Track B
EN_TRACK_B_META_CATS = [
    "Category:2024 film awards",
    "Category:Lists of national parks",
    "Category:Lists of World Heritage Sites",
    "Category:Lists of spacecraft",
    "Category:2023 in spaceflight",
]

ZH_SEED_ENTITIES = [
    "流浪地球",
    "屠呦呦",
    "港珠澳大桥",
    "长征五号运载火箭",
]

ZH_TRACK_B_META_CATS = [
    "Category:历届金鸡奖",
    "Category:2024年電影獎項",
]


def _dist_stats(values: list[int | float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": round(statistics.median(values), 2),
        "mean": round(statistics.mean(values), 2),
        "max": max(values),
    }


def _parallel_mine_track_b(
    miner: TrackBArticleMiner,
    candidates: list[tuple[str, str]],
    *,
    max_pages: int,
    max_workers: int,
    seen_titles: set[str],
    errors: list[dict[str, str]],
    stage_name: str,
) -> tuple[int, list[Any]]:
    todo: list[tuple[str, str]] = []
    for title, tag in candidates:
        if title in seen_titles:
            continue
        seen_titles.add(title)
        todo.append((title, tag))
        if len(todo) >= max_pages * 2:
            break

    inspected = len(todo)
    mined_by_title: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        fut_map = {
            pool.submit(miner.inspect_and_mine_page, title, discovery_channel=tag): title
            for title, tag in todo
        }
        for fut in as_completed(fut_map):
            title = fut_map[fut]
            try:
                cand = fut.result()
                if cand is not None:
                    mined_by_title[title] = cand
            except Exception as exc:
                errors.append({"stage": stage_name, "title": title, "error": str(exc)})

    ordered_results = []
    for title, _ in todo:
        if title in mined_by_title:
            ordered_results.append(mined_by_title[title])
            if len(ordered_results) >= max_pages:
                break
    return inspected, ordered_results


def run_eval(
    out_dir: Path,
    *,
    max_track_a: int = 24,
    max_track_b_per_channel: int = 8,
    max_zh: int = 6,
    max_workers: int = 6,
    llm_client: SimpleOpenAIClient | None = None,
) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    en_wiki = MediaWikiClient(lang="en", timeout_s=25.0, max_retries=5, min_interval_s=0.4)
    zh_wiki = MediaWikiClient(lang="zh", timeout_s=25.0, max_retries=5, min_interval_s=0.4)

    all_sets: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # ==============================================================
    # TRACK B (English): 3 zero-memory discovery channels + Closure Gate
    # ==============================================================
    b_miner_en = TrackBArticleMiner(
        en_wiki,
        min_rows=10,
        max_rows=120,
        min_members=10,
        min_link_density=0.45,
        llm_client=llm_client,
        assets_dir=assets_dir,
    )

    print("[1/3] Track B (EN): discovering & closure-filtering candidates...", flush=True)
    raw_bl = b_miner_en.discover_from_entity_backlinks(
        EN_SEED_ENTITIES[:12],
        limit_per_entity=60,
        max_kept_per_entity=4,
    )
    raw_tpl = (
        b_miner_en.discover_from_templates(
            ["Template:Won"],
            limit_per_template=10,
            title_keywords=["Awards", "Festival", "Prize"],
        )
        + b_miner_en.discover_from_templates(
            ["Template:Complete list"],
            limit_per_template=12,
            title_keywords=["National parks", "Spacecraft", "World Heritage", "Bridges"],
        )
    )
    raw_meta = b_miner_en.discover_from_meta_categories(
        EN_TRACK_B_META_CATS,
        depth=0,
        limit_per_cat=8,
    )

    channel_buckets = [
        ("B1_entity_backlinks", raw_bl),
        ("B2_template_cirrus", raw_tpl),
        ("B3_meta_categories", raw_meta),
    ]

    track_b_records: list[dict[str, Any]] = []
    track_b_funnel: dict[str, dict[str, Any]] = {}
    seen_en_titles: set[str] = set()

    for ch_name, raw_items in channel_buckets:
        closed_items, closure_stats = b_miner_en.filter_closed_candidate_pages(raw_items, max_per_stem=2)
        inspected, cands = _parallel_mine_track_b(
            b_miner_en,
            closed_items,
            max_pages=max_track_b_per_channel,
            max_workers=max_workers,
            seen_titles=seen_en_titles,
            errors=errors,
            stage_name=ch_name,
        )
        sets_emitted = 0
        for cand in cands:
            sets_emitted += len(cand.extracted_sets)
            for sn, gr in zip(cand.extracted_sets, cand.grounding_reports):
                d = sn.to_dict()
                d["eval_channel"] = ch_name
                all_sets.append(d)
                track_b_records.append(
                    {
                        "channel": ch_name,
                        "discovery": cand.discovery_channel,
                        "page_title": cand.page_title,
                        "page_url": cand.page_url,
                        "ext_links": cand.external_link_count,
                        "set_name": sn.name,
                        "member_count": sn.member_count,
                        "block_type": sn.metadata.get("block_type"),
                        "row_filter": sn.metadata.get("row_filter"),
                        "grounding_rate": gr.grounding_rate,
                        "sample_members": [m.name for m in sn.members[:8]],
                    }
                )
        track_b_funnel[ch_name] = {
            "raw_discovered": len(raw_items),
            "closure_gate": closure_stats,
            "pages_inspected": inspected,
            "pages_passed": len(cands),
            "page_pass_rate": round(len(cands) / max(1, inspected), 3),
            "sets_emitted": sets_emitted,
        }
        print(
            f"  {ch_name}: raw={len(raw_items)} -> closed={len(closed_items)} "
            f"(dropped_dyn={closure_stats['dropped_dynamic_or_incomplete_template']}, "
            f"open_title={closure_stats['dropped_open_ended_title']}, stem={closure_stats['dropped_stem_diversity_cap']}) "
            f"-> passed={len(cands)}/{inspected}, sets={sets_emitted}",
            flush=True,
        )

    # ==============================================================
    # TRACK B (Chinese): Meta-Categories + Entity Backlinks
    # ==============================================================
    print("[2/3] Track B (ZH): discovering Chinese Wikipedia sets...", flush=True)
    b_miner_zh = TrackBArticleMiner(
        zh_wiki,
        min_rows=8,
        max_rows=120,
        min_members=8,
        min_link_density=0.35,
        llm_client=llm_client,
        assets_dir=assets_dir,
    )
    zh_raw = (
        b_miner_zh.discover_from_meta_categories(ZH_TRACK_B_META_CATS, depth=0, limit_per_cat=8)
        + b_miner_zh.discover_from_entity_backlinks(ZH_SEED_ENTITIES, limit_per_entity=40, max_kept_per_entity=3)
    )
    zh_closed, zh_closure_stats = b_miner_zh.filter_closed_candidate_pages(zh_raw, max_per_stem=2)
    zh_inspected, zh_cands = _parallel_mine_track_b(
        b_miner_zh,
        zh_closed,
        max_pages=max_zh,
        max_workers=max_workers,
        seen_titles=set(),
        errors=errors,
        stage_name="B_zh",
    )
    zh_records: list[dict[str, Any]] = []
    for cand in zh_cands:
        for sn, gr in zip(cand.extracted_sets, cand.grounding_reports):
            d = sn.to_dict()
            d["eval_channel"] = "B_zh"
            all_sets.append(d)
            zh_records.append(
                {
                    "channel": "B_zh",
                    "discovery": cand.discovery_channel,
                    "page_title": cand.page_title,
                    "page_url": cand.page_url,
                    "ext_links": cand.external_link_count,
                    "set_name": sn.name,
                    "member_count": sn.member_count,
                    "block_type": sn.metadata.get("block_type"),
                    "row_filter": sn.metadata.get("row_filter"),
                    "grounding_rate": gr.grounding_rate,
                    "sample_members": [m.name for m in sn.members[:8]],
                }
            )
    track_b_funnel["B_zh"] = {
        "raw_discovered": len(zh_raw),
        "closure_gate": zh_closure_stats,
        "pages_inspected": zh_inspected,
        "pages_passed": len(zh_cands),
        "page_pass_rate": round(len(zh_cands) / max(1, zh_inspected), 3),
        "sets_emitted": len(zh_records),
    }
    print(f"  B_zh: raw={len(zh_raw)} -> closed={len(zh_closed)} -> passed={len(zh_cands)}/{zh_inspected}, sets={len(zh_records)}", flush=True)

    # ==============================================================
    # TRACK A (English): Round-robin True-Leaf Categories
    # ==============================================================
    print("[3/3] Track A (EN): mining diverse true-leaf categories (max 2/seed)...", flush=True)
    a_miner = TrackACategoryMiner(
        en_wiki,
        min_members=12,
        max_members=60,
        max_subcats=0,
        exclude_topic_categories=True,
    )
    a_ent_raw = a_miner.discover_from_entities(EN_SEED_ENTITIES)
    a_root_raw = a_miner.discover_from_root_categories(
        EN_TRACK_A_ROOTS,
        max_depth=1,
        max_subcats_per_node=18,
        max_candidates=80,
    )
    a_cands = a_miner.filter_and_build(
        a_ent_raw + a_root_raw,
        limit=max_track_a,
        max_per_source=2,
        max_workers=max_workers,
    )
    track_a_records: list[dict[str, Any]] = []
    for ac in a_cands:
        d = ac.set_node.to_dict()
        d["eval_channel"] = "A_leaf_category"
        all_sets.append(d)
        track_a_records.append(
            {
                "set_name": ac.set_node.name,
                "wiki_category": ac.set_node.metadata.get("wiki_category_title", ac.set_node.name),
                "url": ac.set_node.source_url,
                "discovery": ac.discovery_source,
                "member_count": ac.set_node.member_count,
                "subcats": ac.category_info.subcats,
                "qid_coverage": round(ac.qid_coverage, 3),
                "closure_hints": ac.closure_hints,
                "sample_members": [m.name for m in ac.set_node.members[:8]],
            }
        )
    print(f"  Track A: raw_entity={len(a_ent_raw)}, raw_root={len(a_root_raw)} -> diverse_passed={len(a_cands)}", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    all_b = track_b_records + zh_records
    b_counts = [r["member_count"] for r in all_b]
    a_counts = [r["member_count"] for r in track_a_records]

    summary = {
        "mode": "llm_assisted" if llm_client else "zero_llm_deterministic_v2",
        "elapsed_s": elapsed,
        "api_requests": {"en": en_wiki.request_count, "zh": zh_wiki.request_count, "total": en_wiki.request_count + zh_wiki.request_count},
        "total_set_nodes": len(all_sets),
        "error_count": len(errors),
        "track_b": {
            "funnel": track_b_funnel,
            "total_sets": len(all_b),
            "member_count_stats": _dist_stats(b_counts),
            "sweet_spot_12_50_ratio": round(sum(1 for c in b_counts if 12 <= c <= 50) / max(1, len(b_counts)), 3),
            "avg_grounding_rate": round(statistics.mean([r["grounding_rate"] for r in all_b]), 4) if all_b else 0.0,
            "median_external_links": round(statistics.median([r["ext_links"] for r in all_b]), 1) if all_b else 0.0,
            "block_type_counts": dict(Counter(r["block_type"] for r in all_b)),
            "row_filter_counts": dict(Counter(r["row_filter"] for r in all_b)),
        },
        "track_a": {
            "raw_entity_upward": len(a_ent_raw),
            "raw_root_bfs": len(a_root_raw),
            "total_sets": len(track_a_records),
            "unique_sources": len({r["discovery"] for r in track_a_records}),
            "member_count_stats": _dist_stats(a_counts),
            "sweet_spot_12_50_ratio": round(sum(1 for c in a_counts if 12 <= c <= 50) / max(1, len(a_counts)), 3),
            "avg_qid_coverage": round(statistics.mean([r["qid_coverage"] for r in track_a_records]), 4) if track_a_records else 0.0,
            "closure_hint_ratio": round(sum(1 for r in track_a_records if r["closure_hints"]) / max(1, len(track_a_records)), 3),
        },
    }

    save_jsonl(all_sets, out_dir / "sets.jsonl")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if errors:
        save_jsonl(errors, out_dir / "errors.jsonl")

    md: list[str] = [
        "# Dual-Track Category Discovery Batch Evaluation Report (v2)",
        "",
        f"- Mode: `{summary['mode']}` | Elapsed: **{elapsed}s** | API Requests: **{summary['api_requests']['total']}** (`en={en_wiki.request_count}`, `zh={zh_wiki.request_count}`)",
        f"- Total `SetNode`s mined: **{len(all_sets)}** (Track B EN={len(track_b_records)}, Track B ZH={len(zh_records)}, Track A EN={len(track_a_records)}) | Errors: {len(errors)}",
        "",
        "## 1. Quantitative Funnel & Closure Gate Summary",
        "",
        "| Channel | Raw | Dropped (Dynamic/Open/Stem) | Closed Kept | Inspected | Passed Pages | Sets Emitted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ch_name, st in track_b_funnel.items():
        cg = st["closure_gate"]
        dropped = (
            cg["dropped_dynamic_or_incomplete_template"]
            + cg["dropped_open_ended_title"]
            + cg["dropped_stem_diversity_cap"]
        )
        md.append(
            f"| `{ch_name}` | {st['raw_discovered']} | {dropped} "
            f"({cg['dropped_dynamic_or_incomplete_template']}/{cg['dropped_open_ended_title']}/{cg['dropped_stem_diversity_cap']}) | "
            f"{cg['kept']} | {st['pages_inspected']} | {st['pages_passed']} | {st['sets_emitted']} |"
        )
    tb = summary["track_b"]
    ta = summary["track_a"]
    md.extend([
        "",
        f"- Track B member stats: `{tb['member_count_stats']}` | Sweet-spot (12–50): **{tb['sweet_spot_12_50_ratio']:.1%}** | Grounding: **{tb['avg_grounding_rate']:.1%}** | Median ext links: **{tb['median_external_links']}**",
        f"- Track A member stats: `{ta['member_count_stats']}` | Sweet-spot (12–50): **{ta['sweet_spot_12_50_ratio']:.1%}** | Unique sources: **{ta['unique_sources']}** | QID cov: **{ta['avg_qid_coverage']:.1%}**",
        "",
        "---",
        "## 2. Track B Audit Table (English — Natural Names + Closed Lists Only)",
        "",
        "| # | Channel | Set Name | Count | Type / Filter | ExtLinks | Sample Members |",
        "| ---: | --- | --- | ---: | --- | ---: | --- |",
    ])
    for idx, r in enumerate(track_b_records, 1):
        samples = ", ".join(r["sample_members"][:5]).replace("|", "\\|")
        sname = r["set_name"].replace("|", "\\|")
        md.append(
            f"| {idx} | `{r['channel']}` | [{sname}]({r['page_url']}) | {r['member_count']} | "
            f"`{r['block_type']}/{r['row_filter']}` | {r['ext_links']} | {samples} |"
        )

    md.extend([
        "",
        "## 3. Track B Audit Table (Chinese)",
        "",
        "| # | Discovery | Set Name | Count | Type / Filter | ExtLinks | Sample Members |",
        "| ---: | --- | --- | ---: | --- | ---: | --- |",
    ])
    for idx, r in enumerate(zh_records, 1):
        samples = ", ".join(r["sample_members"][:5]).replace("|", "\\|")
        sname = r["set_name"].replace("|", "\\|")
        md.append(
            f"| {idx} | `{r['discovery']}` | [{sname}]({r['page_url']}) | {r['member_count']} | "
            f"`{r['block_type']}/{r['row_filter']}` | {r['ext_links']} | {samples} |"
        )

    md.extend([
        "",
        "## 4. Track A Audit Table (True-Leaf Categories — Diverse Round-Robin)",
        "",
        "| # | Discovery | Natural Set Name | Count | QID% | Closure Hints | Sample Members |",
        "| ---: | --- | --- | ---: | ---: | --- | --- |",
    ])
    for idx, r in enumerate(track_a_records, 1):
        samples = ", ".join(r["sample_members"][:5]).replace("|", "\\|")
        hints = ", ".join(r["closure_hints"][:2]).replace("|", "\\|") or "—"
        sname = r["set_name"].replace("|", "\\|")
        md.append(
            f"| {idx} | `{r['discovery']}` | [{sname}]({r['url']}) | {r['member_count']} | "
            f"{r['qid_coverage']:.0%} | {hints} | {samples} |"
        )

    report_path = out_dir / "audit_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\nEvaluation v2 complete in {elapsed}s! Total sets={len(all_sets)}", flush=True)
    print(f"Audit report: {report_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "discovery_eval_v2")
    parser.add_argument("--max-track-a", type=int, default=20)
    parser.add_argument("--max-track-b-per-channel", type=int, default=6)
    parser.add_argument("--max-zh", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--llm-base-url", type=str, default=os.environ.get("SAC_LLM_BASE_URL", ""))
    parser.add_argument("--llm-api-key", type=str, default=os.environ.get("SAC_LLM_API_KEY", ""))
    parser.add_argument("--llm-model", type=str, default=os.environ.get("SAC_LLM_MODEL", ""))
    args = parser.parse_args()

    client = None
    if args.llm_base_url and args.llm_api_key and args.llm_model:
        client = SimpleOpenAIClient(
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            model=args.llm_model,
        )

    run_eval(
        args.out_dir,
        max_track_a=args.max_track_a,
        max_track_b_per_channel=args.max_track_b_per_channel,
        max_zh=args.max_zh,
        max_workers=args.max_workers,
        llm_client=client,
    )
