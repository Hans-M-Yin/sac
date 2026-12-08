"""Broad-coverage, multi-domain & zero-bias random SetNode discovery runner.

Demonstrates broad domain coverage WITHOUT relying on a tiny hardcoded seed list:
1. Track B - Random Entity Backlinks (MediaWiki list=random, zero human bias)
2. Track B - Certified Complete / Award Templates (Template:Complete list + Template:Won)
3. Track B - 12-Domain Closed Meta-Categories (round-robin interleaved + shuffled):
   Space, Energy/Power, Transport/Airports/Metro, World Heritage, National Parks,
   Finance/Banks/Stock Exchanges, Governance/Treaties, Science/Nobel/Instruments,
   Medicine/Hospitals, Bridges/Dams, Awards, International Sports
4. Track A - True-Leaf Categories from BOTH random Wikipedia articles AND 10-domain roots
   (round-robin interleaved, max 2/source, subcats == 0)

Uses persistent Keep-Alive HTTPS proxy tunneling (~0.6s/req, 10x faster, zero 429).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.set_miner import (
    TrackACategoryMiner,
    TrackBArticleMiner,
    save_jsonl,
)
from sac.wiki_api import MediaWikiClient


BROAD_TRACK_B_META_CATS = [
    # 1. Space & Astronomy
    "Category:Lists of spacecraft",
    # 2. Energy & Power Infrastructure
    "Category:Lists of power stations",
    # 3. Aviation & Transport
    "Category:Lists of airports by country",
    "Category:Lists of rapid transit systems",
    # 4. Geography & Heritage
    "Category:Lists of World Heritage Sites",
    "Category:Lists of national parks",
    # 5. Civil Engineering
    "Category:Lists of bridges",
    "Category:Lists of dams and reservoirs",
    # 6. Finance, Banks & Airlines
    "Category:Lists of banks by country",
    "Category:Lists of airlines by country",
    # 7. Governance, Treaties & International Orgs
    "Category:Lists of member states",
    "Category:Lists of treaties",
    # 8. Science, Awards & Academia
    "Category:Lists of Nobel laureates",
    "Category:Science and technology awards",
    # 9. Medicine & Botanical
    "Category:Lists of hospitals by country",
    "Category:Lists of botanical gardens",
    # 10. Culture & Sports
    "Category:2024 film awards",
    "Category:Lists of Olympic medalists",
]

BROAD_TRACK_A_ROOTS = [
    "Category:National parks by country",
    "Category:World Heritage Sites by country",
    "Category:Spacecraft by launch vehicle",
    "Category:Nuclear power stations by country",
    "Category:Airports by country",
    "Category:Bridges by country",
    "Category:Stock exchanges by country",
    "Category:Rapid transit by country",
    "Category:Science and technology awards",
    "Category:International organizations",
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


def _mine_track_b_channel(
    miner: TrackBArticleMiner,
    candidates: list[tuple[str, str]],
    *,
    max_pages: int,
    seen_titles: set[str],
    errors: list[dict[str, str]],
    stage_name: str,
) -> tuple[int, list[Any]]:
    inspected = 0
    results = []
    for title, tag in candidates:
        if len(results) >= max_pages:
            break
        if title in seen_titles:
            continue
        seen_titles.add(title)
        inspected += 1
        try:
            cand = miner.inspect_and_mine_page(title, discovery_channel=tag)
        except Exception as exc:
            errors.append({"stage": stage_name, "title": title, "error": str(exc)})
            continue
        if cand is not None:
            results.append(cand)
            print(
                f"    [OK][{stage_name}] {cand.page_title} -> "
                f"{[f'{s.name} ({s.member_count})' for s in cand.extracted_sets]}",
                flush=True,
            )
    return inspected, results


def run_broad_discovery(
    out_dir: Path,
    *,
    random_entity_count: int = 35,
    max_b_random: int = 6,
    max_b_template: int = 8,
    max_b_meta: int = 18,
    max_track_a: int = 24,
) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"

    wiki = MediaWikiClient(lang="en", timeout_s=20.0, max_retries=4, min_interval_s=0.1, use_keepalive=True)
    all_sets: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    try:
        # --------------------------------------------------------------
        # Step 0: Zero-bias random entity sampling from full Wikipedia
        # --------------------------------------------------------------
        print(f"[0/4] Sampling {random_entity_count} zero-bias random Wikipedia articles...", flush=True)
        random_entities = wiki.get_random_pages(limit=random_entity_count, namespace=0)
        print(f"  Sampled {len(random_entities)} random pages (e.g., {random_entities[:5]})", flush=True)

        b_miner = TrackBArticleMiner(
            wiki,
            min_rows=10,
            max_rows=120,
            min_members=10,
            min_link_density=0.45,
            assets_dir=assets_dir,
        )

        seen_titles: set[str] = set()
        track_b_records: list[dict[str, Any]] = []
        track_b_funnel: dict[str, dict[str, Any]] = {}

        # --------------------------------------------------------------
        # Step 1: Track B - Random Entity Backlinks (100% zero bias)
        # --------------------------------------------------------------
        print("[1/4] Track B (Channel 1: Random Entity Backlinks)...", flush=True)
        raw_rand_bl = b_miner.discover_from_entity_backlinks(
            random_entities[:25],
            limit_per_entity=40,
            max_kept_per_entity=3,
        )
        closed_rand, st_rand = b_miner.filter_closed_candidate_pages(raw_rand_bl, max_per_stem=2)
        insp_r, cands_r = _mine_track_b_channel(
            b_miner, closed_rand, max_pages=max_b_random,
            seen_titles=seen_titles, errors=errors, stage_name="B1_random_backlinks",
        )
        track_b_funnel["B1_random_backlinks"] = {
            "raw": len(raw_rand_bl), "closure_gate": st_rand,
            "inspected": insp_r, "passed": len(cands_r),
            "sets": sum(len(c.extracted_sets) for c in cands_r),
        }

        # --------------------------------------------------------------
        # Step 2: Track B - Template CirrusSearch (Complete list + Won)
        # --------------------------------------------------------------
        print("[2/4] Track B (Channel 2: Template:Complete list & Template:Won)...", flush=True)
        raw_tpl_complete = b_miner.discover_from_templates(
            ["Template:Complete list"],
            limit_per_template=24,
            require_title_hint=False,
            title_keywords=["parks", "spacecraft", "bridges", "airports", "hospitals", "awards", "banks", "treaties"],
        )
        raw_tpl_won = b_miner.discover_from_templates(
            ["Template:Won"],
            limit_per_template=12,
            require_title_hint=True,
            title_keywords=["Awards", "Festival", "Prize", "Championship"],
        )
        raw_tpl = raw_tpl_complete + raw_tpl_won
        closed_tpl, st_tpl = b_miner.filter_closed_candidate_pages(raw_tpl, max_per_stem=2)
        insp_t, cands_t = _mine_track_b_channel(
            b_miner, closed_tpl, max_pages=max_b_template,
            seen_titles=seen_titles, errors=errors, stage_name="B2_template_cirrus",
        )
        track_b_funnel["B2_template_cirrus"] = {
            "raw": len(raw_tpl), "closure_gate": st_tpl,
            "inspected": insp_t, "passed": len(cands_t),
            "sets": sum(len(c.extracted_sets) for c in cands_t),
        }

        # --------------------------------------------------------------
        # Step 3: Track B - 18-Category Broad Multi-Domain Round-Robin
        # --------------------------------------------------------------
        print("[3/4] Track B (Channel 3: 10-Domain Broad Meta-Categories Round-Robin)...", flush=True)
        raw_meta = b_miner.discover_from_meta_categories(
            BROAD_TRACK_B_META_CATS,
            depth=0,
            limit_per_cat=6,
            shuffle_seed=42,
        )
        closed_meta, st_meta = b_miner.filter_closed_candidate_pages(raw_meta, max_per_stem=2)
        insp_m, cands_m = _mine_track_b_channel(
            b_miner, closed_meta, max_pages=max_b_meta,
            seen_titles=seen_titles, errors=errors, stage_name="B3_broad_meta_cats",
        )
        track_b_funnel["B3_broad_meta_cats"] = {
            "raw": len(raw_meta), "closure_gate": st_meta,
            "inspected": insp_m, "passed": len(cands_m),
            "sets": sum(len(c.extracted_sets) for c in cands_m),
        }

        for ch_name, cands in [
            ("B1_random_backlinks", cands_r),
            ("B2_template_cirrus", cands_t),
            ("B3_broad_meta_cats", cands_m),
        ]:
            for cand in cands:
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
                            "sample_members": [m.name for m in sn.members[:6]],
                        }
                    )

        # --------------------------------------------------------------
        # Step 4: Track A - Random Entities + 10-Domain Broad Roots
        # --------------------------------------------------------------
        print("[4/4] Track A (Random Entities + 10-Domain Roots, subcats=0, max 2/source)...", flush=True)
        a_miner = TrackACategoryMiner(
            wiki,
            min_members=12,
            max_members=60,
            max_subcats=0,
            exclude_topic_categories=True,
        )
        a_from_rand = a_miner.discover_from_entities(random_entities)
        a_from_roots = a_miner.discover_from_root_categories(
            BROAD_TRACK_A_ROOTS,
            max_depth=1,
            max_subcats_per_node=12,
            max_candidates=100,
        )
        a_cands = a_miner.filter_and_build(
            a_from_rand + a_from_roots,
            limit=max_track_a,
            max_per_source=2,
            max_workers=1,  # Keep-Alive single-thread = ~0.6s/req, zero 429!
        )
        track_a_records: list[dict[str, Any]] = []
        for ac in a_cands:
            d = ac.set_node.to_dict()
            d["eval_channel"] = "A_broad_leaf"
            all_sets.append(d)
            track_a_records.append(
                {
                    "set_name": ac.set_node.name,
                    "url": ac.set_node.source_url,
                    "discovery": ac.discovery_source,
                    "member_count": ac.set_node.member_count,
                    "qid_coverage": round(ac.qid_coverage, 3),
                    "closure_hints": ac.closure_hints,
                    "sample_members": [m.name for m in ac.set_node.members[:6]],
                }
            )
            print(f"    [OK][Track A] {ac.set_node.name} ({ac.set_node.member_count}) <- {ac.discovery_source}", flush=True)

        elapsed = round(time.monotonic() - t0, 2)
        b_counts = [r["member_count"] for r in track_b_records]
        a_counts = [r["member_count"] for r in track_a_records]

        summary = {
            "elapsed_s": elapsed,
            "api_requests": wiki.request_count,
            "avg_s_per_req": round(elapsed / max(1, wiki.request_count), 2),
            "random_entities_sampled": len(random_entities),
            "total_set_nodes": len(all_sets),
            "error_count": len(errors),
            "track_b": {
                "funnel": track_b_funnel,
                "total_sets": len(track_b_records),
                "unique_discovery_sources": len({r["discovery"] for r in track_b_records}),
                "member_count_stats": _dist_stats(b_counts),
                "sweet_spot_12_50_ratio": round(sum(1 for c in b_counts if 12 <= c <= 50) / max(1, len(b_counts)), 3),
                "median_external_links": round(statistics.median([r["ext_links"] for r in track_b_records]), 1) if track_b_records else 0.0,
                "block_type_counts": dict(Counter(r["block_type"] for r in track_b_records)),
            },
            "track_a": {
                "raw_from_random": len(a_from_rand),
                "raw_from_roots": len(a_from_roots),
                "total_sets": len(track_a_records),
                "unique_sources": len({r["discovery"] for r in track_a_records}),
                "member_count_stats": _dist_stats(a_counts),
                "sweet_spot_12_50_ratio": round(sum(1 for c in a_counts if 12 <= c <= 50) / max(1, len(a_counts)), 3),
                "avg_qid_coverage": round(statistics.mean([r["qid_coverage"] for r in track_a_records]), 4) if track_a_records else 0.0,
            },
        }

        save_jsonl(all_sets, out_dir / "sets.jsonl")
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if errors:
            save_jsonl(errors, out_dir / "errors.jsonl")

        md: list[str] = [
            "# Broad-Domain & Zero-Bias Category Discovery Report",
            "",
            f"- Elapsed: **{elapsed}s** | API Requests: **{wiki.request_count}** (**{summary['avg_s_per_req']}s/req** via Keep-Alive!) | Errors: {len(errors)}",
            f"- Total `SetNode`s mined: **{len(all_sets)}** (Track B={len(track_b_records)} across **{summary['track_b']['unique_discovery_sources']}** sources, Track A={len(track_a_records)} across **{summary['track_a']['unique_sources']}** sources)",
            "",
            "## 1. Track B Funnel",
            "| Channel | Raw | Dropped (Dyn/Open/Stem) | Closed | Inspected | Passed Pages | Sets |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for ch_name, st in track_b_funnel.items():
            cg = st["closure_gate"]
            dropped = cg["dropped_dynamic_or_incomplete_template"] + cg["dropped_open_ended_title"] + cg["dropped_stem_diversity_cap"]
            md.append(
                f"| `{ch_name}` | {st['raw']} | {dropped} "
                f"({cg['dropped_dynamic_or_incomplete_template']}/{cg['dropped_open_ended_title']}/{cg['dropped_stem_diversity_cap']}) | "
                f"{cg['kept']} | {st['inspected']} | {st['passed']} | {st['sets']} |"
            )

        md.extend([
            "",
            "## 2. Track B Sets (Broad Multi-Domain + Random Backlinks + Complete Templates)",
            "| # | Channel | Source | Natural Set Name | Count | Type | ExtLinks | Sample Members |",
            "| ---: | --- | --- | --- | ---: | --- | ---: | --- |",
        ])
        for idx, r in enumerate(track_b_records, 1):
            samples = ", ".join(r["sample_members"][:5]).replace("|", "\\|")
            sname = r["set_name"].replace("|", "\\|")
            src = r["discovery"].replace("|", "\\|")
            md.append(
                f"| {idx} | `{r['channel']}` | `{src}` | [{sname}]({r['page_url']}) | {r['member_count']} | "
                f"`{r['block_type']}` | {r['ext_links']} | {samples} |"
            )

        md.extend([
            "",
            "## 3. Track A Sets (Random Entities + 10-Domain Roots, `subcats == 0`)",
            "| # | Source | Natural Set Name | Count | QID% | Sample Members |",
            "| ---: | --- | --- | ---: | ---: | --- |",
        ])
        for idx, r in enumerate(track_a_records, 1):
            samples = ", ".join(r["sample_members"][:5]).replace("|", "\\|")
            sname = r["set_name"].replace("|", "\\|")
            src = r["discovery"].replace("|", "\\|")
            md.append(
                f"| {idx} | `{src}` | [{sname}]({r['url']}) | {r['member_count']} | {r['qid_coverage']:.0%} | {samples} |"
            )

        report_path = out_dir / "audit_report.md"
        report_path.write_text("\n".join(md), encoding="utf-8")
        print(f"\nDone in {elapsed}s ({summary['avg_s_per_req']}s/req)! Saved {len(all_sets)} SetNodes.", flush=True)
        print(f"Report: {report_path}", flush=True)
    finally:
        wiki.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "broad_discovery_v1")
    parser.add_argument("--random-entities", type=int, default=35)
    parser.add_argument("--max-b-random", type=int, default=5)
    parser.add_argument("--max-b-template", type=int, default=8)
    parser.add_argument("--max-b-meta", type=int, default=16)
    parser.add_argument("--max-track-a", type=int, default=20)
    args = parser.parse_args()
    run_broad_discovery(
        args.out_dir,
        random_entity_count=args.random_entities,
        max_b_random=args.max_b_random,
        max_b_template=args.max_b_template,
        max_b_meta=args.max_b_meta,
        max_track_a=args.max_track_a,
    )
