"""Post-pass CLI to resolve unlinked SetNode members to canonical Wikipedia articles.

Usage:
    python scripts/resolve_set_members.py --input runs/broad_discovery_v1/sets.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.set_miner import save_jsonl
from sac.wiki_api import MediaWikiClient
from sac.wiki_resolver import TwoStageWikiEntityResolver


def run_resolution(
    input_jsonl: Path,
    *,
    output_jsonl: Path,
    report_md: Path,
    lang: str = "en",
    run_search_fallback: bool = True,
    max_search_per_set: int = 20,
) -> None:
    t0 = time.monotonic()
    records: list[dict[str, Any]] = [
        json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    wiki = MediaWikiClient(lang=lang, timeout_s=20.0, max_retries=4, min_interval_s=0.1, use_keepalive=True)
    resolver = TwoStageWikiEntityResolver(wiki)

    total_before = 0
    total_after = 0
    total_members = 0
    total_s1 = 0
    total_s2 = 0
    total_skipped = 0
    total_unresolved = 0
    sets_100_before = 0
    sets_100_after = 0
    track_b_sets = 0

    per_set_rows: list[str] = []
    all_resolved_examples: list[dict[str, str]] = []
    all_unresolved_examples: list[str] = []

    try:
        for rec in records:
            if rec.get("source_type") != "wiki_article_set":
                continue
            track_b_sets += 1
            stats = resolver.resolve_set_dict_members(
                rec,
                run_search_fallback=run_search_fallback,
                max_search_fallbacks=max_search_per_set,
            )
            total_members += stats.total_members
            total_before += stats.already_linked
            total_after += stats.total_linked_after
            total_s1 += stats.resolved_stage1_exact
            total_s2 += stats.resolved_stage2_search
            total_skipped += stats.skipped_unresolvable
            total_unresolved += stats.unresolved
            if stats.already_linked == stats.total_members and stats.total_members > 0:
                sets_100_before += 1
            if stats.total_linked_after == stats.total_members and stats.total_members > 0:
                sets_100_after += 1

            if stats.resolved_stage1_exact + stats.resolved_stage2_search > 0 or stats.unresolved > 0:
                sname = str(rec.get("name", "")).replace("|", "\\|")
                per_set_rows.append(
                    f"| {sname} | {stats.total_members} | {stats.already_linked} ({stats.coverage_before:.0%}) | "
                    f"+{stats.resolved_stage1_exact} | +{stats.resolved_stage2_search} | "
                    f"{stats.total_linked_after} ({stats.coverage_after:.0%}) | {stats.unresolved} | {stats.skipped_unresolvable} |"
                )
                print(
                    f"  [resolved] {rec.get('name')}: {stats.already_linked}/{stats.total_members} -> "
                    f"{stats.total_linked_after}/{stats.total_members} (s1=+{stats.resolved_stage1_exact}, s2=+{stats.resolved_stage2_search}, unres={stats.unresolved})",
                    flush=True,
                )
            for ex in stats.examples_resolved:
                if len(all_resolved_examples) < 25:
                    all_resolved_examples.append(ex)
            for u in stats.examples_unresolved:
                if len(all_unresolved_examples) < 20:
                    all_unresolved_examples.append(u)
    finally:
        wiki.close()

    elapsed = round(time.monotonic() - t0, 2)
    save_jsonl(records, output_jsonl)

    cov_before = total_before / max(1, total_members)
    cov_after = total_after / max(1, total_members)
    resolvable_denom = max(1, total_members - total_skipped)
    cov_after_resolvable = total_after / resolvable_denom

    md = [
        "# Two-Stage Wikipedia Entity Resolution Report (Track B Members)",
        "",
        f"- Input: `{input_jsonl}` | Elapsed: **{elapsed}s** | API Requests: **{wiki.request_count}**",
        f"- Track B sets processed: **{track_b_sets}** | Total members: **{total_members}**",
        f"- Coverage before: **{total_before}/{total_members} ({cov_before:.1%})** (`100%` sets: **{sets_100_before}/{track_b_sets}**)",
        f"- Newly resolved: **+{total_s1 + total_s2}** (Stage 1 exact/redirect: **+{total_s1}**, Stage 2 contextual search: **+{total_s2}**)",
        f"- Coverage after: **{total_after}/{total_members} ({cov_after:.1%})** (`100%` sets: **{sets_100_after}/{track_b_sets}**)",
        f"- Coverage among resolvable entities (excluding {total_skipped} URL/single-char/note rows): **{total_after}/{resolvable_denom} ({cov_after_resolvable:.1%})**",
        f"- Remaining unresolved (genuinely missing on Wiki or ambiguous): **{total_unresolved}**",
        "",
        "## 1. Per-Set Resolution Breakdown (Sets with Unlinked Members)",
        "| Set Name | Total | Before | +Stage1 Exact | +Stage2 Search | After | Unresolved | Skipped Noise |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *per_set_rows,
        "",
        "## 2. Sample Newly Resolved Entities",
        "| Raw Member Name | Resolved Wikipedia Title | Stage | Wikidata QID |",
        "| --- | --- | --- | --- |",
    ]
    for ex in all_resolved_examples:
        md.append(
            f"| `{ex['raw'].replace('|', '/')}` | {ex['resolved_title']} | `{ex['stage']}` | `{ex['qid']}` |"
        )

    md.extend([
        "",
        "## 3. Sample Remaining Unresolved Names (Correctly Rejected / Missing on Wiki)",
        "- " + (", ".join(f"`{u}`" for u in all_unresolved_examples) if all_unresolved_examples else "(none)"),
    ])

    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(md), encoding="utf-8")
    print(f"\nDone in {elapsed}s! Coverage: {cov_before:.1%} -> {cov_after:.1%} (resolvable: {cov_after_resolvable:.1%})", flush=True)
    print(f"Saved: {output_jsonl}", flush=True)
    print(f"Report: {report_md}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "runs" / "broad_discovery_v1" / "sets.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--no-search-fallback", action="store_true")
    parser.add_argument("--max-search-per-set", type=int, default=20)
    args = parser.parse_args()

    out_path = args.output or args.input.with_name("sets_resolved.jsonl")
    rep_path = args.report or args.input.with_name("resolution_report.md")
    run_resolution(
        args.input,
        output_jsonl=out_path,
        report_md=rep_path,
        lang=args.lang,
        run_search_fallback=not args.no_search_fallback,
        max_search_per_set=args.max_search_per_set,
    )
