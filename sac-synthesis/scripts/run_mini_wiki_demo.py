"""Live smoke demo: run Codex Research Agent to build grounded EntityMiniWiki cards
for real unlinked long-tail entities from broad_discovery_v1/sets_resolved.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sac.codex_researcher import CodexMiniWikiRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sets-jsonl",
        type=Path,
        default=ROOT / "runs" / "broad_discovery_v1" / "sets_resolved.jsonl",
    )
    parser.add_argument("--set-query", type=str, default="Banks in Armenia: Commercial banks")
    parser.add_argument("--max-missing", type=int, default=3)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--sandbox", type=str, default="danger-full-access")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "mini_wiki_demo")
    parser.add_argument("--job-name", type=str, default="armenian_banks_v2")
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.sets_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_set = None
    # Prefer the cleaner list/table match with unlinked members
    for rec in records:
        if args.set_query.lower() in str(rec.get("name", "")).lower():
            if rec.get("metadata", {}).get("block_type") == "list" or target_set is None:
                target_set = rec

    if target_set is None:
        raise SystemExit(f"No set matching {args.set_query!r} found in {args.sets_jsonl}")

    print(f"Selected Set: {target_set['name']} (members={target_set['member_count']})", flush=True)
    runner = CodexMiniWikiRunner(
        model=args.model,
        sandbox_mode=args.sandbox,
        enable_live_web_search=True,
        timeout_s=args.timeout,
    )
    res = runner.run_for_set_dict(
        target_set,
        runs_root=args.runs_root,
        max_missing=args.max_missing,
        job_name=args.job_name,
    )
    if res is None:
        raise SystemExit("Selected set has no unlinked entities to research.")

    print(f"\nCodex finished: exit_code={res.exit_code}, elapsed={res.elapsed_s}s", flush=True)
    print(f"Usage: {json.dumps(res.usage, ensure_ascii=False)}", flush=True)
    if res.validation_report:
        vr = res.validation_report
        print(
            f"Validation: verified={vr.verified_count}/{vr.total_entities}, "
            f"insufficient={vr.insufficient_count}, failed={vr.failed_validation_count}, "
            f"citation_precision={vr.citation_precision:.1%} ({vr.citations_passed}/{vr.total_citations_checked}), "
            f"stripped={vr.stripped_claim_count}, vault_docs={vr.vault_doc_count}",
            flush=True,
        )
        print(f"Report: {res.report_md_path}", flush=True)
    else:
        print(f"No validation report produced! stderr:\n{res.stderr_preview}", flush=True)


if __name__ == "__main__":
    main()
