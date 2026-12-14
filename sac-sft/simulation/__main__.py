"""Author simulated SaC tool-use demonstrations without running student commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import atomic, digest, line
from teacher import PUBLIC, TOOLS, api_config, OpenAIChatModel
from quality import check
from author import author, packets
from formatting import render


def create(task, args, config):
    case = args.out / hashlib.sha256(task["id"].encode()).hexdigest()[:24]
    case.mkdir(exist_ok=True)
    feedback = None
    for attempt in range(1, args.attempts + 1):
        decision = case / f"{attempt}.json"
        if decision.exists():
            report = json.loads(decision.read_text())
        else:
            directory = Path(tempfile.mkdtemp(dir=case, prefix=f"{attempt}-"))
            report = dict(mode="simulated", executed=False, id=task["id"], edge_id=task["edge_id"],
                          attempt=attempt, accepted=False, path=str(directory.relative_to(args.out)))
            try:
                raw = author(OpenAIChatModel(config), task, args.max_steps, args.timeout, feedback)
            except Exception as exc:
                report["reason"] = "teacher_" + type(exc).__name__
            else:
                atomic(directory / "draft.txt", [raw])
                try:
                    sample = render(raw, task, args.max_steps)
                except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
                    reason = str(exc)
                    report["reason"] = reason if reason.isidentifier() else type(exc).__name__
                else:
                    sample["provenance"]["teacher"] = config.model
                    atomic(directory / "sample.json", [line(sample)])
                    report.update(accepted=True, source_matched=bool(task["sources"]),
                                  simulated_actions=(len(sample["messages"]) - 3) // 2)
            atomic(decision, [line(report)])
            print(line(report), end="", flush=True)
        if report["accepted"]:
            return report
        feedback = report["reason"]
    return report


def collect(args):
    tasks = list(packets(args.tasks, args.edges, args.corpus, args.allow_unverified))
    check(tasks and args.max_steps >= 3 and min(args.timeout, args.workers, args.attempts) > 0,
          "Need tasks, at least 3 steps, and positive limits")
    config = api_config(args.model)
    manifest = dict(mode="simulated", executed=False, model=args.model,
                    endpoint=hashlib.sha256(config.base_url.encode()).hexdigest(),
                    inputs={k: digest(p) for k, p in vars(args).items()
                            if k in ("tasks", "edges", "corpus") and p},
                    code={p.name: digest(p) for p in HERE.glob("*.py")},
                    runtime=hashlib.sha256(line([PUBLIC, TOOLS]).encode()).hexdigest(),
                    max_steps=args.max_steps, allow_unverified=args.allow_unverified)
    path = args.out / "manifest.json"
    if path.exists():
        check(json.loads(path.read_text()) == manifest, "Run configuration changed. Choose a new --out")
    else:
        check(not any(p.name != ".lock" for p in args.out.iterdir()), "Choose an empty --out")
        atomic(path, [line(manifest)])
    with ThreadPoolExecutor(args.workers) as pool:
        reports = list(pool.map(lambda task: create(task, args, config), tasks))
    atomic(args.out / "decisions.jsonl", map(line, reports))
    counts = {}
    for matched, name in ((True, "simulated.train"), (False, "simulated.unverified")):
        selected = [r for r in reports if r["accepted"] and r["source_matched"] == matched]
        atomic(args.out / (name + ".jsonl"),
               ((args.out / r["path"] / "sample.json").read_text() for r in selected))
        counts[name] = len(selected)
    print(line(dict(mode="simulated", tasks=len(tasks), rejected=len(tasks)-sum(counts.values()),
                    **counts)), end="")
    return 0 if any(counts.values()) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-unverified", action="store_true")
    parser.add_argument("--model", default="kimi-k3.1-pro")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
