"""Collect the first passing expert demonstration per query, with isolated retries."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from teacher import AgentConfig, PUBLIC, api_config, run_case
from quality import tasks_from, verify
from retrieval import load_corpus


def line(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"


def atomic(path, lines):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.writelines(lines)
    os.replace(out.name, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def process(task, root, args, docs, config, limits):
    case = root / hashlib.sha256(task["id"].encode()).hexdigest()[:24]
    case.mkdir(exist_ok=True)
    for n in range(1, args.attempts + 1):
        decision = case / f"{n}.json"
        if decision.exists():
            report = json.loads(decision.read_text())
        else:
            directory = Path(tempfile.mkdtemp(dir=case, prefix=f"{n}-"))
            report = dict(id=task["id"], edge_id=task["edge_id"], attempt=n,
                          path=str(directory.relative_to(root)), accepted=False)
            try:
                result, recorder = run_case(task, directory, docs, config, limits)
                report.update({k: v for k, v in result.items() if k not in ("answer", "trace_path")})
                report["retrieval"] = dict(recorder.counts)
                try:
                    sample = verify(task, result, recorder)
                except ValueError as exc:
                    report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
                else:
                    atomic(directory / "sample.json", [line(sample)])
                    report["accepted"] = True
            except Exception as exc:
                report["reason"] = "execution_" + type(exc).__name__
            atomic(decision, [line(report)])
            print(line(report), end="", flush=True)
        if report["accepted"]:
            break
    return report


def collect(args):
    tasks = list(tasks_from(args.tasks, args.edges))
    if not tasks or min(args.workers, args.attempts, args.max_steps, args.timeout) < 1:
        raise ValueError("Need tasks and positive limits")
    if not shutil.which("bwrap"):
        raise RuntimeError("Linux bubblewrap is required to execute model commands")
    docs = load_corpus(args.corpus)
    config = api_config(args.model)
    limits = AgentConfig(max_steps=args.max_steps, max_actions=args.max_steps * 2,
                         wall_timeout_s=args.timeout)
    root = args.out
    code = Path(__file__).resolve().parent
    manifest = dict(collector={str(p.relative_to(code)): digest(p) for p in
                               [*code.glob("*.py"), code / "bridge/sitecustomize.py"]},
                    model=args.model, endpoint=hashlib.sha256(config.base_url.encode()).hexdigest(),
                    tasks=digest(args.tasks), edges=digest(args.edges) if args.edges else None,
                    corpus=digest(args.corpus) if args.corpus else "web",
                    reader=os.getenv("ENHANCED_READER_URL") if docs is None else None,
                    search=os.getenv("SERPER_SEARCH_URL") if docs is None else None,
                    max_steps=args.max_steps, timeout=args.timeout,
                    prompt=hashlib.sha256(PUBLIC.encode()).hexdigest())
    for name in ("reader", "search"):
        if manifest[name]:
            manifest[name] = hashlib.sha256(manifest[name].encode()).hexdigest()
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Run configuration changed. Choose a fresh --out")
    atomic(path, [line(manifest)])
    with ThreadPoolExecutor(args.workers) as pool:
        reports = list(pool.map(lambda t: process(t, root, args, docs, config, limits), tasks))
    passed = [r for r in reports if r["accepted"]]
    atomic(root / "decisions.jsonl", map(line, reports))
    atomic(root / "train.jsonl", ((root / r["path"] / "sample.json").read_text() for r in passed))
    print(line(dict(queries=len(tasks), accepted=len(passed), mode="snapshot" if docs else "web",
                    rejected=Counter(r["reason"] for r in reports if not r["accepted"]))), end="")
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="kimi-k3.1-pro")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
