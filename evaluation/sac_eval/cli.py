"""Command-line interface for sac-eval."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from .config import DockerConfig, EvalConfig, JudgeConfig, ModelConfig, SandboxConfig
from .judge import evaluate_run
from .runner import run_eval_set, summarize_run
from .sandbox import cleanup_docker_containers


def _parse_key_value(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        parsed[k] = v
    return parsed


def _format_summary(summary: dict[str, Any]) -> str:
    if "benchmarks" in summary:
        lines = [
            "=== Eval Set Summary ===",
            f"Output dir:    {summary['output_dir']}",
            f"Total samples: {summary['completed_samples']}/{summary['total_samples']} completed",
        ]
        if summary.get("judged_samples"):
            acc = summary["overall_accuracy"]
            lines.append(
                f"Overall acc:   {summary['correct_samples']}/{summary['judged_samples']} "
                f"({acc * 100:.2f}%)"
            )
        lines.append("Benchmarks:")
        for name, sub in summary["benchmarks"].items():
            acc_str = f"{sub['accuracy'] * 100:.2f}%" if sub.get("accuracy") is not None else "n/a"
            lines.append(
                f"  - {name}: completed={sub['completed_samples']}/{sub['total_samples']} "
                f"judged={sub['judged_samples']} acc={acc_str}"
            )
        return "\n".join(lines)

    lines = [
        "=== Evaluation Summary ===",
        f"Run dir:       {summary['run_dir']}",
        f"Samples:       {summary['completed_samples']}/{summary['total_samples']} completed "
        f"({summary['completion_rate'] * 100:.1f}%)",
        f"Terminations:  {summary['termination_reasons']}",
        f"Avg steps:     {summary['avg_model_calls']} | Avg actions: {summary['avg_actions']}",
        f"Latency (s):   avg={summary['latency_s']['avg']} p50={summary['latency_s']['p50']} "
        f"p95={summary['latency_s']['p95']}",
    ]
    if summary.get("judged_samples"):
        acc = summary["accuracy"]
        lines.append(
            f"Accuracy:      {summary['correct_samples']}/{summary['judged_samples']} "
            f"({acc * 100:.2f}%)"
        )
    if summary.get("sdk_tool_calls"):
        lines.append(f"SDK tools:     {summary['sdk_tool_calls']}")

    by_source = summary.get("by_source") or {}
    if len(by_source) > 1:
        lines.append("By source:")
        for src, stats in by_source.items():
            acc_str = f"{stats['accuracy'] * 100:.2f}%" if stats["accuracy"] is not None else "n/a"
            lines.append(
                f"  - {src}: completed={stats['completed']}/{stats['total']} "
                f"judged={stats['judged']} acc={acc_str}"
            )

    by_cat = summary.get("by_category") or {}
    if len(by_cat) > 1 or (len(by_cat) == 1 and "uncategorized" not in by_cat):
        lines.append("By category:")
        for cat, stats in by_cat.items():
            acc_str = f"{stats['accuracy'] * 100:.2f}%" if stats["accuracy"] is not None else "n/a"
            lines.append(
                f"  - {cat}: completed={stats['completed']}/{stats['total']} "
                f"judged={stats['judged']} acc={acc_str}"
            )
    return "\n".join(lines)


def _cmd_run(args: argparse.Namespace) -> int:
    sandbox_env = _parse_key_value(args.sandbox_env or [])
    extra_body = json.loads(args.model_extra_body) if args.model_extra_body else {}
    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8") if args.system_prompt_file else None
    judge_prompt = Path(args.judge_prompt_file).read_text(encoding="utf-8") if args.judge_prompt_file else None

    enable_thinking: bool | None = None
    if args.enable_thinking:
        enable_thinking = True
    elif args.disable_thinking:
        enable_thinking = False

    raw_model_urls = args.model_base_url or [os.environ.get("MODEL_BASE_URL", "http://127.0.0.1:8000/v1")]
    parsed_model_urls = [u.strip() for item in raw_model_urls for u in item.split(",") if u.strip()]
    if not parsed_model_urls:
        raise ValueError("At least one --model-base-url must be provided")

    config = EvalConfig(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        run_id=args.run_id or "",
        agent_mode=args.agent_mode,
        concurrency=args.concurrency,
        resume=not args.no_resume,
        retry_errors=args.retry_errors,
        allow_config_mismatch=args.allow_config_mismatch,
        limit=args.limit,
        offset=args.offset,
        sample_ids=args.sample_id or [],
        category=args.category,
        source=args.source,
        max_steps=args.max_steps,
        max_actions=args.max_actions,
        shell_timeout_s=args.shell_timeout,
        wall_timeout_s=args.wall_timeout,
        max_observation_chars=args.max_observation_chars,
        attach_input_images=not args.no_attach_input_images,
        max_input_image_dim=(args.max_input_image_dim if args.max_input_image_dim and args.max_input_image_dim > 0 else None),
        force_final_answer_on_limit=not args.no_force_final_answer,
        system_prompt=system_prompt,
        sac_harness_path=args.sac_harness_path,
        model=ModelConfig(
            base_url=parsed_model_urls[0],
            base_urls=parsed_model_urls if len(parsed_model_urls) > 1 else [],
            model=args.model_name,
            api_key=args.model_api_key or os.environ.get("MODEL_API_KEY", ""),
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
            enable_thinking=enable_thinking,
            api_max_retries=args.api_max_retries,
            extra_body=extra_body,
        ),
        sandbox=SandboxConfig(
            backend=args.backend,
            max_output_bytes=args.max_output_bytes,
            env=sandbox_env,
            unshare_memory_limit_mb=args.unshare_memory_mb,
            unshare_max_procs=args.unshare_max_procs,
            docker=DockerConfig(
                image=args.docker_image,
                docker_bin=args.docker_bin,
                network=args.docker_network,
                cpus=args.docker_cpus,
                memory=args.docker_memory,
                pids_limit=args.docker_pids_limit,
                shm_size=args.docker_shm_size,
                user=args.docker_user or "",
                extra_run_args=args.docker_arg or [],
            ),
        ),
        judge=JudgeConfig(
            mode=args.judge,
            prompt_style=args.judge_prompt_style,
            base_url=args.judge_base_url,
            model=args.judge_model,
            api_key=args.judge_api_key or os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            timeout_s=args.judge_timeout,
            concurrency=args.judge_concurrency,
            extract_answer=not args.no_extract_answer,
            answer_file=args.answer_file,
            prompt_template=judge_prompt,
        ),
    )

    summary = run_eval_set(config)
    print(_format_summary(summary))
    return 0


def _cmd_judge(args: argparse.Namespace) -> int:
    judge_prompt = Path(args.judge_prompt_file).read_text(encoding="utf-8") if args.judge_prompt_file else None
    enable_thinking: bool | None = None
    if args.enable_thinking:
        enable_thinking = True
    elif args.disable_thinking:
        enable_thinking = False
    cfg = JudgeConfig(
        mode=args.mode,
        prompt_style=args.prompt_style,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key or os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
        timeout_s=args.timeout,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        enable_thinking=enable_thinking,
        extract_answer=not args.no_extract_answer,
        answer_file=args.answer_file,
        prompt_template=judge_prompt,
    )
    evaluate_run(args.run_dir, cfg, overwrite=args.overwrite)
    summary = summarize_run(args.run_dir)
    print(_format_summary(summary))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    summary = summarize_run(args.run_dir)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(_format_summary(summary))
    return 0


def _cmd_cleanup_docker(args: argparse.Namespace) -> int:
    removed = cleanup_docker_containers(run_id=args.run_id, docker_bin=args.docker_bin)
    print(f"Removed {len(removed)} container(s).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sac-eval", description="Lightweight sandboxed evaluation for Search as Code")
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run parallel sandboxed evaluation (single file or benchmark directory)")
    p_run.add_argument("--dataset", required=True, help="Dataset file (.jsonl/.json/.csv/.parquet) or directory of datasets")
    p_run.add_argument("--output-dir", required=True, help="Directory to store run artifacts")
    p_run.add_argument("--run-id", default="", help="Optional run identifier (used for Docker container labels)")
    p_run.add_argument(
        "--agent-mode",
        choices=["sac", "react"],
        default="sac",
        help="Agent harness mode: 'sac' (Search-as-Code shell) or 'react' (declarative 6-tool ReAct baseline)",
    )
    p_run.add_argument("--concurrency", type=int, default=4, help="Parallel rollouts")
    p_run.add_argument("--no-resume", action="store_true", help="Re-run samples even if result.json exists")
    p_run.add_argument("--retry-errors", action="store_true", help="Re-run retryable failed samples when resuming")
    p_run.add_argument("--allow-config-mismatch", action="store_true", help="Bypass resume model/sandbox mismatch check")
    p_run.add_argument("--offset", type=int, default=0)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--sample-id", action="append", help="Filter to specific sample_id (repeatable)")
    p_run.add_argument("--category", default=None, help="Filter to a specific category")
    p_run.add_argument("--source", default=None, help="Filter to a specific benchmark source")

    # agent limits
    p_run.add_argument("--max-steps", type=int, default=100)
    p_run.add_argument("--max-actions", type=int, default=150)
    p_run.add_argument("--shell-timeout", type=float, default=60.0)
    p_run.add_argument("--wall-timeout", type=float, default=1800.0)
    p_run.add_argument("--max-observation-chars", type=int, default=16000)
    p_run.add_argument("--no-attach-input-images", action="store_true", help="Only save input images to workspace/inputs/ without attaching them to turn-0 user message")
    p_run.add_argument("--max-input-image-dim", type=int, default=1600, help="Resize turn-0 input images so longest side <= N px (0 disables)")
    p_run.add_argument("--no-force-final-answer", action="store_true", help="Disable forced final-answer turn when hitting step/action limit")
    p_run.add_argument("--system-prompt-file", default=None)
    p_run.add_argument("--sac-harness-path", default=None, help="Path to sac-harness/sac-harness package root")

    # model (opt-in sampling params: omitted unless explicitly passed; max_tokens defaults to 16000)
    p_run.add_argument(
        "--model-base-url",
        action="append",
        default=None,
        help="OpenAI-compatible base URL (repeatable or comma-separated for multi-replica load balancing)",
    )
    p_run.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "sac-model"))
    p_run.add_argument("--model-api-key", default="")
    p_run.add_argument("--max-tokens", type=int, default=16000)
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--repetition-penalty", type=float, default=None)
    p_run.add_argument("--presence-penalty", type=float, default=None)
    thinking = p_run.add_mutually_exclusive_group()
    thinking.add_argument("--enable-thinking", action="store_true")
    thinking.add_argument("--disable-thinking", action="store_true")
    p_run.add_argument("--api-max-retries", type=int, default=2)
    p_run.add_argument("--model-extra-body", default="", help="Extra JSON fields merged into model payload")

    # sandbox
    p_run.add_argument("--backend", choices=["docker", "unshare", "local"], default="unshare")
    p_run.add_argument("--max-output-bytes", type=int, default=16000)
    p_run.add_argument("--sandbox-env", action="append", help="Extra KEY=VALUE env var injected into sandbox")
    p_run.add_argument("--unshare-memory-mb", type=int, default=None)
    p_run.add_argument("--unshare-max-procs", type=int, default=None)
    p_run.add_argument("--docker-image", default="sac-base:latest")
    p_run.add_argument("--docker-bin", default="docker")
    p_run.add_argument("--docker-network", default="bridge")
    p_run.add_argument("--docker-cpus", type=float, default=2.0)
    p_run.add_argument("--docker-memory", default="4g")
    p_run.add_argument("--docker-pids-limit", type=int, default=256)
    p_run.add_argument("--docker-shm-size", default="512m")
    p_run.add_argument("--docker-user", default="")
    p_run.add_argument("--docker-arg", action="append", help="Extra argument passed to `docker run`")

    # judge
    p_run.add_argument("--judge", choices=["none", "exact", "contains", "llm"], default="none")
    p_run.add_argument("--judge-prompt-style", choices=["official", "local", "json"], default="official")
    p_run.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1"))
    p_run.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    p_run.add_argument("--judge-api-key", default="")
    p_run.add_argument("--judge-timeout", type=float, default=60.0)
    p_run.add_argument("--judge-concurrency", type=int, default=8)
    p_run.add_argument("--judge-prompt-file", default=None)
    p_run.add_argument("--answer-file", default=None, help="Optional external reference answer dataset")
    p_run.add_argument("--no-extract-answer", action="store_true", help="Pass raw prediction without tag/boxed extraction")
    p_run.set_defaults(func=_cmd_run)

    # judge standalone
    p_judge = sub.add_parser("judge", help="Judge an existing evaluation run directory")
    p_judge.add_argument("--run-dir", required=True)
    p_judge.add_argument("--mode", choices=["exact", "contains", "llm"], default="llm")
    p_judge.add_argument("--prompt-style", choices=["official", "local", "json"], default="official")
    p_judge.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1"))
    p_judge.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    p_judge.add_argument("--api-key", default="")
    p_judge.add_argument("--timeout", type=float, default=60.0)
    p_judge.add_argument("--concurrency", type=int, default=8)
    p_judge.add_argument("--max-tokens", type=int, default=1024)
    judge_thinking = p_judge.add_mutually_exclusive_group()
    judge_thinking.add_argument("--enable-thinking", action="store_true")
    judge_thinking.add_argument("--disable-thinking", action="store_true")
    p_judge.add_argument("--judge-prompt-file", default=None)
    p_judge.add_argument("--answer-file", default=None)
    p_judge.add_argument("--no-extract-answer", action="store_true")
    p_judge.add_argument("--overwrite", action="store_true")
    p_judge.set_defaults(func=_cmd_judge)

    # summary
    p_sum = sub.add_parser("summary", help="Recompute and display summary for an evaluation run")
    p_sum.add_argument("--run-dir", required=True)
    p_sum.add_argument("--json", action="store_true")
    p_sum.set_defaults(func=_cmd_summary)

    # cleanup-docker
    p_clean = sub.add_parser("cleanup-docker", help="Remove leftover Docker containers created by sac-eval")
    p_clean.add_argument("--run-id", default=None, help="Only remove containers belonging to this run_id")
    p_clean.add_argument("--docker-bin", default="docker")
    p_clean.set_defaults(func=_cmd_cleanup_docker)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
