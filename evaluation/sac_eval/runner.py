"""Concurrent evaluation runner, sac-harness integration, resume guards, and reporting."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import EvalConfig, ModelConfig
from .dataset import EvalSample, load_dataset, resolve_dataset_files
from .judge import evaluate_run
from .sandbox import create_environment

# Transient / failure termination reasons that `--retry-errors` will re-run on resume.
# Terminal budget stops (`step_limit`, `action_limit`, `time_limit`) stay skipped like deepsearch's max_turns.
_RETRYABLE_REASONS = {
    "model_error",
    "environment_error",
    "runner_error",
    "invalid_model_response",
    "empty_answer",
}
_TERMINAL_REASONS = {"completed", "step_limit", "action_limit", "time_limit"}
_RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def _ensure_sac_harness_importable(explicit_path: str | None = None) -> None:
    try:
        import sac_harness.agent  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).resolve())
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "sac-harness" / "sac-harness",
            repo_root / "sac-harness",
            Path.cwd() / "sac-harness" / "sac-harness",
            Path.cwd().parent / "sac-harness" / "sac-harness",
        ]
    )
    for candidate in candidates:
        if (candidate / "sac_harness" / "agent.py").is_file():
            path_str = str(candidate)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return

    raise ImportError(
        "Unable to import `sac_harness`. Install it with `pip install -e ../sac-harness/sac-harness` "
        "or pass `--sac-harness-path /path/to/sac-harness/sac-harness`."
    )


class OpenAIChatModel:
    """Stdlib OpenAI-compatible chat model adapter with opt-in sampling and retries."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def build_payload(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
        }
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            payload["top_k"] = self.config.top_k
        if self.config.repetition_penalty is not None:
            payload["repetition_penalty"] = self.config.repetition_penalty
        if self.config.presence_penalty is not None:
            payload["presence_penalty"] = self.config.presence_penalty
        if self.config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.config.enable_thinking}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.config.extra_body:
            payload.update(self.config.extra_body)
        return payload

    def query(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]], timeout_s: float) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload = self.build_payload(messages, tools=tools)
        data = json.dumps(payload).encode("utf-8")
        url = self.config.base_url.rstrip("/") + "/chat/completions"

        deadline = time.monotonic() + max(0.1, float(timeout_s))
        attempts = max(1, int(self.config.api_max_retries) + 1)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Model request exceeded remaining wall timeout")
            req = Request(url, data=data, headers=headers, method="POST")
            try:
                with urlopen(req, timeout=remaining) as resp:
                    raw = resp.read(4_000_000)
                    body = json.loads(raw.decode("utf-8"))
                break
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                last_exc = RuntimeError(f"Model HTTP {exc.code}: {detail}")
                if exc.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= attempts:
                    raise last_exc from exc
            except URLError as exc:
                last_exc = RuntimeError(f"Model network error: {exc.reason}")
                if attempt + 1 >= attempts:
                    raise last_exc from exc
            sleep_s = min(2.0 ** attempt, max(0.0, deadline - time.monotonic() - 0.5))
            if sleep_s > 0:
                time.sleep(sleep_s)
        else:
            assert last_exc is not None
            raise last_exc

        choice = body["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Model output reached max_tokens; refusing partial answer/action")
        message = choice["message"]
        if message.get("role") != "assistant":
            raise ValueError("Expected an assistant response")
        return message


def extract_tool_stats(workspace: Path) -> dict[str, Any]:
    """Read sac-harness's `.sac/tools.sqlite3` (if present) and summarize tool call counts."""
    db_path = workspace / ".sac" / "tools.sqlite3"
    if not db_path.is_file():
        return {"total_calls": 0, "by_tool": {}}
    by_tool: dict[str, dict[str, int]] = {}
    total_calls = 0
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            rows = conn.execute("SELECT tool, result FROM calls").fetchall()
        finally:
            conn.close()
        for tool_name, raw_result in rows:
            total_calls += 1
            stats = by_tool.setdefault(str(tool_name), {"total": 0, "ok": 0, "error": 0})
            stats["total"] += 1
            status = None
            if raw_result:
                try:
                    parsed = json.loads(raw_result)
                    if isinstance(parsed, dict):
                        status = parsed.get("status")
                except ValueError:
                    status = None
            if status == "ok":
                stats["ok"] += 1
            else:
                stats["error"] += 1
    except sqlite3.Error:
        return {"total_calls": 0, "by_tool": {}, "read_error": True}
    return {"total_calls": total_calls, "by_tool": by_tool}


def _stage_sample_images(sample: EvalSample, workspace: Path) -> tuple[list[str], list[str | Path]]:
    """Materialize local/embedded images into `workspace/inputs/` and return (workspace_refs, host_image_refs)."""
    if not sample.image_assets:
        return [], []
    workspace_refs: list[str] = []
    host_refs: list[str | Path] = []
    inputs_dir = workspace / "inputs"
    for idx, asset in enumerate(sample.image_assets):
        if asset.kind == "url":
            workspace_refs.append(asset.value)
            host_refs.append(asset.value)
            continue
        if asset.kind == "bytes":
            inputs_dir.mkdir(parents=True, exist_ok=True)
            ext = asset.ext if asset.ext.startswith(".") else f".{asset.ext}"
            dest_name = f"input_{idx:02d}{ext}"
            dest = inputs_dir / dest_name
            dest.write_bytes(asset.data)
            workspace_refs.append(f"inputs/{dest_name}")
            host_refs.append(dest)
            continue
        src_path = Path(asset.value)
        if not src_path.is_file():
            workspace_refs.append(asset.value)
            continue
        inputs_dir.mkdir(parents=True, exist_ok=True)
        dest_name = f"input_{idx:02d}{src_path.suffix or '.png'}"
        dest = inputs_dir / dest_name
        shutil.copy2(src_path, dest)
        workspace_refs.append(f"inputs/{dest_name}")
        host_refs.append(dest)
    return workspace_refs, host_refs


def _build_task_prompt(
    sample: EvalSample,
    staged_images: list[str],
    *,
    attached_directly: bool = False,
    agent_mode: str = "sac",
) -> str:
    if not staged_images:
        return sample.question
    if agent_mode == "react":
        header = (
            "Input images are attached to this prompt and also saved in your workspace:"
            if attached_directly
            else "Attached input images (accessible in your workspace):"
        )
        lines = [sample.question.rstrip(), "", header]
        for ref in staged_images:
            lines.append(f"- {ref}")
        lines.append(
            "You may inspect or zoom into these local image files with `crop_image(path, left, top, right, bottom)` "
            "or `view_image(path)` if needed."
        )
        return "\n".join(lines)
    if attached_directly:
        lines = [
            sample.question.rstrip(),
            "",
            "Input images are attached to this prompt and also saved in your current working directory:",
        ]
        for ref in staged_images:
            lines.append(f"- {ref}")
        lines.append(
            "You may inspect, crop, or enhance these local image files with Python/Pillow inside `shell` "
            "and use `from sac_harness.tools import view_image; view_image(path)` if needed (do NOT call `view_image` as a top-level tool)."
        )
        return "\n".join(lines)
    lines = [sample.question.rstrip(), "", "Attached input images (accessible in your current working directory):"]
    for ref in staged_images:
        lines.append(f"- {ref}")
    lines.append(
        "Use Python/Pillow and `from sac_harness.tools import view_image; view_image(path)` inside `shell` to inspect local image files if needed."
    )
    return "\n".join(lines)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _git_head(cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _file_metadata(path_str: str) -> dict[str, Any]:
    path = Path(path_str).expanduser().resolve()
    info: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.is_file():
        st = path.stat()
        info["size_bytes"] = st.st_size
        info["mtime"] = st.st_mtime
    return info


def _build_config_snapshot(config: EvalConfig) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(Path(__file__).resolve().parent),
        "dataset_meta": _file_metadata(config.dataset_path),
        "config": config.to_redacted_dict(),
    }


def _check_resume_compatibility(existing_snapshot: dict[str, Any], current: EvalConfig) -> None:
    """Prevent accidentally mixing different models or sandbox setups in one output_dir."""
    if current.allow_config_mismatch:
        return
    prev_cfg = existing_snapshot.get("config") if isinstance(existing_snapshot, dict) else None
    if not isinstance(prev_cfg, dict):
        return
    mismatches: list[str] = []
    prev_mode = prev_cfg.get("agent_mode") or "sac"
    if prev_mode != current.agent_mode:
        mismatches.append(f"agent_mode ({prev_mode!r} != {current.agent_mode!r})")
    prev_model = (prev_cfg.get("model") or {}).get("model")
    if prev_model and prev_model != current.model.model:
        mismatches.append(f"model ({prev_model!r} != {current.model.model!r})")
    prev_backend = (prev_cfg.get("sandbox") or {}).get("backend")
    if prev_backend and prev_backend != current.sandbox.backend:
        mismatches.append(f"sandbox.backend ({prev_backend!r} != {current.sandbox.backend!r})")
    if current.sandbox.backend == "docker" and prev_backend == "docker":
        prev_image = ((prev_cfg.get("sandbox") or {}).get("docker") or {}).get("image")
        if prev_image and prev_image != current.sandbox.docker.image:
            mismatches.append(f"docker.image ({prev_image!r} != {current.sandbox.docker.image!r})")
    if mismatches:
        joined = ", ".join(mismatches)
        raise ValueError(
            f"Refusing to resume into existing output_dir due to config mismatch: {joined}. "
            "Use a new --output-dir or pass --allow-config-mismatch to override."
        )


def _persist_run_configuration(run_dir: Path, config: EvalConfig) -> None:
    """Keep immutable `run_config.json` from initial run and append every invocation to `run_invocations.jsonl`."""
    snapshot = _build_config_snapshot(config)
    config_path = run_dir / "run_config.json"
    if config_path.is_file():
        if config.resume:
            try:
                existing = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = {}
            _check_resume_compatibility(existing, config)
    else:
        _atomic_write_json(config_path, snapshot)

    invocations_path = run_dir / "run_invocations.jsonl"
    with invocations_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def _aggregate_group(records: list[dict[str, Any]], key: str, default_label: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for rec in records:
        label = str(rec.get(key) or default_label)
        bucket = buckets.setdefault(label, {"total": 0, "completed": 0, "judged": 0, "correct": 0, "score_sum": 0.0})
        bucket["total"] += 1
        if rec.get("termination_reason") == "completed":
            bucket["completed"] += 1
        judge = rec.get("judge")
        if isinstance(judge, dict) and judge.get("judged") is True:
            bucket["judged"] += 1
            if judge.get("correct") is True:
                bucket["correct"] += 1
            if isinstance(judge.get("score"), (int, float)):
                bucket["score_sum"] += float(judge["score"])

    result: dict[str, dict[str, Any]] = {}
    for label, bucket in sorted(buckets.items()):
        j = bucket["judged"]
        result[label] = {
            "total": bucket["total"],
            "completed": bucket["completed"],
            "judged": j,
            "correct": bucket["correct"],
            "accuracy": round(bucket["correct"] / j, 4) if j else None,
            "mean_score": round(bucket["score_sum"] / j, 4) if j else None,
        }
    return result


def summarize_run(run_dir: str | Path) -> dict[str, Any]:
    """Aggregate all per-sample `result.json` and `judge.json` files into `summary.json` and `predictions.jsonl`."""
    run_path = Path(run_dir).resolve()
    samples_root = run_path / "samples"
    records: list[dict[str, Any]] = []
    if samples_root.is_dir():
        for sample_dir in sorted(p for p in samples_root.iterdir() if p.is_dir()):
            result_path = sample_dir / "result.json"
            if not result_path.is_file():
                continue
            record = json.loads(result_path.read_text(encoding="utf-8"))
            judge_path = sample_dir / "judge.json"
            if judge_path.is_file():
                record["judge"] = json.loads(judge_path.read_text(encoding="utf-8"))
            records.append(record)

    records.sort(key=lambda r: str(r.get("sample_id", "")))

    pred_path = run_path / "predictions.jsonl"
    tmp_pred = run_path / "predictions.jsonl.tmp"
    with tmp_pred.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_pred.replace(pred_path)

    total = len(records)
    reasons = Counter(str(r.get("termination_reason", "unknown")) for r in records)
    completed = reasons.get("completed", 0)
    latencies = [float(r["elapsed_s"]) for r in records if isinstance(r.get("elapsed_s"), (int, float))]
    model_calls = [int(r.get("model_calls", 0)) for r in records]
    actions = [int(r.get("actions", 0)) for r in records]

    tool_totals: dict[str, dict[str, int]] = {}
    for rec in records:
        by_tool = (rec.get("tool_stats") or {}).get("by_tool") or {}
        for tool_name, counts in by_tool.items():
            agg = tool_totals.setdefault(tool_name, {"total": 0, "ok": 0, "error": 0})
            agg["total"] += int(counts.get("total", 0))
            agg["ok"] += int(counts.get("ok", 0))
            agg["error"] += int(counts.get("error", 0))

    judged = 0
    correct = 0
    score_sum = 0.0
    for rec in records:
        judge = rec.get("judge")
        if isinstance(judge, dict) and judge.get("judged") is True:
            judged += 1
            if judge.get("correct") is True:
                correct += 1
            if isinstance(judge.get("score"), (int, float)):
                score_sum += float(judge["score"])

    summary = {
        "run_dir": str(run_path),
        "total_samples": total,
        "completed_samples": completed,
        "completion_rate": round(completed / total, 4) if total else 0.0,
        "termination_reasons": dict(reasons),
        "judged_samples": judged,
        "correct_samples": correct,
        "accuracy": round(correct / judged, 4) if judged else None,
        "mean_score": round(score_sum / judged, 4) if judged else None,
        "avg_model_calls": round(sum(model_calls) / total, 2) if total else 0.0,
        "avg_actions": round(sum(actions) / total, 2) if total else 0.0,
        "latency_s": {
            "avg": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
        "sdk_tool_calls": tool_totals,
        "by_source": _aggregate_group(records, "source", "default"),
        "by_category": _aggregate_group(records, "category", "uncategorized"),
    }
    _atomic_write_json(run_path / "summary.json", summary)
    return summary


class EvalRunner:
    """Orchestrates parallel sandboxed rollouts with resume guards, tracing, and judging."""

    def __init__(
        self,
        config: EvalConfig,
        *,
        model_factory: Callable[[EvalSample], Any] | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ):
        config.validate()
        self.config = config
        self.model_factory = model_factory
        self.progress_callback = progress_callback or (lambda msg: print(msg, flush=True))
        self.run_dir = Path(config.output_dir).resolve()
        self.run_id = config.run_id or self.run_dir.name
        self._lock = threading.Lock()
        self._endpoints = config.model.resolved_base_urls()
        self._endpoint_inflight = [0] * len(self._endpoints)
        self._endpoint_rr = 0

    def _acquire_endpoint(self) -> tuple[int, str]:
        with self._lock:
            min_load = min(self._endpoint_inflight)
            n = len(self._endpoints)
            chosen = self._endpoint_rr % n
            for offset in range(n):
                idx = (self._endpoint_rr + offset) % n
                if self._endpoint_inflight[idx] == min_load:
                    chosen = idx
                    break
            self._endpoint_inflight[chosen] += 1
            self._endpoint_rr = (chosen + 1) % n
            return chosen, self._endpoints[chosen]

    def _release_endpoint(self, idx: int) -> None:
        with self._lock:
            self._endpoint_inflight[idx] = max(0, self._endpoint_inflight[idx] - 1)

    def _should_skip(self, sample: EvalSample, result_path: Path) -> bool:
        if not self.config.resume or not result_path.is_file():
            return False
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(existing, dict) or existing.get("sample_id") != sample.sample_id:
            return False
        reason = str(existing.get("termination_reason") or "")
        if reason in _TERMINAL_REASONS:
            return True
        if self.config.retry_errors and reason in _RETRYABLE_REASONS:
            return False
        return bool(reason)

    def _run_single_sample(self, sample: EvalSample) -> dict[str, Any]:
        from sac_harness.agent import Agent, AgentConfig, SYSTEM_PROMPT

        sample_dir = self.run_dir / "samples" / sample.safe_dir_name
        result_path = sample_dir / "result.json"
        if self._should_skip(sample, result_path):
            record = json.loads(result_path.read_text(encoding="utf-8"))
            record["_skipped"] = True
            return record

        workspace = sample_dir / "workspace"
        traces_dir = sample_dir / "traces"
        stale_judge = sample_dir / "judge.json"
        if stale_judge.exists():
            stale_judge.unlink()
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        traces_dir.mkdir(parents=True, exist_ok=True)

        staged_images, host_image_refs = _stage_sample_images(sample, workspace)
        attach_images = host_image_refs if (self.config.attach_input_images and host_image_refs) else None
        task_prompt = _build_task_prompt(
            sample,
            staged_images,
            attached_directly=bool(attach_images),
            agent_mode=self.config.agent_mode,
        )
        endpoint_idx, assigned_base_url = self._acquire_endpoint()
        model = (
            self.model_factory(sample)
            if self.model_factory
            else OpenAIChatModel(self.config.model.for_base_url(assigned_base_url))
        )

        agent_cfg = AgentConfig(
            max_steps=self.config.max_steps,
            max_actions=self.config.max_actions,
            shell_timeout_s=self.config.shell_timeout_s,
            wall_timeout_s=self.config.wall_timeout_s,
            max_observation_chars=self.config.max_observation_chars,
            force_final_answer_on_limit=self.config.force_final_answer_on_limit,
        )

        extra_env: dict[str, str] = {}
        if self.config.sac_harness_path and self.config.sandbox.backend != "docker":
            existing_pp = self.config.sandbox.env.get("PYTHONPATH", "")
            extra_env["PYTHONPATH"] = (
                f"{self.config.sac_harness_path}:{existing_pp}" if existing_pp else self.config.sac_harness_path
            )

        started = time.monotonic()
        error_msg = ""
        agent_result: dict[str, Any] = {
            "run_id": "",
            "answer": "",
            "termination_reason": "runner_error",
            "model_calls": 0,
            "actions": 0,
            "trace_path": "",
        }

        try:
            if self.config.agent_mode == "react":
                from sac_harness.react import REACT_SYSTEM_PROMPT, ReActAgent
                from sac_harness.tools import SearchTools

                sdk_tools = SearchTools.from_env(workspace=workspace, env=self.config.sandbox.env or None)
                system_prompt = self.config.system_prompt or REACT_SYSTEM_PROMPT
                agent = ReActAgent(model, sdk_tools, workspace, config=agent_cfg, system_prompt=system_prompt)
                if attach_images:
                    agent_result = agent.run(
                        task_prompt,
                        trace_dir=traces_dir,
                        images=attach_images,
                        max_image_dim=self.config.max_input_image_dim,
                    )
                else:
                    agent_result = agent.run(task_prompt, trace_dir=traces_dir)
            else:
                system_prompt = self.config.system_prompt or SYSTEM_PROMPT
                env = create_environment(
                    workspace,
                    self.config.sandbox,
                    run_id=self.run_id,
                    sample_id=sample.sample_id,
                    extra_env=extra_env or None,
                )
                with env:
                    agent = Agent(model, env, config=agent_cfg, system_prompt=system_prompt)
                    if attach_images:
                        agent_result = agent.run(
                            task_prompt,
                            trace_dir=traces_dir,
                            images=attach_images,
                            max_image_dim=self.config.max_input_image_dim,
                        )
                    else:
                        agent_result = agent.run(task_prompt, trace_dir=traces_dir)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            self._release_endpoint(endpoint_idx)

        elapsed = round(time.monotonic() - started, 3)
        tool_stats = extract_tool_stats(workspace)

        record = {
            "sample_id": sample.sample_id,
            "source": sample.source,
            "category": sample.category,
            "question": sample.question,
            "reference_answer": sample.answer,
            "prediction": agent_result.get("answer", ""),
            "termination_reason": agent_result.get("termination_reason", "runner_error"),
            "model_calls": agent_result.get("model_calls", 0),
            "actions": agent_result.get("actions", 0),
            "elapsed_s": elapsed,
            "agent_mode": self.config.agent_mode,
            "backend": self.config.sandbox.backend if self.config.agent_mode == "sac" else "react",
            "model_base_url": assigned_base_url,
            "agent_run_id": agent_result.get("run_id", ""),
            "trace_path": agent_result.get("trace_path", ""),
            "workspace": str(workspace),
            "tool_stats": tool_stats,
            "error": error_msg or agent_result.get("error", ""),
            "metadata": sample.metadata,
        }
        _atomic_write_json(result_path, record)
        return record

    def run(self) -> dict[str, Any]:
        _ensure_sac_harness_importable(self.config.sac_harness_path)
        samples = load_dataset(
            self.config.dataset_path,
            offset=self.config.offset,
            limit=self.config.limit,
            sample_ids=self.config.sample_ids or None,
            category=self.config.category,
            source=self.config.source,
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "samples").mkdir(parents=True, exist_ok=True)
        _persist_run_configuration(self.run_dir, self.config)

        total = len(samples)
        done = 0

        def _report(rec: dict[str, Any]) -> None:
            nonlocal done
            with self._lock:
                done += 1
                tag = "skipped" if rec.get("_skipped") else rec.get("termination_reason", "unknown")
                self.progress_callback(
                    f"[{done}/{total}] sample={rec['sample_id']} status={tag} "
                    f"steps={rec.get('model_calls', 0)} actions={rec.get('actions', 0)} "
                    f"elapsed={rec.get('elapsed_s', 0)}s"
                )

        if self.config.concurrency == 1 or total <= 1:
            for sample in samples:
                _report(self._run_single_sample(sample))
        else:
            with ThreadPoolExecutor(max_workers=self.config.concurrency) as pool:
                futures = {pool.submit(self._run_single_sample, s): s for s in samples}
                for future in as_completed(futures):
                    _report(future.result())

        if self.config.judge.mode != "none":
            self.progress_callback(
                f"Judging {total} samples with mode={self.config.judge.mode} "
                f"(style={self.config.judge.prompt_style}, concurrency={self.config.judge.concurrency})..."
            )
            evaluate_run(self.run_dir, self.config.judge)

        return summarize_run(self.run_dir)


def run_eval_set(
    config: EvalConfig,
    *,
    model_factory: Callable[[EvalSample], Any] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run either a single dataset file or every dataset file in a directory."""
    files = resolve_dataset_files(config.dataset_path)
    if len(files) == 1 and Path(config.dataset_path).expanduser().is_file():
        return EvalRunner(config, model_factory=model_factory, progress_callback=progress_callback).run()

    out_root = Path(config.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    report = progress_callback or (lambda msg: print(msg, flush=True))

    per_benchmark: dict[str, dict[str, Any]] = {}
    total_samples = 0
    total_completed = 0
    total_judged = 0
    total_correct = 0

    for idx, ds_file in enumerate(files, start=1):
        sub_out = out_root / ds_file.stem
        report(f"=== Benchmark [{idx}/{len(files)}] {ds_file.name} -> {sub_out} ===")
        sub_cfg = deepcopy(config)
        sub_cfg.dataset_path = str(ds_file)
        sub_cfg.output_dir = str(sub_out)
        if config.run_id:
            sub_cfg.run_id = f"{config.run_id}-{ds_file.stem}"
        summary = EvalRunner(sub_cfg, model_factory=model_factory, progress_callback=report).run()
        per_benchmark[ds_file.stem] = summary
        total_samples += summary["total_samples"]
        total_completed += summary["completed_samples"]
        total_judged += summary["judged_samples"]
        total_correct += summary["correct_samples"]

    combined = {
        "output_dir": str(out_root),
        "benchmarks": per_benchmark,
        "total_samples": total_samples,
        "completed_samples": total_completed,
        "judged_samples": total_judged,
        "correct_samples": total_correct,
        "overall_accuracy": round(total_correct / total_judged, 4) if total_judged else None,
    }
    _atomic_write_json(out_root / "eval_set_summary.json", combined)
    return combined
