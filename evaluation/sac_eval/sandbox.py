"""Pluggable isolated execution environments implementing sac-harness's Environment protocol.

Supports three backends:
- docker:  One isolated Docker container per sample with CPU/memory/PID limits,
           in-container timeout killing, bind-mounted per-sample workspace,
           and automatic `docker rm -f` teardown.
- unshare: Rootless Linux user+PID+mount namespace isolation via `unshare`,
           guaranteeing kernel-level cleanup of all descendants (even detached
           sessions) without requiring Docker or root privileges.
- local:   Process-group isolated local shell inside a per-sample workspace
           (for trusted development and offline smoke tests).
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
from typing import Any
from uuid import uuid4

from .config import DockerConfig, SandboxConfig

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 5_000_000

_SAFE_HOST_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PYTHONPATH",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)


class HostImageChannel:
    """Host-side collector for sac-harness's per-action `view_image()` side channel.

    Compatible with `sac_harness.observations.view_image` and `split_observation`.
    For Docker containers, the temporary directory lives inside the bind-mounted
    workspace so the container writes JSON snapshots and the host validates and
    collects them immediately after command completion.
    """

    def __init__(
        self,
        host_workspace: Path,
        *,
        guest_workspace: str | None = None,
        permissive_mode: bool = False,
    ):
        self.host_workspace = Path(host_workspace).resolve()
        self.guest_workspace = guest_workspace or str(self.host_workspace)
        self.permissive_mode = permissive_mode
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.env: dict[str, str] = {}

    def __enter__(self) -> "HostImageChannel":
        obs_root = self.host_workspace / ".sac" / "observations"
        obs_root.mkdir(parents=True, exist_ok=True)
        if self.permissive_mode:
            try:
                os.chmod(self.host_workspace / ".sac", 0o777)
                os.chmod(obs_root, 0o777)
            except OSError:
                pass
        self._temp_dir = tempfile.TemporaryDirectory(prefix="action-", dir=obs_root)
        if self.permissive_mode:
            try:
                os.chmod(self._temp_dir.name, 0o777)
            except OSError:
                pass
        action_dir_name = Path(self._temp_dir.name).name
        guest_dir = f"{self.guest_workspace.rstrip('/')}/.sac/observations/{action_dir_name}"
        self.env = {"SAC_IMAGE_OBSERVATIONS": guest_dir}
        return self

    def collect(self) -> dict[str, Any]:
        if self._temp_dir is None:
            return {}
        images: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for path in sorted(Path(self._temp_dir.name).glob("image-*.json"))[:MAX_IMAGES]:
            try:
                if path.stat().st_size > MAX_IMAGE_BYTES * 4 // 3 + 8192:
                    raise ValueError("Attachment exceeds size limit")
                record = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(record, dict) or not isinstance(record.get("data_url"), str):
                    raise ValueError("Invalid image attachment record")
                mime = record["mime_type"]
                if mime not in {"image/png", "image/jpeg", "image/webp"}:
                    raise ValueError("Unsupported image MIME type")
                prefix = f"data:{mime};base64,"
                if not record["data_url"].startswith(prefix):
                    raise ValueError("Invalid image data URL")
                data = base64.b64decode(record["data_url"][len(prefix) :], validate=True)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("Attachment exceeds size limit")
                images.append(record)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append({"code": "invalid_image_observation", "message": str(exc)})
        result: dict[str, Any] = {}
        if images:
            result["images"] = images
        if errors:
            result["image_errors"] = errors
        return result

    def __exit__(self, *args: Any) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


def _build_child_env(
    sandbox_config: SandboxConfig,
    *,
    include_safe_host_vars: bool,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env: dict[str, str] = {}
    if include_safe_host_vars:
        for key in _SAFE_HOST_ENV_KEYS:
            if key in os.environ:
                env[key] = os.environ[key]
    for key in sandbox_config.passthrough_env_keys:
        if key in os.environ and os.environ[key]:
            env[key] = os.environ[key]
    env.update(sandbox_config.env)
    if extra_env:
        env.update(extra_env)
    return env


def _validate_command(command: str, timeout_s: float) -> None:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty string")
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
        raise ValueError("timeout_s must be a positive finite number")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")


def _run_capped_process(
    argv: list[str],
    *,
    cwd: Path | None,
    env: dict[str, str] | None,
    timeout_s: float,
    max_output_bytes: int,
) -> dict[str, Any]:
    """Run a POSIX subprocess in its own process group with bounded output and strict cleanup."""
    process = subprocess.Popen(
        argv,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    output = bytearray()
    total = 0

    def _drain() -> None:
        nonlocal total
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(8192)
            if not chunk:
                break
            total += len(chunk)
            remaining = max_output_bytes - len(output)
            if remaining > 0:
                output.extend(chunk[:remaining])

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    timed_out = False
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                process.kill()
            except OSError:
                pass
        process.wait()
        reader.join(timeout=2.0)
        if not reader.is_alive() and process.stdout is not None:
            process.stdout.close()

    return {
        "output": output.decode("utf-8", errors="replace"),
        "returncode": process.returncode,
        "timed_out": timed_out,
        "truncated": total > max_output_bytes,
    }


class BaseEvalEnvironment:
    """Base class for per-sample evaluation environments (context-managed)."""

    def __init__(self, workspace: str | Path, *, max_output_bytes: int = 16000):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.max_output_bytes = max_output_bytes

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    def __enter__(self) -> "BaseEvalEnvironment":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def execute(self, command: str, *, timeout_s: float = 60.0) -> dict[str, Any]:
        raise NotImplementedError


class LocalSandboxEnvironment(BaseEvalEnvironment):
    """Per-sample local workspace shell with process-group cleanup and private TMPDIR.

    Intended for trusted development and offline smoke tests; does NOT provide
    container-level filesystem isolation.
    """

    def __init__(
        self,
        workspace: str | Path,
        *,
        sandbox_config: SandboxConfig | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        cfg = sandbox_config or SandboxConfig(backend="local")
        super().__init__(workspace, max_output_bytes=cfg.max_output_bytes)
        self.config = cfg
        self.tmp_dir = self.workspace / ".sac" / "tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.env = _build_child_env(
            cfg,
            include_safe_host_vars=True,
            extra_env={
                "SAC_WORKSPACE": str(self.workspace),
                "HOME": str(self.workspace),
                "TMPDIR": str(self.tmp_dir),
                **(extra_env or {}),
            },
        )

    def execute(self, command: str, *, timeout_s: float = 60.0) -> dict[str, Any]:
        _validate_command(command, timeout_s)
        with HostImageChannel(self.workspace) as channel:
            result = _run_capped_process(
                ["/bin/bash", "-c", command],
                cwd=self.workspace,
                env=self.env | channel.env,
                timeout_s=timeout_s,
                max_output_bytes=self.max_output_bytes,
            )
            result.update(channel.collect())
            return result


class UnshareEnvironment(BaseEvalEnvironment):
    """Rootless Linux namespace sandbox using `unshare --user --map-root-user --pid --fork --mount-proc`.

    Advantages over plain subprocesses:
    - Each command executes in an isolated PID namespace (PID 1). Killing PID 1 on
      timeout or exit makes the Linux kernel reap ALL descendants, including
      detached `setsid()` / `nohup` background processes.
    - Works without Docker or root on Linux kernels with unprivileged user namespaces.
    - Enforces optional virtual memory (`ulimit -v`) and process count (`ulimit -u`) limits.
    """

    def __init__(
        self,
        workspace: str | Path,
        *,
        sandbox_config: SandboxConfig | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        cfg = sandbox_config or SandboxConfig(backend="unshare")
        super().__init__(workspace, max_output_bytes=cfg.max_output_bytes)
        self.config = cfg
        self.tmp_dir = self.workspace / ".sac" / "tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.env = _build_child_env(
            cfg,
            include_safe_host_vars=True,
            extra_env={
                "SAC_WORKSPACE": str(self.workspace),
                "HOME": str(self.workspace),
                "TMPDIR": str(self.tmp_dir),
                **(extra_env or {}),
            },
        )

    def _wrap_limits(self, command: str) -> str:
        prefixes: list[str] = []
        if self.config.unshare_memory_limit_mb:
            kb = int(self.config.unshare_memory_limit_mb) * 1024
            prefixes.append(f"ulimit -v {kb}")
        if self.config.unshare_max_procs:
            prefixes.append(f"ulimit -u {int(self.config.unshare_max_procs)}")
        if not prefixes:
            return command
        return " && ".join(prefixes) + "\n" + command

    def execute(self, command: str, *, timeout_s: float = 60.0) -> dict[str, Any]:
        _validate_command(command, timeout_s)
        wrapped = self._wrap_limits(command)
        argv = [
            self.config.unshare_bin,
            "--user",
            "--map-root-user",
            "--pid",
            "--fork",
            "--mount-proc",
            "/bin/bash",
            "-c",
            wrapped,
        ]
        with HostImageChannel(self.workspace) as channel:
            result = _run_capped_process(
                argv,
                cwd=self.workspace,
                env=self.env | channel.env,
                timeout_s=timeout_s,
                max_output_bytes=self.max_output_bytes,
            )
            result.update(channel.collect())
            return result


def _sanitize_container_name(prefix: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", prefix).strip("-.")
    return f"{cleaned[:48]}-{uuid4().hex[:8]}".lower()


class DockerEnvironment(BaseEvalEnvironment):
    """Per-sample isolated Docker container with strict resource limits and teardown.

    Lifecycle:
    - `start()` creates one long-lived idle container (`sleep infinity`) bound to the
      sample's workspace directory and labeled for orphan cleanup.
    - `execute(command, timeout_s)` runs `docker exec ... timeout -k 3 <timeout_s> /bin/bash -c <cmd>`
      so timed-out processes are terminated INSIDE the container, not just the client.
    - `close()` always removes the container via `docker rm -f`.
    """

    def __init__(
        self,
        workspace: str | Path,
        *,
        sandbox_config: SandboxConfig | None = None,
        run_id: str = "manual",
        sample_id: str = "sample",
        extra_env: dict[str, str] | None = None,
    ):
        cfg = sandbox_config or SandboxConfig(backend="docker")
        super().__init__(workspace, max_output_bytes=cfg.max_output_bytes)
        self.config = cfg
        self.docker: DockerConfig = cfg.docker
        self.run_id = run_id
        self.sample_id = sample_id
        self.container_name = _sanitize_container_name(f"sac-{run_id}-{sample_id}")
        self.container_env = _build_child_env(
            cfg,
            include_safe_host_vars=False,
            extra_env={
                "SAC_WORKSPACE": self.docker.container_workspace,
                **(extra_env or {}),
            },
        )
        self._started = False

    def build_run_argv(self) -> list[str]:
        argv = [
            self.docker.docker_bin,
            "run",
            "-d",
            "--name",
            self.container_name,
            "--label",
            "sac_eval=1",
            "--label",
            f"sac_eval_run={self.run_id}",
            "--label",
            f"sac_eval_sample={self.sample_id}",
            "--network",
            self.docker.network,
            "--cpus",
            str(self.docker.cpus),
            "--memory",
            str(self.docker.memory),
            "--pids-limit",
            str(self.docker.pids_limit),
            "--shm-size",
            str(self.docker.shm_size),
            "-v",
            f"{self.workspace}:{self.docker.container_workspace}:rw",
            "-w",
            self.docker.container_workspace,
        ]
        if self.docker.user:
            argv.extend(["--user", self.docker.user])
        for key in sorted(self.container_env):
            argv.extend(["-e", f"{key}={self.container_env[key]}"])
        argv.extend(self.docker.extra_run_args)
        argv.extend([self.docker.image, "sleep", "infinity"])
        return argv

    def build_exec_argv(
        self,
        command: str,
        *,
        timeout_s: float,
        extra_env: dict[str, str] | None = None,
    ) -> list[str]:
        argv = [
            self.docker.docker_bin,
            "exec",
            "-w",
            self.docker.container_workspace,
        ]
        if self.docker.user:
            argv.extend(["--user", self.docker.user])
        merged_env = {"SAC_WORKSPACE": self.docker.container_workspace, **(extra_env or {})}
        for key in sorted(merged_env):
            argv.extend(["-e", f"{key}={merged_env[key]}"])
        # Enforce timeout inside the container so timed-out subtrees are killed cleanly.
        timeout_str = f"{max(0.1, float(timeout_s)):.3f}"
        argv.extend(
            [
                self.container_name,
                "timeout",
                "--signal=TERM",
                "--kill-after=3",
                timeout_str,
                "/bin/bash",
                "-c",
                command,
            ]
        )
        return argv

    def start(self) -> None:
        if self._started:
            return
        if self.docker.pull_if_missing:
            subprocess.run(
                [self.docker.docker_bin, "pull", self.docker.image],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        proc = subprocess.run(
            self.build_run_argv(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start Docker container {self.container_name} "
                f"(rc={proc.returncode}): {proc.stdout.strip()}"
            )
        self._started = True

    def execute(self, command: str, *, timeout_s: float = 60.0) -> dict[str, Any]:
        _validate_command(command, timeout_s)
        if not self._started:
            self.start()
        with HostImageChannel(
            self.workspace,
            guest_workspace=self.docker.container_workspace,
            permissive_mode=True,
        ) as channel:
            argv = self.build_exec_argv(command, timeout_s=timeout_s, extra_env=channel.env)
            # Outer host timeout provides a grace window over the in-container `timeout -k 3`.
            result = _run_capped_process(
                argv,
                cwd=None,
                env=None,
                timeout_s=float(timeout_s) + 10.0,
                max_output_bytes=self.max_output_bytes,
            )
            if result["returncode"] == 124:
                result["timed_out"] = True
            result.update(channel.collect())
            return result

    def close(self) -> None:
        if not self._started:
            return
        try:
            subprocess.run(
                [self.docker.docker_bin, "rm", "-f", self.container_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )
        finally:
            self._started = False


def cleanup_docker_containers(
    *,
    run_id: str | None = None,
    docker_bin: str = "docker",
) -> list[str]:
    """Remove any leftover containers created by sac-eval (optionally filtered by run_id)."""
    label = f"sac_eval_run={run_id}" if run_id else "sac_eval=1"
    listed = subprocess.run(
        [docker_bin, "ps", "-aq", "--filter", f"label={label}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    if listed.returncode != 0:
        raise RuntimeError(f"docker ps failed: {listed.stdout.strip()}")
    ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    if ids:
        subprocess.run(
            [docker_bin, "rm", "-f", *ids],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            check=False,
        )
    return ids


def create_environment(
    workspace: str | Path,
    sandbox_config: SandboxConfig,
    *,
    run_id: str = "manual",
    sample_id: str = "sample",
    extra_env: dict[str, str] | None = None,
) -> BaseEvalEnvironment:
    """Factory creating the requested isolated evaluation environment."""
    sandbox_config.validate()
    if sandbox_config.backend == "docker":
        return DockerEnvironment(
            workspace,
            sandbox_config=sandbox_config,
            run_id=run_id,
            sample_id=sample_id,
            extra_env=extra_env,
        )
    if sandbox_config.backend == "unshare":
        return UnshareEnvironment(
            workspace,
            sandbox_config=sandbox_config,
            extra_env=extra_env,
        )
    if sandbox_config.backend == "local":
        return LocalSandboxEnvironment(
            workspace,
            sandbox_config=sandbox_config,
            extra_env=extra_env,
        )
    raise ValueError(f"Unsupported backend: {sandbox_config.backend!r}")
