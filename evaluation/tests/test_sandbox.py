"""Unit and integration tests for sac_eval.sandbox."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from sac_eval.config import DockerConfig, SandboxConfig
from sac_eval.sandbox import (
    DockerEnvironment,
    LocalSandboxEnvironment,
    UnshareEnvironment,
    cleanup_docker_containers,
)


def _unshare_available() -> bool:
    if os.name != "posix" or not shutil.which("unshare"):
        return False
    proc = subprocess.run(
        ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc", "true"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class SandboxTests(unittest.TestCase):
    def test_local_environment_exec_timeout_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SandboxConfig(backend="local", max_output_bytes=64, env={"TEST_FLAG": "yes"})
            with LocalSandboxEnvironment(tmp, sandbox_config=cfg) as env:
                res = env.execute("echo $TEST_FLAG && pwd")
                self.assertEqual(res["returncode"], 0)
                self.assertFalse(res["timed_out"])
                self.assertIn("yes", res["output"])

                big = env.execute("python3 -c 'print(\"x\" * 500)'")
                self.assertTrue(big["truncated"])
                self.assertLessEqual(len(big["output"].encode("utf-8")), 64)

                slow = env.execute("sleep 5", timeout_s=0.3)
                self.assertTrue(slow["timed_out"])

    def test_local_environment_image_observation_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with LocalSandboxEnvironment(tmp) as env:
                cmd = (
                    "python3 -c 'import json, os, pathlib; "
                    "p = pathlib.Path(os.environ[\"SAC_IMAGE_OBSERVATIONS\"]) / \"image-0.json\"; "
                    "p.write_text(json.dumps({\"path\": \"a.png\", \"mime_type\": \"image/png\", "
                    "\"width\": 1, \"height\": 1, \"data_url\": \"data:image/png;base64,"
                    + _TINY_PNG_B64
                    + "\"}))'"
                )
                res = env.execute(cmd)
                self.assertEqual(res["returncode"], 0)
                self.assertIn("images", res)
                self.assertEqual(len(res["images"]), 1)
                self.assertEqual(res["images"][0]["mime_type"], "image/png")

    @unittest.skipUnless(_unshare_available(), "unprivileged unshare PID namespaces not available")
    def test_unshare_environment_isolation_and_detached_reaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "detached_alive.txt"
            with UnshareEnvironment(tmp) as env:
                # Inside a new PID namespace, the shell should see PID 1 (or low PIDs).
                pid_check = env.execute("echo $$ && ls /proc | grep -E '^[0-9]+$' | wc -l")
                self.assertEqual(pid_check["returncode"], 0)
                lines = [ln.strip() for ln in pid_check["output"].splitlines() if ln.strip()]
                self.assertEqual(lines[0], "1")

                # Spawn a detached background process via setsid; when the command exits,
                # the PID namespace dies and the kernel MUST kill the detached child before it writes.
                detach_cmd = (
                    f"setsid bash -c 'sleep 1.0 && echo leaked > {marker}' >/dev/null 2>&1 </dev/null & "
                    "echo done"
                )
                res = env.execute(detach_cmd, timeout_s=5.0)
                self.assertEqual(res["returncode"], 0)
                self.assertIn("done", res["output"])

            time.sleep(1.3)
            self.assertFalse(marker.exists(), "Detached child survived PID namespace teardown!")

    def test_docker_environment_argv_lifecycle_timeout_and_image_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SandboxConfig(
                backend="docker",
                env={"SERPER_API_KEY": "secret-val"},
                docker=DockerConfig(
                    image="sac-base:test",
                    network="sac-net",
                    cpus=1.5,
                    memory="2g",
                    pids_limit=128,
                    user="1000:1000",
                ),
            )
            env = DockerEnvironment(tmp, sandbox_config=cfg, run_id="r1", sample_id="s1")

            run_argv = env.build_run_argv()
            self.assertEqual(run_argv[:3], ["docker", "run", "-d"])
            self.assertIn("sac_eval_run=r1", run_argv)
            self.assertIn("sac_eval_sample=s1", run_argv)
            self.assertIn("sac-net", run_argv)
            self.assertIn("1.5", run_argv)
            self.assertIn("2g", run_argv)
            self.assertIn("128", run_argv)
            self.assertIn("SERPER_API_KEY=secret-val", run_argv)
            self.assertEqual(run_argv[-3:], ["sac-base:test", "sleep", "infinity"])

            exec_argv = env.build_exec_argv("echo hi", timeout_s=12.5, extra_env={"SAC_IMAGE_OBSERVATIONS": "/workspace/.sac/observations/a"})
            self.assertEqual(exec_argv[:2], ["docker", "exec"])
            self.assertIn("timeout", exec_argv)
            self.assertIn("--kill-after=3", exec_argv)
            self.assertIn("SAC_IMAGE_OBSERVATIONS=/workspace/.sac/observations/a", exec_argv)

            calls: list[list[str]] = []

            def fake_subproc_run(argv, **kwargs):
                calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, stdout="cid123\n")

            def fake_capped(argv, **kwargs):
                calls.append(list(argv))
                # Simulate container writing an image observation into the bind-mounted folder.
                obs_root = Path(tmp) / ".sac" / "observations"
                action_dirs = list(obs_root.glob("action-*"))
                self.assertEqual(len(action_dirs), 1)
                (action_dirs[0] / "image-0.json").write_text(
                    json.dumps(
                        {
                            "path": "/workspace/x.png",
                            "mime_type": "image/png",
                            "width": 1,
                            "height": 1,
                            "data_url": f"data:image/png;base64,{_TINY_PNG_B64}",
                        }
                    ),
                    encoding="utf-8",
                )
                return {"output": "ok\n", "returncode": 124, "timed_out": False, "truncated": False}

            with (
                mock.patch("sac_eval.sandbox.subprocess.run", side_effect=fake_subproc_run),
                mock.patch("sac_eval.sandbox._run_capped_process", side_effect=fake_capped),
            ):
                with env:
                    res = env.execute("sleep 99", timeout_s=5.0)
                    # Exit code 124 from GNU `timeout` must be translated to timed_out=True.
                    self.assertTrue(res["timed_out"])
                    self.assertEqual(len(res["images"]), 1)

            self.assertEqual(calls[0][:3], ["docker", "run", "-d"])
            self.assertEqual(calls[-1][:3], ["docker", "rm", "-f"])

    def test_cleanup_docker_containers(self) -> None:
        recorded: list[list[str]] = []

        def fake_run(argv, **kwargs):
            recorded.append(list(argv))
            if "ps" in argv:
                return subprocess.CompletedProcess(argv, 0, stdout="abc\ndef\n")
            return subprocess.CompletedProcess(argv, 0, stdout="abc\ndef\n")

        with mock.patch("sac_eval.sandbox.subprocess.run", side_effect=fake_run):
            removed = cleanup_docker_containers(run_id="demo")
        self.assertEqual(removed, ["abc", "def"])
        self.assertIn("label=sac_eval_run=demo", recorded[0])
        self.assertEqual(recorded[1], ["docker", "rm", "-f", "abc", "def"])


if __name__ == "__main__":
    unittest.main()
