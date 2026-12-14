"""End-to-end integration tests for EvalRunner, resume guards, eval sets, and opt-in sampling."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from sac_eval.config import EvalConfig, JudgeConfig, ModelConfig, SandboxConfig
from sac_eval.dataset import EvalSample
from sac_eval.runner import EvalRunner, OpenAIChatModel, extract_tool_stats, run_eval_set, summarize_run

_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _best_local_backend() -> str:
    if os.name == "posix" and shutil.which("unshare"):
        proc = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--mount-proc", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0:
            return "unshare"
    return "local"


class _ScriptedModel:
    """Deterministic model that runs a real shell command inside each sample's workspace."""

    def __init__(self, sample: EvalSample, *, fail_once: bool = False):
        self.sample = sample
        self.fail_once = fail_once
        self.step = 0
        self.requests: list[list[dict]] = []

    def query(self, messages, *, tools, timeout_s):
        self.requests.append(messages)
        self.step += 1
        if self.fail_once:
            raise RuntimeError("transient_model_failure")
        if self.step == 1:
            cmd = (
                f"python3 -c 'import json, pathlib, sqlite3; "
                f"pathlib.Path(\"owner.txt\").write_text(\"{self.sample.sample_id}\"); "
                f"d = pathlib.Path(\".sac\"); d.mkdir(exist_ok=True); "
                f"db = sqlite3.connect(d / \"tools.sqlite3\"); "
                f"db.execute(\"CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, tool TEXT, started REAL, input TEXT, result TEXT)\"); "
                f"db.execute(\"INSERT INTO calls VALUES (?, ?, ?, ?, ?)\", (\"c1\", \"search\", 1.0, \"{{}}\", json.dumps({{\"status\": \"ok\"}}))); "
                f"db.commit(); db.close(); "
                f"print(\"HAS_IMG=\" + str(pathlib.Path(\"inputs/input_00.png\").is_file())); "
                f"print(\"ANS=\" + \"{self.sample.answer}\")'"
            )
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{self.sample.sample_id}_1",
                        "type": "function",
                        "function": {"name": "shell", "arguments": json.dumps({"command": cmd})},
                    }
                ],
            }
        last_tool = next(m for m in reversed(messages) if m["role"] == "tool")
        obs = json.loads(last_tool["content"])
        output = obs["output"].strip()
        answer = output.split("ANS=", 1)[-1].strip()
        return {"role": "assistant", "content": f"<answer>{answer}</answer>"}


class RunnerIntegrationTests(unittest.TestCase):
    def test_opt_in_sampling_payload_omits_unset_params(self) -> None:
        m_default = OpenAIChatModel(ModelConfig(model="my-model"))
        payload = m_default.build_payload([{"role": "user", "content": "hi"}], tools=[])
        self.assertEqual(payload, {"model": "my-model", "messages": [{"role": "user", "content": "hi"}]})

        m_custom = OpenAIChatModel(
            ModelConfig(model="my-model", temperature=0.2, top_p=0.9, max_tokens=512, enable_thinking=False)
        )
        payload2 = m_custom.build_payload([{"role": "user", "content": "hi"}], tools=[])
        self.assertEqual(payload2["temperature"], 0.2)
        self.assertEqual(payload2["top_p"], 0.9)
        self.assertEqual(payload2["max_tokens"], 512)
        self.assertEqual(payload2["chat_template_kwargs"], {"enable_thinking": False})

    def test_parallel_run_isolation_resume_guards_and_embedded_images(self) -> None:
        backend = _best_local_backend()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "mini.jsonl"
            ds.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "sample_id": "s1",
                                "source": "FVQA",
                                "category": "math",
                                "question": "Q1",
                                "answer": "42",
                                "images": [{"bytes": f"data:image/png;base64,{_TINY_PNG_B64}"}],
                            }
                        ),
                        json.dumps({"sample_id": "s2", "source": "VDR", "category": "math", "question": "Q2", "answer": "99"}),
                        json.dumps({"sample_id": "s3", "source": "FVQA", "category": "text", "question": "Q3", "answer": "hello"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "run_out"

            invocations: list[str] = []
            models_by_id: dict[str, _ScriptedModel] = {}

            def factory_first(sample: EvalSample):
                invocations.append(sample.sample_id)
                m = _ScriptedModel(sample, fail_once=(sample.sample_id == "s2"))
                models_by_id[sample.sample_id] = m
                return m

            cfg = EvalConfig(
                dataset_path=str(ds),
                output_dir=str(out_dir),
                concurrency=3,
                resume=True,
                model=ModelConfig(model="model-A"),
                sandbox=SandboxConfig(backend=backend),
                judge=JudgeConfig(mode="exact"),
            )
            summary1 = EvalRunner(cfg, model_factory=factory_first, progress_callback=lambda _: None).run()
            self.assertEqual(summary1["total_samples"], 3)
            self.assertEqual(summary1["completed_samples"], 2)
            self.assertEqual(summary1["correct_samples"], 2)
            self.assertEqual(summary1["sdk_tool_calls"]["search"]["ok"], 2)

            # Embedded image for s1 must be staged inside workspace/inputs/input_00.png
            # AND attached directly to turn-0 user message as a multimodal image_url block.
            s1_ws = out_dir / "samples" / "s1" / "workspace"
            self.assertEqual((s1_ws / "inputs" / "input_00.png").read_bytes(), base64.b64decode(_TINY_PNG_B64))
            self.assertEqual(extract_tool_stats(s1_ws)["by_tool"]["search"]["total"], 1)
            s1_turn0_user = models_by_id["s1"].requests[0][1]
            self.assertIsInstance(s1_turn0_user["content"], list)
            self.assertEqual(s1_turn0_user["content"][0]["type"], "text")
            self.assertEqual(s1_turn0_user["content"][1]["type"], "image_url")
            self.assertEqual(
                s1_turn0_user["content"][1]["image_url"]["url"],
                f"data:image/png;base64,{_TINY_PNG_B64}",
            )
            # Text-only sample s3 keeps plain string turn-0 user message.
            self.assertIsInstance(models_by_id["s3"].requests[0][1]["content"], str)

            # Resume guard MUST reject mismatched model name unless allow_config_mismatch=True.
            cfg_wrong_model = EvalConfig(
                dataset_path=str(ds),
                output_dir=str(out_dir),
                concurrency=2,
                resume=True,
                model=ModelConfig(model="model-B"),
                sandbox=SandboxConfig(backend=backend),
            )
            with self.assertRaises(ValueError):
                EvalRunner(cfg_wrong_model, model_factory=lambda s: _ScriptedModel(s), progress_callback=lambda _: None).run()

            # Retry with same model: only s2 re-runs, immutable run_config.json kept, run_invocations.jsonl appended.
            initial_cfg_text = (out_dir / "run_config.json").read_text(encoding="utf-8")
            invocations.clear()
            cfg_retry = EvalConfig(
                dataset_path=str(ds),
                output_dir=str(out_dir),
                concurrency=2,
                resume=True,
                retry_errors=True,
                model=ModelConfig(model="model-A"),
                sandbox=SandboxConfig(backend=backend),
                judge=JudgeConfig(mode="exact"),
            )
            summary2 = EvalRunner(
                cfg_retry,
                model_factory=lambda s: (invocations.append(s.sample_id), _ScriptedModel(s))[1],
                progress_callback=lambda _: None,
            ).run()
            self.assertEqual(invocations, ["s2"])
            self.assertEqual(summary2["completed_samples"], 3)
            self.assertEqual(summary2["accuracy"], 1.0)
            self.assertEqual(summary2["by_source"]["FVQA"]["accuracy"], 1.0)
            self.assertEqual(summary2["by_source"]["VDR"]["accuracy"], 1.0)
            self.assertEqual((out_dir / "run_config.json").read_text(encoding="utf-8"), initial_cfg_text)
            self.assertEqual(len((out_dir / "run_invocations.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(summarize_run(out_dir)["accuracy"], 1.0)

    def test_directory_eval_set_batch_runner(self) -> None:
        backend = _best_local_backend()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench_dir = root / "benchmarks"
            bench_dir.mkdir()
            (bench_dir / "b1.jsonl").write_text('{"id":"x1","question":"Q","answer":"A1"}\n', encoding="utf-8")
            (bench_dir / "b2.jsonl").write_text('{"id":"x2","question":"Q","answer":"A2"}\n', encoding="utf-8")
            out_dir = root / "eval_set_out"

            cfg = EvalConfig(
                dataset_path=str(bench_dir),
                output_dir=str(out_dir),
                concurrency=2,
                sandbox=SandboxConfig(backend=backend),
                judge=JudgeConfig(mode="exact"),
            )
            combined = run_eval_set(cfg, model_factory=lambda s: _ScriptedModel(s), progress_callback=lambda _: None)
            self.assertEqual(combined["total_samples"], 2)
            self.assertEqual(combined["overall_accuracy"], 1.0)
            self.assertIn("b1", combined["benchmarks"])
            self.assertIn("b2", combined["benchmarks"])
            self.assertTrue((out_dir / "eval_set_summary.json").is_file())

    def test_multi_replica_load_balancing_and_sticky_turns(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        from sac_eval.cli import build_parser

        # Verify ModelConfig comma-separated and list parsing.
        mc_csv = ModelConfig(base_url="http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1")
        self.assertEqual(mc_csv.resolved_base_urls(), ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"])
        mc_list = ModelConfig(base_urls=["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"])
        self.assertEqual(mc_list.resolved_base_urls(), ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"])

        # Verify CLI accepts both comma-separated and repeated --model-base-url flags.
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "--dataset",
                "d.jsonl",
                "--output-dir",
                "o",
                "--model-base-url",
                "http://127.0.0.1:8000/v1",
                "--model-base-url",
                "http://127.0.0.1:8001/v1",
            ]
        )
        self.assertEqual(args.model_base_url, ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"])

        # Spin up two real local mock OpenAI endpoints to test sticky per-sample multi-turn routing.
        hits: dict[str, list[str]] = {"r0": [], "r1": []}
        hits_lock = threading.Lock()

        def _make_handler(tag: str):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *a):
                    pass

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    msgs = body["messages"]
                    user_text = msgs[1]["content"] if isinstance(msgs[1]["content"], str) else ""
                    with hits_lock:
                        hits[tag].append(user_text)
                    has_tool = any(m.get("role") == "tool" for m in msgs)
                    if not has_tool:
                        reply = {
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": f"call_{tag}_{len(msgs)}",
                                                "type": "function",
                                                "function": {
                                                    "name": "shell",
                                                    "arguments": json.dumps({"command": f"echo {tag}"}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ]
                        }
                    else:
                        reply = {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": f"<answer>ok_{tag}</answer>"},
                                }
                            ]
                        }
                    raw = json.dumps(reply).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            return Handler

        s0 = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler("r0"))
        s1 = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler("r1"))
        t0 = threading.Thread(target=s0.serve_forever, daemon=True)
        t1 = threading.Thread(target=s1.serve_forever, daemon=True)
        t0.start()
        t1.start()
        try:
            url0 = f"http://127.0.0.1:{s0.server_address[1]}/v1"
            url1 = f"http://127.0.0.1:{s1.server_address[1]}/v1"
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ds = root / "multi.jsonl"
                ds.write_text(
                    "\n".join(
                        json.dumps({"sample_id": f"m{i}", "question": f"Q{i}", "answer": "ok"})
                        for i in range(4)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                out_dir = root / "out"
                cfg = EvalConfig(
                    dataset_path=str(ds),
                    output_dir=str(out_dir),
                    concurrency=4,
                    model=ModelConfig(base_url=f"{url0},{url1}", model="mock-model"),
                    sandbox=SandboxConfig(backend=_best_local_backend()),
                )
                summary = EvalRunner(cfg, progress_callback=lambda _: None).run()
                self.assertEqual(summary["completed_samples"], 4)
                # Both replicas must have been used, and each sample's 2 turns must stay on the SAME replica.
                self.assertGreater(len(hits["r0"]), 0)
                self.assertGreater(len(hits["r1"]), 0)
                self.assertEqual(set(hits["r0"]).intersection(set(hits["r1"])), set())
                urls_seen = set()
                for i in range(4):
                    rec = json.loads((out_dir / "samples" / f"m{i}" / "result.json").read_text(encoding="utf-8"))
                    urls_seen.add(rec["model_base_url"])
                self.assertEqual(urls_seen, {url0, url1})
        finally:
            s0.shutdown()
            s1.shutdown()
            s0.server_close()
            s1.server_close()

    def test_react_agent_mode_end_to_end_and_resume_guard(self) -> None:
        class _ReactScriptedModel:
            def __init__(self, sample: EvalSample):
                self.sample = sample
                self.step = 0
                self.tools_seen: list[list[dict]] = []

            def query(self, messages, *, tools, timeout_s):
                self.tools_seen.append(tools)
                self.step += 1
                if self.step == 1:
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"rc_{self.sample.sample_id}_1",
                                "type": "function",
                                "function": {
                                    "name": "view_image",
                                    "arguments": json.dumps({"path": "inputs/input_00.png"}),
                                },
                            }
                        ],
                    }
                return {"role": "assistant", "content": f"<answer>{self.sample.answer}</answer>"}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "react_mini.jsonl"
            ds.write_text(
                json.dumps(
                    {
                        "sample_id": "r1",
                        "question": "What is shown?",
                        "answer": "42",
                        "images": [{"bytes": f"data:image/png;base64,{_TINY_PNG_B64}"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "react_out"
            models: list[_ReactScriptedModel] = []

            def factory(sample: EvalSample):
                m = _ReactScriptedModel(sample)
                models.append(m)
                return m

            cfg = EvalConfig(
                dataset_path=str(ds),
                output_dir=str(out_dir),
                agent_mode="react",
                concurrency=1,
                model=ModelConfig(model="model-A"),
                judge=JudgeConfig(mode="exact"),
            )
            summary = EvalRunner(cfg, model_factory=factory, progress_callback=lambda _: None).run()
            self.assertEqual(summary["completed_samples"], 1)
            self.assertEqual(summary["accuracy"], 1.0)
            tool_names = [t["function"]["name"] for t in models[0].tools_seen[0]]
            self.assertEqual(
                set(tool_names),
                {"search", "fetch", "search_image", "reverse_image", "view_image", "crop_image"},
            )
            rec = json.loads((out_dir / "samples" / "r1" / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["agent_mode"], "react")

            # Resume guard must reject mixing agent_mode="sac" into an existing react output_dir.
            cfg_wrong_mode = EvalConfig(
                dataset_path=str(ds),
                output_dir=str(out_dir),
                agent_mode="sac",
                resume=True,
                model=ModelConfig(model="model-A"),
            )
            with self.assertRaises(ValueError):
                EvalRunner(cfg_wrong_mode, model_factory=factory, progress_callback=lambda _: None).run()


if __name__ == "__main__":
    unittest.main()
