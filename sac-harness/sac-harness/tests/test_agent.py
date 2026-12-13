import json
from pathlib import Path
import tempfile
import time
import unittest

from sac_harness.agent import Agent, AgentConfig, execute_tool
from sac_harness.environment import LocalEnvironment


def action(command="printf evidence", arguments=None):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_1", "type": "function", "function": {
            "name": "shell", "arguments": arguments or json.dumps({"command": command})}}]}


class ScriptedModel:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.requests = []

    def query(self, messages, **kwargs):
        self.requests.append(messages)
        return next(self.messages)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.env = LocalEnvironment(self.path / "work", allow_host_execution=True)

    def run_agent(self, model, **config):
        return Agent(model, self.env, config=AgentConfig(**config)).run("question", trace_dir=self.path / "traces")

    def test_loop_logs_actual_observations_and_returns_answer(self):
        model = ScriptedModel([action(), {"role": "assistant", "content": "Answer with URL"}])
        result = self.run_agent(model)
        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["answer"], "Answer with URL")
        self.assertEqual(json.loads(model.requests[1][-1]["content"])["output"], "evidence")
        events = [json.loads(line) for line in Path(result["trace_path"]).read_text().splitlines()]
        self.assertEqual(events[0]["tools"][0]["function"]["name"], "shell")
        self.assertEqual(events[-1]["event"], "result")

    def test_bad_arguments_are_returned_to_model(self):
        model = ScriptedModel([action(arguments="{bad"), {"role": "assistant", "content": "Recovered"}])
        self.assertEqual(self.run_agent(model)["termination_reason"], "completed")
        self.assertEqual(json.loads(model.requests[1][-1]["content"])["error"]["code"], "invalid_arguments")

    def test_step_and_action_limits(self):
        self.assertEqual(self.run_agent(ScriptedModel([action()] * 3), max_steps=2)["termination_reason"], "step_limit")
        result = self.run_agent(ScriptedModel([action()] * 3), max_actions=1)
        self.assertEqual(result["termination_reason"], "action_limit")
        self.assertEqual(result["actions"], 1)

    def test_model_failure_keeps_trace(self):
        result = self.run_agent(ScriptedModel([]))
        self.assertEqual(result["termination_reason"], "model_error")
        self.assertIn('"event": "model_error"', Path(result["trace_path"]).read_text())

    def test_timeout_capped_and_unknown_tool_rejected(self):
        result = execute_tool(self.env, "shell", {"command": "sleep 1", "timeout_s": 100}, timeout_s=0.02)
        self.assertTrue(result["timed_out"])
        self.assertEqual(execute_tool(self.env, "other", {})["error"]["code"], "unknown_tool")

    def test_reusing_agent_starts_new_history_and_trace(self):
        model = ScriptedModel([{"role": "assistant", "content": "first"}, {"role": "assistant", "content": "second"}])
        agent = Agent(model, self.env)
        first = agent.run("one", trace_dir=self.path)
        second = agent.run("two", trace_dir=self.path)
        self.assertNotEqual(first["trace_path"], second["trace_path"])
        self.assertEqual(len(model.requests[1]), 2)

    def test_invalid_responses_and_limits_do_not_crash_loop(self):
        for message in [{"role": "assistant", "tool_calls": "bad"},
                        {"role": "assistant", "content": ["not text"]},
                        {"role": "user", "content": "wrong role"},
                        {"role": "assistant", "tool_calls": [{"function": {}}]}]:
            with self.subTest(message=message):
                self.assertEqual(self.run_agent(ScriptedModel([message]))["termination_reason"], "invalid_model_response")
        with self.assertRaises(ValueError):
            AgentConfig(max_steps=1.5)

    def test_expired_deadline_does_not_execute_late_model_action(self):
        class SlowModel:
            def query(self, *args, **kwargs):
                time.sleep(0.02)
                return action("touch should_not_exist")
        result = self.run_agent(SlowModel(), wall_timeout_s=0.005)
        self.assertEqual(result["termination_reason"], "time_limit")
        self.assertEqual(result["actions"], 0)
        self.assertFalse((self.env.workspace / "should_not_exist").exists())

    def test_multimodal_initial_prompt_with_images_and_blocks(self):
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        img_path = self.path / "sample.png"
        img_path.write_bytes(tiny_png)

        model = ScriptedModel([{"role": "assistant", "content": "Red pixel"}])
        result = Agent(model, self.env).run(
            "What is in this image?",
            trace_dir=self.path / "traces",
            images=[img_path, "https://example.com/pic.jpg"],
        )
        self.assertEqual(result["termination_reason"], "completed")
        user_msg = model.requests[0][1]
        self.assertEqual(user_msg["role"], "user")
        self.assertIsInstance(user_msg["content"], list)
        self.assertEqual(user_msg["content"][0], {"type": "text", "text": "What is in this image?"})
        self.assertTrue(user_msg["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(user_msg["content"][2], {"type": "image_url", "image_url": {"url": "https://example.com/pic.jpg"}})

        # Pre-built OpenAI content block list is also accepted directly.
        blocks = [
            {"type": "text", "text": "Inspect"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]
        model2 = ScriptedModel([{"role": "assistant", "content": "Done"}])
        res2 = Agent(model2, self.env).run(blocks, trace_dir=self.path / "traces")
        self.assertEqual(res2["termination_reason"], "completed")
        self.assertEqual(model2.requests[0][1]["content"], blocks)

        with self.assertRaises(ValueError):
            Agent(ScriptedModel([]), self.env).run([], trace_dir=self.path / "traces")

    def test_force_final_answer_on_step_limit(self):
        model = ScriptedModel([action(), action(), {"role": "assistant", "content": "Best effort answer"}])
        result = self.run_agent(model, max_steps=2, force_final_answer_on_limit=True)
        self.assertEqual(result["termination_reason"], "step_limit")
        self.assertEqual(result["answer"], "Best effort answer")
        self.assertEqual(result["model_calls"], 3)

    def test_oversized_initial_image_auto_resizes(self):
        try:
            import base64
            import io
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        big_path = self.path / "big.jpg"
        Image.new("RGB", (3200, 2400), (40, 120, 200)).save(big_path, format="JPEG", quality=95)
        model = ScriptedModel([{"role": "assistant", "content": "Resized ok"}])
        result = Agent(model, self.env).run("Check big image", trace_dir=self.path / "traces", images=[big_path], max_image_dim=800)
        self.assertEqual(result["termination_reason"], "completed")
        data_url = model.requests[0][1]["content"][1]["image_url"]["url"]
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as decoded:
            self.assertLessEqual(max(decoded.size), 800)
        # Trace must redact bulky inline base64 data URLs instead of bloating disk.
        trace_text = Path(result["trace_path"]).read_text(encoding="utf-8")
        self.assertIn("<redacted:data:image/", trace_text)
        self.assertNotIn(data_url, trace_text)

    def test_trace_uses_delta_messages_across_turns(self):
        model = ScriptedModel([action(), action(), {"role": "assistant", "content": "Done"}])
        result = self.run_agent(model)
        events = [json.loads(line) for line in Path(result["trace_path"]).read_text(encoding="utf-8").splitlines()]
        reqs = [e for e in events if e["event"] == "model_request"]
        self.assertEqual(len(reqs), 3)
        self.assertNotIn("delta", reqs[0])
        self.assertEqual(len(reqs[0]["messages"]), 2)
        self.assertIn("tools", reqs[0])
        self.assertTrue(reqs[1]["delta"])
        self.assertEqual(reqs[1]["message_count"], 4)
        self.assertEqual(len(reqs[1]["messages"]), 2)
        self.assertTrue(reqs[2]["delta"])
        self.assertEqual(reqs[2]["message_count"], 6)
        self.assertEqual(len(reqs[2]["messages"]), 2)

    def test_empty_answer_nudge_and_max_tokens_recovery(self):
        # Empty answer once -> nudged -> recovers on next turn.
        model_empty = ScriptedModel([
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": "Recovered answer"},
        ])
        res_empty = self.run_agent(model_empty, max_steps=4)
        self.assertEqual(res_empty["termination_reason"], "completed")
        self.assertEqual(res_empty["answer"], "Recovered answer")
        self.assertEqual(res_empty["model_calls"], 2)

        # Model error hitting max_tokens -> error string recorded + forced final answer recovers.
        class MaxTokensThenAnswer:
            def __init__(self):
                self.calls = 0

            def query(self, messages, *, tools, timeout_s):
                self.calls += 1
                if self.calls == 1:
                    return action()
                if self.calls == 2:
                    raise ValueError("Model output reached max_tokens; refusing partial answer/action")
                return {"role": "assistant", "content": "Concise final answer"}

        res_mt = self.run_agent(MaxTokensThenAnswer(), max_steps=5, force_final_answer_on_limit=True)
        self.assertEqual(res_mt["termination_reason"], "model_error")
        self.assertIn("max_tokens", res_mt["error"])
        self.assertEqual(res_mt["answer"], "Concise final answer")
        self.assertIn("max_tokens", Path(res_mt["trace_path"]).read_text(encoding="utf-8"))
