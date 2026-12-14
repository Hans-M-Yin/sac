import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from sac_harness.agent import AgentConfig
from sac_harness.react import REACT_TOOLS, ReActAgent, execute_react_tool
from sac_harness.tools import Response, SearchTools


class SequenceTransport:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


class ScriptedModel:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.requests = []
        self.tools_seen = []

    def query(self, messages, *, tools, timeout_s):
        self.requests.append(messages)
        self.tools_seen.append(tools)
        return next(self.messages)


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class ReActAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.ws = self.path / "ws"
        self.ws.mkdir()

    def test_search_fetch_truncation_unknown_tool_and_delta_trace(self):
        serper_body = json.dumps({
            "organic": [
                {"title": "Result A", "link": "https://example.com/page", "snippet": "Key snippet A"},
            ]
        }).encode()
        long_page = "Evidence body " * 500
        reader_body = json.dumps({
            "data": {"title": "Page A", "url": "https://example.com/page", "content": long_page}
        }).encode()
        transport = SequenceTransport(
            Response(serper_body, "https://google.serper.dev/search", "application/json"),
            Response(reader_body, "http://127.0.0.1:8004/https://example.com/page", "application/json"),
        )
        sdk = SearchTools(self.ws, api_key="test-key", transport=transport)

        model = ScriptedModel([
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("c1", "search", {"query": "example query", "top_k": 3}),
                tool_call("c2", "nonexistent_tool", {}),
            ]},
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("c3", "fetch", {"url": "https://example.com/page"}),
            ]},
            {"role": "assistant", "content": "Final verified answer"},
        ])

        result = ReActAgent(
            model,
            sdk,
            self.ws,
            config=AgentConfig(max_steps=10, max_actions=20, max_observation_chars=200),
        ).run("Find evidence", trace_dir=self.path / "traces")

        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["answer"], "Final verified answer")
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(result["actions"], 3)
        self.assertEqual(len(model.tools_seen[0]), len(REACT_TOOLS))

        # Turn 2 sees search results and unknown_tool error cleanly.
        obs_c1 = json.loads(model.requests[1][-2]["content"])
        obs_c2 = json.loads(model.requests[1][-1]["content"])
        self.assertEqual(obs_c1["status"], "ok")
        self.assertEqual(obs_c1["results"][0]["title"], "Result A")
        self.assertEqual(obs_c2["error"]["code"], "unknown_tool")

        # Turn 3 sees truncated fetch content capped at max_observation_chars=200.
        obs_c3 = json.loads(model.requests[2][-1]["content"])
        self.assertEqual(obs_c3["status"], "ok")
        self.assertTrue(obs_c3["truncated"])
        self.assertEqual(len(obs_c3["content"]), 200)
        self.assertEqual(obs_c3["total_chars"], len(long_page))

        # Trace uses delta messages after turn 0.
        events = [json.loads(ln) for ln in Path(result["trace_path"]).read_text(encoding="utf-8").splitlines()]
        reqs = [e for e in events if e["event"] == "model_request"]
        self.assertEqual(len(reqs), 3)
        self.assertNotIn("delta", reqs[0])
        self.assertTrue(reqs[1]["delta"])
        self.assertTrue(reqs[2]["delta"])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "optional Pillow dependency")
    def test_crop_image_view_image_and_workspace_escape_guard(self):
        from PIL import Image

        inputs_dir = self.ws / "inputs"
        inputs_dir.mkdir()
        img_path = inputs_dir / "input_00.png"
        Image.new("RGB", (200, 100), (10, 80, 160)).save(img_path, format="PNG")

        outside = self.path / "outside.png"
        Image.new("RGB", (20, 20), (255, 0, 0)).save(outside, format="PNG")

        sdk = SearchTools(self.ws, api_key="k", transport=SequenceTransport())
        # Escaping workspace must be rejected.
        obs_esc, blocks_esc = execute_react_tool(sdk, self.ws, "view_image", {"path": "../outside.png"})
        self.assertEqual(obs_esc["status"], "error")
        self.assertEqual(blocks_esc, [])

        model = ScriptedModel([
            {"role": "assistant", "content": None, "tool_calls": [
                tool_call("c1", "crop_image", {"path": "inputs/input_00.png", "left": 0.25, "top": 0.0, "right": 0.75, "bottom": 0.5}),
            ]},
            {"role": "assistant", "content": "Saw cropped 100x50 blue region"},
        ])
        res = ReActAgent(model, sdk, self.ws).run(
            "Inspect image",
            trace_dir=self.path / "traces",
            images=[img_path],
        )
        self.assertEqual(res["termination_reason"], "completed")
        # Turn 2 must have received the cropped image as a multimodal user block.
        crop_user_msg = model.requests[1][-1]
        self.assertEqual(crop_user_msg["role"], "user")
        self.assertEqual(crop_user_msg["content"][1]["type"], "image_url")
        self.assertTrue(crop_user_msg["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertTrue((self.ws / "crops" / "crop_001.png").is_file())

    def test_empty_answer_nudge_and_max_tokens_forced_final(self):
        sdk = SearchTools(self.ws, api_key="k", transport=SequenceTransport())
        model_empty = ScriptedModel([
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": "Recovered after nudge"},
        ])
        res = ReActAgent(model_empty, sdk, self.ws, config=AgentConfig(max_steps=4)).run("Q", trace_dir=self.path / "t1")
        self.assertEqual(res["termination_reason"], "completed")
        self.assertEqual(res["answer"], "Recovered after nudge")

        class MaxTokensModel:
            def __init__(self):
                self.n = 0

            def query(self, messages, *, tools, timeout_s):
                self.n += 1
                if self.n == 1:
                    raise ValueError("Model output reached max_tokens; refusing partial answer/action")
                return {"role": "assistant", "content": "Concise fallback answer"}

        res2 = ReActAgent(
            MaxTokensModel(),
            sdk,
            self.ws,
            config=AgentConfig(max_steps=4, force_final_answer_on_limit=True),
        ).run("Q", trace_dir=self.path / "t2")
        self.assertEqual(res2["termination_reason"], "model_error")
        self.assertIn("max_tokens", res2["error"])
        self.assertEqual(res2["answer"], "Concise fallback answer")


if __name__ == "__main__":
    unittest.main()
