"""Run without credentials: scripted agent plus real isolated SDK where available."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from teacher import Agent, GuidedModel, MARKER, PUBLIC
from quality import public_system_message, tasks_from, trace_messages, verify
from retrieval import Environment, Recorder, broker, load_corpus


class Client:
    def __init__(self, task):
        self.calls = 0
        self.task = task

    def query(self, messages, **kwargs):
        assert MARKER in messages[0]["content"] and self.task["design"] in messages[0]["content"]
        if not self.calls:
            assert self.task["answer"] not in json.dumps(messages)
        else:
            assert messages[2]["reasoning_content"] == "private-test"
        self.calls += 1
        actions = [
            "from sac_harness.tools import search; print(search('Larkspur'))",
            "from sac_harness.tools import fetch; print([d['content'] for d in fetch.many("
            + repr(self.task["required_urls"]) + ")])",
        ]
        if self.calls <= len(actions):
            command = "python3 - <<'PY'\n" + actions[self.calls - 1] + "\nPY"
            return {"role": "assistant", "reasoning_content": "private-test",
                    "tool_calls": [{"id": str(self.calls), "function": {"name": "shell",
                                    "arguments": json.dumps({"command": command})}}]}
        return {"role": "assistant", "content": json.dumps({
            "answer": "Silver Glass",
            "evidence": [{"url": url, "quote": quote} for url, quote in zip(
                self.task["required_urls"], ["Quiet Fern was directed by Alma Clay.",
                                             "Silver Glass was written by Alma Clay and Nara Bell."])]})}


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.task = next(tasks_from(HERE / "examples/tasks.jsonl"))
        self.docs = load_corpus(HERE / "examples/corpus.jsonl")

    def test_upstream_edge(self):
        path = HERE.parent / "sac-synthesis/data/seed_phase1/largest_power_plants_v3_edges.jsonl"
        tasks = self.root / "queries.jsonl"
        row = dict(probe_id="p", edge_id="edge_7677646dd63116dc",
                   question="Which former world-record power plant outside Russia opened second most recently?")
        tasks.write_text(json.dumps(row))
        task = next(tasks_from(tasks, path))
        self.assertEqual(task["answer"], "Itaipu Dam")
        self.assertIn("filtered_order_stat", task["design"])
        self.assertNotIn(task["answer"], task["design"])
        self.assertNotIn("candidate_checks", task["design"])
        tasks.write_text(json.dumps(dict(row, design="Select Itaipu Dam")))
        with self.assertRaisesRegex(ValueError, "contains answer"):
            list(tasks_from(tasks, path))
        tasks.write_text(json.dumps(dict(row, edge_id="unknown")))
        with self.assertRaisesRegex(ValueError, "no active verified"):
            list(tasks_from(tasks, path))

    def test_no_unsearched_page(self):
        with self.assertRaises(ValueError):
            Recorder(self.docs, self.root).fetch(self.task["required_urls"][0])

    def test_trace_formats(self):
        first = [dict(role="system", content=PUBLIC), dict(role="user", content="task")]
        extra = [dict(role="assistant", content="call"), dict(role="tool", content="result")]
        answer = dict(role="assistant", content="answer")
        start = dict(event="model_request", messages=first)
        finish = dict(event="model_response", message=answer)
        for follow in [dict(event="model_request", messages=first + extra),
                       dict(event="model_request", messages=extra, delta=True, message_count=4)]:
            self.assertEqual(trace_messages([start, follow, finish]), first + extra + [answer])
        with self.assertRaisesRegex(ValueError, "incomplete_trace_delta"):
            trace_messages([start, dict(follow, message_count=5), finish])
        with self.assertRaisesRegex(ValueError, "incomplete_trace"):
            trace_messages([start, finish, follow])
        self.assertFalse(public_system_message(dict(role="system", content=PUBLIC + "private data")))

    def test_model_error_redaction(self):
        class FailingClient:
            def query(self, messages, **kwargs):
                raise RuntimeError("Model HTTP 400: " + messages[0]["content"])

        model = GuidedModel(FailingClient(), "author-only material")
        agent = Agent(model, None, system_prompt=PUBLIC)
        result = agent.run("task", trace_dir=self.root / "traces")
        self.assertEqual(result["termination_reason"], "model_error")
        trace = Path(result["trace_path"]).read_text()
        self.assertIn("Model HTTP 400", trace)
        self.assertNotIn("author-only material", trace)

    def test_empty_trajectory(self):
        with self.assertRaisesRegex(ValueError, "step_limit"):
            verify(self.task, dict(termination_reason="step_limit"), None)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "requires bwrap")
    def test_harness(self):
        rec = Recorder(self.docs, self.root)
        model = GuidedModel(Client(self.task), self.task["design"])
        with broker(rec) as sock:
            env = Environment(self.root / "work", sock)
            r = env.execute('test ! -e /home/wza && test -z "$HUAXIA_API_KEY" && test ! -e /workspace/../traces',
                            timeout_s=10)
            self.assertEqual(r["returncode"], 0, r["output"])
            agent = Agent(model, env, system_prompt=PUBLIC)
            result = agent.run(self.task["query"], trace_dir=self.root / "traces")
        sample = verify(self.task, result, rec)
        self.assertEqual([m["role"] for m in sample["messages"]],
                         ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"])
        trace = Path(result["trace_path"]).read_text()
        for field in (self.task["design"], MARKER, "private-test", "reasoning_content"):
            self.assertNotIn(field, trace + json.dumps(sample))
        with self.assertRaisesRegex(ValueError, "answer_mismatch"):
            verify(dict(self.task, answer="wrong"), result, rec)
        with self.assertRaisesRegex(ValueError, "missing_required_sources"):
            verify(dict(self.task, required_urls=["https://other.example"]), result, rec)
        rec.pages[self.task["required_urls"][0]] = ["no such passage"]
        with self.assertRaisesRegex(ValueError, "unverified_citation"):
            verify(self.task, result, rec)


if __name__ == "__main__":
    unittest.main()
