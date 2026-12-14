"""Offline checks for dataset boundaries and the per-turn supervision audit."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from prepare import PUBLIC, TOOLS, audit_mask, input_rows, validate


def example():
    messages = [{"role": "system", "content": PUBLIC}, {"role": "user", "content": "Which film?"}]
    calls = [{"id": str(i), "type": "function",
              "function": {"name": "shell", "arguments": json.dumps({"command": f"python3 task{i}.py"})}}
             for i in (1, 2)]
    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    for call in calls:
        obs = dict(output="report " + call["id"], returncode=0, timed_out=False, truncated=False)
        messages.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(obs)))
    messages.append(dict(role="assistant", content=json.dumps(dict(answer="Title",
                    evidence=[dict(url="https://film.example", quote="Title was directed by Jo.")]))))
    return dict(messages=messages, tools=TOOLS)


def fake_template(row, leak=False):
    m = row["messages"]
    segments = [(False, PUBLIC + m[1]["content"]),
                (True, "<function=shell>python3 task1.py\n<function=shell>python3 task2.py"),
                (leak, m[3]["content"] + m[4]["content"]), (True, m[5]["content"])]
    tokens = [ord(c) for _, text in segments for c in text]
    labels = [ord(c) if learn else -100 for learn, text in segments for c in text]
    return SimpleNamespace(encode=lambda _: dict(input_ids=tokens, labels=labels),
                           tokenizer=SimpleNamespace(decode=lambda ids: "".join(map(chr, ids))))


class TrainingTests(unittest.TestCase):
    def test_multiple_tool_calls(self):
        row = example()
        validate(row, "real")
        stats = audit_mask(fake_template(row), row, row, 10000)
        self.assertEqual(stats["tool_calls"], 2)
        self.assertEqual(stats["assistant_turns"], 2)
        self.assertLess(stats["supervised"], stats["tokens"])

    def test_overflow_and_mask(self):
        row = example()
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            audit_mask(fake_template(row), row, row, 50)
        with self.assertRaisesRegex(ValueError, "turn count"):
            audit_mask(fake_template(row, leak=True), row, row, 10000)

    def test_reject_broken_pairs(self):
        row = example()
        row["messages"][3]["tool_call_id"] = "other"
        with self.assertRaisesRegex(ValueError, "orphan"):
            validate(row, "real")

    def test_reject_teacher_data(self):
        row = example()
        row["messages"][1]["content"] += " [PRIVATE_AUTHOR_GUIDE]"
        with self.assertRaisesRegex(ValueError, "private"):
            validate(row, "real")

    def test_provenance(self):
        row = example()
        row["provenance"] = dict(mode="simulated", executed=False, source_matched=False)
        with self.assertRaisesRegex(ValueError, "unverified"):
            validate(row, "simulated")
        row["provenance"]["source_matched"] = True
        validate(row, "simulated")
        with self.assertRaisesRegex(ValueError, "wrong source"):
            validate(row, "real")

    def test_source_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "real.jsonl"
            simulated = Path(tmp) / "simulated.jsonl"
            row = example()
            path.write_text(json.dumps(row))
            row["provenance"] = dict(mode="simulated", executed=False, source_matched=True)
            simulated.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "duplicate query"):
                list(input_rows([path], [simulated]))
            data, meta = next(input_rows([], [simulated]))
            self.assertEqual(set(data), {"messages", "tools"})
            self.assertEqual(meta["source"], "simulated")


if __name__ == "__main__":
    unittest.main()
