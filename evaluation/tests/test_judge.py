"""Unit and local-HTTP integration tests for sac_eval.judge."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from sac_eval.config import JudgeConfig
from sac_eval.judge import evaluate_run, extract_final_answer, judge_prediction


class _MockJudgeHandler(BaseHTTPRequestHandler):
    call_count = 0

    def do_POST(self) -> None:  # noqa: N802
        type(self).call_count += 1
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][0]["content"]
        is_correct = "1591" in prompt and "wrong" not in prompt
        if "valid JSON object" in prompt:
            reply = json.dumps({"correct": is_correct, "score": 1.0 if is_correct else 0.0, "reason": "json check"})
        else:
            reply = f"correct: {'yes' if is_correct else 'no'}\nreasoning: mock check"
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class JudgeTests(unittest.TestCase):
    def test_extract_final_answer(self) -> None:
        self.assertEqual(extract_final_answer("<think>scratch</think><answer> 42 </answer>"), "42")
        self.assertEqual(extract_final_answer(r"Therefore \boxed{\text{100\%}}."), "100%")
        self.assertEqual(extract_final_answer("<response>Paris</response>"), "Paris")
        self.assertEqual(extract_final_answer("<think>abc</think>\nFinal answer: Tokyo"), "Final answer: Tokyo")

    def test_exact_and_contains_with_answer_extraction(self) -> None:
        res_exact = judge_prediction(
            question="Q",
            reference_answer="Hello, World!",
            predicted_answer="<think>checking</think><answer>  hello world  </answer>",
            config=JudgeConfig(mode="exact"),
        )
        self.assertTrue(res_exact["correct"])
        self.assertEqual(res_exact["extracted_answer"], "hello world")

        res_contains = judge_prediction(
            question="Q",
            reference_answer="1591",
            predicted_answer="The final answer is 1591.",
            config=JudgeConfig(mode="contains"),
        )
        self.assertTrue(res_contains["correct"])

    def test_llm_judge_styles_resume_and_external_answer_file(self) -> None:
        _MockJudgeHandler.call_count = 0
        server = HTTPServer(("127.0.0.1", 0), _MockJudgeHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "run"
                # Reference answer omitted in result.json for s1 -> resolved from external answer_file!
                ans_file = root / "answers.jsonl"
                ans_file.write_text('{"data_id":"d_s1","answer":"1591"}\n', encoding="utf-8")

                for sid, ref, pred, meta in [
                    ("s1", "", "<answer>1591</answer>", {"data_id": "d_s1"}),
                    ("s2", "385", "wrong", {}),
                ]:
                    sdir = run_dir / "samples" / sid
                    sdir.mkdir(parents=True)
                    (sdir / "result.json").write_text(
                        json.dumps(
                            {
                                "sample_id": sid,
                                "question": "Q",
                                "reference_answer": ref,
                                "prediction": pred,
                                "metadata": meta,
                            }
                        ),
                        encoding="utf-8",
                    )

                cfg_official = JudgeConfig(
                    mode="llm",
                    prompt_style="official",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="mock-judge",
                    concurrency=2,
                    answer_file=str(ans_file),
                )
                verdicts = evaluate_run(run_dir, cfg_official)
                self.assertEqual(_MockJudgeHandler.call_count, 2)
                by_id = {v["sample_id"]: v for v in verdicts}
                self.assertTrue(by_id["s1"]["correct"])
                self.assertFalse(by_id["s2"]["correct"])

                # Same mode + prompt_style reuses cached judge.json without extra HTTP calls.
                evaluate_run(run_dir, cfg_official, overwrite=False)
                self.assertEqual(_MockJudgeHandler.call_count, 2)

                # Switching prompt_style from official -> local must re-judge!
                cfg_local = JudgeConfig(
                    mode="llm",
                    prompt_style="local",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="mock-judge",
                    concurrency=2,
                    answer_file=str(ans_file),
                )
                evaluate_run(run_dir, cfg_local, overwrite=False)
                self.assertEqual(_MockJudgeHandler.call_count, 4)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
