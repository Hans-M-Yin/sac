"""Offline checks for the full-information simulated path."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "simulation")]
from author import author, packets
from formatting import render
from teacher import PUBLIC, TOOLS


class Simulation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tasks.jsonl"
        self.row = dict(id="t1", query="Which entry has the most seats?", answer="Lime",
                        author_trajectory=["Inspect venue roster", "Compare seating", "Lime wins"],
                        sources=[dict(url="https://venue.example/list",
                                      text="Lime 123 seats\nSand 102 seats")])
        self.task = self.load()
        self.steps = [
            dict(kind="search", python="from sac_harness.tools import search\n"
                 "for hit in search('venue seating')['results']: print(hit['url'])",
                 stdout="https://venue.example/list\n"),
            dict(kind="fetch", python="from sac_harness.tools import fetch\n"
                 "d=fetch('https://venue.example/list')\nprint(d['final_url'])\nprint(d['content'])\n"
                 "open('seats.txt','w').write(d['content'])",
                 stdout="https://venue.example/list\nLime 123 seats\nSand 102 seats\n"),
            dict(kind="compute", python="rows=[s.split() for s in open('seats.txt')]\n"
                 "print(max(rows,key=lambda x:int(x[1]))[0])", stdout="Lime\n")]
        self.final = dict(answer="Lime", evidence=[dict(url="https://venue.example/list",
                                                       quote="Lime 123 seats")])

    def load(self, **options):
        self.path.write_text(json.dumps(self.row))
        return next(packets(self.path, **options))

    def render(self):
        return render(json.dumps(dict(steps=self.steps, final=self.final)), self.task, 8)

    def test_private_packet_and_inert_runtime(self):
        test = self

        class Stub:
            def query(self, messages, tools, timeout_s):
                packet = json.loads(messages[-1]["content"])
                test.assertEqual(packet["answer"], "Lime")
                test.assertEqual(packet["author_trajectory"], test.row["author_trajectory"])
                test.assertEqual(tools, [])
                return {"content": "authored", "reasoning_content": "private"}

        self.assertEqual(author(Stub(), self.task, 8, 30), "authored")
        with patch("subprocess.Popen", side_effect=AssertionError("must never execute")):
            sample = self.render()
        self.assertFalse(sample["provenance"]["executed"])
        self.assertEqual(sample["tools"], TOOLS)
        m = sample["messages"]
        self.assertEqual(m[:2], [{"role": "system", "content": PUBLIC},
                                {"role": "user", "content": self.row["query"]}])
        self.assertNotIn("Lime wins", json.dumps(m))
        for i, step in enumerate(self.steps):
            call = m[2+i*2]["tool_calls"][0]
            tool = m[3+i*2]
            self.assertEqual(tool["tool_call_id"], call["id"])
            self.assertEqual(call["function"]["name"], "shell")
            self.assertEqual(json.loads(tool["content"]),
                             dict(output=step["stdout"], returncode=0, timed_out=False, truncated=False))
        self.assertEqual(json.loads(m[-1]["content"]), self.final)

    def test_url_parser_but_no_http_client(self):
        step = self.steps[-1]
        step["python"] = "from urllib.parse import unquote\n" + step["python"]
        self.assertTrue(self.render()["provenance"]["source_matched"])
        step["python"] = "from urllib.request import urlopen\n" + step["python"]
        with self.assertRaisesRegex(ValueError, "unexpected_import"):
            self.render()

    def test_follow_up_search(self):
        extra = [dict(step, python=step["python"] + "\n# follow-up") for step in self.steps[:2]]
        self.steps[2:2] = extra
        self.assertEqual(len(self.render()["messages"]), 13)

    def test_reject_unseen_answer(self):
        self.steps[0]["python"] = self.steps[0]["python"].replace("venue seating", "Lime seats")
        with self.assertRaisesRegex(ValueError, "answer_in_code"):
            self.render()

    def test_reject_unsupported_page(self):
        self.steps[1]["stdout"] += "Unrelated line."
        with self.assertRaisesRegex(ValueError, "fetch_not_in_source"):
            self.render()

    def test_disjoint_source_excerpts(self):
        self.task["sources"] = [dict(url=self.final["evidence"][0]["url"], text=text)
                                for text in ["Lime 123 seats", "Sand 102 seats"]]
        self.assertTrue(self.render()["provenance"]["source_matched"])
        self.final["evidence"][0]["quote"] = "Lime 123 seats\nSand 102 seats"
        with self.assertRaisesRegex(ValueError, "quote_not_in_matching_fetch"):
            self.render()

    def test_wrong_sdk_status(self):
        self.steps[1]["python"] += "\nif d.get('status') != 'success': raise ValueError"
        with self.assertRaisesRegex(ValueError, "invalid_sdk_status"):
            self.render()

    def test_reject_answer_specific_extraction(self):
        self.task["answer"] = "Itaipu Dam"
        self.steps[1]["python"] += "\nif d['final_url'].endswith('/Itaipu_Dam'): print('special')"
        with self.assertRaisesRegex(ValueError, "answer_specific_branch"):
            self.render()

    def test_reject_seeded_search(self):
        self.task["construction"] = dict(candidate_checks=[dict(candidate_name="Itaipu Dam"),
                                                          dict(candidate_name="Hoover Dam")])
        self.task["answer"] = "Itaipu Dam"
        self.steps[0]["python"] = self.steps[0]["python"].replace("venue seating", "Itaipu capacity")
        with self.assertRaisesRegex(ValueError, "answer_seeded_search"):
            self.render()

    def test_reject_wrong_url(self):
        self.final["evidence"][0]["url"] = "https://other.example"
        with self.assertRaisesRegex(ValueError, "quote_not_in_matching_fetch"):
            self.render()

    def test_reject_missing_compute(self):
        self.steps[-1]["python"] = "print('Lime')"
        with self.assertRaisesRegex(ValueError, "missing_computation"):
            self.render()

    def test_reject_wrong_answer(self):
        self.final["answer"] = "Sand"
        with self.assertRaisesRegex(ValueError, "answer_mismatch"):
            self.render()

    def test_missing_sources(self):
        self.row.pop("sources")
        with self.assertRaisesRegex(ValueError, "no_sources"):
            self.load()
        self.task = self.load(allow_unverified=True)
        self.assertFalse(self.render()["provenance"]["source_matched"])

    def test_real_edge_join(self):
        self.row = dict(probe_id="p", edge_id="edge_7677646dd63116dc",
                        question="Which former world-record power plant outside Russia opened second most recently?")
        task = self.load(edges=BASE.parent / "sac-synthesis/data/seed_phase1/largest_power_plants_v3_edges.jsonl")
        self.assertEqual(task["answer"], "Itaipu Dam")
        for key in ("candidate_checks", "computation_record", "evidence_refs", "scope_and_criteria"):
            self.assertTrue(task["construction"][key])
        self.assertTrue(task["sources"])


if __name__ == "__main__":
    unittest.main()
