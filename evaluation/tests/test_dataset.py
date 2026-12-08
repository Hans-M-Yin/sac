"""Unit tests for sac_eval.dataset."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest

from sac_eval.dataset import load_answer_map, load_dataset, resolve_dataset_files

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class DatasetTests(unittest.TestCase):
    def test_load_jsonl_with_flexible_fields_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "photo.png"
            img.write_bytes(_TINY_PNG)
            ds = root / "bench.jsonl"
            ds.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "q1", "prompt": "What is 1+1?", "ground_truth": 2, "domain": "math"}),
                        json.dumps(
                            {
                                "sample_id": "q2",
                                "question": "Describe image",
                                "answer": "cat",
                                "category": "vision",
                                "image_path": "photo.png",
                                "extra_note": "keep",
                            }
                        ),
                        json.dumps({"question": "Auto id question", "target": "ok"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            samples = load_dataset(ds)
            self.assertEqual([s.sample_id for s in samples], ["q1", "q2", "sample_000002"])
            self.assertEqual(samples[0].answer, "2")
            self.assertEqual(samples[0].category, "math")
            self.assertEqual(samples[1].image_paths, (str(img.resolve()),))
            self.assertEqual(samples[1].metadata, {"extra_note": "keep"})

            filtered = load_dataset(ds, sample_ids=["q2"])
            self.assertEqual([s.sample_id for s in filtered], ["q2"])

            sliced = load_dataset(ds, offset=1, limit=1)
            self.assertEqual([s.sample_id for s in sliced], ["q2"])

    def test_opensearch_vl_schema_prompt_list_embedded_images_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b64_str = base64.b64encode(_TINY_PNG).decode("ascii")
            ds = root / "mixed.json"
            ds.write_text(
                json.dumps(
                    [
                        {
                            "data_id": "vdr_001",
                            "data_source": "VDR-Bench",
                            "category": "chart",
                            "prompt": [{"role": "user", "content": "What is shown?"}],
                            "images": [
                                {"bytes": f"data:image/png;base64,{b64_str}"},
                                {"url": "https://example.com/a.jpg"},
                            ],
                            "answers": ["42", "forty-two"],
                        },
                        {
                            "data_id": "fvqa_001",
                            "source": "FVQA",
                            "category": "fact",
                            "prompt": [{"content": "Who built it?"}],
                            "images": [b64_str],
                            "answer": "Eiffel",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            samples = load_dataset(ds)
            self.assertEqual(samples[0].sample_id, "vdr_001")
            self.assertEqual(samples[0].source, "VDR-Bench")
            self.assertEqual(samples[0].question, "What is shown?")
            self.assertEqual(samples[0].answer, "42, forty-two")
            self.assertEqual(len(samples[0].image_assets), 2)
            self.assertEqual(samples[0].image_assets[0].kind, "bytes")
            self.assertEqual(samples[0].image_assets[0].data, _TINY_PNG)
            self.assertEqual(samples[0].image_assets[0].ext, ".png")
            self.assertEqual(samples[0].image_assets[1].kind, "url")

            self.assertEqual(samples[1].source, "FVQA")
            self.assertEqual(samples[1].image_assets[0].kind, "bytes")
            self.assertEqual(samples[1].image_assets[0].data, _TINY_PNG)

            # Filter by source & category.
            only_fvqa = load_dataset(ds, source="FVQA")
            self.assertEqual([s.sample_id for s in only_fvqa], ["fvqa_001"])

    def test_vision_deepresearch_image_packed_json_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b64_str = base64.b64encode(_TINY_PNG).decode("ascii")
            ds = root / "bcvl.jsonl"
            ds.write_text(
                json.dumps(
                    {
                        "id": 0,
                        "question": "Which country?",
                        "answer": "United States",
                        "images": ["level1_1.jpg"],
                        "image_packed": json.dumps([{"filename": "level1_1.jpg", "data": b64_str}]),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            samples = load_dataset(ds)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].sample_id, "0")
            self.assertEqual(samples[0].image_assets[0].kind, "bytes")
            self.assertEqual(samples[0].image_assets[0].data, _TINY_PNG)
            self.assertNotIn("image_packed", samples[0].metadata)

    def test_directory_resolution_and_answer_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b_set.jsonl").write_text('{"data_id":"d2","question":"Q2","answer":"A2"}\n', encoding="utf-8")
            (root / "a_set.csv").write_text("id,question,answer\nd1,Q1,A1\n", encoding="utf-8")
            (root / "notes.txt").write_text("ignore me", encoding="utf-8")

            files = resolve_dataset_files(root)
            self.assertEqual([f.name for f in files], ["a_set.csv", "b_set.jsonl"])

            amap = load_answer_map(root / "b_set.jsonl")
            self.assertEqual(amap["d2"], "A2")

    def test_duplicate_sample_id_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "dup.jsonl"
            ds.write_text('{"id":"x","question":"a"}\n{"id":"x","question":"b"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(ds)


if __name__ == "__main__":
    unittest.main()
