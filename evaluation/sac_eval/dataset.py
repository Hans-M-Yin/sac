"""Dataset loading and normalization compatible with OpenSearch-VL & SaC benchmarks.

Supports:
- Formats: .jsonl, .json, .csv, .parquet (via optional pyarrow), or a directory of benchmark files.
- OpenSearch-VL unified schema (`COMMON_COLUMNS`):
  data_id, question_id, sample_id, category, data_source, source, question, prompt,
  images (paths, URLs, file:// URIs, dicts with embedded `bytes`, data URLs, or base64),
  answer / answers, source_metadata.
"""

from __future__ import annotations

import base64
import binascii
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse


_ID_KEYS = ("sample_id", "question_id", "data_id", "id", "qid", "uid", "task_id")
_QUESTION_KEYS = ("question", "prompt", "query", "task", "problem", "instruction")
_ANSWER_KEYS = ("answer", "answers", "ground_truth", "gold_answer", "reference_answer", "target", "label")
_CATEGORY_KEYS = ("category", "domain", "type", "subset", "task_type")
_SOURCE_KEYS = ("source", "data_source", "benchmark")
_IMAGE_KEYS = ("image_packed", "images", "image_paths", "image_path", "image")
_SUPPORTED_SUFFIXES = (".parquet", ".jsonl", ".json", ".csv")


@dataclass(frozen=True)
class ImageAsset:
    """Normalized representation of a sample's input image."""

    kind: str  # "path" | "url" | "bytes"
    value: str = ""
    data: bytes = b""
    ext: str = ".png"


@dataclass(frozen=True)
class EvalSample:
    """Canonical representation of one evaluation item."""

    sample_id: str
    question: str
    answer: str = ""
    category: str = ""
    source: str = ""
    image_assets: tuple[ImageAsset, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def image_paths(self) -> tuple[str, ...]:
        """Backward-compatible string view of path/URL image references."""
        return tuple(asset.value for asset in self.image_assets if asset.kind in {"path", "url"})

    @property
    def safe_dir_name(self) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", self.sample_id).strip("._-")
        return cleaned[:120] or "sample"


def _to_python(value: Any) -> Any:
    """Convert optional pandas/numpy values into plain Python objects."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (bytes, bytearray, str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if hasattr(value, "tolist"):
        return _to_python(value.tolist())
    if hasattr(value, "item"):
        return _to_python(value.item())
    return value


def _pick_first(record: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    for key in keys:
        if key in record:
            val = _to_python(record[key])
            if val is not None and val != "":
                return key, val
    return None, None


def _detect_image_ext(data: bytes, hint_path: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if hint_path:
        suffix = Path(hint_path).suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
            return suffix
    return ".png"


def _maybe_decode_base64_image(text: str) -> tuple[bytes, str] | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("data:image/"):
        match = re.match(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", stripped, flags=re.DOTALL)
        if not match:
            return None
        try:
            raw = base64.b64decode("".join(match.group(2).split()), validate=True)
        except (binascii.Error, ValueError):
            return None
        return raw, _detect_image_ext(raw)

    if stripped.startswith(("http://", "https://", "file://")) or len(stripped) < 32:
        return None
    compact = "".join(stripped.split())
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None
    if raw.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a")) or (
        raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
    ):
        return raw, _detect_image_ext(raw)
    return None


def _parse_single_image(item: Any, base_dir: Path) -> ImageAsset | None:
    item = _to_python(item)
    if item is None or item == "":
        return None

    if isinstance(item, (bytes, bytearray)):
        raw = bytes(item)
        return ImageAsset(kind="bytes", data=raw, ext=_detect_image_ext(raw))

    if isinstance(item, dict):
        hint = str(item.get("path") or item.get("filename") or "")
        for byte_key in ("bytes", "data"):
            raw_bytes = _to_python(item.get(byte_key))
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
                raw = bytes(raw_bytes)
                return ImageAsset(kind="bytes", value=hint, data=raw, ext=_detect_image_ext(raw, hint))
            if isinstance(raw_bytes, str) and raw_bytes.strip():
                decoded = _maybe_decode_base64_image(raw_bytes)
                if decoded:
                    return ImageAsset(kind="bytes", value=hint, data=decoded[0], ext=decoded[1])
        for key in ("url", "image_url", "path", "image"):
            val = item.get(key)
            if val:
                return _parse_single_image(val, base_dir)
        return None

    if isinstance(item, str):
        stripped = item.strip()
        if not stripped:
            return None
        if stripped.startswith(("http://", "https://")):
            return ImageAsset(kind="url", value=stripped)
        if stripped.startswith("file://"):
            parsed = urlparse(stripped)
            local = unquote(parsed.path)
            return ImageAsset(kind="path", value=str(Path(local).resolve()))
        decoded = _maybe_decode_base64_image(stripped)
        if decoded:
            return ImageAsset(kind="bytes", data=decoded[0], ext=decoded[1])
        p = Path(stripped)
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return ImageAsset(kind="path", value=str(p))

    return None


def _normalize_images(value: Any, base_dir: Path) -> tuple[ImageAsset, ...]:
    value = _to_python(value)
    if not value:
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("[", "{")):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (list, dict)):
                    value = parsed
            except ValueError:
                pass
    if isinstance(value, (str, bytes, bytearray, dict)):
        raw_list = [value]
    elif isinstance(value, (list, tuple)):
        raw_list = list(value)
    else:
        return ()

    assets: list[ImageAsset] = []
    for item in raw_list:
        asset = _parse_single_image(item, base_dir)
        if asset is not None:
            assets.append(asset)
    return tuple(assets)


def _extract_question_text(value: Any) -> str:
    value = _to_python(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # Support OpenSearch-VL `prompt: [{"content": "..."}]` or chat message lists.
        for msg in value:
            if isinstance(msg, dict) and msg.get("role") == "user" and msg.get("content"):
                return str(msg["content"])
        for msg in value:
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg["content"])
        return "\n".join(str(x) for x in value if x)
    if isinstance(value, dict) and value.get("content"):
        return str(value["content"])
    return str(value)


def _normalize_answer(value: Any) -> str:
    value = _to_python(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return ", ".join(parts)
    return json.dumps(value, ensure_ascii=False)


def _record_to_sample(record: dict[str, Any], index: int, base_dir: Path, default_source: str = "") -> EvalSample:
    id_key, raw_id = _pick_first(record, _ID_KEYS)
    q_key, raw_q = _pick_first(record, _QUESTION_KEYS)
    a_key, raw_a = _pick_first(record, _ANSWER_KEYS)
    c_key, raw_c = _pick_first(record, _CATEGORY_KEYS)
    s_key, raw_s = _pick_first(record, _SOURCE_KEYS)
    img_key, raw_imgs = _pick_first(record, _IMAGE_KEYS)

    question = _extract_question_text(raw_q)
    if not question.strip():
        raise ValueError(f"Record at index {index} is missing a nonempty question/prompt field")

    sample_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"sample_{index:06d}"
    used = {k for k in (id_key, q_key, a_key, c_key, s_key, img_key) if k is not None} | {"image_packed"}
    metadata: dict[str, Any] = {}
    for k, v in record.items():
        if k in used:
            continue
        cleaned = _to_python(v)
        # Skip raw binary payloads in metadata so result.json stays clean JSON.
        if isinstance(cleaned, (bytes, bytearray)):
            continue
        metadata[k] = cleaned
    # Preserve alternate ID keys (e.g., data_id / question_id) in metadata for answer_file joins.
    for alt_id in _ID_KEYS:
        if alt_id in record and alt_id != id_key:
            val = _to_python(record[alt_id])
            if val is not None and str(val).strip():
                metadata[alt_id] = str(val).strip()

    source = str(raw_s).strip() if raw_s is not None else default_source
    return EvalSample(
        sample_id=sample_id,
        question=question,
        answer=_normalize_answer(raw_a),
        category=str(raw_c).strip() if raw_c is not None else "",
        source=source,
        image_assets=_normalize_images(raw_imgs, base_dir),
        metadata=metadata,
    )


def _read_raw_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                obj = json.loads(text)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{lineno}: expected JSON object")
                records.append(obj)
        return records

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            for container_key in ("samples", "data", "items", "examples"):
                if isinstance(payload.get(container_key), list):
                    items = payload[container_key]
                    break
            else:
                raise ValueError(f"{path}: expected JSON list or dict with 'samples'/'data' list")
        else:
            raise ValueError(f"{path}: expected JSON list or object")
        if any(not isinstance(item, dict) for item in items):
            raise ValueError(f"{path}: all dataset entries must be JSON objects")
        return items

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Reading .parquet datasets requires pyarrow (pip install pyarrow)"
            ) from exc
        table = pq.read_table(path)
        return table.to_pylist()

    raise ValueError(f"Unsupported dataset format: {path.suffix!r} (use .jsonl, .json, .csv, or .parquet)")


def resolve_dataset_files(path: str | Path) -> list[Path]:
    """Resolve either a single dataset file or a directory of benchmark files."""
    target = Path(path).expanduser().resolve()
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(
                f"No supported dataset files ({', '.join(_SUPPORTED_SUFFIXES)}) found in {target}"
            )
        return files
    raise FileNotFoundError(f"Dataset path not found: {target}")


def load_answer_map(path: str | Path) -> dict[str, str]:
    """Load an external ID -> reference answer mapping from JSONL/JSON/CSV/Parquet."""
    answer_path = Path(path).expanduser().resolve()
    if not answer_path.is_file():
        raise FileNotFoundError(f"Answer file not found: {answer_path}")
    raw_records = _read_raw_records(answer_path)
    mapping: dict[str, str] = {}
    for rec in raw_records:
        _, raw_ans = _pick_first(rec, _ANSWER_KEYS)
        answer = _normalize_answer(raw_ans).strip()
        if not answer:
            continue
        for key in _ID_KEYS:
            val = _to_python(rec.get(key))
            if val is not None and str(val).strip():
                mapping[str(val).strip()] = answer
    return mapping


def load_dataset(
    path: str | Path,
    *,
    offset: int = 0,
    limit: int | None = None,
    sample_ids: list[str] | set[str] | None = None,
    category: str | None = None,
    source: str | None = None,
) -> list[EvalSample]:
    """Load and normalize samples from JSONL/JSON/CSV/Parquet."""
    dataset_path = Path(path).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    raw_records = _read_raw_records(dataset_path)
    default_source = dataset_path.stem
    samples = [
        _record_to_sample(rec, idx, dataset_path.parent, default_source=default_source)
        for idx, rec in enumerate(raw_records)
    ]

    seen: set[str] = set()
    for sample in samples:
        if sample.sample_id in seen:
            raise ValueError(f"Duplicate sample_id in dataset: {sample.sample_id!r}")
        seen.add(sample.sample_id)

    if sample_ids:
        wanted = set(sample_ids)
        samples = [s for s in samples if s.sample_id in wanted]
    if category:
        samples = [s for s in samples if s.category == category]
    if source:
        samples = [s for s in samples if s.source == source]

    if offset:
        samples = samples[offset:]
    if limit is not None:
        samples = samples[:limit]
    return samples
