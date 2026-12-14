"""Per-action image side channel; independent of bounded shell stdout."""
import base64
import io
import json
import math
import os
from pathlib import Path
import tempfile
from uuid import uuid4

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 5_000_000
MAX_INPUT_BYTES = 20_000_000


def _detect_raw_image_mime(payload: bytes) -> str | None:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        return "image/webp"
    return None


def encode_image_data_url(
    path: str | Path,
    *,
    max_dim: int | None = 1600,
    max_input_bytes: int = 50_000_000,
) -> str:
    """Encode a local image file as a validated `data:<mime>;base64,...` URL.

    When Pillow is installed, automatically resizes oversized images so their
    longest side is at most `max_dim` pixels (default 1600) and re-encodes/scales
    if needed so the encoded attachment stays within `MAX_IMAGE_BYTES` (5 MB).
    Falls back to magic-byte validation for PNG/JPEG/WebP when Pillow is absent.
    """
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = Path(os.environ.get("SAC_WORKSPACE", os.getcwd())) / source
    source = source.resolve()
    with source.open("rb") as handle:
        payload = handle.read(max_input_bytes + 1)
    if len(payload) > max_input_bytes:
        raise ValueError(f"Image input exceeds {max_input_bytes // 1_000_000} MB")
    try:
        from PIL import Image
    except ImportError:
        mime = _detect_raw_image_mime(payload)
        if not mime:
            raise RuntimeError("Encoding non-PNG/JPEG/WebP images requires pip install 'sac-harness[media]'")
        if len(payload) > MAX_IMAGE_BYTES:
            raise ValueError("Image attachment exceeds 5 MB; install Pillow for automatic resizing")
        return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(io.BytesIO(payload)) as raw_image:
        raw_image.load()
        fmt = raw_image.format
        width, height = raw_image.size
        needs_reencode = fmt not in {"PNG", "JPEG", "WEBP"} or len(payload) > MAX_IMAGE_BYTES
        image = raw_image.copy()

    if max_dim is not None and max_dim > 0 and max(width, height) > max_dim:
        scale = max_dim / float(max(width, height))
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        image = image.resize(new_size, resampling)
        needs_reencode = True

    if needs_reencode:
        target_fmt = fmt if fmt in {"PNG", "JPEG", "WEBP"} else "PNG"
        out = io.BytesIO()
        if target_fmt == "JPEG":
            image.convert("RGB").save(out, format="JPEG", quality=88, optimize=True)
        elif target_fmt == "WEBP":
            image.save(out, format="WEBP", quality=88)
        else:
            image.convert("RGBA").save(out, format="PNG", optimize=True)
        payload, fmt = out.getvalue(), target_fmt

        # If still over MAX_IMAGE_BYTES, compress as JPEG and downscale progressively.
        if len(payload) > MAX_IMAGE_BYTES:
            rgb = image.convert("RGB")
            for scale_factor in (1.0, 0.8, 0.64, 0.5):
                candidate = rgb if scale_factor == 1.0 else rgb.resize(
                    (max(1, int(rgb.width * scale_factor)), max(1, int(rgb.height * scale_factor))),
                    resampling,
                )
                for quality in (85, 75, 65):
                    out = io.BytesIO()
                    candidate.save(out, format="JPEG", quality=quality, optimize=True)
                    payload, fmt = out.getvalue(), "JPEG"
                    if len(payload) <= MAX_IMAGE_BYTES:
                        break
                if len(payload) <= MAX_IMAGE_BYTES:
                    break

    if len(payload) > MAX_IMAGE_BYTES:
        raise ValueError("Image attachment exceeds 5 MB even after resizing")
    mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[fmt]
    return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")


def build_user_content(
    task: str | list[dict],
    images: list[str | Path | dict] | None = None,
    *,
    max_image_dim: int | None = 1600,
) -> str | list[dict]:
    """Build turn-0 Chat Completions user `content` for text-only or multimodal prompts.

    - Plain string without `images` returns `task` unchanged.
    - `task` may already be a non-empty list of OpenAI content blocks (`{"type": ...}`).
    - `images` items may be local file paths, `http(s)://` / `data:` URLs,
      `{"data_url": ...}` / `{"url": ...}` dicts, or prebuilt `{"type": "image_url", ...}` blocks.
    """
    if isinstance(task, str):
        if not images:
            return task
        blocks: list[dict] = [{"type": "text", "text": task}]
    elif isinstance(task, list) and task and all(isinstance(b, dict) and isinstance(b.get("type"), str) for b in task):
        blocks = list(task)
        if not images:
            return blocks
    else:
        raise ValueError("task must be a string or a nonempty list of content block dicts with 'type'")

    for item in images:
        if isinstance(item, dict):
            if item.get("type") == "image_url" and isinstance(item.get("image_url"), dict):
                blocks.append(item)
            elif isinstance(item.get("data_url"), str):
                blocks.append({"type": "image_url", "image_url": {"url": item["data_url"]}})
            elif isinstance(item.get("url"), str):
                blocks.append({"type": "image_url", "image_url": {"url": item["url"]}})
            else:
                raise ValueError("Unsupported image dict; expected image_url block, data_url, or url")
        elif isinstance(item, (str, Path)):
            raw = str(item)
            if raw.startswith(("http://", "https://", "data:")):
                url = raw
            else:
                url = encode_image_data_url(item, max_dim=max_image_dim)
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        else:
            raise ValueError(f"Unsupported image entry type: {type(item).__name__}")
    return blocks


def view_image(path: str | Path) -> dict:
    """Attach a local image to the next model observation; no print is needed.

    Requires an active image observation channel and the optional media extra.
    PNG/JPEG/WebP are preserved; other Pillow formats use their first frame as PNG.
    """
    directory = os.environ.get("SAC_IMAGE_OBSERVATIONS")
    if not directory or not Path(directory).is_dir():
        raise RuntimeError("view_image requires an active harness image observation channel")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("view_image requires pip install 'sac-harness[media]'") from exc
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = Path(os.environ.get("SAC_WORKSPACE", os.getcwd())) / source
    source = source.resolve()
    with source.open("rb") as handle:
        payload = handle.read(MAX_INPUT_BYTES + 1)
    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError("view_image input exceeds 20 MB; resize or crop it first")
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        if width * height > 40_000_000:
            raise ValueError("view_image exceeds 40 million pixels; resize or crop it first")
        image.load()
        fmt = image.format
        if fmt not in {"PNG", "JPEG", "WEBP"}:
            output = io.BytesIO()
            image.convert("RGBA").save(output, format="PNG")
            payload, fmt = output.getvalue(), "PNG"
    if len(payload) > MAX_IMAGE_BYTES:
        raise ValueError("view_image attachment exceeds 5 MB; resize or crop it first")
    mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[fmt]
    metadata = {"path": str(source), "mime_type": mime, "width": width, "height": height}
    record = {**metadata, "data_url": f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")}
    # Reserve one of four slots atomically, including when Python threads call us.
    for slot in range(MAX_IMAGES):
        destination = Path(directory) / f"image-{slot}.json"
        try:
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        return {"queued": True, **metadata}
    raise ValueError("At most four images may be viewed per shell action")


def crop_image(
    path: str | Path,
    left: float,
    top: float,
    right: float,
    bottom: float,
    *,
    save_path: str | Path | None = None,
    view: bool = True,
) -> dict:
    """Crop a local image using normalized [0.0, 1.0] coordinates and optionally attach it via `view_image`.

    Matches `ReActAgent`'s `crop_image(path, left, top, right, bottom)` coordinate contract.
    """
    coords = (left, top, right, bottom)
    if any(type(v) not in {int, float} or not math.isfinite(v) for v in coords):
        raise ValueError("Crop coordinates must be finite numbers in [0.0, 1.0]")
    l, t, r, b = (float(v) for v in coords)
    if not (0.0 <= l < r <= 1.0 and 0.0 <= t < b <= 1.0):
        raise ValueError("Coordinates must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("crop_image requires pip install 'sac-harness[media]'") from exc

    workspace = Path(os.environ.get("SAC_WORKSPACE", os.getcwd())).resolve()
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = workspace / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"file not found: {path!r}")

    if save_path is not None:
        dest = Path(save_path).expanduser()
        if not dest.is_absolute():
            dest = workspace / dest
        dest = dest.resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        crops_dir = workspace / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        dest = crops_dir / f"crop_{uuid4().hex[:8]}.png"

    with Image.open(source) as img:
        w, h = img.size
        x0 = max(0, min(w - 1, int(round(l * w))))
        y0 = max(0, min(h - 1, int(round(t * h))))
        x1 = max(x0 + 1, min(w, int(round(r * w))))
        y1 = max(y0 + 1, min(h, int(round(b * h))))
        cropped = img.crop((x0, y0, x1, y1))
        cropped.save(dest, format="PNG")
        cw, ch = cropped.size

    try:
        rel_path = str(dest.relative_to(workspace))
    except ValueError:
        rel_path = str(dest)

    result = {"status": "ok", "saved_path": rel_path, "path": str(dest), "width": cw, "height": ch, "queued": False}
    if view:
        viewed = view_image(dest)
        result.update(viewed)
        result["saved_path"] = rel_path
    return result


class ImageObservationChannel:
    """Use inside the execution environment, where image paths are accessible.

    Remote adapters must create/collect this channel inside their container and
    return its JSON-safe attachments, rather than read container paths on host.
    """
    def __init__(self, workspace):
        self.workspace = Path(workspace)

    def __enter__(self):
        directory = self.workspace / ".sac" / "observations"
        directory.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="action-", dir=directory)
        self.env = {"SAC_IMAGE_OBSERVATIONS": self.temporary.name}
        return self

    def collect(self):
        images, errors = [], []
        for path in sorted(Path(self.temporary.name).glob("image-*.json"))[:MAX_IMAGES]:
            try:
                if path.stat().st_size > MAX_IMAGE_BYTES * 4 // 3 + 8192:
                    raise ValueError("Attachment exceeds size limit")
                record = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(record, dict) or not isinstance(record.get("data_url"), str):
                    raise ValueError("Invalid image attachment record")
                mime = record["mime_type"]
                if mime not in {"image/png", "image/jpeg", "image/webp"}:
                    raise ValueError("Unsupported image MIME type")
                prefix = f"data:{mime};base64,"
                if not record["data_url"].startswith(prefix):
                    raise ValueError("Invalid image data URL")
                data = base64.b64decode(record["data_url"][len(prefix):], validate=True)
                if len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("Attachment exceeds size limit")
                images.append(record)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append({"code": "invalid_image_observation", "message": str(exc)})
        result = {}
        if images:
            result["images"] = images
        if errors:
            result["image_errors"] = errors
        return result

    def __exit__(self, *args):
        self.temporary.cleanup()


def split_observation(observation: dict, tool_call_id: str):
    """Return a text tool response and image blocks for a subsequent user message.

    Chat Completions tool messages carry text. Send image blocks as a user
    message AFTER all tool responses for the assistant's pending calls.
    """
    text = {key: value for key, value in observation.items() if key != "images"}
    blocks = []
    if observation.get("images"):
        text["images"] = []
        for image in observation["images"]:
            metadata = {key: value for key, value in image.items() if key != "data_url"}
            text["images"].append(metadata)
            blocks.extend([
                {"type": "text", "text": f"Image from shell tool call {tool_call_id}: " + json.dumps(metadata, ensure_ascii=False)},
                {"type": "image_url", "image_url": {"url": image["data_url"]}},
            ])
    return {"role": "tool", "tool_call_id": tool_call_id,
            "content": json.dumps(text, ensure_ascii=False)}, blocks
