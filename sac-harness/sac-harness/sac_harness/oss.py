"""Alibaba Cloud OSS image uploader supporting both direct REST PUT and OSS Relay.

Matches the environment convention used by deepsearch:
- Relay mode (preferred when configured):
    OSS_RELAY_URL, OSS_RELAY_TOKEN (optional), OSS_RELAY_TIMEOUT_S (optional)
- Direct Alibaba OSS mode (zero external dependencies; stdlib HMAC-SHA1 OSS v1 auth):
    OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET, OSS_ENDPOINT, OSS_BUCKET_NAME
    Optional: OSS_KEY_PREFIX (default "sac_reverse_image"),
              OSS_PUBLIC_BASE_URL, OSS_UPLOAD_MAX_DIM (default 1000)
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import formatdate
import hashlib
import hmac
import io
import json
import mimetypes
import os
from pathlib import Path
import re
from uuid import uuid4

from .observations import _detect_raw_image_mime


MAX_UPLOAD_INPUT_BYTES = 20_000_000
DEFAULT_UPLOAD_MAX_DIM = 1000
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _normalise_endpoint(endpoint: str) -> tuple[str, str]:
    raw = endpoint.strip()
    if not raw:
        raise ValueError("OSS_ENDPOINT is empty")
    if raw.startswith("http://"):
        return "http", raw[len("http://"):].rstrip("/")
    if raw.startswith("https://"):
        return "https", raw[len("https://"):].rstrip("/")
    return "https", raw.rstrip("/")


def _safe_segment(value: str, *, default: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (value or "").strip()).strip("._-")
    return cleaned or default


def _parse_positive_float(raw: str | None, default: float) -> float:
    if not raw:
        return default
    try:
        val = float(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


def _parse_positive_int(raw: str | None, default: int) -> int:
    if not raw:
        return default
    try:
        val = int(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class OSSConfig:
    relay_url: str = ""
    relay_token: str = ""
    access_key_id: str = ""
    access_key_secret: str = ""
    endpoint: str = ""
    bucket_name: str = ""
    key_prefix: str = "sac_reverse_image"
    public_base_url: str = ""
    max_dim: int = DEFAULT_UPLOAD_MAX_DIM
    timeout_s: float = 30.0
    mode: str = "sac"
    user: str = "sac-harness"

    @property
    def has_relay(self) -> bool:
        return bool(self.relay_url.strip())

    @property
    def has_direct(self) -> bool:
        return bool(
            self.access_key_id.strip()
            and self.access_key_secret.strip()
            and self.endpoint.strip()
            and self.bucket_name.strip()
        )

    @property
    def configured(self) -> bool:
        return self.has_relay or self.has_direct

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, default_timeout_s: float = 30.0) -> "OSSConfig":
        src = os.environ if env is None else env
        return cls(
            relay_url=str(src.get("OSS_RELAY_URL") or "").strip().rstrip("/"),
            relay_token=str(src.get("OSS_RELAY_TOKEN") or "").strip(),
            access_key_id=str(src.get("OSS_ACCESS_KEY_ID") or "").strip(),
            access_key_secret=str(src.get("OSS_ACCESS_KEY_SECRET") or "").strip(),
            endpoint=str(src.get("OSS_ENDPOINT") or "").strip(),
            bucket_name=str(src.get("OSS_BUCKET_NAME") or "").strip(),
            key_prefix=str(src.get("OSS_KEY_PREFIX") or "sac_reverse_image").strip().strip("/") or "sac_reverse_image",
            public_base_url=str(src.get("OSS_PUBLIC_BASE_URL") or "").strip().rstrip("/"),
            max_dim=_parse_positive_int(src.get("OSS_UPLOAD_MAX_DIM"), DEFAULT_UPLOAD_MAX_DIM),
            timeout_s=_parse_positive_float(src.get("OSS_RELAY_TIMEOUT_S"), default_timeout_s),
            mode=str(src.get("OSS_UPLOAD_MODE") or "sac").strip() or "sac",
            user=str(src.get("OSS_UPLOAD_USER") or "sac-harness").strip() or "sac-harness",
        )


def prepare_upload_image(path: Path, *, max_dim: int = DEFAULT_UPLOAD_MAX_DIM) -> tuple[bytes, str, str]:
    """Read and optionally downscale a local image for fast, Lens-compatible OSS upload.

    Returns ``(image_bytes, mime_type, extension)``.
    """
    with path.open("rb") as handle:
        payload = handle.read(MAX_UPLOAD_INPUT_BYTES + 1)
    if not payload:
        raise ValueError(f"Image file is empty: {path}")
    if len(payload) > MAX_UPLOAD_INPUT_BYTES:
        raise ValueError(f"Image file exceeds {MAX_UPLOAD_INPUT_BYTES // 1_000_000} MB limit")

    try:
        from PIL import Image
    except ImportError:
        mime = _detect_raw_image_mime(payload)
        if not mime:
            guessed, _ = mimetypes.guess_type(path.name)
            if guessed and guessed.startswith("image/"):
                mime = guessed
            else:
                raise ValueError(f"Unsupported image format: {path.name}")
        ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, path.suffix or ".png")
        return payload, mime, ext

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(io.BytesIO(payload)) as raw:
        raw.load()
        fmt = (raw.format or "").upper()
        width, height = raw.size
        has_alpha = "A" in raw.getbands() or "transparency" in raw.info
        needs_resize = max_dim > 0 and max(width, height) > max_dim
        needs_reencode = needs_resize or fmt not in {"JPEG", "PNG", "WEBP"}
        if not needs_reencode:
            mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}[fmt]
            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[fmt]
            return payload, mime, ext
        img = raw.copy()

    if needs_resize:
        scale = max_dim / float(max(width, height))
        img = img.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            resampling,
        )
    out = io.BytesIO()
    if has_alpha:
        img.convert("RGBA").save(out, format="PNG", optimize=True)
        return out.getvalue(), "image/png", ".png"
    img.convert("RGB").save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue(), "image/jpeg", ".jpg"


def sign_oss_v1(
    *,
    method: str,
    access_key_id: str,
    access_key_secret: str,
    bucket_name: str,
    object_key: str,
    content_type: str,
    date_header: str,
) -> str:
    """Compute Alibaba Cloud OSS v1 Authorization header value using stdlib HMAC-SHA1."""
    canonical_resource = f"/{bucket_name}/{object_key.lstrip('/')}"
    string_to_sign = f"{method.upper()}\n\n{content_type}\n{date_header}\n{canonical_resource}"
    digest = hmac.new(
        access_key_secret.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    signature = base64.b64encode(digest).decode("ascii")
    return f"OSS {access_key_id}:{signature}"


class ImageUploader:
    """Uploads local workspace images to Alibaba OSS (via Relay or direct REST PUT) with local hash dedup."""

    def __init__(self, config: OSSConfig, *, transport, cache_path: Path | None = None):
        self.config = config
        self.transport = transport
        self.cache_path = cache_path

    def _read_cache(self) -> dict[str, str]:
        if not self.cache_path or not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_cache(self, digest: str, public_url: str) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            data = self._read_cache()
            data[digest] = public_url
            tmp = self.cache_path.with_suffix(f".{uuid4().hex}.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            pass

    def upload_file(self, path: Path) -> str:
        from .tools import ToolError

        if not self.config.configured:
            raise ToolError(
                "missing_oss_config",
                "Local reverse_image requires OSS_RELAY_URL or OSS_ACCESS_KEY_ID/OSS_ACCESS_KEY_SECRET/OSS_ENDPOINT/OSS_BUCKET_NAME",
            )
        try:
            image_bytes, content_type, ext = prepare_upload_image(path, max_dim=self.config.max_dim)
        except (OSError, ValueError) as exc:
            raise ToolError("invalid_image", f"Failed to read local image for upload: {exc}") from exc

        digest = hashlib.sha256(image_bytes).hexdigest()[:16]
        cached_url = self._read_cache().get(digest)
        if isinstance(cached_url, str) and cached_url.startswith(("http://", "https://")):
            return cached_url

        date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        filename = f"{digest}{ext}"
        if self.config.has_relay:
            public_url = self._upload_via_relay(image_bytes, filename, date_str)
        else:
            public_url = self._upload_direct_oss(image_bytes, content_type, filename, date_str)

        self._write_cache(digest, public_url)
        return public_url

    def _upload_via_relay(self, image_bytes: bytes, filename: str, date_str: str) -> str:
        from .tools import ToolError

        relay_base = self.config.relay_url.rstrip("/")
        upload_url = relay_base if relay_base.endswith("/upload") else f"{relay_base}/upload"
        payload = {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "filename": filename,
            "date_str": date_str,
            "mode": self.config.mode,
            "user": self.config.user,
            "use_direct_url": True,
        }
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.config.relay_token:
            headers["X-OSS-Relay-Token"] = self.config.relay_token
        response = self.transport.request(
            "POST",
            upload_url,
            headers=headers,
            body=(json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"),
            timeout_s=self.config.timeout_s,
            redirects=False,
        )
        try:
            data = json.loads(response.body)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ToolError("oss_upload_failed", "OSS relay returned non-JSON response") from exc
        if not isinstance(data, dict) or not data.get("ok") or not isinstance(data.get("url"), str):
            detail = data.get("error") if isinstance(data, dict) else "invalid response"
            raise ToolError("oss_upload_failed", f"OSS relay upload failed: {detail}")
        return data["url"]

    def _upload_direct_oss(self, image_bytes: bytes, content_type: str, filename: str, date_str: str) -> str:
        scheme, endpoint_host = _normalise_endpoint(self.config.endpoint)
        bucket = self.config.bucket_name.strip()
        prefix = "/".join(
            _safe_segment(seg, default="sac")
            for seg in self.config.key_prefix.split("/")
            if seg.strip()
        ) or "sac_reverse_image"
        safe_filename = _safe_segment(filename, default="image.jpg")
        object_key = f"{prefix}/{date_str}/{safe_filename}"
        upload_url = f"{scheme}://{bucket}.{endpoint_host}/{object_key}"
        date_header = formatdate(usegmt=True)
        auth_header = sign_oss_v1(
            method="PUT",
            access_key_id=self.config.access_key_id,
            access_key_secret=self.config.access_key_secret,
            bucket_name=bucket,
            object_key=object_key,
            content_type=content_type,
            date_header=date_header,
        )
        headers = {
            "Date": date_header,
            "Content-Type": content_type,
            "Content-Disposition": f'inline; filename="{safe_filename}"',
            "Authorization": auth_header,
        }
        self.transport.request(
            "PUT",
            upload_url,
            headers=headers,
            body=image_bytes,
            timeout_s=self.config.timeout_s,
            redirects=False,
        )
        if self.config.public_base_url:
            return f"{self.config.public_base_url.rstrip('/')}/{object_key}"
        return upload_url
