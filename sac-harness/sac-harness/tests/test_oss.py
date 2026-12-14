import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from sac_harness.oss import OSSConfig, prepare_upload_image, sign_oss_v1
from sac_harness.react import execute_react_tool
from sac_harness.tools import Response, SearchTools


class _SequenceTransport:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        if not self._responses:
            raise AssertionError(f"Unexpected extra request: {method} {url}")
        return self._responses.pop(0)


class OSSTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name).resolve()
        self.img_rel = "inputs/input_00.png"
        self.img_path = self.path / self.img_rel
        self.img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1600, 800), color=(40, 80, 120)).save(self.img_path, format="PNG")

    def test_prepare_upload_image_downscales_to_max_dim(self):
        payload, mime, ext = prepare_upload_image(self.img_path, max_dim=1000)
        self.assertEqual((mime, ext), ("image/jpeg", ".jpg"))
        import io
        with Image.open(io.BytesIO(payload)) as resized:
            self.assertEqual(resized.size, (1000, 500))

    def test_sign_oss_v1_deterministic_format(self):
        header = sign_oss_v1(
            method="PUT",
            access_key_id="AKID123",
            access_key_secret="SECRET456",
            bucket_name="my-bucket",
            object_key="sac_reverse_image/20261214/abc.jpg",
            content_type="image/jpeg",
            date_header="Mon, 14 Dec 2026 07:00:00 GMT",
        )
        self.assertTrue(header.startswith("OSS AKID123:"))
        self.assertGreater(len(header.split(":", 1)[1]), 16)

    def test_direct_oss_upload_reverse_image_cache_and_no_secret_leak(self):
        lens_body = json.dumps({"organic": [
            {"title": "Matched Entity", "link": "https://example.com/entity", "imageUrl": "https://img.example/1.jpg"}
        ]}).encode()
        transport = _SequenceTransport([
            Response(b"", "https://my-bucket.oss-us-west-1.aliyuncs.com/ok", "text/plain"),
            Response(lens_body, "https://google.serper.dev/lens", "application/json"),
            # Second reverse_image call should skip OSS PUT (cache hit) and go straight to Lens
            Response(lens_body, "https://google.serper.dev/lens", "application/json"),
        ])
        oss_cfg = OSSConfig(
            access_key_id="AK_TEST_ID",
            access_key_secret="SUPER_SECRET_OSS_KEY",
            endpoint="oss-us-west-1.aliyuncs.com",
            bucket_name="my-bucket",
            key_prefix="sac_test",
        )
        sdk = SearchTools(self.path, api_key="serper-secret", reader_url=None, auto_save=False,
                          oss_config=oss_cfg, transport=transport)

        res1 = sdk.reverse_image(self.img_rel, top_k=3)
        self.assertEqual(res1["status"], "ok")
        self.assertEqual(len(res1["results"]), 1)
        self.assertTrue(res1["uploaded_url"].startswith("https://my-bucket.oss-us-west-1.aliyuncs.com/sac_test/"))

        # Verify PUT request headers and Lens payload
        put_method, put_url, put_kw = transport.requests[0]
        self.assertEqual(put_method, "PUT")
        self.assertEqual(put_url, res1["uploaded_url"])
        self.assertTrue(put_kw["headers"]["Authorization"].startswith("OSS AK_TEST_ID:"))
        self.assertFalse(put_kw["redirects"])

        lens_method, lens_url, lens_kw = transport.requests[1]
        self.assertEqual((lens_method, lens_url), ("POST", "https://google.serper.dev/lens"))
        self.assertEqual(json.loads(lens_kw["body"])["url"], res1["uploaded_url"])

        # Second call reuses workspace hash cache -> only 1 new request (Lens), no second PUT
        res2 = sdk.reverse_image(self.img_rel, top_k=3)
        self.assertEqual(res2["status"], "ok")
        self.assertEqual(res2["uploaded_url"], res1["uploaded_url"])
        self.assertEqual(len(transport.requests), 3)

        # Secrets never leak into tool events or returned payloads
        dumped = json.dumps({"events": sdk.store.events(), "res1": res1, "res2": res2})
        self.assertNotIn("SUPER_SECRET_OSS_KEY", dumped)
        self.assertNotIn("serper-secret", dumped)

    def test_oss_relay_mode_and_react_parity(self):
        relay_resp = json.dumps({
            "ok": True,
            "object_key": "vision_deepresearch/20261214/sac/sac-harness/abc.jpg",
            "url": "https://search-hans-us.oss-us-west-1.aliyuncs.com/vision_deepresearch/20261214/sac/sac-harness/abc.jpg",
        }).encode()
        lens_resp = json.dumps({"organic": [
            {"title": "Relay Match", "link": "https://example.com/relay", "imageUrl": "https://img.example/r.jpg"}
        ]}).encode()
        transport = _SequenceTransport([
            Response(relay_resp, "http://127.0.0.1:18082/upload", "application/json"),
            Response(lens_resp, "https://google.serper.dev/lens", "application/json"),
        ])
        with patch.dict("os.environ", {
            "SERPER_API_KEY": "serper-secret",
            "OSS_RELAY_URL": "http://127.0.0.1:18082",
            "OSS_RELAY_TOKEN": "relay-secret-token",
        }, clear=True):
            sdk = SearchTools.from_env(workspace=self.path)
        sdk.transport = transport
        sdk.oss_uploader.transport = transport
        sdk.auto_save = False

        obs, blocks = execute_react_tool(sdk, self.path, "reverse_image", {"image_url": self.img_rel, "top_k": 2})
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["results"][0]["title"], "Relay Match")
        self.assertEqual(blocks, [])

        relay_method, relay_url, relay_kw = transport.requests[0]
        self.assertEqual((relay_method, relay_url), ("POST", "http://127.0.0.1:18082/upload"))
        self.assertEqual(relay_kw["headers"]["X-OSS-Relay-Token"], "relay-secret-token")
        sent_body = json.loads(relay_kw["body"])
        self.assertTrue(base64.b64decode(sent_body["image_base64"]))
        self.assertTrue(sent_body["use_direct_url"])
        self.assertNotIn("relay-secret-token", json.dumps(sdk.store.events()))

    def test_missing_oss_config_and_workspace_escape_rejected(self):
        transport = _SequenceTransport([])
        sdk = SearchTools(self.path, api_key="serper-secret", reader_url=None, auto_save=False, transport=transport)
        res = sdk.reverse_image(self.img_rel)
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error"]["code"], "missing_oss_config")

        escape = sdk.reverse_image("../outside.png")
        self.assertEqual(escape["status"], "error")
        self.assertEqual(escape["error"]["code"], "invalid_path")

        up = sdk.upload_image(self.img_rel)
        self.assertEqual(up["status"], "error")
        self.assertEqual(up["error"]["code"], "missing_oss_config")
        self.assertEqual(transport.requests, [])


if __name__ == "__main__":
    unittest.main()
