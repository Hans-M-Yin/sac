"""Host-side evidence recorder. No network or provider credentials in model shells."""
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import shutil
from socketserver import ThreadingUnixStreamServer
import sys
import tempfile
import threading
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from sac_eval.sandbox import _run_capped_process

HERE = Path(__file__).resolve().parent
SDK = HERE.parent / "sac-harness/sac-harness"


def words(text):
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.casefold()))


def load_corpus(path):
    if path is None:
        if not all(os.getenv(k) for k in ("SERPER_API_KEY", "ENHANCED_READER_URL")):
            raise ValueError("Web mode needs SERPER_API_KEY and ENHANCED_READER_URL")
        return None
    docs = {}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        url = d["url"]
        if url in docs or not urlsplit(url).hostname or not d["text"].strip():
            raise ValueError("Invalid snapshot document")
        docs[url] = (d["title"], d["text"], words(d["title"] + " " + d["text"]))
    if not docs:
        raise ValueError("Empty corpus")
    return docs


def request_json(request):
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read(2_000_001))


class Recorder:
    def __init__(self, docs, directory):
        self.docs = docs
        self.directory = directory
        self.links = set()
        self.pages = {}
        self.counts = Counter()
        self.lock = threading.Lock()

    def reserve(self, key, limit):
        with self.lock:
            self.counts[key] += 1
            if self.counts[key] > limit:
                raise ValueError("Budget exceeded")
            return self.counts[key]

    def search(self, q, num):
        seq = self.reserve("search", 20)
        if not q.strip() or len(q) > 1024:
            raise ValueError("Invalid query")
        num = min(100, max(1, int(num)))
        if self.docs is None:
            req = Request(os.getenv("SERPER_SEARCH_URL", "https://google.serper.dev/search"),
                          data=json.dumps({"q": q, "num": num}).encode(),
                          headers={"X-API-KEY": os.environ["SERPER_API_KEY"],
                                   "Content-Type": "application/json"})
            hits = request_json(req)["organic"][:num]
        else:
            terms = words(q)
            ordered = sorted(self.docs.items(), key=lambda p: -len(terms & p[1][2]))
            hits = [{"link": url, "title": title, "snippet": text[:100]}
                    for url, (title, text, tokens) in ordered if terms & tokens][:num]
        links = [h["link"] for h in hits if h.get("link")]
        (self.directory / f"search-{seq}.json").write_text(json.dumps({"q": q, "hits": hits}))
        with self.lock:
            self.links.update(links)
        return {"organic": hits}

    def fetch(self, url):
        seq = self.reserve("fetch", 30)
        if url not in self.links or urlsplit(url).scheme not in {"http", "https"}:
            raise ValueError("Fetch only returned links")
        if self.docs is None:
            headers = {"Accept": "application/json"}
            if os.getenv("JINA_API_KEY"):
                headers["Authorization"] = "Bearer " + os.environ["JINA_API_KEY"]
            req = Request(os.environ["ENHANCED_READER_URL"].rstrip("/") + "/" + url, headers=headers)
            doc = request_json(req)["data"]
        else:
            title, text, _ = self.docs[url]
            doc = {"url": url, "title": title, "content": text}
        if not doc["content"].strip():
            raise ValueError("Empty document")
        (self.directory / f"fetch-{seq}.json").write_text(json.dumps({"requested": url, "data": doc}))
        with self.lock:
            for key in {url, doc.get("url") or url}:
                self.pages.setdefault(key, []).append(doc["content"])
        return {"data": doc}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle_request(self):
        try:
            rec = self.server.recorder
            if self.command == "POST" and self.path == "/search":
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8192:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                result = rec.search(data["q"], data["num"])
            elif self.command == "GET" and self.path.startswith("/read/"):
                result = rec.fetch(self.path[len("/read/"):])
            else:
                raise ValueError
            payload = json.dumps(result, ensure_ascii=False).encode()
        except Exception as exc:
            with self.server.recorder.lock:
                self.server.recorder.counts[type(exc).__name__] += 1
            self.send_error(502)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = handle_request


@contextmanager
def broker(recorder):
    with tempfile.TemporaryDirectory() as tmp:
        name = str(Path(tmp) / "http.sock")
        with ThreadingUnixStreamServer(name, Handler) as server:
            server.recorder = recorder
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield name
            finally:
                server.shutdown()
                thread.join()


class Environment:
    def __init__(self, workspace, socket):
        workspace.mkdir()
        self.workspace = workspace
        self.socket = socket

    def execute(self, command, *, timeout_s):
        args = [shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--new-session",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                "--ro-bind", sys.base_prefix, "/python", "--ro-bind", str(SDK), "/sdk",
                "--ro-bind", str(HERE / "bridge"), "/bridge",
                "--ro-bind", self.socket, "/broker.sock",
                "--bind", str(self.workspace.resolve()), "/workspace",
                "--chdir", "/workspace", "/bin/bash", "-c", command]
        env = {"PATH": "/python/bin:/usr/bin:/bin", "HOME": "/workspace", "LANG": "C.UTF-8",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "/bridge:/sdk",
               "SERPER_API_KEY": "socket", "SERPER_SEARCH_URL": "http://sac-broker/search",
               "ENHANCED_READER_URL": "http://sac-broker/read", "SAC_WORKSPACE": "/workspace"}
        return _run_capped_process(args, cwd=None, env=env, timeout_s=timeout_s,
                                   max_output_bytes=100_000)
