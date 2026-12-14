"""Evidence-logged web search & fetch vault for Research Agents (Codex harness).

Every fetched page or search snapshot is archived under `<job_dir>/docs/doc_NNN.txt`
and indexed in `<job_dir>/docs/docs_manifest.json` with its canonical URL, timestamp,
and SHA-256 digest. Downstream validators verify all LLM citations deterministically
against these archived files.

Can be used both as a Python library and as a CLI tool invoked by Codex:
    python -m sac.evidence_store --job-dir <dir> search "Armenia commercial banks"
    python -m sac.evidence_store --job-dir <dir> fetch "https://..."
    python -m sac.evidence_store --job-dir <dir> read doc_001 --offset 0 --limit 6000
    python -m sac.evidence_store --job-dir <dir> find doc_001 "founded"
    python -m sac.evidence_store --job-dir <dir> list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _ReadableHTMLParser(HTMLParser):
    """Pure-stdlib HTML-to-clean-text extractor preserving headings, tables, and paragraphs."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template", "head"}
    BLOCK_TAGS = {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "blockquote", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
            return
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in self.BLOCK_TAGS:
            self._chunks.append("\n")
        elif t in ("td", "th"):
            self._chunks.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            return
        if t in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip_depth > 0:
            return
        if data:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln)
        return "\n".join(cleaned).strip()


def html_to_clean_text(html: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(html)
    parser.close()
    title = re.sub(r"\s+", " ", parser.title).strip()
    return title, parser.get_text()


@dataclass(slots=True)
class DocRecord:
    doc_id: str
    kind: str  # "webpage" | "search_results" | "local_snapshot"
    url: str
    title: str
    text_path: str
    char_count: int
    sha256: str
    status_code: int = 200
    captured_at: str = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceVault:
    """Persistent per-job archive of fetched webpages and search snapshots."""

    def __init__(self, job_dir: str | Path, *, timeout_s: float = 25.0) -> None:
        self.job_dir = Path(job_dir)
        self.docs_dir = self.job_dir / "docs"
        self.manifest_path = self.docs_dir / "docs_manifest.json"
        self.timeout_s = timeout_s
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._docs: dict[str, DocRecord] = {}
        self._url_to_doc_id: dict[str, str] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for item in raw.get("docs", []):
            rec = DocRecord(**item)
            self._docs[rec.doc_id] = rec
            if rec.kind == "webpage" and rec.url:
                self._url_to_doc_id[rec.url] = rec.doc_id

    def _save_manifest(self) -> None:
        payload = {
            "job_dir": str(self.job_dir),
            "doc_count": len(self._docs),
            "docs": [self._docs[k].to_dict() for k in sorted(self._docs.keys())],
        }
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _next_doc_id(self) -> str:
        idx = len(self._docs) + 1
        while f"doc_{idx:03d}" in self._docs:
            idx += 1
        return f"doc_{idx:03d}"

    def list_docs(self) -> list[DocRecord]:
        return [self._docs[k] for k in sorted(self._docs.keys())]

    def get_doc(self, doc_id: str) -> DocRecord | None:
        return self._docs.get(doc_id)

    def get_doc_text(self, doc_id: str) -> str | None:
        rec = self._docs.get(doc_id)
        if rec is None:
            return None
        p = Path(rec.text_path)
        if not p.is_absolute():
            p = self.job_dir / p
        if not p.exists():
            return None
        return p.read_text(encoding="utf-8", errors="replace")

    def register_text(
        self,
        *,
        kind: str,
        url: str,
        title: str,
        text: str,
        status_code: int = 200,
        metadata: dict[str, Any] | None = None,
    ) -> DocRecord:
        doc_id = self._next_doc_id()
        rel_path = Path("docs") / f"{doc_id}.txt"
        full_path = self.job_dir / rel_path
        full_path.write_text(text, encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rec = DocRecord(
            doc_id=doc_id,
            kind=kind,
            url=url,
            title=title,
            text_path=str(rel_path).replace("\\", "/"),
            char_count=len(text),
            sha256=digest,
            status_code=status_code,
            metadata=metadata or {},
        )
        self._docs[doc_id] = rec
        if kind == "webpage" and url:
            self._url_to_doc_id[url] = doc_id
        self._save_manifest()
        return rec

    def _http_get(self, url: str) -> tuple[int, str, str]:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
            },
        )
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=self.timeout_s, context=ctx) as resp:
            status = getattr(resp, "status", 200)
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
        encoding = "utf-8"
        m = re.search(r"charset=([\w\-]+)", ctype, re.IGNORECASE)
        if m:
            encoding = m.group(1)
        try:
            body = raw.decode(encoding, errors="replace")
        except LookupError:
            body = raw.decode("utf-8", errors="replace")
        return status, ctype, body

    def fetch_url(self, url: str, *, force_refresh: bool = False) -> DocRecord:
        """Fetch an open-web URL, convert to clean text, and archive under a stable doc_id."""
        norm_url = url.strip()
        if not force_refresh and norm_url in self._url_to_doc_id:
            return self._docs[self._url_to_doc_id[norm_url]]

        # Optional Firecrawl path if configured
        fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        fc_base = os.environ.get("FIRECRAWL_RELAY_URL", "https://api.firecrawl.dev").rstrip("/")
        if fc_key:
            try:
                payload = json.dumps({"url": norm_url, "formats": ["markdown"]}).encode("utf-8")
                req = urllib.request.Request(
                    f"{fc_base}/v2/scrape",
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {fc_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=max(self.timeout_s, 45.0)) as resp:
                    fc_data = json.loads(resp.read().decode("utf-8"))
                md = (fc_data.get("data") or {}).get("markdown") or ""
                title = ((fc_data.get("data") or {}).get("metadata") or {}).get("title") or norm_url
                if md.strip():
                    return self.register_text(
                        kind="webpage",
                        url=norm_url,
                        title=str(title),
                        text=md.strip(),
                        status_code=200,
                        metadata={"backend": "firecrawl"},
                    )
            except Exception:
                pass  # fall back to direct HTTP fetch

        # Polite MediaWiki API path for Wikipedia article URLs (avoids HTTP 429 on direct HTML scraping)
        wiki_m = re.match(r"^https?://([a-z\-]+)\.wikipedia\.org/wiki/([^?#]+)", norm_url, flags=re.I)
        if wiki_m:
            try:
                from .wiki_api import MediaWikiClient

                w_lang = wiki_m.group(1).lower()
                w_title = urllib.parse.unquote(wiki_m.group(2)).replace("_", " ")
                w_client = MediaWikiClient(lang=w_lang)
                parsed = w_client.parse_page_html(w_title)
                w_html = parsed.get("html") if isinstance(parsed, dict) else str(parsed or "")
                if w_html:
                    title, text = html_to_clean_text(w_html)
                    if len(text) > 250_000:
                        text = text[:250_000] + "\n...[truncated at 250k chars]"
                    return self.register_text(
                        kind="webpage",
                        url=norm_url,
                        title=title or w_title,
                        text=text,
                        status_code=200,
                        metadata={"backend": "mediawiki_api", "wiki_lang": w_lang},
                    )
            except Exception:
                pass  # fall back to direct HTTP fetch

        status, ctype, body = self._http_get(norm_url)
        if "html" in ctype.lower() or "<html" in body[:500].lower():
            title, text = html_to_clean_text(body)
        else:
            title, text = norm_url, body.strip()

        if len(text) > 250_000:
            text = text[:250_000] + "\n...[truncated at 250k chars]"

        return self.register_text(
            kind="webpage",
            url=norm_url,
            title=title or norm_url,
            text=text,
            status_code=status,
            metadata={"backend": "direct_http", "content_type": ctype},
        )

    def search_web(self, query: str, *, limit: int = 8) -> dict[str, Any]:
        """Search open web via Serper (if SERPER_API_KEY set) or DuckDuckGo HTML fallback."""
        q = query.strip()
        serper_key = os.environ.get("SERPER_API_KEY", "").strip()
        serper_url = os.environ.get("SERPER_SEARCH_URL", "https://google.serper.dev/search").strip()

        results: list[dict[str, str]] = []
        backend = "duckduckgo_html"

        if serper_key:
            backend = "serper"
            payload = json.dumps({"q": q, "num": min(limit, 10)}).encode("utf-8")
            req = urllib.request.Request(
                serper_url,
                data=payload,
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("organic", [])[:limit]:
                results.append(
                    {
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("link") or ""),
                        "snippet": str(item.get("snippet") or ""),
                    }
                )
        else:
            # Zero-key fallback: DuckDuckGo HTML endpoint
            ddg_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
            _, _, body = self._http_get(ddg_url)
            # Extract result links and snippets from DDG HTML
            link_matches = re.findall(
                r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                body,
                flags=re.IGNORECASE | re.DOTALL,
            )
            snip_matches = re.findall(
                r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
                body,
                flags=re.IGNORECASE | re.DOTALL,
            )
            for idx, (href, raw_title) in enumerate(link_matches[:limit]):
                # Unwrap DDG redirect URL if present
                parsed_href = urllib.parse.urlparse(href)
                qs = urllib.parse.parse_qs(parsed_href.query)
                real_url = qs.get("uddg", [href])[0]
                if real_url.startswith("//"):
                    real_url = "https:" + real_url
                title = re.sub(r"<[^>]+>", "", raw_title)
                title = re.sub(r"\s+", " ", title).strip()
                snippet = ""
                if idx < len(snip_matches):
                    raw_s = snip_matches[idx][0] or snip_matches[idx][1] or ""
                    snippet = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", raw_s)).strip()
                if real_url.startswith("http"):
                    results.append({"title": title, "url": real_url, "snippet": snippet})

        formatted_lines = [f"Search Query: {q} (backend={backend})", ""]
        for idx, item in enumerate(results, 1):
            formatted_lines.append(f"[{idx}] {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}\n")
        snapshot_text = "\n".join(formatted_lines).strip()
        rec = self.register_text(
            kind="search_results",
            url=f"search://{backend}?q={urllib.parse.quote(q)}",
            title=f"Search: {q}",
            text=snapshot_text,
            metadata={"backend": backend, "query": q, "result_count": len(results)},
        )
        return {
            "doc_id": rec.doc_id,
            "query": q,
            "backend": backend,
            "results": results,
        }

    def read_doc(self, doc_id: str, *, offset: int = 0, limit: int = 6000) -> dict[str, Any]:
        rec = self.get_doc(doc_id)
        if rec is None:
            raise KeyError(f"Unknown doc_id: {doc_id}")
        text = self.get_doc_text(doc_id) or ""
        chunk = text[offset : offset + limit]
        return {
            "doc_id": rec.doc_id,
            "url": rec.url,
            "title": rec.title,
            "offset": offset,
            "limit": limit,
            "total_chars": len(text),
            "has_more": (offset + limit) < len(text),
            "text": chunk,
        }

    def find_in_doc(self, doc_id: str, pattern: str, *, context_chars: int = 250, max_hits: int = 10) -> dict[str, Any]:
        rec = self.get_doc(doc_id)
        if rec is None:
            raise KeyError(f"Unknown doc_id: {doc_id}")
        text = self.get_doc_text(doc_id) or ""
        hits: list[dict[str, Any]] = []
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        for m in rx.finditer(text):
            start = max(0, m.start() - context_chars)
            end = min(len(text), m.end() + context_chars)
            hits.append(
                {
                    "match": m.group(0),
                    "start": m.start(),
                    "snippet": text[start:end],
                }
            )
            if len(hits) >= max_hits:
                break
        return {
            "doc_id": rec.doc_id,
            "url": rec.url,
            "pattern": pattern,
            "hit_count": len(hits),
            "hits": hits,
        }


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Evidence-logged search/fetch CLI for Codex Research Agent")
    parser.add_argument("--job-dir", type=Path, required=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search")
    p_search.add_argument("query", type=str)
    p_search.add_argument("--limit", type=int, default=8)

    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("url", type=str)
    p_fetch.add_argument("--preview", type=int, default=4000)

    p_bfetch = sub.add_parser("batch_fetch")
    p_bfetch.add_argument("urls", nargs="+", type=str)
    p_bfetch.add_argument("--preview", type=int, default=2500)

    p_read = sub.add_parser("read")
    p_read.add_argument("doc_id", type=str)
    p_read.add_argument("--offset", type=int, default=0)
    p_read.add_argument("--limit", type=int, default=6000)

    p_find = sub.add_parser("find")
    p_find.add_argument("doc_id", type=str)
    p_find.add_argument("pattern", type=str)
    p_find.add_argument("--context", type=int, default=250)

    sub.add_parser("list")

    args = parser.parse_args()
    vault = EvidenceVault(args.job_dir)

    try:
        if args.cmd == "search":
            out = vault.search_web(args.query, limit=args.limit)
        elif args.cmd == "fetch":
            rec = vault.fetch_url(args.url)
            txt = vault.get_doc_text(rec.doc_id) or ""
            out = {
                "doc_id": rec.doc_id,
                "url": rec.url,
                "title": rec.title,
                "char_count": rec.char_count,
                "preview": txt[: args.preview],
                "truncated": len(txt) > args.preview,
            }
        elif args.cmd == "batch_fetch":
            items = []
            for u in args.urls:
                try:
                    rec = vault.fetch_url(u)
                    txt = vault.get_doc_text(rec.doc_id) or ""
                    items.append(
                        {
                            "ok": True,
                            "doc_id": rec.doc_id,
                            "url": rec.url,
                            "title": rec.title,
                            "char_count": rec.char_count,
                            "preview": txt[: args.preview],
                            "truncated": len(txt) > args.preview,
                        }
                    )
                except Exception as exc:
                    items.append({"ok": False, "url": u, "error": str(exc)})
            out = {"fetched": items}
        elif args.cmd == "read":
            out = vault.read_doc(args.doc_id, offset=args.offset, limit=args.limit)
        elif args.cmd == "find":
            out = vault.find_in_doc(args.doc_id, args.pattern, context_chars=args.context)
        elif args.cmd == "list":
            out = {"docs": [d.to_dict() for d in vault.list_docs()]}
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    _cli_main()
