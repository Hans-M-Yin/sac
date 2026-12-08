"""Zero-dependency MediaWiki Action API client for Track A and Track B set discovery.

Supports English, Chinese, and any other Wikipedia language edition using the
official MediaWiki Action API (no fragile HTML scraping for metadata/graph queries).
"""

from __future__ import annotations

import http.client
import json
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable


DEFAULT_USER_AGENT = "SaC-Research-SetMiner/0.1 (academic research; MediaWiki API client)"


@dataclass(slots=True)
class CategoryInfo:
    title: str
    pages: int
    subcats: int
    files: int
    hidden: bool
    missing: bool = False


@dataclass(slots=True)
class PageSummary:
    title: str
    pageid: int | None = None
    url: str = ""
    description: str | None = None
    wikidata_qid: str | None = None


@dataclass(slots=True)
class ParsedPage:
    title: str
    pageid: int | None
    revid: int | None
    url: str
    html: str
    sections: list[dict[str, Any]] = field(default_factory=list)
    externallinks: list[str] = field(default_factory=list)


class MediaWikiClient:
    """Polite, batched MediaWiki Action API client."""

    def __init__(
        self,
        lang: str = "en",
        *,
        timeout_s: float = 20.0,
        max_retries: int = 4,
        min_interval_s: float = 0.15,
        user_agent: str = DEFAULT_USER_AGENT,
        use_keepalive: bool = True,
    ) -> None:
        self.lang = lang.strip().lower()
        self.host = f"{self.lang}.wikipedia.org"
        self.base_url = f"https://{self.host}/w/api.php"
        self.wiki_base = f"https://{self.host}/wiki/"
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s
        self.user_agent = user_agent
        self.use_keepalive = use_keepalive
        self._last_request_ts = 0.0
        self.request_count = 0
        self._canonical_cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._tls_local = threading.local()
        self._ssl_context = ssl.create_default_context()
        self._proxy_host, self._proxy_port = self._detect_https_proxy()

    @staticmethod
    def _detect_https_proxy() -> tuple[str | None, int | None]:
        proxies = urllib.request.getproxies()
        proxy_url = proxies.get("https") or proxies.get("http")
        if not proxy_url:
            return None, None
        parsed = urllib.parse.urlparse(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
        if parsed.hostname and parsed.port:
            return parsed.hostname, int(parsed.port)
        return None, None

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn: http.client.HTTPSConnection | None = getattr(self._tls_local, "conn", None)
        if conn is not None:
            return conn
        if self._proxy_host and self._proxy_port:
            conn = http.client.HTTPSConnection(
                self._proxy_host,
                self._proxy_port,
                timeout=self.timeout_s,
                context=self._ssl_context,
            )
            conn.set_tunnel(self.host, 443)
        else:
            conn = http.client.HTTPSConnection(
                self.host,
                443,
                timeout=self.timeout_s,
                context=self._ssl_context,
            )
        self._tls_local.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn: http.client.HTTPSConnection | None = getattr(self._tls_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls_local.conn = None

    def close(self) -> None:
        self._reset_conn()

    def resolve_canonical_title(self, title: str) -> str:
        """Resolve redirects and Simplified/Traditional Chinese variants via MediaWiki API."""
        with self._lock:
            cached = self._canonical_cache.get(title)
        if cached is not None:
            return cached
        data = self._get(
            {
                "action": "query",
                "titles": title,
                "redirects": "1",
                "converttitles": "1",
            }
        )
        pages = data.get("query", {}).get("pages", [])
        resolved = title
        if pages and pages[0].get("title"):
            resolved = str(pages[0]["title"])
        with self._lock:
            self._canonical_cache[title] = resolved
        return resolved

    def get_incomplete_list_pages(self, titles: list[str]) -> set[str]:
        """Batch-detect pages carrying Dynamic/Incomplete/Expand list templates (50 per API call)."""
        if not titles:
            return set()
        if self.lang == "zh":
            bad_templates = "Template:Dynamic list|Template:Incomplete list|Template:Expand list|Template:动态列表"
        else:
            bad_templates = (
                "Template:Dynamic list|Template:Incomplete list|"
                "Template:Expand list|Template:List of notable"
            )
        flagged: set[str] = set()
        for batch in self._batched(titles, 50):
            data = self._get(
                {
                    "action": "query",
                    "prop": "templates",
                    "titles": "|".join(batch),
                    "tltemplates": bad_templates,
                    "tllimit": "500",
                    "redirects": "1",
                }
            )
            # Map normalized/redirected titles back so caller's input title matches too
            redirect_back: dict[str, str] = {}
            for r in data.get("query", {}).get("redirects", []):
                if r.get("from") and r.get("to"):
                    redirect_back[str(r["to"])] = str(r["from"])
            for page in data.get("query", {}).get("pages", []):
                if page.get("templates"):
                    t = str(page.get("title") or "")
                    if t:
                        flagged.add(t)
                        if t in redirect_back:
                            flagged.add(redirect_back[t])
        return flagged

    def page_url(self, title: str) -> str:
        encoded = urllib.parse.quote(title.replace(" ", "_"), safe=":/()")
        return f"{self.wiki_base}{encoded}"

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        query = {
            "format": "json",
            "formatversion": "2",
            **params,
        }
        path_and_query = f"/w/api.php?{urllib.parse.urlencode(query)}"
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            if self.min_interval_s > 0:
                with self._lock:
                    elapsed = time.monotonic() - self._last_request_ts
                    if elapsed < self.min_interval_s:
                        time.sleep(self.min_interval_s - elapsed)
                    self._last_request_ts = time.monotonic()
            try:
                with self._lock:
                    self.request_count += 1
                if self.use_keepalive:
                    conn = self._get_conn()
                    conn.request("GET", path_and_query, headers=headers)
                    resp = conn.getresponse()
                    raw_bytes = resp.read()
                    status = resp.status
                    if status == 429:
                        retry_after = resp.getheader("Retry-After")
                        self._reset_conn()
                        try:
                            wait_s = float(retry_after) if retry_after else 4.0 * (2 ** attempt)
                        except ValueError:
                            wait_s = 4.0 * (2 ** attempt)
                        time.sleep(min(wait_s, 30.0))
                        last_exc = RuntimeError(f"HTTP 429 Too Many Requests")
                        continue
                    if status >= 400:
                        self._reset_conn()
                        last_exc = RuntimeError(f"HTTP {status} {resp.reason}")
                        time.sleep(min(2.0 * (attempt + 1), 8.0))
                        continue
                    return json.loads(raw_bytes.decode("utf-8"))
                else:
                    url = f"{self.base_url}?{urllib.parse.urlencode(query)}"
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        raw = resp.read().decode("utf-8")
                    return json.loads(raw)
            except (
                http.client.HTTPException,
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
            ) as exc:
                last_exc = exc
                self._reset_conn()
                time.sleep(min(1.5 * (attempt + 1), 8.0))
        raise RuntimeError(f"MediaWiki API failed after {self.max_retries} attempts: {last_exc}") from last_exc

    def get_random_pages(self, *, limit: int = 30, namespace: int = 0) -> list[str]:
        """Zero-bias random Wikipedia page sampling via MediaWiki list=random."""
        collected: list[str] = []
        seen: set[str] = set()
        while len(collected) < limit:
            batch = min(50, limit - len(collected))
            data = self._get(
                {
                    "action": "query",
                    "list": "random",
                    "rnnamespace": str(namespace),
                    "rnfilterredir": "nonredirects",
                    "rnlimit": str(batch),
                }
            )
            items = data.get("query", {}).get("random", [])
            if not items:
                break
            for item in items:
                title = str(item.get("title") or "")
                if title and title not in seen:
                    seen.add(title)
                    collected.append(title)
        return collected[:limit]

    @staticmethod
    def _batched(items: Iterable[str], batch_size: int = 50) -> Iterable[list[str]]:
        buf: list[str] = []
        for item in items:
            buf.append(item)
            if len(buf) >= batch_size:
                yield buf
                buf = []
        if buf:
            yield buf

    def get_entity_categories(
        self,
        titles: list[str],
        *,
        include_hidden: bool = False,
        limit_per_batch: int = 500,
    ) -> dict[str, list[str]]:
        """Return {article_title: [Category:...]} for each input article."""
        results: dict[str, list[str]] = {t: [] for t in titles}
        for batch in self._batched(titles, 50):
            params: dict[str, Any] = {
                "action": "query",
                "prop": "categories",
                "titles": "|".join(batch),
                "cllimit": str(limit_per_batch),
                "redirects": "1",
            }
            if not include_hidden:
                params["clshow"] = "!hidden"
            data = self._get(params)
            for page in data.get("query", {}).get("pages", []):
                title = page.get("title", "")
                cats = [c.get("title", "") for c in page.get("categories", []) if c.get("title")]
                if title:
                    results[title] = cats
        return results

    def get_category_info(self, category_titles: list[str]) -> dict[str, CategoryInfo]:
        """Batch fetch member/subcat/hidden counts (50 categories per API request)."""
        out: dict[str, CategoryInfo] = {}
        normalized = [
            t if ":" in t else f"Category:{t}"
            for t in category_titles
        ]
        for batch in self._batched(normalized, 50):
            data = self._get(
                {
                    "action": "query",
                    "prop": "categoryinfo",
                    "titles": "|".join(batch),
                    "redirects": "1",
                    "converttitles": "1",
                }
            )
            for page in data.get("query", {}).get("pages", []):
                title = page.get("title", "")
                if not title:
                    continue
                if page.get("missing"):
                    out[title] = CategoryInfo(title=title, pages=0, subcats=0, files=0, hidden=False, missing=True)
                    continue
                ci = page.get("categoryinfo", {})
                out[title] = CategoryInfo(
                    title=title,
                    pages=int(ci.get("pages", 0)),
                    subcats=int(ci.get("subcats", 0)),
                    files=int(ci.get("files", 0)),
                    hidden=bool(ci.get("hidden", False)),
                )
        return out

    def get_category_members(
        self,
        category_title: str,
        *,
        cmtype: str = "page",
        namespace: int | None = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List pages or subcategories directly inside a category."""
        cat = category_title if ":" in category_title else f"Category:{category_title}"
        if self.lang != "en":
            cat = self.resolve_canonical_title(cat)
        collected: list[dict[str, Any]] = []
        cmcontinue: str | None = None
        while len(collected) < limit:
            batch_limit = min(500, limit - len(collected))
            params: dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": cmtype,
                "cmlimit": str(batch_limit),
            }
            if namespace is not None:
                params["cmnamespace"] = str(namespace)
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            data = self._get(params)
            members = data.get("query", {}).get("categorymembers", [])
            collected.extend(members)
            cont = data.get("continue", {})
            cmcontinue = cont.get("cmcontinue")
            if not cmcontinue or not members:
                break
        return collected[:limit]

    def get_page_summaries(self, titles: list[str]) -> dict[str, PageSummary]:
        """Batch fetch short description and Wikidata QID (50 pages per call)."""
        out: dict[str, PageSummary] = {}
        for batch in self._batched(titles, 50):
            data = self._get(
                {
                    "action": "query",
                    "prop": "description|pageprops",
                    "ppprop": "wikibase_item",
                    "titles": "|".join(batch),
                    "redirects": "1",
                }
            )
            for page in data.get("query", {}).get("pages", []):
                title = page.get("title", "")
                if not title or page.get("missing"):
                    continue
                qid = page.get("pageprops", {}).get("wikibase_item")
                out[title] = PageSummary(
                    title=title,
                    pageid=page.get("pageid"),
                    url=self.page_url(title),
                    description=page.get("description"),
                    wikidata_qid=qid,
                )
        return out

    def get_page_intro(self, title: str, *, max_chars: int = 600) -> str:
        """Fetch plain-text lead paragraph of an article or category page."""
        data = self._get(
            {
                "action": "query",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "exchars": str(max_chars),
                "titles": title,
                "redirects": "1",
            }
        )
        for page in data.get("query", {}).get("pages", []):
            return str(page.get("extract") or "").strip()
        return ""

    def get_page_links(self, title: str, *, namespace: int = 0, limit: int = 50) -> list[str]:
        """Return outgoing article links (useful for checking Category main article / List of...)."""
        data = self._get(
            {
                "action": "query",
                "prop": "links",
                "titles": title,
                "plnamespace": str(namespace),
                "pllimit": str(min(500, limit)),
            }
        )
        for page in data.get("query", {}).get("pages", []):
            return [lnk["title"] for lnk in page.get("links", []) if lnk.get("title")]
        return []

    def get_backlinks(
        self,
        title: str,
        *,
        namespace: int = 0,
        limit: int = 100,
    ) -> list[str]:
        """Channel 1 for Track B: find articles linking TO a concrete entity."""
        collected: list[str] = []
        blcontinue: str | None = None
        while len(collected) < limit:
            params: dict[str, Any] = {
                "action": "query",
                "list": "backlinks",
                "bltitle": title,
                "blnamespace": str(namespace),
                "blfilterredir": "nonredirects",
                "bllimit": str(min(500, limit - len(collected))),
            }
            if blcontinue:
                params["blcontinue"] = blcontinue
            data = self._get(params)
            items = [x["title"] for x in data.get("query", {}).get("backlinks", []) if x.get("title")]
            collected.extend(items)
            blcontinue = data.get("continue", {}).get("blcontinue")
            if not blcontinue or not items:
                break
        return collected[:limit]

    def search_pages(
        self,
        query: str,
        *,
        namespace: int = 0,
        limit: int = 20,
    ) -> list[str]:
        """CirrusSearch query (supports hastemplate:, intitle:, incategory:)."""
        data = self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srnamespace": str(namespace),
                "srlimit": str(min(50, limit)),
            }
        )
        return [x["title"] for x in data.get("query", {}).get("search", []) if x.get("title")]

    def get_template_transclusions(
        self,
        template_title: str,
        *,
        namespace: int = 0,
        limit: int = 100,
    ) -> list[str]:
        """Channel 2 for Track B: list pages transcluding e.g. Template:Won / Template:Complete list."""
        tpl = template_title if ":" in template_title else f"Template:{template_title}"
        collected: list[str] = []
        eicontinue: str | None = None
        while len(collected) < limit:
            params: dict[str, Any] = {
                "action": "query",
                "list": "embeddedin",
                "eititle": tpl,
                "einamespace": str(namespace),
                "eifilterredir": "nonredirects",
                "eilimit": str(min(500, limit - len(collected))),
            }
            if eicontinue:
                params["eicontinue"] = eicontinue
            data = self._get(params)
            items = [x["title"] for x in data.get("query", {}).get("embeddedin", []) if x.get("title")]
            collected.extend(items)
            eicontinue = data.get("continue", {}).get("eicontinue")
            if not eicontinue or not items:
                break
        return collected[:limit]

    def parse_page_html(self, title: str) -> ParsedPage:
        """Fetch parsed HTML + sections + revid + external links for Track B block extraction."""
        target = self.resolve_canonical_title(title) if self.lang != "en" else title
        data = self._get(
            {
                "action": "parse",
                "page": target,
                "prop": "text|sections|revid|externallinks",
                "redirects": "1",
                "disableeditsection": "1",
            }
        )
        if "error" in data:
            raise ValueError(f"Failed to parse page {title!r}: {data['error']}")
        parsed = data["parse"]
        canonical_title = parsed.get("title", title)
        html = parsed.get("text", "")
        if isinstance(html, dict):
            html = html.get("*", "")
        return ParsedPage(
            title=canonical_title,
            pageid=parsed.get("pageid"),
            revid=parsed.get("revid"),
            url=self.page_url(canonical_title),
            html=str(html),
            sections=parsed.get("sections", []),
            externallinks=parsed.get("externallinks", []),
        )
