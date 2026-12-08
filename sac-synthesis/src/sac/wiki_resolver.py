"""Two-stage Wikipedia entity resolver for unlinked SetNode members.

Adapted from deepsearch-main's WikiEntityResolver and upgraded with:
1. Stage 1 (Fast Batch Exact/Redirect Lookup): resolves up to 50 names per single
   MediaWiki API call via `titles=...|...&redirects=1&converttitles=1`, filtering
   out missing and disambiguation pages.
2. Stage 2 (Contextual CirrusSearch + Margin Gate): for remaining misses, runs
   context-aware `list=search` queries using (label, source_title, row_quote) and
   accepts only high-confidence, unambiguous matches (score >= 4.0 and margin >= 0.75,
   or single candidate with score >= 2.5).
3. Built on top of MediaWikiClient (Keep-Alive proxy tunnel + 429 Retry-After backoff).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .wiki_api import MediaWikiClient


_NON_WORD_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_ONLY_RE = re.compile(
    r"^(?:https?://|www\.|[a-z0-9\-]+\.(?:com|org|net|gov|edu|io|al|am|uk|de|fr|cn|jp|ca|au)(?:/.*)?$)",
    re.IGNORECASE,
)
_SENTENCE_NOISE_RE = re.compile(
    r"^(?:there\s+is\s+no\b|no\s+data\b|unknown\b|n/?a\b|none\b|total\b|空缺$)",
    re.IGNORECASE,
)
_QUOTE_WRAP_RE = re.compile(r'^["\'“”‘’«»]+|["\'“”‘’«»]+$')
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:CJSC|OJSC|JSC|LLC|Ltd\.?|Inc\.?|Corp\.?|PLC|S\.A\.|GmbH|AG)\b\.?",
    re.IGNORECASE,
)


def normalize_label(text: str | None) -> str:
    return re.sub(r"\s+", " ", _NON_WORD_RE.sub(" ", (text or "")).lower()).strip()


def clean_query_label(raw: str) -> str:
    """Clean quotes and noisy legal suffixes while keeping core entity name intact."""
    text = _QUOTE_WRAP_RE.sub("", (raw or "").strip()).strip()
    text = re.sub(r"\[\d+\]|\[[a-z]\]", "", text).strip()
    return re.sub(r"\s+", " ", text)


def is_resolvable_entity_name(name: str) -> bool:
    cleaned = clean_query_label(name)
    if len(cleaned) <= 1 or len(cleaned) > 120:
        return False
    if _URL_ONLY_RE.match(cleaned):
        return False
    if _SENTENCE_NOISE_RE.match(cleaned):
        return False
    # Skip full prose sentences accidentally extracted from note rows
    if len(cleaned.split()) > 14 and cleaned.endswith("."):
        return False
    return True


def is_wiki_article_url(url: str | None, *, lang: str = "en") -> bool:
    if not url:
        return False
    prefix = f"https://{lang}.wikipedia.org/wiki/"
    return url.startswith(prefix) and "redlink=1" not in url


@dataclass(slots=True)
class WikiEntityCandidate:
    title: str
    url: str
    canonical_id: str
    snippet: str | None = None
    qid: str | None = None
    score: float = 0.0
    resolution_stage: str = "stage2_search"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResolutionStats:
    total_members: int = 0
    already_linked: int = 0
    skipped_unresolvable: int = 0
    resolved_stage1_exact: int = 0
    resolved_stage2_search: int = 0
    unresolved: int = 0
    examples_resolved: list[dict[str, str]] = field(default_factory=list)
    examples_unresolved: list[str] = field(default_factory=list)

    @property
    def total_linked_after(self) -> int:
        return self.already_linked + self.resolved_stage1_exact + self.resolved_stage2_search

    @property
    def coverage_before(self) -> float:
        return self.already_linked / max(1, self.total_members)

    @property
    def coverage_after(self) -> float:
        return self.total_linked_after / max(1, self.total_members)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_linked_after"] = self.total_linked_after
        data["coverage_before"] = round(self.coverage_before, 4)
        data["coverage_after"] = round(self.coverage_after, 4)
        return data


class TwoStageWikiEntityResolver:
    """Resolve unlinked entity names to canonical Wikipedia articles & Wikidata QIDs."""

    def __init__(
        self,
        wiki: MediaWikiClient,
        *,
        search_limit: int = 5,
    ) -> None:
        self.wiki = wiki
        self.search_limit = search_limit
        self._exact_cache: dict[str, WikiEntityCandidate | None] = {}
        self._search_cache: dict[tuple[str, str, str], WikiEntityCandidate | None] = {}

    @staticmethod
    def _strip_html(text: str | None) -> str | None:
        if not text:
            return text
        return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", text)).strip()

    @staticmethod
    def score_candidate(
        title: str | None,
        snippet: str | None,
        *,
        query: str,
        rank: int,
    ) -> float:
        """Proven heuristic scoring from deepsearch-main's WikiEntityResolver."""
        normalized_title = normalize_label(title)
        normalized_query = normalize_label(query)
        score = 0.0
        if normalized_title and normalized_title == normalized_query:
            score += 5.0
        elif normalized_title and normalized_query:
            title_tokens = set(normalized_title.split())
            query_tokens = set(normalized_query.split())
            overlap = len(title_tokens & query_tokens)
            if overlap:
                score += 1.0 + 0.5 * overlap
            if normalized_title in normalized_query or normalized_query in normalized_title:
                score += 1.0

        snippet_text = normalize_label(TwoStageWikiEntityResolver._strip_html(snippet))
        if snippet_text and normalized_query:
            query_tokens = set(normalized_query.split())
            snippet_tokens = set(snippet_text.split())
            score += min(1.5, 0.2 * len(query_tokens & snippet_tokens))
        score -= 0.15 * max(0, rank - 1)
        return score

    # ------------------------------------------------------------------
    # Stage 1: Fast Batch Exact Title + Redirect + Variant Resolution
    # ------------------------------------------------------------------
    def batch_resolve_exact(self, labels: list[str]) -> dict[str, WikiEntityCandidate | None]:
        """Resolve up to 50 entity names per API call; rejects missing & disambiguation pages."""
        results: dict[str, WikiEntityCandidate | None] = {}
        to_query: list[str] = []
        raw_to_query_variants: dict[str, list[str]] = {}

        for raw in labels:
            if raw in self._exact_cache:
                results[raw] = self._exact_cache[raw]
                continue
            cleaned = clean_query_label(raw)
            stripped_legal = re.sub(r"\s+", " ", _LEGAL_SUFFIX_RE.sub("", cleaned)).strip(" ,-\"'")
            variants = [v for v in dict.fromkeys([cleaned, stripped_legal]) if v]
            raw_to_query_variants[raw] = variants
            for v in variants:
                if v not in self._exact_cache and v not in to_query:
                    to_query.append(v)

        resolved_by_variant: dict[str, WikiEntityCandidate | None] = {}
        for i in range(0, len(to_query), 50):
            batch = to_query[i : i + 50]
            try:
                data = self.wiki._get(
                    {
                        "action": "query",
                        "titles": "|".join(batch),
                        "redirects": "1",
                        "converttitles": "1",
                        "prop": "info|pageprops",
                        "inprop": "url",
                        "ppprop": "wikibase_item|disambiguation",
                    }
                )
            except Exception:
                continue

            query_block = data.get("query", {})
            # Build normalization + redirect chain map: original -> final canonical title
            norm_map = {str(x["from"]): str(x["to"]) for x in query_block.get("normalized", []) if x.get("from") and x.get("to")}
            conv_map = {str(x["from"]): str(x["to"]) for x in query_block.get("converted", []) if x.get("from") and x.get("to")}
            redir_map = {str(x["from"]): str(x["to"]) for x in query_block.get("redirects", []) if x.get("from") and x.get("to")}

            pages_by_title: dict[str, dict[str, Any]] = {}
            for page in query_block.get("pages", []):
                t = str(page.get("title") or "")
                if t:
                    pages_by_title[t] = page

            for variant in batch:
                cur = variant
                cur = norm_map.get(cur, cur)
                cur = conv_map.get(cur, cur)
                # Follow redirect chain safely (max 5 hops)
                for _ in range(5):
                    nxt = redir_map.get(cur)
                    if not nxt or nxt == cur:
                        break
                    cur = nxt
                page = pages_by_title.get(cur)
                if not page or page.get("missing") or int(page.get("ns", 0)) != 0:
                    resolved_by_variant[variant] = None
                    continue
                pageprops = page.get("pageprops") or {}
                if "disambiguation" in pageprops:
                    # Do NOT accept disambiguation page in Stage 1; let Stage 2 disambiguate with context!
                    resolved_by_variant[variant] = None
                    continue
                title = str(page.get("title") or cur)
                fullurl = str(page.get("fullurl") or self.wiki.page_url(title))
                qid = pageprops.get("wikibase_item")
                cand = WikiEntityCandidate(
                    title=title,
                    url=fullurl,
                    canonical_id=f"wikidata:{qid}" if qid else f"wikipedia:{title}",
                    qid=str(qid) if qid else None,
                    score=6.0,
                    resolution_stage="stage1_exact",
                )
                resolved_by_variant[variant] = cand
                self._exact_cache[variant] = cand

        for raw, variants in raw_to_query_variants.items():
            matched: WikiEntityCandidate | None = None
            for v in variants:
                cand = resolved_by_variant.get(v) or self._exact_cache.get(v)
                if cand is not None:
                    matched = cand
                    break
            self._exact_cache[raw] = matched
            results[raw] = matched

        return results

    # ------------------------------------------------------------------
    # Stage 2: Contextual Search + Conservative Margin Gate
    # ------------------------------------------------------------------
    def _build_queries(
        self,
        label: str,
        *,
        entity_type: str | None = None,
        source_title: str | None = None,
        context: str | None = None,
    ) -> list[str]:
        cleaned = clean_query_label(label)
        stripped_legal = re.sub(r"\s+", " ", _LEGAL_SUFFIX_RE.sub("", cleaned)).strip(" ,-\"'")
        core = stripped_legal or cleaned
        queries = [core]
        if entity_type:
            queries.append(f"{core} {entity_type.strip()}")
        if source_title:
            # Strip boilerplate "List of ..." from source_title to make a cleaner disambiguation hint
            src_hint = re.sub(r"^(?:Lists?\s+of|Comparison\s+of)\s+", "", source_title.strip(), flags=re.IGNORECASE)
            if src_hint and src_hint.lower() != core.lower():
                queries.append(f"{core} {src_hint}")
        if context:
            hint_words = [w for w in context.replace("|", " ").split() if w.lower() != core.lower()][:6]
            if hint_words:
                queries.append(f"{core} {' '.join(hint_words)}")

        deduped: list[str] = []
        seen: set[str] = set()
        for q in queries:
            norm = re.sub(r"\s+", " ", q).strip()
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                deduped.append(norm)
        return deduped[:3]

    def _search_one_query(self, query: str, *, anchor_label: str) -> list[WikiEntityCandidate]:
        """Single-request search + url + QID + disambiguation check via generator=search."""
        try:
            payload = self.wiki._get(
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrnamespace": "0",
                    "gsrlimit": str(max(1, min(self.search_limit, 10))),
                    "prop": "info|pageprops|description",
                    "inprop": "url",
                    "ppprop": "wikibase_item|disambiguation",
                }
            )
        except Exception:
            return []
        pages = payload.get("query", {}).get("pages") or []
        if not pages:
            return []

        # Preserve search rank using the `index` field returned by generator=search
        pages_sorted = sorted(pages, key=lambda p: int(p.get("index", 999)))
        candidates: list[WikiEntityCandidate] = []
        for rank, page in enumerate(pages_sorted, start=1):
            pageprops = page.get("pageprops") or {}
            if "disambiguation" in pageprops:
                continue
            title = str(page.get("title") or "")
            if not title:
                continue
            fullurl = str(page.get("fullurl") or self.wiki.page_url(title))
            qid = pageprops.get("wikibase_item")
            desc = str(page.get("description") or "") or None
            score = self.score_candidate(title, desc, query=anchor_label, rank=rank)
            candidates.append(
                WikiEntityCandidate(
                    title=title,
                    url=fullurl,
                    canonical_id=f"wikidata:{qid}" if qid else f"wikipedia:{title}",
                    snippet=desc,
                    qid=str(qid) if qid else None,
                    score=score,
                    resolution_stage="stage2_search",
                )
            )
        return candidates

    @staticmethod
    def _pick_winner(ranked: list[WikiEntityCandidate]) -> WikiEntityCandidate | None:
        if len(ranked) == 1 and ranked[0].score >= 2.5:
            return ranked[0]
        if ranked:
            top = ranked[0]
            runner_up = ranked[1] if len(ranked) > 1 else None
            if top.score >= 4.0 and (runner_up is None or top.score - runner_up.score >= 0.75):
                return top
        return None

    def resolve_by_search(
        self,
        label: str,
        *,
        entity_type: str | None = None,
        source_title: str | None = None,
        context: str | None = None,
    ) -> WikiEntityCandidate | None:
        cleaned = clean_query_label(label)
        if not cleaned:
            return None
        cache_key = (cleaned.lower(), (source_title or "").lower(), (entity_type or "").lower())
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]

        queries = self._build_queries(
            cleaned,
            entity_type=entity_type,
            source_title=source_title,
            context=context,
        )
        anchor = re.sub(r"\s+", " ", _LEGAL_SUFFIX_RE.sub("", cleaned)).strip(" ,-\"'") or cleaned
        by_url: dict[str, WikiEntityCandidate] = {}
        chosen: WikiEntityCandidate | None = None
        for q in queries[:2]:
            for cand in self._search_one_query(q, anchor_label=anchor):
                prev = by_url.get(cand.url)
                if prev is None or cand.score > prev.score:
                    by_url[cand.url] = cand
            ranked = sorted(by_url.values(), key=lambda c: c.score, reverse=True)
            chosen = self._pick_winner(ranked)
            if chosen is not None:
                break

        self._search_cache[cache_key] = chosen
        return chosen

    # ------------------------------------------------------------------
    # End-to-End Member Resolution on a SetNode dict (or SetNode object)
    # ------------------------------------------------------------------
    def resolve_set_dict_members(
        self,
        set_dict: dict[str, Any],
        *,
        run_search_fallback: bool = True,
        max_search_fallbacks: int = 25,
    ) -> ResolutionStats:
        """In-place resolve unlinked members of a SetNode dict, preserving external URLs."""
        stats = ResolutionStats()
        members = set_dict.get("members") or []
        stats.total_members = len(members)
        source_title = str(
            (set_dict.get("metadata") or {}).get("page_title")
            or set_dict.get("name")
            or ""
        )

        need_stage1: list[dict[str, Any]] = []
        for m in members:
            url = m.get("url")
            if is_wiki_article_url(url, lang=self.wiki.lang):
                stats.already_linked += 1
                continue
            name = str(m.get("name") or "")
            if not is_resolvable_entity_name(name):
                stats.skipped_unresolvable += 1
                continue
            need_stage1.append(m)

        if not need_stage1:
            return stats

        exact_map = self.batch_resolve_exact([str(m.get("name") or "") for m in need_stage1])
        need_stage2: list[dict[str, Any]] = []

        for m in need_stage1:
            name = str(m.get("name") or "")
            cand = exact_map.get(name)
            if cand is not None:
                self._apply_candidate(m, cand)
                stats.resolved_stage1_exact += 1
                if len(stats.examples_resolved) < 10:
                    stats.examples_resolved.append(
                        {"raw": name, "resolved_title": cand.title, "stage": cand.resolution_stage, "qid": cand.qid or ""}
                    )
            else:
                need_stage2.append(m)

        search_budget = max_search_fallbacks if run_search_fallback else 0
        for m in need_stage2:
            name = str(m.get("name") or "")
            if search_budget <= 0:
                stats.unresolved += 1
                if len(stats.examples_unresolved) < 10:
                    stats.examples_unresolved.append(name)
                continue
            search_budget -= 1
            row_quote = str((m.get("metadata") or {}).get("row_quote") or "")
            cand = self.resolve_by_search(
                name,
                source_title=source_title,
                context=row_quote,
            )
            if cand is not None:
                self._apply_candidate(m, cand)
                stats.resolved_stage2_search += 1
                if len(stats.examples_resolved) < 10:
                    stats.examples_resolved.append(
                        {"raw": name, "resolved_title": cand.title, "stage": cand.resolution_stage, "qid": cand.qid or ""}
                    )
            else:
                stats.unresolved += 1
                if len(stats.examples_unresolved) < 10:
                    stats.examples_unresolved.append(name)

        return stats

    @staticmethod
    def _apply_candidate(member_dict: dict[str, Any], cand: WikiEntityCandidate) -> None:
        meta = member_dict.setdefault("metadata", {})
        old_url = member_dict.get("url")
        if old_url and old_url != cand.url and "wikipedia.org/wiki/" not in old_url:
            meta["external_url"] = old_url
        member_dict["url"] = cand.url
        meta["resolved_wiki_title"] = cand.title
        meta["canonical_id"] = cand.canonical_id
        if cand.qid:
            meta["wikidata_qid"] = cand.qid
        meta["resolution_stage"] = cand.resolution_stage
