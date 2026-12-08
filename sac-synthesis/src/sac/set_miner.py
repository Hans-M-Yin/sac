"""Dual-track SetNode miner:
- Track B (Primary): Article-embedded semantic sets via zero-memory Wikipedia discovery
  (Template transclusions, Meta-Categories, Entity Backlinks) + rich HTML block parsing
  + optional LLM semantic boundary extraction + deterministic verbatim grounding.
- Track A (Secondary): True-leaf Wikipedia Category discovery + homogeneity & closure check.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .html_blocks import ExtractedBlock, RichCell, extract_wiki_blocks
from .schemas import AssetRef, SetMember, SetNode, stable_hash
from .wiki_api import CategoryInfo, MediaWikiClient, PageSummary


# --- Blacklists & title heuristics ---

CATEGORY_BLACKLIST_RE = re.compile(
    r"(?:"
    r"articles\s+with|articles\s+needing|articles\s+containing|all\s+articles|"
    r"pages\s+using|pages\s+with|cs1\s+|webarchive|short\s+description|"
    r"wikidata|commons\s+category|stubs?\b|redirects?\b|disambiguation|"
    r"templates?\b|navbox|wikiproject|wikipedia\s+|user\s+|"
    r"\bliving\s+people\b|\b\d{4}\s+births\b|\b\d{4}\s+deaths\b|"
    r"\bpeople\s+from\b|\b\d{1,2}(?:st|nd|rd|th)-century\b|\b\d{4}s\s+(?:in|establishments|disestablishments)\b|"
    r"\blists\s+of\b|\btimelines\s+of\b|\bhistory\s+of\b|\bculture\s+of\b|"
    r"\bsuicides?\b|\blgbtq?\b|\bgay\b|\blesbian\b|\bbisexual\b|\btransgender\b|"
    r"\bconvicted\b|\bcriminals?\b|\bmurdered\b|\bassassinated\b|\bexecuted\b|"
    r"\bpardons?\b|\bexpatriates\b|\bemigrants\b|\bimmigrants\b|\bdeaths\s+from\b|"
    r"含有|使用|带有|小作品|消歧义|重定向|模板|在世人物|年出生|年逝世|维护|分类"
    r")",
    re.IGNORECASE,
)

NON_ENTITY_MEMBER_RE = re.compile(
    r"^(?:list\s+of|lists\s+of|timeline\s+of|history\s+of|index\s+of|outline\s+of|glossary\s+of|comparison\s+of|.+列表$)",
    re.IGNORECASE,
)

# Award category / meta-column headers that should NOT be picked as the entity column
META_COLUMN_HEADER_RE = re.compile(
    r"^(?:category|categories|award|awards|prize|result|outcome|status|year|years|date|rank|no\.?|#|ref\.?|refs?\.?|notes?|citation|source|website|websites|url|link|links|homepage|web|奖项|类别|结果|年份|备注|网站|官网)$",
    re.IGNORECASE,
)

URL_LIKE_CELL_RE = re.compile(
    r"^(?:https?://|www\.|[a-z0-9\-]+\.(?:com|org|net|gov|edu|io|al|am|uk|de|fr|cn|jp|ca|au)(?:/.*)?$)",
    re.IGNORECASE,
)

# Grouping/location columns penalized when a primary entity column exists
GROUPING_COLUMN_HEADER_RE = re.compile(
    r"^(?:country|countries|province|provinces|state|states|region|regions|location|locations|district|county|municipality|city|continent|type|kind|国家|省份|地区|位置)$",
    re.IGNORECASE,
)

# Primary entity column headers boosted in _guess_entity_column
PRIMARY_ENTITY_HEADER_RE = re.compile(
    r"(?:name|title|park|site|sanctuary|reserve|spacecraft|mission|satellite|film|movie|program|show|series|candidate|ceremony|organization|institution|bridge|facility|software|project|laureate|recipient|winner|名称|片名|作品|项目|公园)",
    re.IGNORECASE,
)

# Non-entity award category labels (e.g., "Best Actor", "Outstanding Music")
AWARD_CATEGORY_LABEL_RE = re.compile(
    r"^(?:best\s+|outstanding\s+|most\s+popular\s+|favorite\s+|最佳|年度最佳)",
    re.IGNORECASE,
)

# Umbrella / topic category names (e.g., "AI industry in Canada", "X family")
TOPIC_CATEGORY_RE = re.compile(
    r"(?:\bindustry\s+in\b|\bfamily$|\beconomy\s+of\b|\bpolitics\s+of\b|\bsociety\s+of\b|\bsport\s+in\b)",
    re.IGNORECASE,
)

# Inherently open-ended / non-self-contained "List of <unbounded class>" pages
OPEN_ENDED_LIST_TITLE_RE = re.compile(
    r"^list\s+of\s+(?:"
    r"(?:biologists|physicists|chemists|mathematicians|computer\s+scientists|programmers|cryptographers|"
    r"scientists|engineers|inventors|philosophers|writers|authors|actors|actresses|musicians|singers|"
    r"artists|painters|architects|politicians|economists|historians|psychologists|entrepreneurs)\b|"
    r".*\bpeople\b|"
    r".*\bprojects\b|"
    r"free\s+and\s+open-source\s+software|"
    r"open-source\s+software|"
    r".*programming\s+languages\b|"
    r".*software\s+packages\b|"
    r"lists\s+of\b"
    r")",
    re.IGNORECASE,
)

# Broad region phrase pattern for natural renaming: "National parks in Africa" + section "Kenya" -> "National parks in Kenya"
_BROAD_REGION_SUFFIX_RE = re.compile(
    r"^(?P<head>.+?)\s+(?:in|of)\s+(?:Africa|Asia|Europe|North America|South America|Oceania|the Americas|the world)$",
    re.IGNORECASE,
)


def make_natural_set_name(
    page_title: str,
    *,
    section: str = "",
    row_filter: str = "all",
) -> str:
    """Turn raw Wikipedia page/section titles into clean, natural-language set names."""
    base = page_title.strip()
    if ":" in base and base.lower().startswith("category:"):
        return base.split(":", 1)[1].strip()

    # Strip boilerplate Wikipedia list prefixes
    base = re.sub(r"^(?:Lists?\s+of|Comparison\s+of|Index\s+of)\s+", "", base, flags=re.IGNORECASE).strip()
    if base and base[0].islower():
        base = base[0].upper() + base[1:]

    sec = section.strip()
    if not sec or sec.lower() in {"lead", "list", "table", "overview", "summary"}:
        name = base
    else:
        # Rewrite "National parks in Africa" + section "Kenya" -> "National parks in Kenya"
        m_region = _BROAD_REGION_SUFFIX_RE.match(base)
        if m_region and len(sec.split()) <= 4 and sec.lower() not in base.lower():
            name = f"{m_region.group('head')} in {sec}"
        # Skip section when already redundant with base title (e.g., "National Parks" in "National parks of Argentina")
        elif sec.lower() in base.lower() or base.lower() in sec.lower():
            name = base
        else:
            # Natural join depending on language
            if re.search(r"[\u4e00-\u9fff]", base):
                name = f"{base}（{sec}）"
            else:
                name = f"{base}: {sec}"

    if row_filter == "highlighted_only":
        return f"{name} (winners)" if not re.search(r"[\u4e00-\u9fff]", name) else f"{name}获奖项"
    if row_filter == "bold_only":
        return f"{name} (highlighted entries)" if not re.search(r"[\u4e00-\u9fff]", name) else f"{name}加粗项"
    return name


def normalize_title_stem(title: str) -> str:
    """Group repetitive Wikipedia list templates (e.g. 'List of radio stations in <State>')."""
    t = title.strip().lower()
    m = re.match(r"^(list\s+of\s+.+?\s+(?:in|of|by))\s+.+$", t)
    if m:
        return m.group(1)
    m2 = re.match(r"^(\d+(?:st|nd|rd|th)|第[0-9一二三四五六七八九十百]+届)\s*(.+)$", t)
    if m2:
        return m2.group(2)
    return t

TRACK_B_TITLE_HINT_RE = re.compile(
    r"(?:"
    r"^list\s+of\s+|^comparison\s+of\s+|^index\s+of\s+|"
    r"^\d{4}(?:[–-]\d{2,4})?\s+in\s+|"
    r"\b\d{1,3}(?:st|nd|rd|th)\s+.{2,50}?(?:awards?|festival|prize|championship|games|biennale|academy|golden|oscar|emmy|grammy|bafta|tony|cannes|venice|berlin)|"
    r"\bawards?\s+\d{4}\b|\b\d{4}\s+.{0,40}?(?:awards?|championship|olympics|cup|tournament|conference|elections?)\b|"
    r"^第[0-9一二三四五六七八九十百]+届|列表$|奖$|大赛$|锦标赛$|奥运会$"
    r")",
    re.IGNORECASE,
)

# --- Optional zero-dependency OpenAI-compatible LLM client for Stage B3/A3 ---


class SimpleOpenAIClient:
    """Minimal stdlib OpenAI-compatible chat client for optional LLM set proposal."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)


# --- Track A: True-Leaf Wikipedia Category Miner ---


@dataclass(slots=True)
class TrackACandidate:
    set_node: SetNode
    category_info: CategoryInfo
    discovery_source: str
    list_like_ratio: float
    qid_coverage: float
    closure_hints: list[str] = field(default_factory=list)
    sample_descriptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": "A_wiki_category",
            "discovery_source": self.discovery_source,
            "pages": self.category_info.pages,
            "subcats": self.category_info.subcats,
            "list_like_ratio": round(self.list_like_ratio, 3),
            "qid_coverage": round(self.qid_coverage, 3),
            "closure_hints": self.closure_hints,
            "sample_descriptions": self.sample_descriptions,
            "set_node": self.set_node.to_dict(),
        }


class TrackACategoryMiner:
    """Zero-LLM deterministic leaf-category miner with homogeneity & closure hints."""

    def __init__(
        self,
        wiki: MediaWikiClient,
        *,
        min_members: int = 12,
        max_members: int = 60,
        max_subcats: int = 0,
        max_list_like_ratio: float = 0.2,
        exclude_topic_categories: bool = True,
    ) -> None:
        self.wiki = wiki
        self.min_members = min_members
        self.max_members = max_members
        self.max_subcats = max_subcats
        self.max_list_like_ratio = max_list_like_ratio
        self.exclude_topic_categories = exclude_topic_categories

    @staticmethod
    def is_blacklisted_category(cat_title: str) -> bool:
        clean = cat_title.split(":", 1)[-1]
        return bool(CATEGORY_BLACKLIST_RE.search(clean) or TOPIC_CATEGORY_RE.search(clean))

    def discover_from_entities(self, entity_titles: list[str]) -> list[tuple[str, str]]:
        """Return [(category_title, source_tag)] by walking upward from concrete entities."""
        cat_map = self.wiki.get_entity_categories(entity_titles, include_hidden=False)
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for ent, cats in cat_map.items():
            for cat in cats:
                if cat in seen or self.is_blacklisted_category(cat):
                    continue
                seen.add(cat)
                out.append((cat, f"entity_upward:{ent}"))
        return out

    def discover_from_root_categories(
        self,
        root_categories: list[str],
        *,
        max_depth: int = 2,
        max_subcats_per_node: int = 25,
        max_candidates: int = 120,
    ) -> list[tuple[str, str]]:
        """BFS downward through subcategories to collect candidate leaf categories."""
        queue: deque[tuple[str, int, str]] = deque()
        visited: set[str] = set()
        candidates: list[tuple[str, str]] = []

        for root in root_categories:
            norm = root if ":" in root else f"Category:{root}"
            queue.append((norm, 0, f"root_bfs:{norm}"))
            visited.add(norm)

        while queue and len(candidates) < max_candidates:
            cat, depth, src = queue.popleft()
            if depth > 0 and not self.is_blacklisted_category(cat):
                candidates.append((cat, src))
            if depth >= max_depth:
                continue
            subcats = self.wiki.get_category_members(
                cat,
                cmtype="subcat",
                namespace=14,
                limit=max_subcats_per_node,
            )
            for sc in subcats:
                sc_title = sc.get("title", "")
                if not sc_title or sc_title in visited or self.is_blacklisted_category(sc_title):
                    continue
                visited.add(sc_title)
                queue.append((sc_title, depth + 1, src))
        return candidates

    def filter_and_build(
        self,
        raw_candidates: list[tuple[str, str]],
        *,
        limit: int = 20,
        max_per_source: int = 2,
        max_workers: int = 6,
    ) -> list[TrackACandidate]:
        """Batch-filter categories with round-robin source diversity & parallel member fetches."""
        if not raw_candidates:
            return []

        # Group by discovery source and round-robin interleave so no single seed dominates
        by_source: dict[str, list[str]] = defaultdict(list)
        seen_cats: set[str] = set()
        source_by_cat: dict[str, str] = {}
        for cat, src in raw_candidates:
            norm = cat if ":" in cat else f"Category:{cat}"
            if norm in seen_cats or self.is_blacklisted_category(norm):
                continue
            seen_cats.add(norm)
            source_by_cat[norm] = src
            by_source[src].append(norm)

        ordered_cats: list[str] = []
        source_queues = [deque(v) for v in by_source.values()]
        while source_queues:
            next_queues: list[deque[str]] = []
            for q in source_queues:
                if q:
                    ordered_cats.append(q.popleft())
                if q:
                    next_queues.append(q)
            source_queues = next_queues

        info_map = self.wiki.get_category_info(ordered_cats)
        passing_infos: list[CategoryInfo] = []
        per_source_counts: dict[str, int] = defaultdict(int)
        for cat in ordered_cats:
            ci = info_map.get(cat)
            if ci is None or ci.missing or ci.hidden:
                continue
            if not (self.min_members <= ci.pages <= self.max_members):
                continue
            if ci.subcats > self.max_subcats:
                continue
            src = source_by_cat.get(cat, "")
            if per_source_counts[src] >= max_per_source * 2:
                continue
            per_source_counts[src] += 1
            passing_infos.append(ci)
            if len(passing_infos) >= limit * 2:
                break

        def _build_one(ci: CategoryInfo) -> TrackACandidate | None:
            raw_members = self.wiki.get_category_members(
                ci.title,
                cmtype="page",
                namespace=0,
                limit=self.max_members + 10,
            )
            clean_name = ci.title.split(":", 1)[-1].strip()
            raw_titles = [m["title"] for m in raw_members if m.get("title")]

            # Strip eponymous main article (e.g., "VinFuture Prize" inside "Category:VinFuture Prize")
            has_eponymous_page = any(t.strip().lower() == clean_name.lower() for t in raw_titles)
            titles = [t for t in raw_titles if t.strip().lower() != clean_name.lower()]

            # Reject topic/umbrella categories that contain an eponymous article and lack a plural entity-set noun
            if self.exclude_topic_categories and has_eponymous_page:
                if not re.search(
                    r"(?:s\b|people\b|laureates\b|alumni\b|faculty\b|staff\b|members\b|spacecraft\b|aircraft\b|facilities\b)",
                    clean_name,
                    re.IGNORECASE,
                ):
                    return None

            if not (self.min_members <= len(titles) <= self.max_members):
                return None

            list_like = sum(1 for t in titles if NON_ENTITY_MEMBER_RE.search(t))
            list_ratio = list_like / max(1, len(titles))
            if list_ratio > self.max_list_like_ratio:
                return None

            summaries = self.wiki.get_page_summaries(titles)
            qid_hits = sum(1 for t in titles if summaries.get(t) and summaries[t].wikidata_qid)
            qid_cov = qid_hits / max(1, len(titles))

            cat_links = self.wiki.get_page_links(ci.title, namespace=0, limit=15)
            closure_hints = [
                lnk for lnk in cat_links
                if NON_ENTITY_MEMBER_RE.search(lnk) or lnk.lower() in ci.title.lower()
            ][:5]
            if has_eponymous_page and clean_name not in closure_hints:
                closure_hints.insert(0, clean_name)

            members: list[SetMember] = []
            sample_descs: list[str] = []
            for t in titles:
                s: PageSummary | None = summaries.get(t)
                desc = s.description if s else None
                if desc and len(sample_descs) < 8:
                    sample_descs.append(f"{t}: {desc}")
                members.append(
                    SetMember.create(
                        t,
                        url=s.url if s else self.wiki.page_url(t),
                        metadata={
                            "pageid": s.pageid if s else None,
                            "wikidata_qid": s.wikidata_qid if s else None,
                            "description": desc,
                        },
                    )
                )

            natural_name = make_natural_set_name(ci.title)
            set_node = SetNode.create(
                natural_name,
                source_type="wiki_category",
                source_url=self.wiki.page_url(ci.title),
                definition=f"Members of '{natural_name}' (seeded from Wikipedia {ci.title}, subcats={ci.subcats}; verify closure before extremum/exclusivity use).",
                include_subcategories=False,
                members=members,
                metadata={
                    "lang": self.wiki.lang,
                    "wiki_category_title": ci.title,
                    "clean_name": clean_name,
                    "subcats": ci.subcats,
                    "closure_hints": closure_hints,
                    "discovery_source": source_by_cat.get(ci.title, ""),
                },
            )
            return TrackACandidate(
                set_node=set_node,
                category_info=ci,
                discovery_source=source_by_cat.get(ci.title, ""),
                list_like_ratio=list_ratio,
                qid_coverage=qid_cov,
                closure_hints=closure_hints,
                sample_descriptions=sample_descs,
            )

        built_by_cat: dict[str, TrackACandidate] = {}
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            fut_map = {pool.submit(_build_one, ci): ci.title for ci in passing_infos}
            for fut in as_completed(fut_map):
                cat_title = fut_map[fut]
                try:
                    cand = fut.result()
                    if cand is not None:
                        built_by_cat[cat_title] = cand
                except Exception:
                    continue

        results: list[TrackACandidate] = []
        final_per_source: dict[str, int] = defaultdict(int)
        for ci in passing_infos:
            cand = built_by_cat.get(ci.title)
            if cand is None:
                continue
            if final_per_source[cand.discovery_source] >= max_per_source:
                continue
            final_per_source[cand.discovery_source] += 1
            results.append(cand)
            if len(results) >= limit:
                break
        return results


# --- Track B: Article-Embedded Semantic Set Miner ---


@dataclass(slots=True)
class GroundingReport:
    total_extracted: int
    grounded_count: int
    ungrounded_names: list[str] = field(default_factory=list)

    @property
    def grounding_rate(self) -> float:
        return self.grounded_count / max(1, self.total_extracted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_extracted": self.total_extracted,
            "grounded_count": self.grounded_count,
            "grounding_rate": round(self.grounding_rate, 3),
            "ungrounded_names": self.ungrounded_names,
        }


@dataclass(slots=True)
class TrackBCandidate:
    page_title: str
    page_url: str
    revid: int | None
    discovery_channel: str
    qualifying_blocks: list[ExtractedBlock]
    extracted_sets: list[SetNode] = field(default_factory=list)
    grounding_reports: list[GroundingReport] = field(default_factory=list)
    external_link_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": "B_wiki_article_set",
            "page_title": self.page_title,
            "page_url": self.page_url,
            "revid": self.revid,
            "discovery_channel": self.discovery_channel,
            "external_link_count": self.external_link_count,
            "qualifying_block_previews": [
                {
                    "block_id": b.block_id,
                    "block_type": b.block_type,
                    "section": b.section,
                    "headers": b.headers,
                    "row_count": b.row_count,
                    "link_density": round(b.link_density, 3),
                    "highlight_row_count": b.highlight_row_count,
                    "bold_row_count": b.bold_row_count,
                    "preview": b.to_preview_text(head=4, tail=2),
                }
                for b in self.qualifying_blocks
            ],
            "extracted_sets": [s.to_dict() for s in self.extracted_sets],
            "grounding_reports": [g.to_dict() for g in self.grounding_reports],
        }


def verify_member_grounding(block: ExtractedBlock, members: list[SetMember]) -> GroundingReport:
    """Deterministic anti-hallucination audit: every extracted member must exist in the source block."""
    row_texts = [
        " ".join(cell.text for cell in row).lower()
        for row in block.rows
    ]
    row_link_texts = [
        {lnk.text.lower() for cell in row for lnk in cell.links}
        for row in block.rows
    ]

    grounded = 0
    ungrounded: list[str] = []
    for m in members:
        name_l = m.name.strip().lower()
        row_idx = m.metadata.get("row_idx")
        found = False
        if isinstance(row_idx, int) and 0 <= row_idx < len(row_texts):
            if name_l in row_texts[row_idx] or name_l in row_link_texts[row_idx]:
                found = True
        if not found:
            for r_txt, r_links in zip(row_texts, row_link_texts):
                if name_l in r_txt or name_l in r_links:
                    found = True
                    break
        if found:
            grounded += 1
        else:
            ungrounded.append(m.name)
    return GroundingReport(
        total_extracted=len(members),
        grounded_count=grounded,
        ungrounded_names=ungrounded,
    )


def _pick_primary_entity_from_row(row: list[RichCell], preferred_col: int | None = None) -> tuple[str, str | None] | None:
    """Heuristically extract the primary entity (name, url) from a table/list row."""
    order: list[int] = []
    if preferred_col is not None and 0 <= preferred_col < len(row):
        order.append(preferred_col)
    order.extend(i for i in range(len(row)) if i not in order)

    for idx in order:
        cell = row[idx]
        wiki_links = [lnk for lnk in cell.links if lnk.is_wiki and not lnk.is_redlink]
        if wiki_links:
            return wiki_links[0].text, wiki_links[0].url
        all_links = cell.links
        if all_links:
            return all_links[0].text, all_links[0].url
        txt = cell.text.strip()
        if txt and not re.fullmatch(r"[\d.,%$€£¥\-–—/]+", txt):
            return txt[:120], None
    return None


def _guess_entity_column(block: ExtractedBlock) -> int:
    """Pick the primary entity column while penalizing meta/category and grouping/location columns."""
    if block.block_type == "list" or not block.rows:
        return 0
    num_cols = max(len(r) for r in block.rows)
    best_col = 0
    best_score = -1e9
    for c_idx in range(num_cols):
        cells = [r[c_idx] for r in block.rows if c_idx < len(r)]
        if not cells:
            continue
        header = block.headers[c_idx].strip() if c_idx < len(block.headers) else ""
        link_ratio = sum(1 for c in cells if c.links) / len(cells)
        non_num_ratio = sum(1 for c in cells if c.text and not re.fullmatch(r"[\d.,%#\-–—/]+", c.text)) / len(cells)
        uniq_ratio = len({c.text for c in cells if c.text}) / max(1, len(cells))
        award_label_ratio = sum(1 for c in cells if AWARD_CATEGORY_LABEL_RE.search(c.text)) / len(cells)
        url_cell_ratio = sum(1 for c in cells if URL_LIKE_CELL_RE.match(c.text.strip())) / len(cells)
        meta_penalty = 2.8 if META_COLUMN_HEADER_RE.search(header) else 0.0
        group_penalty = 1.6 if GROUPING_COLUMN_HEADER_RE.search(header) else 0.0
        primary_boost = 1.4 if PRIMARY_ENTITY_HEADER_RE.search(header) else 0.0
        score = (
            link_ratio * 2.0
            + non_num_ratio * 1.0
            + uniq_ratio * 1.2
            + primary_boost
            - award_label_ratio * 2.5
            - url_cell_ratio * 3.0
            - meta_penalty
            - group_penalty
        )
        if score > best_score:
            best_score = score
            best_col = c_idx
    return best_col


PROMPT_TRACK_B_PROPOSE = """You are inspecting structural blocks (tables/lists) extracted from a Wikipedia article to identify clean, self-contained semantic entity sets for open-web research tasks.

Return strict JSON:
{
  "sets": [
    {
      "set_name": "concise natural-language name of the set",
      "definition": "clear, unambiguous, self-contained definition",
      "block_id": "TABLE_1",
      "target_column_index": 0,
      "row_filter": "all" | "highlighted_only" | "bold_only",
      "reason": "why this set is homogeneous, closed, and useful for external open-web comparison/filtering"
    }
  ]
}

Rules:
- Propose at most 2 sets. Return {"sets": []} if no clean homogeneous entity set (10-80 members) exists.
- For award/ceremony tables where winners are marked with [HIGHLIGHT], [BOLD], or [MARK], prefer extracting the winner subset ("highlighted_only" or "bold_only") if it yields >= 8 distinct entities.
- Reject heterogeneous/meta/navigation blocks.
"""


def _round_robin_interleave(groups: list[list[tuple[str, str]]]) -> list[tuple[str, str]]:
    """Interleave items across source groups so every domain/seed gets fair representation."""
    queues = [deque(g) for g in groups if g]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    while queues:
        next_queues: list[deque[tuple[str, str]]] = []
        for q in queues:
            while q:
                title, tag = q.popleft()
                if title not in seen:
                    seen.add(title)
                    out.append((title, tag))
                    break
            if q:
                next_queues.append(q)
        queues = next_queues
    return out


class TrackBArticleMiner:
    """Zero-memory article discovery + rich HTML parsing + semantic set extraction."""

    def __init__(
        self,
        wiki: MediaWikiClient,
        *,
        min_rows: int = 10,
        max_rows: int = 120,
        min_members: int = 10,
        min_link_density: float = 0.45,
        llm_client: SimpleOpenAIClient | None = None,
        assets_dir: Path | None = None,
    ) -> None:
        self.wiki = wiki
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.min_members = min_members
        self.min_link_density = min_link_density
        self.llm_client = llm_client
        self.assets_dir = assets_dir

    @staticmethod
    def is_open_ended_title(title: str) -> bool:
        return bool(OPEN_ENDED_LIST_TITLE_RE.search(title.strip()))

    def filter_closed_candidate_pages(
        self,
        candidates: list[tuple[str, str]],
        *,
        max_per_stem: int = 2,
    ) -> tuple[list[tuple[str, str]], dict[str, int]]:
        """Drop Dynamic/Incomplete list pages, open-ended titles, and repetitive stems."""
        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        dropped_open_title = 0
        dropped_stem_cap = 0
        stem_counts: dict[str, int] = defaultdict(int)

        for title, tag in candidates:
            if title in seen:
                continue
            seen.add(title)
            if self.is_open_ended_title(title):
                dropped_open_title += 1
                continue
            deduped.append((title, tag))

        flagged_dynamic = self.wiki.get_incomplete_list_pages([t for t, _ in deduped])
        kept: list[tuple[str, str]] = []
        dropped_dynamic_tpl = 0
        for title, tag in deduped:
            if title in flagged_dynamic:
                dropped_dynamic_tpl += 1
                continue
            stem = normalize_title_stem(title)
            if stem_counts[stem] >= max_per_stem:
                dropped_stem_cap += 1
                continue
            stem_counts[stem] += 1
            kept.append((title, tag))

        stats = {
            "input": len(candidates),
            "dropped_open_ended_title": dropped_open_title,
            "dropped_dynamic_or_incomplete_template": dropped_dynamic_tpl,
            "dropped_stem_diversity_cap": dropped_stem_cap,
            "kept": len(kept),
        }
        return kept, stats

    def discover_from_templates(
        self,
        templates: list[str],
        *,
        limit_per_template: int = 20,
        require_title_hint: bool = True,
        title_keywords: list[str] | None = None,
    ) -> list[tuple[str, str]]:
        """Channel 2: zero-memory discovery via Wikipedia template + CirrusSearch, round-robined across keywords."""
        groups: list[list[tuple[str, str]]] = []
        for tpl in templates:
            clean_tpl = tpl.split(":", 1)[-1]
            if title_keywords:
                per_kw = max(6, (limit_per_template + len(title_keywords) - 1) // len(title_keywords) * 2)
                for kw in title_keywords:
                    kw_expr = f'intitle:"{kw}"' if " " in kw else f"intitle:{kw}"
                    q = f'hastemplate:"{clean_tpl}" {kw_expr}'
                    try:
                        pages = self.wiki.search_pages(q, namespace=0, limit=min(50, per_kw))
                    except Exception:
                        pages = []
                    bucket = [
                        (p, f"template:{tpl}:{kw}")
                        for p in pages
                        if (not require_title_hint) or TRACK_B_TITLE_HINT_RE.search(p)
                    ]
                    if bucket:
                        groups.append(bucket)
            else:
                q = f'hastemplate:"{clean_tpl}"'
                try:
                    pages = self.wiki.search_pages(q, namespace=0, limit=min(50, limit_per_template * 2))
                except Exception:
                    pages = self.wiki.get_template_transclusions(tpl, namespace=0, limit=min(200, limit_per_template * 6))
                bucket = [
                    (p, f"template:{tpl}")
                    for p in pages
                    if (not require_title_hint) or TRACK_B_TITLE_HINT_RE.search(p)
                ]
                if bucket:
                    groups.append(bucket)

        interleaved = _round_robin_interleave(groups)
        return interleaved[: limit_per_template * max(1, len(templates))]

    def discover_from_meta_categories(
        self,
        meta_categories: list[str],
        *,
        depth: int = 1,
        limit_per_cat: int = 20,
        shuffle_seed: int | None = 42,
    ) -> list[tuple[str, str]]:
        """Channel 3: zero-memory discovery via meta-categories with round-robin domain balance."""
        rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
        per_root_groups: list[list[tuple[str, str]]] = []

        for mc in meta_categories:
            norm = mc if ":" in mc else f"Category:{mc}"
            root_tag = f"meta_cat:{norm}"
            seen_cats: set[str] = {norm}
            seen_pages: set[str] = set()
            queue: deque[tuple[str, int]] = deque([(norm, 0)])
            bucket: list[tuple[str, str]] = []

            while queue and len(bucket) < limit_per_cat * 2:
                cat, d = queue.popleft()
                try:
                    pages = self.wiki.get_category_members(cat, cmtype="page", namespace=0, limit=limit_per_cat)
                except Exception:
                    pages = []
                titles = [p.get("title", "") for p in pages if p.get("title")]
                if rng is not None and len(titles) > 1:
                    rng.shuffle(titles)
                for title in titles:
                    if title not in seen_pages:
                        seen_pages.add(title)
                        bucket.append((title, root_tag))
                if d < depth:
                    try:
                        subcats = self.wiki.get_category_members(cat, cmtype="subcat", namespace=14, limit=12)
                    except Exception:
                        subcats = []
                    sc_titles = [sc.get("title", "") for sc in subcats if sc.get("title")]
                    if rng is not None and len(sc_titles) > 1:
                        rng.shuffle(sc_titles)
                    for sc_t in sc_titles[:6]:
                        if sc_t not in seen_cats:
                            seen_cats.add(sc_t)
                            queue.append((sc_t, d + 1))

            if bucket:
                per_root_groups.append(bucket[:limit_per_cat])

        return _round_robin_interleave(per_root_groups)

    def discover_from_entity_backlinks(
        self,
        entity_titles: list[str],
        *,
        limit_per_entity: int = 60,
        max_kept_per_entity: int = 10,
    ) -> list[tuple[str, str]]:
        """Channel 1: zero-memory discovery via backlinks from concrete entities (round-robined)."""
        groups: list[list[tuple[str, str]]] = []
        for ent in entity_titles:
            try:
                bls = self.wiki.get_backlinks(ent, namespace=0, limit=limit_per_entity)
            except Exception:
                continue
            bucket: list[tuple[str, str]] = []
            for title in bls:
                if TRACK_B_TITLE_HINT_RE.search(title):
                    bucket.append((title, f"backlink:{ent}"))
                    if len(bucket) >= max_kept_per_entity:
                        break
            if bucket:
                groups.append(bucket)
        return _round_robin_interleave(groups)

    def _save_block_asset(self, page_title: str, revid: int | None, block: ExtractedBlock) -> AssetRef | None:
        if self.assets_dir is None:
            return None
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        fname = f"block_{stable_hash(self.wiki.lang, page_title, revid, block.block_id)}.json"
        fpath = self.assets_dir / fname
        payload = json.dumps(block.to_dict(), ensure_ascii=False, indent=2)
        fpath.write_text(payload, encoding="utf-8")
        return AssetRef(
            ref_type="wiki_parsed_block_json",
            uri=str(fpath),
            original_url=block.page_url,
            metadata={"block_id": block.block_id, "revid": revid, "section": block.section},
        )

    def _extract_set_from_block(
        self,
        page_title: str,
        page_url: str,
        revid: int | None,
        block: ExtractedBlock,
        *,
        set_name: str,
        definition: str,
        col_index: int,
        row_filter: str,
        discovery_channel: str,
    ) -> tuple[SetNode, GroundingReport] | None:
        selected_rows: list[tuple[int, list[RichCell]]] = []
        for idx, row in enumerate(block.rows):
            if row_filter == "highlighted_only":
                if not any(c.is_highlighted or c.has_winner_symbol for c in row):
                    continue
            elif row_filter == "bold_only":
                if not any(c.is_bold for c in row):
                    continue
            selected_rows.append((idx, row))

        members: list[SetMember] = []
        seen_names: set[str] = set()
        for row_idx, row in selected_rows:
            picked = _pick_primary_entity_from_row(row, preferred_col=col_index)
            if not picked:
                continue
            name, url = picked
            key = name.strip().lower()
            if not key or key in seen_names:
                continue
            seen_names.add(key)
            row_quote = " | ".join(c.text for c in row if c.text)[:240]
            members.append(
                SetMember.create(
                    name,
                    url=url,
                    metadata={
                        "row_idx": row_idx,
                        "row_quote": row_quote,
                    },
                )
            )

        if len(members) < self.min_members:
            return None

        # Reject extracted sets dominated by meta-index pages ("List of..."), award categories ("Best Actor"), or A-Z nav bars
        non_entity_hits = sum(
            1 for m in members
            if NON_ENTITY_MEMBER_RE.search(m.name)
            or AWARD_CATEGORY_LABEL_RE.search(m.name)
            or len(m.name.strip()) <= 1
        )
        if non_entity_hits / len(members) > 0.25:
            return None

        asset_ref = self._save_block_asset(page_title, revid, block)
        set_node = SetNode.create(
            set_name,
            source_type="wiki_article_set",
            source_url=page_url,
            definition=definition,
            include_subcategories=False,
            members=members,
            asset_refs=[asset_ref] if asset_ref else [],
            metadata={
                "lang": self.wiki.lang,
                "page_title": page_title,
                "revid": revid,
                "block_id": block.block_id,
                "block_type": block.block_type,
                "section": block.section,
                "row_filter": row_filter,
                "col_index": col_index,
                "headers": block.headers,
                "discovery_channel": discovery_channel,
            },
        )
        grounding = verify_member_grounding(block, members)
        return set_node, grounding

    def _heuristic_propose_sets(self, page_title: str, blocks: list[ExtractedBlock]) -> list[dict[str, Any]]:
        """Zero-LLM fallback proposer so Track B can be tested & audited before spending LLM tokens."""
        proposals: list[dict[str, Any]] = []
        # Prefer tables over lists, and prefer blocks with highlight/winner cues or sweet-spot row count
        ranked = sorted(
            blocks,
            key=lambda b: (
                1 if b.block_type == "table" else 0,
                1 if b.highlight_row_count >= 5 else 0,
                b.link_density,
                -abs(b.row_count - 25),
            ),
            reverse=True,
        )
        for blk in ranked[:2]:
            col_idx = _guess_entity_column(blk)
            # If a clear highlighted subset exists (like award winners), propose it!
            if 5 <= blk.highlight_row_count < int(blk.row_count * 0.75):
                natural_name = make_natural_set_name(
                    page_title,
                    section=blk.section,
                    row_filter="highlighted_only",
                )
                proposals.append(
                    {
                        "set_name": natural_name,
                        "definition": f"Winning/highlighted entries of '{natural_name}' (grounded in Wikipedia '{page_title}', section '{blk.section}').",
                        "block_id": blk.block_id,
                        "target_column_index": col_idx,
                        "row_filter": "highlighted_only",
                    }
                )
            elif 8 <= blk.bold_row_count < int(blk.row_count * 0.75) and blk.block_type == "table":
                natural_name = make_natural_set_name(
                    page_title,
                    section=blk.section,
                    row_filter="bold_only",
                )
                proposals.append(
                    {
                        "set_name": natural_name,
                        "definition": f"Emphasized entries of '{natural_name}' (grounded in Wikipedia '{page_title}', section '{blk.section}').",
                        "block_id": blk.block_id,
                        "target_column_index": col_idx,
                        "row_filter": "bold_only",
                    }
                )
            else:
                natural_name = make_natural_set_name(
                    page_title,
                    section=blk.section,
                    row_filter="all",
                )
                proposals.append(
                    {
                        "set_name": natural_name,
                        "definition": f"All entries in '{natural_name}' (grounded in Wikipedia '{page_title}', section '{blk.section}').",
                        "block_id": blk.block_id,
                        "target_column_index": col_idx,
                        "row_filter": "all",
                    }
                )
        return proposals

    def inspect_and_mine_page(
        self,
        title: str,
        *,
        discovery_channel: str = "manual",
    ) -> TrackBCandidate | None:
        """Parse one article, apply structural gates, extract SetNodes, and run grounding audit."""
        parsed = self.wiki.parse_page_html(title)
        all_blocks = extract_wiki_blocks(
            parsed.html,
            lang=self.wiki.lang,
            page_title=parsed.title,
            page_url=parsed.url,
        )
        qualifying = [
            b for b in all_blocks
            if self.min_rows <= b.row_count <= self.max_rows
            and b.link_density >= self.min_link_density
        ]
        if not qualifying:
            return None

        block_by_id = {b.block_id: b for b in qualifying}
        proposals: list[dict[str, Any]]
        if self.llm_client is not None:
            intro = self.wiki.get_page_intro(parsed.title, max_chars=450)
            previews = "\n\n".join(b.to_preview_text(head=5, tail=2) for b in qualifying[:6])
            user_prompt = (
                f"Article title: {parsed.title}\n"
                f"Lead: {intro}\n\n"
                f"Candidate structured blocks:\n{previews}"
            )
            resp = self.llm_client.chat_json(PROMPT_TRACK_B_PROPOSE, user_prompt)
            proposals = resp.get("sets", [])
        else:
            proposals = self._heuristic_propose_sets(parsed.title, qualifying)

        extracted_sets: list[SetNode] = []
        reports: list[GroundingReport] = []
        for prop in proposals:
            blk = block_by_id.get(str(prop.get("block_id", "")))
            if blk is None:
                continue
            col_idx = int(prop.get("target_column_index", _guess_entity_column(blk)))
            row_filter = str(prop.get("row_filter", "all"))
            res = self._extract_set_from_block(
                parsed.title,
                parsed.url,
                parsed.revid,
                blk,
                set_name=str(prop.get("set_name", parsed.title)),
                definition=str(prop.get("definition", parsed.title)),
                col_index=col_idx,
                row_filter=row_filter,
                discovery_channel=discovery_channel,
            )
            if res is not None:
                sn, gr = res
                extracted_sets.append(sn)
                reports.append(gr)

        if not extracted_sets:
            return None

        return TrackBCandidate(
            page_title=parsed.title,
            page_url=parsed.url,
            revid=parsed.revid,
            discovery_channel=discovery_channel,
            qualifying_blocks=qualifying,
            extracted_sets=extracted_sets,
            grounding_reports=reports,
            external_link_count=len(parsed.externallinks),
        )


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
