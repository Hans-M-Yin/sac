"""Materialize a discovered SetNode into unified CategoryNode + EntityNodes + ArtifactNodes.

Bridges all three entity knowledge states into one standardized graph snapshot:
1. Members with real Wikipedia articles -> fetched via MediaWikiClient, Infobox/lead/prose/links
   parsed and archived into `wiki_docs/` with SHA-256 AssetRefs (`EntityNode`, subtype=`wiki_article`).
2. Long-tail members without Wikipedia articles -> loaded from zero-trust validated
   `mini_wikis_validated.json`, rendered to individual `mini_wiki_docs/*.md` files with
   Vault `AssetRef`s (`EntityNode`, subtype=`mini_wiki`).
3. Remaining ungrounded members -> preserved explicitly as `EntityNode` with
   subtype=`insufficient_web_evidence` so downstream Heavy-Edge discovery never treats
   missing coverage as negative evidence.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .nodes import (
    ArtifactNode,
    CategoryNode,
    EntityNode,
    EntitySubtype,
    GraphNode,
    write_nodes_jsonl,
)
from .schemas import AssetRef
from .wiki_api import MediaWikiClient
from .wiki_resolver import is_wiki_article_url


SKIP_WIKI_LINK_PREFIXES = (
    "File:",
    "Image:",
    "Category:",
    "Help:",
    "Wikipedia:",
    "Special:",
    "Template:",
    "Template_talk:",
    "Portal:",
    "Talk:",
    "Module:",
    "Draft:",
    "Book:",
)


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _slugify(name: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", (name or "").strip()).strip("_").lower()
    return (s or "entity")[:max_len]


def _clean_wiki_text(text: str) -> str:
    s = re.sub(r"\[\s*\d+\s*\]", "", text or "")
    s = re.sub(r"\[\s*edit\s*\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\[\s*citation needed\s*\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_attr_key(label: str) -> str:
    s = _clean_wiki_text(label).lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", s).strip("_")
    return s or "attribute"


def _wiki_title_from_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or ""
    if "/wiki/" in path:
        raw = path.split("/wiki/", 1)[1]
    else:
        raw = path.lstrip("/")
    return urllib.parse.unquote(raw).replace("_", " ").strip()


def _wiki_lang_from_url(url: str, default: str = "en") -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.endswith(".wikipedia.org"):
        return host.split(".", 1)[0]
    return default


class _WikiArticleHTMLParser(HTMLParser):
    """Pure-stdlib parser extracting Wikipedia Infobox, lead/body paragraphs, and body links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.infobox_rows: list[tuple[str, str, list[str]]] = []
        self.sections: list[tuple[str, list[str]]] = [("Lead", [])]
        self.related_links: list[str] = []

        self._skip_tag_stack: list[str] = []
        self._skip_tags = {"script", "style", "noscript"}
        self._sup_ref_depth = 0

        # Infobox state
        self._in_infobox = False
        self._infobox_table_depth = 0
        self._in_tr = False
        self._cell_tag: str | None = None
        self._cur_th: list[str] = []
        self._cur_td: list[str] = []
        self._cur_td_hrefs: list[str] = []

        # Body paragraph/heading state
        self._in_p = False
        self._cur_p: list[str] = []
        self._in_h2 = False
        self._cur_h2: list[str] = []
        self._stop_body = False
        self._table_depth = 0
        self._seen_links: set[str] = set()

    @staticmethod
    def _attrs_dict(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {k.lower(): (v or "") for k, v in attrs}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = self._attrs_dict(attrs)
        cls = ad.get("class", "").lower()

        if self._skip_tag_stack:
            if t == self._skip_tag_stack[-1]:
                self._skip_tag_stack.append(t)
            return
        if t in self._skip_tags or "mw-editsection" in cls or "navbox" in cls or "reflist" in cls:
            self._skip_tag_stack.append(t)
            return
        if t == "sup" and ("reference" in cls or "noprint" in cls):
            self._sup_ref_depth += 1
            return
        if self._sup_ref_depth > 0:
            return

        if t == "table":
            self._table_depth += 1
            if not self._in_infobox and "infobox" in cls:
                self._in_infobox = True
                self._infobox_table_depth = 1
            elif self._in_infobox:
                self._infobox_table_depth += 1
            return

        if self._in_infobox and self._infobox_table_depth == 1:
            if t == "tr":
                self._in_tr = True
                self._cur_th = []
                self._cur_td = []
                self._cur_td_hrefs = []
            elif self._in_tr and t in ("th", "td"):
                self._cell_tag = t
            elif self._cell_tag == "td" and t == "a":
                href = ad.get("href", "").strip()
                if href.startswith("http://") or href.startswith("https://"):
                    self._cur_td_hrefs.append(href)
            elif t == "br" and self._cell_tag in ("th", "td"):
                (self._cur_th if self._cell_tag == "th" else self._cur_td).append("; ")
            return

        if self._stop_body:
            return

        if t == "h2" and self._table_depth == 0:
            self._in_h2 = True
            self._cur_h2 = []
        elif t == "p" and self._table_depth == 0:
            self._in_p = True
            self._cur_p = []
        elif t == "a" and self._in_p:
            href = ad.get("href", "")
            title = ad.get("title", "").strip()
            if (
                href.startswith("/wiki/")
                and "new" not in cls
                and "redlink=1" not in href
                and title
            ):
                slug = href[len("/wiki/") :]
                if not any(slug.startswith(p) for p in SKIP_WIKI_LINK_PREFIXES):
                    clean_t = title.split(" (page does not exist)")[0].strip()
                    if clean_t and clean_t not in self._seen_links:
                        self._seen_links.add(clean_t)
                        self.related_links.append(clean_t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_tag_stack:
            if t == self._skip_tag_stack[-1]:
                self._skip_tag_stack.pop()
            return
        if self._sup_ref_depth > 0:
            if t == "sup":
                self._sup_ref_depth -= 1
            return

        if t == "table":
            self._table_depth = max(0, self._table_depth - 1)
            if self._in_infobox:
                self._infobox_table_depth -= 1
                if self._infobox_table_depth <= 0:
                    self._in_infobox = False
                    self._infobox_table_depth = 0
            return

        if self._in_infobox and self._infobox_table_depth == 1:
            if t == self._cell_tag:
                self._cell_tag = None
            elif t == "tr" and self._in_tr:
                self._in_tr = False
                k = _clean_wiki_text("".join(self._cur_th))
                v = _clean_wiki_text("".join(self._cur_td))
                if k and v:
                    self.infobox_rows.append((k, v, list(self._cur_td_hrefs)))
            return

        if t == "h2" and self._in_h2:
            self._in_h2 = False
            heading = _clean_wiki_text("".join(self._cur_h2))
            if heading.lower() in {
                "references",
                "see also",
                "external links",
                "further reading",
                "notes",
                "bibliography",
                "参考资料",
                "参见",
                "外部链接",
            }:
                self._stop_body = True
            elif heading:
                self.sections.append((heading, []))
        elif t == "p" and self._in_p:
            self._in_p = False
            para = _clean_wiki_text("".join(self._cur_p))
            if len(para) >= 25:
                self.sections[-1][1].append(para)

    def handle_data(self, data: str) -> None:
        if self._skip_tag_stack or self._sup_ref_depth > 0:
            return
        if self._in_infobox and self._infobox_table_depth == 1:
            if self._cell_tag == "th":
                self._cur_th.append(data)
            elif self._cell_tag == "td":
                self._cur_td.append(data)
            return
        if self._in_h2:
            self._cur_h2.append(data)
        elif self._in_p:
            self._cur_p.append(data)


def parse_wikipedia_article_html(html: str, *, max_related: int = 20) -> dict[str, Any]:
    """Extract Infobox attributes, official URL, lead summary, full clean text, and related links."""
    parser = _WikiArticleHTMLParser()
    parser.feed(html or "")

    attributes: list[dict[str, Any]] = []
    official_url: str | None = None
    for raw_k, raw_v, hrefs in parser.infobox_rows:
        norm_k = _normalize_attr_key(raw_k)
        attributes.append({"key": norm_k, "label": raw_k, "value": raw_v})
        if not official_url and ("website" in norm_k or "官网" in raw_k or "url" == norm_k) and hrefs:
            official_url = hrefs[0]

    non_empty_sections = [(h, ps) for h, ps in parser.sections if ps]
    lead_paras = next((ps for h, ps in non_empty_sections if h == "Lead"), [])
    if not lead_paras and non_empty_sections:
        lead_paras = non_empty_sections[0][1]
    summary = " ".join(lead_paras[:2]).strip()

    # Render clean full plain text for local archiving (metadata/payload separation)
    text_blocks: list[str] = []
    if attributes:
        text_blocks.append("## Infobox")
        for a in attributes:
            text_blocks.append(f"- {a['label']}: {a['value']}")
        text_blocks.append("")
    for heading, paras in non_empty_sections:
        text_blocks.append(f"## {heading}")
        text_blocks.extend(paras)
        text_blocks.append("")

    full_text = "\n".join(text_blocks).strip()
    prose_only = " ".join(p for _, ps in non_empty_sections for p in ps).strip()
    prose_word_count = len(prose_only.split()) if prose_only else 0

    return {
        "summary": summary,
        "attributes": attributes,
        "official_url": official_url,
        "section_headings": [h for h, _ in non_empty_sections],
        "full_text": full_text,
        "prose_word_count": prose_word_count,
        "related_entities": parser.related_links[:max_related],
    }


def render_single_mini_wiki_markdown(entity: dict[str, Any]) -> str:
    """Render one validated EntityMiniWiki into a clean standalone Wikipedia-style Markdown file."""
    name = str(entity.get("entity_name") or "").strip()
    lines = [f"# {name}", ""]
    if entity.get("official_url"):
        lines.append(f"- **Official Website**: {entity['official_url']}")
    anchor = entity.get("identity_anchor")
    if isinstance(anchor, dict) and anchor.get("doc_id"):
        q = re.sub(r"\s+", " ", str(anchor.get("verbatim_quote") or "")).strip()[:160]
        lines.append(
            f"- **Identity Anchor**: `{anchor['doc_id']}` ({anchor.get('resolved_url', '')}) — \"{q}\""
        )
    summary = str(entity.get("summary") or "").strip()
    if summary:
        cits = ", ".join(sorted({c["doc_id"] for c in (entity.get("summary_citations") or []) if c.get("doc_id")}))
        lines.append("")
        lines.append(f"{summary} `[{cits}]`" if cits else summary)
    attrs = entity.get("attributes") or []
    if attrs:
        lines.append("")
        lines.append("## Infobox")
        lines.append("| Field | Value | Source |")
        lines.append("| --- | --- | --- |")
        for a in attrs:
            val = re.sub(r"\s+", " ", str(a.get("value") or "")).strip().replace("|", "\\|")
            q = re.sub(r"\s+", " ", str(a.get("verbatim_quote") or "")).strip()[:90].replace("|", "\\|")
            lines.append(f"| **{a.get('key', '')}** | {val} | `{a.get('doc_id', '')}` (\"{q}\") |")
    for sec in entity.get("sections") or []:
        facts = sec.get("facts") or []
        if not facts:
            continue
        lines.append("")
        lines.append(f"## {sec.get('heading', 'Overview')}")
        para = " ".join(f"{f['statement']} `[{f['doc_id']}]`" for f in facts)
        lines.append(para)
    rel = entity.get("related_entities") or []
    if rel:
        lines.append("")
        lines.append(f"**Related Entities**: {', '.join(rel)}")
    if entity.get("notes"):
        lines.append("")
        lines.append(f"**Notes**: {entity['notes']}")
    lines.append("")
    return "\n".join(lines)


@dataclass(slots=True)
class MaterializedSetGraph:
    category: CategoryNode
    entities: list[EntityNode]
    artifacts: list[ArtifactNode]
    out_dir: Path
    nodes_jsonl_path: Path
    summary_md_path: Path

    @property
    def all_nodes(self) -> list[GraphNode]:
        return [self.category, *self.entities, *self.artifacts]


def _load_mini_wiki_bundle(
    mini_wiki_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load validated mini-wikis by lowercased entity name + vault docs manifest by doc_id."""
    if mini_wiki_dir is None or not mini_wiki_dir.exists():
        return {}, {}
    validated_path = mini_wiki_dir / "mini_wikis_validated.json"
    manifest_path = mini_wiki_dir / "docs" / "docs_manifest.json"
    by_name: dict[str, dict[str, Any]] = {}
    if validated_path.exists():
        data = json.loads(validated_path.read_text(encoding="utf-8"))
        for ent in data.get("entities") or []:
            key = str(ent.get("entity_name") or "").strip().lower()
            if key:
                by_name[key] = ent
    docs_by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        docs_list = raw_manifest.get("docs") if isinstance(raw_manifest, dict) else raw_manifest
        for d in docs_list or []:
            did = str(d.get("doc_id") or "").strip()
            if did:
                text_rel = d.get("text_path") or f"docs/{did}.txt"
                full_p = Path(text_rel)
                if not full_p.is_absolute():
                    full_p = (mini_wiki_dir / text_rel).resolve()
                docs_by_id[did] = {**d, "local_path": str(full_p)}
    return by_name, docs_by_id


def materialize_set_graph(
    set_dict: dict[str, Any],
    *,
    out_dir: Path,
    mini_wiki_dir: Path | None = None,
    wiki_client: MediaWikiClient | None = None,
    lang: str = "en",
    run_id: str | None = None,
    fetch_wikipedia_pages: bool = True,
) -> MaterializedSetGraph:
    """Materialize a SetNode dict into unified CategoryNode + EntityNodes + ArtifactNodes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wiki_docs_dir = out_dir / "wiki_docs"
    mini_docs_dir = out_dir / "mini_wiki_docs"
    wiki_docs_dir.mkdir(exist_ok=True)
    mini_docs_dir.mkdir(exist_ok=True)

    # Preview CategoryNode to get stable category node_id
    preview_cat = CategoryNode.from_set_record(set_dict, run_id=run_id)
    cat_id = preview_cat.node_id
    set_name = preview_cat.title or ""

    mini_by_name, vault_docs_by_id = _load_mini_wiki_bundle(mini_wiki_dir)
    members = list(set_dict.get("members") or [])

    # Batch fetch Wikidata QIDs & canonical summaries for all Wikipedia-linked members
    wiki_member_titles: list[str] = []
    for m in members:
        url = m.get("url")
        if is_wiki_article_url(url, lang=lang):
            wiki_member_titles.append(_wiki_title_from_url(str(url)))

    client = wiki_client
    if client is None and fetch_wikipedia_pages and wiki_member_titles:
        client = MediaWikiClient(lang=lang)

    summaries_by_title: dict[str, Any] = {}
    if client is not None and fetch_wikipedia_pages and wiki_member_titles:
        try:
            summaries_by_title = client.get_page_summaries(wiki_member_titles)
        except Exception:
            summaries_by_title = {}

    entities: list[EntityNode] = []
    artifacts: list[ArtifactNode] = []
    added_artifact_ids: set[str] = set()

    def _add_artifact(art: ArtifactNode) -> None:
        if art.node_id not in added_artifact_ids:
            added_artifact_ids.add(art.node_id)
            artifacts.append(art)

    wiki_idx = 0
    for m in members:
        name = str(m.get("name") or "").strip()
        if not name:
            continue
        url = m.get("url")
        row_meta = dict(m.get("metadata") or {})

        # Case 1: Real Wikipedia article
        if is_wiki_article_url(url, lang=lang):
            wiki_idx += 1
            wiki_url = str(url).strip()
            w_title = _wiki_title_from_url(wiki_url)
            w_lang = _wiki_lang_from_url(wiki_url, default=lang)
            ps = summaries_by_title.get(w_title)
            qid = ps.wikidata_qid if ps else None
            canonical_title = ps.title if ps and ps.title else w_title

            parsed_info: dict[str, Any] = {
                "summary": (ps.description if ps else "") or "",
                "attributes": [],
                "official_url": None,
                "full_text": "",
                "prose_word_count": 0,
                "related_entities": [],
                "section_headings": [],
            }
            asset_refs: list[AssetRef] = []
            raw_ref_uri: str | None = None

            if client is not None and fetch_wikipedia_pages:
                try:
                    parsed_page = client.parse_page_html(canonical_title)
                    if parsed_page and parsed_page.html:
                        parsed_info = parse_wikipedia_article_html(parsed_page.html)
                        doc_name = f"wiki_{wiki_idx:03d}_{_slugify(canonical_title)}.txt"
                        doc_path = wiki_docs_dir / doc_name
                        header = (
                            f"TITLE: {parsed_page.title}\n"
                            f"URL: {parsed_page.url}\n"
                            f"PAGEID: {parsed_page.pageid}\n"
                            f"REVID: {parsed_page.revid}\n"
                            f"WIKIDATA_QID: {qid or ''}\n\n"
                        )
                        full_payload = header + parsed_info["full_text"]
                        doc_path.write_text(full_payload, encoding="utf-8")
                        digest = _sha256_text(full_payload)
                        raw_ref_uri = str(doc_path.resolve())
                        asset_refs.append(
                            AssetRef(
                                ref_type="wikipedia_article_text",
                                uri=raw_ref_uri,
                                original_url=parsed_page.url,
                                sha256=digest,
                                metadata={
                                    "pageid": parsed_page.pageid,
                                    "revid": parsed_page.revid,
                                    "section_headings": parsed_info["section_headings"],
                                },
                            )
                        )
                        _add_artifact(
                            ArtifactNode.from_local_file(
                                raw_ref_uri,
                                subtype="wikipedia_page",
                                title=parsed_page.title,
                                original_url=parsed_page.url,
                                sha256=digest,
                                doc_id=f"wiki_{wiki_idx:03d}",
                                char_count=len(full_payload),
                                run_id=run_id,
                                metadata={"wikidata_qid": qid, "revid": parsed_page.revid},
                            )
                        )
                except Exception as exc:
                    row_meta["wiki_fetch_error"] = str(exc)

            aliases = [name] if name.lower() != canonical_title.lower() else []
            ent = EntityNode.from_wiki_article(
                title=name,
                wiki_url=wiki_url,
                wiki_lang=w_lang,
                wiki_title=canonical_title,
                wikidata_qid=qid,
                summary=parsed_info["summary"],
                official_url=parsed_info["official_url"],
                aliases=aliases,
                attributes=parsed_info["attributes"],
                related_entities=parsed_info["related_entities"],
                prose_word_count=parsed_info["prose_word_count"],
                asset_refs=asset_refs,
                run_id=run_id,
                raw_ref=raw_ref_uri,
                metadata={
                    "origin_set_id": cat_id,
                    "section_headings": parsed_info.get("section_headings", []),
                    **row_meta,
                },
            )
            entities.append(ent)
            continue

        # Case 2: Validated Codex EntityMiniWiki
        mw = mini_by_name.get(name.lower())
        if mw is not None:
            md_ref: AssetRef | None = None
            if str(mw.get("evidence_status")) == "verified":
                md_text = render_single_mini_wiki_markdown(mw)
                md_path = mini_docs_dir / f"mini_{_slugify(name)}.md"
                md_path.write_text(md_text, encoding="utf-8")
                md_sha = _sha256_text(md_text)
                md_ref = AssetRef(
                    ref_type="mini_wiki_markdown",
                    uri=str(md_path.resolve()),
                    original_url=mw.get("official_url"),
                    sha256=md_sha,
                    metadata={"entity_name": name},
                )
                _add_artifact(
                    ArtifactNode.from_local_file(
                        md_path.resolve(),
                        subtype="mini_wiki_markdown",
                        title=f"MiniWiki: {name}",
                        original_url=mw.get("official_url"),
                        sha256=md_sha,
                        char_count=len(md_text),
                        run_id=run_id,
                    )
                )
            ent = EntityNode.from_mini_wiki(
                mw,
                set_id=cat_id,
                set_name=set_name,
                vault_docs_by_id=vault_docs_by_id,
                markdown_asset_ref=md_ref,
                run_id=run_id,
                metadata=row_meta,
            )
            # Register referenced vault source docs as ArtifactNodes
            for did in ent.metadata.get("cited_doc_ids") or []:
                doc_info = vault_docs_by_id.get(did)
                if doc_info:
                    _add_artifact(
                        ArtifactNode.from_vault_doc(
                            doc_info,
                            local_path=doc_info["local_path"],
                            subtype="webpage",
                            run_id=run_id,
                        )
                    )
            entities.append(ent)
            continue

        # Case 3: No Wikipedia & not yet grounded (or insufficient evidence) -> retain stub EntityNode
        entities.append(
            EntityNode.from_ungrounded(
                name,
                set_id=cat_id,
                set_name=set_name,
                existing_url=str(url) if url and str(url).startswith("http") else None,
                notes="No English Wikipedia article and no MiniWiki provided yet.",
                run_id=run_id,
                metadata=row_meta,
            )
        )

    category = CategoryNode.from_set_record(
        set_dict,
        entities=entities,
        closure_verified=bool((set_dict.get("metadata") or {}).get("closure_verified", False)),
        run_id=run_id,
    )

    nodes_jsonl_path = out_dir / "nodes.jsonl"
    all_nodes: list[GraphNode] = [category, *entities, *artifacts]
    write_nodes_jsonl(nodes_jsonl_path, all_nodes)

    summary_data = {
        "category_node_id": category.node_id,
        "category_title": category.title,
        "category_subtype": category.subtype,
        "coverage_stats": category.coverage_stats,
        "artifact_count": len(artifacts),
        "total_nodes": len(all_nodes),
        "entities": [
            {
                "node_id": e.node_id,
                "title": e.title,
                "subtype": e.subtype,
                "has_wikipedia": e.has_wikipedia,
                "grounding_status": e.grounding_status,
                "prose_word_count": e.prose_word_count,
                "attribute_count": len(e.attributes),
                "asset_ref_count": len(e.asset_refs),
                "official_url": e.official_url,
                "wiki_url": e.wiki_url,
            }
            for e in entities
        ],
    }
    (out_dir / "graph_summary.json").write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        f"# Materialized Graph Snapshot: {category.title}",
        "",
        f"- **CategoryNode**: `{category.node_id}` (`subtype={category.subtype}`)",
        f"- **Definition**: {category.definition}",
        f"- **Source URL**: {category.source_url or ''}",
        f"- **Coverage**: total=**{category.coverage_stats['total_members']}** | "
        f"wiki_article=**{category.coverage_stats['wiki_article_count']}** | "
        f"mini_wiki=**{category.coverage_stats['mini_wiki_count']}** | "
        f"insufficient_web_evidence=**{category.coverage_stats['insufficient_count']}**",
        f"- **ArtifactNodes archived**: **{len(artifacts)}**",
        "",
        "## EntityNodes",
        "| # | Title | Subtype | Grounding | Prose Words | Infobox Attrs | Assets | URL / Official |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for idx, e in enumerate(entities, 1):
        link = e.wiki_url or e.official_url or "-"
        md_lines.append(
            f"| {idx} | **{e.title}** | `{e.subtype}` | `{e.grounding_status}` | "
            f"{e.prose_word_count} | {len(e.attributes)} | {len(e.asset_refs)} | {link} |"
        )
    md_lines.append("")
    summary_md_path = out_dir / "graph_summary.md"
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return MaterializedSetGraph(
        category=category,
        entities=entities,
        artifacts=artifacts,
        out_dir=out_dir,
        nodes_jsonl_path=nodes_jsonl_path,
        summary_md_path=summary_md_path,
    )
