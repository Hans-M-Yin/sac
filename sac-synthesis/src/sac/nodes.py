"""Unified graph node definitions for SaC (Complex Single-Hop / Heavy-Edge synthesis).

Inspired by ModalSearcher's `synthesis/nodes.py`, all graph objects inherit from a
single `Node` base class with metadata/payload separation:
- `CategoryNode` (`node_type="category"`): a closed semantic set (Wikipedia list/table,
  true-leaf Category, or open-web official registry) linked to its member `EntityNode`s.
- `EntityNode` (`node_type="entity"`): a concrete entity node natively unifying three
  knowledge-source states:
    1. `subtype="wiki_article"`: grounded in a real Wikipedia article (with local archive ref).
    2. `subtype="mini_wiki"`: long-tail entity lacking a Wikipedia article, materialized via
       our Codex Research Agent + zero-trust deterministic citation validator (400–600 words).
    3. `subtype="insufficient_web_evidence"`: real set member lacking reliable public sources,
       explicitly retained in the graph to preserve set closure and prevent false uniqueness.
- `ArtifactNode` (`node_type="artifact"`): an archived open-web webpage, Wikipedia text,
  CSV/HTML table, PDF, or official registry referenced by `AssetRef` + SHA-256.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Iterable

from .schemas import AssetRef, _dc_to_dict, jsonify, stable_hash, utc_now


class GraphNodeType(str, Enum):
    CATEGORY = "category"
    ENTITY = "entity"
    ARTIFACT = "artifact"


class NodeStatus(str, Enum):
    ACTIVE = "active"
    REJECTED = "rejected"
    STALE = "stale"


class EntitySubtype(str, Enum):
    WIKI_ARTICLE = "wiki_article"
    MINI_WIKI = "mini_wiki"
    INSUFFICIENT_WEB_EVIDENCE = "insufficient_web_evidence"


class EntityGroundingStatus(str, Enum):
    WIKIPEDIA_CANONICAL = "wikipedia_canonical"
    VERIFIED_MINI_WIKI = "verified_mini_wiki"
    INSUFFICIENT_WEB_EVIDENCE = "insufficient_web_evidence"
    FAILED_VALIDATION = "failed_validation"


@dataclass(slots=True)
class NodeSource:
    """Where a node came from and which builder produced it."""

    source_type: str
    url: str | None = None
    source_id: str | None = None
    run_id: str | None = None
    builder: str | None = None
    raw_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "NodeSource | None":
        if not data:
            return None
        return cls(
            source_type=str(data.get("source_type") or ""),
            url=data.get("url"),
            source_id=data.get("source_id"),
            run_id=data.get("run_id"),
            builder=data.get("builder"),
            raw_ref=data.get("raw_ref"),
        )


def _asset_ref_from_dict(data: dict[str, Any]) -> AssetRef:
    return AssetRef(
        ref_type=str(data.get("ref_type") or ""),
        uri=str(data.get("uri") or ""),
        original_url=data.get("original_url"),
        sha256=data.get("sha256"),
        captured_at=str(data.get("captured_at") or utc_now()),
        metadata=dict(data.get("metadata") or {}),
    )


@dataclass(slots=True)
class Node:
    """Base node shared by CategoryNode, EntityNode, and ArtifactNode."""

    node_type: ClassVar[GraphNodeType]

    node_id: str
    title: str | None = None
    summary: str | None = None
    source: NodeSource | None = None
    asset_refs: list[AssetRef] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: NodeStatus = NodeStatus.ACTIVE
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        data = _dc_to_dict(self)
        data["node_type"] = self.node_type.value
        return data

    @classmethod
    def make_id(cls, *parts: object) -> str:
        return f"{cls.node_type.value}_{stable_hash(*parts)}"


@dataclass(slots=True)
class EntityNode(Node):
    """Concrete entity node unifying real Wikipedia articles, grounded MiniWikis, and stubs."""

    node_type: ClassVar[GraphNodeType] = GraphNodeType.ENTITY

    subtype: str = EntitySubtype.WIKI_ARTICLE.value
    canonical_id: str | None = None
    aliases: list[str] = field(default_factory=list)
    has_wikipedia: bool = False
    wiki_url: str | None = None
    wiki_title: str | None = None
    wiki_lang: str | None = None
    wikidata_qid: str | None = None
    official_url: str | None = None
    grounding_status: str = EntityGroundingStatus.WIKIPEDIA_CANONICAL.value
    identity_anchor: dict[str, Any] | None = None
    summary_citations: list[dict[str, Any]] = field(default_factory=list)
    attributes: list[dict[str, Any]] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    related_entities: list[str] = field(default_factory=list)
    prose_word_count: int = 0
    notes: str = ""

    @classmethod
    def from_wiki_article(
        cls,
        title: str,
        wiki_url: str,
        *,
        wiki_lang: str = "en",
        wiki_title: str | None = None,
        wikidata_qid: str | None = None,
        summary: str | None = None,
        official_url: str | None = None,
        aliases: list[str] | None = None,
        attributes: list[dict[str, Any]] | None = None,
        sections: list[dict[str, Any]] | None = None,
        related_entities: list[str] | None = None,
        prose_word_count: int = 0,
        asset_refs: list[AssetRef] | None = None,
        run_id: str | None = None,
        raw_ref: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EntityNode":
        clean_title = (title or "").strip()
        clean_wiki_title = (wiki_title or clean_title).strip()
        canonical = (
            f"wikidata:{wikidata_qid}"
            if wikidata_qid and not str(wikidata_qid).startswith("wikidata:")
            else (str(wikidata_qid) if wikidata_qid else f"{wiki_lang}wiki:{clean_wiki_title}")
        )
        return cls(
            node_id=cls.make_id("wiki_article", wiki_url.strip()),
            title=clean_title,
            summary=(summary or "").strip() or None,
            subtype=EntitySubtype.WIKI_ARTICLE.value,
            canonical_id=canonical,
            aliases=list(aliases or []),
            has_wikipedia=True,
            wiki_url=wiki_url.strip(),
            wiki_title=clean_wiki_title,
            wiki_lang=wiki_lang.strip().lower(),
            wikidata_qid=wikidata_qid,
            official_url=official_url,
            grounding_status=EntityGroundingStatus.WIKIPEDIA_CANONICAL.value,
            attributes=list(attributes or []),
            sections=list(sections or []),
            related_entities=list(related_entities or []),
            prose_word_count=int(prose_word_count),
            asset_refs=list(asset_refs or []),
            source=NodeSource(
                source_type="wikipedia_article",
                url=wiki_url.strip(),
                source_id=wikidata_qid or clean_wiki_title,
                run_id=run_id,
                builder="wiki_article_materializer",
                raw_ref=raw_ref,
            ),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_mini_wiki(
        cls,
        validated_entity: dict[str, Any],
        *,
        set_id: str,
        set_name: str = "",
        vault_docs_by_id: dict[str, dict[str, Any]] | None = None,
        markdown_asset_ref: AssetRef | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EntityNode":
        """Build an EntityNode from a zero-trust validated EntityMiniWiki dict."""
        name = str(validated_entity.get("entity_name") or "").strip()
        ev_status = str(validated_entity.get("evidence_status") or "insufficient_web_evidence").strip()
        official_url = validated_entity.get("official_url") or None
        notes = str(validated_entity.get("notes") or "").strip()

        if ev_status != "verified":
            grounding = (
                EntityGroundingStatus.FAILED_VALIDATION.value
                if ev_status == "failed_validation"
                else EntityGroundingStatus.INSUFFICIENT_WEB_EVIDENCE.value
            )
            return cls.from_ungrounded(
                name,
                set_id=set_id,
                set_name=set_name,
                existing_url=official_url,
                grounding_status=grounding,
                notes=notes,
                run_id=run_id,
                metadata={**(metadata or {}), "stripped_claims": validated_entity.get("stripped_claims") or []},
            )

        # Collect unique cited doc_ids and map them to AssetRefs if vault manifest provided
        cited_doc_ids: set[str] = set()
        anchor = validated_entity.get("identity_anchor")
        if isinstance(anchor, dict) and anchor.get("doc_id"):
            cited_doc_ids.add(str(anchor["doc_id"]))
        for c in validated_entity.get("summary_citations") or []:
            if c.get("doc_id"):
                cited_doc_ids.add(str(c["doc_id"]))
        for a in validated_entity.get("attributes") or []:
            if a.get("doc_id"):
                cited_doc_ids.add(str(a["doc_id"]))
        for sec in validated_entity.get("sections") or []:
            for f in sec.get("facts") or []:
                if f.get("doc_id"):
                    cited_doc_ids.add(str(f["doc_id"]))

        refs: list[AssetRef] = []
        if markdown_asset_ref is not None:
            refs.append(markdown_asset_ref)
        if vault_docs_by_id:
            for did in sorted(cited_doc_ids):
                doc = vault_docs_by_id.get(did)
                if doc:
                    refs.append(
                        AssetRef(
                            ref_type="vault_webpage_text",
                            uri=str(doc.get("local_path") or doc.get("text_path") or ""),
                            original_url=doc.get("url"),
                            sha256=doc.get("sha256"),
                            metadata={"doc_id": did, "title": doc.get("title")},
                        )
                    )

        summary = str(validated_entity.get("summary") or "").strip()
        sections = list(validated_entity.get("sections") or [])
        prose_words = int(validated_entity.get("prose_word_count") or 0)
        if prose_words == 0:
            parts = [summary] + [
                str(f.get("statement") or "")
                for s in sections
                for f in (s.get("facts") or [])
            ]
            joined = " ".join(parts).strip()
            prose_words = len(joined.split()) if joined else 0

        anchor_url = anchor.get("resolved_url") if isinstance(anchor, dict) else None
        key_for_id = official_url or f"{set_id}::{name.lower()}"
        return cls(
            node_id=cls.make_id("mini_wiki", set_id, name.lower()),
            title=name,
            summary=summary or None,
            subtype=EntitySubtype.MINI_WIKI.value,
            canonical_id=f"miniwiki:{stable_hash(key_for_id, length=12)}",
            has_wikipedia=False,
            wiki_url=None,
            wiki_title=None,
            wiki_lang=None,
            official_url=official_url,
            grounding_status=EntityGroundingStatus.VERIFIED_MINI_WIKI.value,
            identity_anchor=anchor if isinstance(anchor, dict) else None,
            summary_citations=list(validated_entity.get("summary_citations") or []),
            attributes=list(validated_entity.get("attributes") or []),
            sections=sections,
            related_entities=list(validated_entity.get("related_entities") or []),
            prose_word_count=prose_words,
            notes=notes,
            asset_refs=refs,
            source=NodeSource(
                source_type="codex_mini_wiki",
                url=official_url or anchor_url,
                source_id=set_id,
                run_id=run_id,
                builder="codex_mini_wiki_researcher",
                raw_ref=markdown_asset_ref.uri if markdown_asset_ref else None,
            ),
            metadata={
                "origin_set_id": set_id,
                "origin_set_name": set_name,
                "cited_doc_ids": sorted(cited_doc_ids),
                "stripped_claim_count": len(validated_entity.get("stripped_claims") or []),
                **(metadata or {}),
            },
        )

    @classmethod
    def from_ungrounded(
        cls,
        name: str,
        *,
        set_id: str,
        set_name: str = "",
        existing_url: str | None = None,
        grounding_status: str = EntityGroundingStatus.INSUFFICIENT_WEB_EVIDENCE.value,
        notes: str = "",
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EntityNode":
        """Retain a real set member lacking Wikipedia & sufficient web evidence."""
        clean_name = (name or "").strip()
        return cls(
            node_id=cls.make_id("ungrounded_entity", set_id, clean_name.lower()),
            title=clean_name,
            summary=None,
            subtype=EntitySubtype.INSUFFICIENT_WEB_EVIDENCE.value,
            canonical_id=f"ungrounded:{stable_hash(set_id, clean_name.lower(), length=12)}",
            has_wikipedia=False,
            official_url=existing_url,
            grounding_status=grounding_status,
            notes=notes or "No Wikipedia article and insufficient verifiable web evidence.",
            source=NodeSource(
                source_type="set_member_ungrounded",
                url=existing_url,
                source_id=set_id,
                run_id=run_id,
                builder="node_materializer",
            ),
            metadata={
                "origin_set_id": set_id,
                "origin_set_name": set_name,
                **(metadata or {}),
            },
        )


@dataclass(slots=True)
class CategoryNode(Node):
    """Closed semantic set node (Wikipedia list/table, leaf Category, or official registry)."""

    node_type: ClassVar[GraphNodeType] = GraphNodeType.CATEGORY

    subtype: str = "wiki_article_table"
    definition: str = ""
    source_url: str | None = None
    include_subcategories: bool = False
    closure_verified: bool = False
    member_node_ids: list[str] = field(default_factory=list)
    coverage_stats: dict[str, int] = field(default_factory=dict)

    def recompute_coverage(self, entities: Iterable[EntityNode]) -> dict[str, int]:
        entity_list = list(entities)
        wiki_cnt = sum(1 for e in entity_list if e.subtype == EntitySubtype.WIKI_ARTICLE.value)
        mini_cnt = sum(1 for e in entity_list if e.subtype == EntitySubtype.MINI_WIKI.value)
        insuff_cnt = sum(
            1 for e in entity_list if e.subtype == EntitySubtype.INSUFFICIENT_WEB_EVIDENCE.value
        )
        self.coverage_stats = {
            "total_members": len(entity_list),
            "wiki_article_count": wiki_cnt,
            "mini_wiki_count": mini_cnt,
            "insufficient_count": insuff_cnt,
            "grounded_count": wiki_cnt + mini_cnt,
        }
        return self.coverage_stats

    @classmethod
    def from_set_record(
        cls,
        set_dict: dict[str, Any],
        *,
        member_node_ids: list[str] | None = None,
        entities: Iterable[EntityNode] | None = None,
        closure_verified: bool = False,
        asset_refs: list[AssetRef] | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "CategoryNode":
        """Convert a discovered SetNode dict (from sets_resolved.jsonl) into a CategoryNode."""
        raw_source_type = str(set_dict.get("source_type") or "wikipedia_article_block")
        block_type = str((set_dict.get("metadata") or {}).get("block_type") or "")
        if "category" in raw_source_type:
            subtype = "wiki_category"
        elif block_type == "list":
            subtype = "wiki_article_list"
        elif block_type == "table":
            subtype = "wiki_article_table"
        else:
            subtype = raw_source_type

        source_url = set_dict.get("source_url")
        name = str(set_dict.get("name") or "").strip()
        definition = str(set_dict.get("definition") or name).strip()
        include_subcats = bool(set_dict.get("include_subcategories", False))

        # Deterministic category node_id incorporating set_id or source_url + name
        legacy_set_id = set_dict.get("set_id")
        node_id = cls.make_id(subtype, source_url or "", name, include_subcats)

        node = cls(
            node_id=node_id,
            title=name,
            summary=definition,
            subtype=subtype,
            definition=definition,
            source_url=source_url,
            include_subcategories=include_subcats,
            closure_verified=closure_verified,
            member_node_ids=list(member_node_ids or []),
            asset_refs=list(asset_refs or []),
            source=NodeSource(
                source_type=raw_source_type,
                url=source_url,
                source_id=str(legacy_set_id) if legacy_set_id else None,
                run_id=run_id,
                builder="set_miner",
            ),
            metadata={
                "legacy_set_id": legacy_set_id,
                **(dict(set_dict.get("metadata") or {})),
                **(metadata or {}),
            },
        )
        if entities is not None:
            ent_list = list(entities)
            if not node.member_node_ids:
                node.member_node_ids = [e.node_id for e in ent_list]
            node.recompute_coverage(ent_list)
        return node


@dataclass(slots=True)
class ArtifactNode(Node):
    """External archived document/table/CSV/PDF/Wikipedia page used as traceable evidence."""

    node_type: ClassVar[GraphNodeType] = GraphNodeType.ARTIFACT

    subtype: str = "webpage"
    original_url: str | None = None
    local_path: str | None = None
    sha256: str | None = None
    doc_id: str | None = None
    char_count: int = 0

    @classmethod
    def from_local_file(
        cls,
        local_path: str | Path,
        *,
        subtype: str = "webpage",
        title: str | None = None,
        original_url: str | None = None,
        sha256: str | None = None,
        doc_id: str | None = None,
        char_count: int = 0,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ArtifactNode":
        uri = str(local_path)
        key = sha256 or original_url or uri
        ref = AssetRef(
            ref_type=subtype,
            uri=uri,
            original_url=original_url,
            sha256=sha256,
            metadata={"doc_id": doc_id} if doc_id else {},
        )
        return cls(
            node_id=cls.make_id(subtype, key),
            title=title or Path(uri).name,
            summary=f"Archived {subtype} ({char_count} chars)",
            subtype=subtype,
            original_url=original_url,
            local_path=uri,
            sha256=sha256,
            doc_id=doc_id,
            char_count=int(char_count),
            asset_refs=[ref],
            source=NodeSource(
                source_type=subtype,
                url=original_url,
                source_id=doc_id,
                run_id=run_id,
                builder="artifact_archiver",
                raw_ref=uri,
            ),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_vault_doc(
        cls,
        doc_dict: dict[str, Any],
        *,
        local_path: str | Path,
        subtype: str = "webpage",
        run_id: str | None = None,
    ) -> "ArtifactNode":
        return cls.from_local_file(
            local_path=local_path,
            subtype=subtype,
            title=doc_dict.get("title"),
            original_url=doc_dict.get("url"),
            sha256=doc_dict.get("sha256"),
            doc_id=doc_dict.get("doc_id"),
            char_count=int(doc_dict.get("char_count") or 0),
            run_id=run_id,
            metadata={"fetched_at": doc_dict.get("fetched_at"), "vault_kind": doc_dict.get("kind")},
        )


GraphNode = CategoryNode | EntityNode | ArtifactNode


def node_from_dict(data: dict[str, Any]) -> GraphNode:
    """Lossless deserialization of any serialized GraphNode dict."""
    ntype = str(data.get("node_type") or "").strip().lower()
    common = {
        "node_id": str(data["node_id"]),
        "title": data.get("title"),
        "summary": data.get("summary"),
        "source": NodeSource.from_dict(data.get("source")),
        "asset_refs": [_asset_ref_from_dict(r) for r in (data.get("asset_refs") or [])],
        "metadata": dict(data.get("metadata") or {}),
        "status": NodeStatus(str(data.get("status") or NodeStatus.ACTIVE.value)),
        "created_at": str(data.get("created_at") or utc_now()),
        "updated_at": str(data.get("updated_at") or utc_now()),
    }
    if ntype == GraphNodeType.CATEGORY.value:
        return CategoryNode(
            **common,
            subtype=str(data.get("subtype") or "wiki_article_table"),
            definition=str(data.get("definition") or ""),
            source_url=data.get("source_url"),
            include_subcategories=bool(data.get("include_subcategories", False)),
            closure_verified=bool(data.get("closure_verified", False)),
            member_node_ids=list(data.get("member_node_ids") or []),
            coverage_stats=dict(data.get("coverage_stats") or {}),
        )
    if ntype == GraphNodeType.ENTITY.value:
        return EntityNode(
            **common,
            subtype=str(data.get("subtype") or EntitySubtype.WIKI_ARTICLE.value),
            canonical_id=data.get("canonical_id"),
            aliases=list(data.get("aliases") or []),
            has_wikipedia=bool(data.get("has_wikipedia", False)),
            wiki_url=data.get("wiki_url"),
            wiki_title=data.get("wiki_title"),
            wiki_lang=data.get("wiki_lang"),
            wikidata_qid=data.get("wikidata_qid"),
            official_url=data.get("official_url"),
            grounding_status=str(
                data.get("grounding_status") or EntityGroundingStatus.WIKIPEDIA_CANONICAL.value
            ),
            identity_anchor=data.get("identity_anchor"),
            summary_citations=list(data.get("summary_citations") or []),
            attributes=list(data.get("attributes") or []),
            sections=list(data.get("sections") or []),
            related_entities=list(data.get("related_entities") or []),
            prose_word_count=int(data.get("prose_word_count") or 0),
            notes=str(data.get("notes") or ""),
        )
    if ntype == GraphNodeType.ARTIFACT.value:
        return ArtifactNode(
            **common,
            subtype=str(data.get("subtype") or "webpage"),
            original_url=data.get("original_url"),
            local_path=data.get("local_path"),
            sha256=data.get("sha256"),
            doc_id=data.get("doc_id"),
            char_count=int(data.get("char_count") or 0),
        )
    raise ValueError(f"Unknown node_type: {ntype!r}")


def write_nodes_jsonl(path: Path, nodes: Iterable[GraphNode]) -> int:
    """Persist a sequence of GraphNodes to UTF-8 JSONL."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for node in nodes:
            fh.write(json.dumps(jsonify(node.to_dict()), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_nodes_jsonl(path: Path) -> list[GraphNode]:
    """Load GraphNodes from UTF-8 JSONL."""
    import json

    out: list[GraphNode] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(node_from_dict(json.loads(line)))
    return out
