"""Unified graph edge definitions for SaC (Structural + Complex Single-Hop Heavy Edges).

Aligned with ModalSearcher's `synthesis/edges.py` and SaC's `nodes.py`:
- Structural edges (deterministic, zero LLM):
    * `CONTAINS_MEMBER`: CategoryNode -> EntityNode
    * `BACKED_BY_ARTIFACT`: CategoryNode/EntityNode -> ArtifactNode
    * `RELATED_ENTITY`: EntityNode -> EntityNode
- Core Heavy Edges:
    * `HEAVY_RELATION`: CategoryNode -> EntityNode (carrying archetype, executable
      scope_and_criteria, complete tri-state candidate_checks, reproducible
      computation_record, verification_checks, and shortcut_audit).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from .nodes import ArtifactNode, CategoryNode, EntityNode, GraphNodeType
from .schemas import (
    CandidateCheck,
    CandidateVerdict,
    RelationArchetype,
    ShortcutAudit,
    VerificationCheck,
    VerificationStatus,
    _dc_to_dict,
    jsonify,
    stable_hash,
    utc_now,
)


class EdgeType(str, Enum):
    CONTAINS_MEMBER = "contains_member"
    BACKED_BY_ARTIFACT = "backed_by_artifact"
    RELATED_ENTITY = "related_entity"
    ENTITY_TO_CATEGORY = "entity_to_category"
    HEAVY_RELATION = "heavy_relation"


class EdgeStatus(str, Enum):
    ACTIVE = "active"
    REJECTED = "rejected"
    STALE = "stale"


@dataclass(slots=True)
class EdgeSource:
    """Provenance of an edge and the builder/run that produced it."""

    source_type: str
    url: str | None = None
    source_id: str | None = None
    run_id: str | None = None
    builder: str | None = None
    raw_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EdgeSource | None":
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


@dataclass(slots=True)
class EvidenceRef:
    """Reference to an archived document/quote supporting an edge."""

    evidence_id: str | None = None
    doc_id: str | None = None
    artifact_node_id: str | None = None
    asset_uri: str | None = None
    url: str | None = None
    quote: str | None = None
    sha256: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceRef":
        return cls(
            evidence_id=data.get("evidence_id"),
            doc_id=data.get("doc_id"),
            artifact_node_id=data.get("artifact_node_id"),
            asset_uri=data.get("asset_uri"),
            url=data.get("url"),
            quote=data.get("quote"),
            sha256=data.get("sha256"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class Edge:
    """Directed relationship between two SaC graph nodes."""

    edge_id: str
    src_node_id: str
    dst_node_id: str
    edge_type: EdgeType
    relation: str
    src_node_type: str | None = None
    dst_node_type: str | None = None
    evidence_refs: list[EvidenceRef] = field(default_factory=list)
    source: EdgeSource | None = None
    confidence: float | None = None
    extractor: str | None = None
    # Heavy-Edge structured payload (populated when edge_type == EdgeType.HEAVY_RELATION)
    archetype: RelationArchetype | None = None
    scope_and_criteria: dict[str, Any] = field(default_factory=dict)
    candidate_checks: list[CandidateCheck] = field(default_factory=list)
    computation_record: dict[str, Any] = field(default_factory=dict)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    verification_checks: list[VerificationCheck] = field(default_factory=list)
    shortcut_audit: ShortcutAudit = field(default_factory=ShortcutAudit)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: EdgeStatus = EdgeStatus.ACTIVE
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def make_id(
        cls,
        src_node_id: str,
        dst_node_id: str,
        edge_type: EdgeType | str,
        relation: str,
        evidence_key: str | None = None,
    ) -> str:
        et = edge_type.value if isinstance(edge_type, EdgeType) else str(edge_type)
        return f"edge_{stable_hash(src_node_id, dst_node_id, et, relation, evidence_key)}"

    @classmethod
    def create(
        cls,
        src_node_id: str,
        dst_node_id: str,
        *,
        edge_type: EdgeType,
        relation: str,
        src_node_type: str | None = None,
        dst_node_type: str | None = None,
        evidence_refs: list[EvidenceRef] | None = None,
        source: EdgeSource | None = None,
        confidence: float | None = None,
        extractor: str | None = None,
        archetype: RelationArchetype | None = None,
        scope_and_criteria: dict[str, Any] | None = None,
        candidate_checks: list[CandidateCheck] | None = None,
        computation_record: dict[str, Any] | None = None,
        verification_status: VerificationStatus = VerificationStatus.PENDING,
        verification_checks: list[VerificationCheck] | None = None,
        shortcut_audit: ShortcutAudit | None = None,
        metadata: dict[str, Any] | None = None,
        evidence_key: str | None = None,
    ) -> "Edge":
        return cls(
            edge_id=cls.make_id(src_node_id, dst_node_id, edge_type, relation, evidence_key),
            src_node_id=src_node_id,
            dst_node_id=dst_node_id,
            edge_type=edge_type,
            relation=relation.strip(),
            src_node_type=src_node_type,
            dst_node_type=dst_node_type,
            evidence_refs=list(evidence_refs or []),
            source=source,
            confidence=confidence,
            extractor=extractor,
            archetype=archetype,
            scope_and_criteria=dict(scope_and_criteria or {}),
            candidate_checks=list(candidate_checks or []),
            computation_record=dict(computation_record or {}),
            verification_status=verification_status,
            verification_checks=list(verification_checks or []),
            shortcut_audit=shortcut_audit or ShortcutAudit(),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def create_heavy_relation(
        cls,
        category_node_id: str,
        dst_entity_node_id: str,
        *,
        archetype: RelationArchetype,
        relation_nl: str,
        scope_and_criteria: dict[str, Any],
        candidate_checks: list[CandidateCheck],
        computation_record: dict[str, Any] | None = None,
        evidence_refs: list[EvidenceRef] | None = None,
        verification_status: VerificationStatus = VerificationStatus.PENDING,
        verification_checks: list[VerificationCheck] | None = None,
        shortcut_audit: ShortcutAudit | None = None,
        source: EdgeSource | None = None,
        extractor: str = "low_salience_heavy_edge_builder",
        metadata: dict[str, Any] | None = None,
    ) -> "Edge":
        return cls.create(
            category_node_id,
            dst_entity_node_id,
            edge_type=EdgeType.HEAVY_RELATION,
            relation=relation_nl,
            src_node_type=GraphNodeType.CATEGORY.value,
            dst_node_type=GraphNodeType.ENTITY.value,
            evidence_refs=evidence_refs,
            source=source,
            extractor=extractor,
            archetype=archetype,
            scope_and_criteria=scope_and_criteria,
            candidate_checks=candidate_checks,
            computation_record=computation_record,
            verification_status=verification_status,
            verification_checks=verification_checks,
            shortcut_audit=shortcut_audit,
            metadata=metadata,
            evidence_key=archetype.value,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Edge":
        raw_arch = data.get("archetype")
        arch = RelationArchetype(raw_arch) if raw_arch else None
        raw_checks = [
            CandidateCheck(
                candidate_name=str(c.get("candidate_name") or ""),
                verdict=CandidateVerdict(str(c.get("verdict") or CandidateVerdict.INSUFFICIENT_EVIDENCE.value)),
                candidate_id=c.get("candidate_id"),
                extracted_value=c.get("extracted_value"),
                raw_quote=c.get("raw_quote"),
                source_url=c.get("source_url"),
                note=c.get("note"),
            )
            for c in (data.get("candidate_checks") or [])
        ]
        raw_vchecks = [
            VerificationCheck(
                name=str(v.get("name") or ""),
                passed=bool(v.get("passed")),
                detail=str(v.get("detail") or ""),
                score=v.get("score"),
                metadata=dict(v.get("metadata") or {}),
            )
            for v in (data.get("verification_checks") or [])
        ]
        sa_raw = data.get("shortcut_audit") or {}
        sa = ShortcutAudit(
            closed_book_solved=sa_raw.get("closed_book_solved"),
            direct_search_solved=sa_raw.get("direct_search_solved"),
            closed_book_answer=sa_raw.get("closed_book_answer"),
            direct_search_answer=sa_raw.get("direct_search_answer"),
            direct_search_query=sa_raw.get("direct_search_query"),
            detail=sa_raw.get("detail"),
        )
        return cls(
            edge_id=str(data["edge_id"]),
            src_node_id=str(data["src_node_id"]),
            dst_node_id=str(data["dst_node_id"]),
            edge_type=EdgeType(str(data["edge_type"])),
            relation=str(data.get("relation") or ""),
            src_node_type=data.get("src_node_type"),
            dst_node_type=data.get("dst_node_type"),
            evidence_refs=[EvidenceRef.from_dict(r) for r in (data.get("evidence_refs") or [])],
            source=EdgeSource.from_dict(data.get("source")),
            confidence=data.get("confidence"),
            extractor=data.get("extractor"),
            archetype=arch,
            scope_and_criteria=dict(data.get("scope_and_criteria") or {}),
            candidate_checks=raw_checks,
            computation_record=dict(data.get("computation_record") or {}),
            verification_status=VerificationStatus(
                str(data.get("verification_status") or VerificationStatus.PENDING.value)
            ),
            verification_checks=raw_vchecks,
            shortcut_audit=sa,
            metadata=dict(data.get("metadata") or {}),
            status=EdgeStatus(str(data.get("status") or EdgeStatus.ACTIVE.value)),
            created_at=str(data.get("created_at") or utc_now()),
            updated_at=str(data.get("updated_at") or utc_now()),
        )


def allowed_edge_types(src_node_type: str, dst_node_type: str) -> set[EdgeType]:
    """Advisory edge-type mapping for SaC node pairs."""
    mapping: dict[tuple[str, str], set[EdgeType]] = {
        ("category", "entity"): {EdgeType.CONTAINS_MEMBER, EdgeType.HEAVY_RELATION},
        ("entity", "category"): {EdgeType.ENTITY_TO_CATEGORY},
        ("category", "artifact"): {EdgeType.BACKED_BY_ARTIFACT},
        ("entity", "artifact"): {EdgeType.BACKED_BY_ARTIFACT},
        ("entity", "entity"): {EdgeType.RELATED_ENTITY},
    }
    return mapping.get((src_node_type, dst_node_type), set())


def build_structural_edges(
    category: CategoryNode,
    entities: Iterable[EntityNode],
    artifacts: Iterable[ArtifactNode],
    *,
    run_id: str | None = None,
) -> list[Edge]:
    """Deterministically materialize CONTAINS_MEMBER and BACKED_BY_ARTIFACT edges."""
    edges: list[Edge] = []
    art_by_uri: dict[str, ArtifactNode] = {}
    art_by_sha: dict[str, ArtifactNode] = {}
    for a in artifacts:
        if a.local_path:
            art_by_uri[str(Path(a.local_path).resolve()).lower()] = a
        if a.sha256:
            art_by_sha[a.sha256] = a

    for ent in entities:
        row_quote = ent.metadata.get("row_quote")
        ev_refs = []
        if category.source_url or row_quote:
            ev_refs.append(
                EvidenceRef(
                    url=category.source_url,
                    quote=str(row_quote)[:240] if row_quote else None,
                )
            )
        edges.append(
            Edge.create(
                category.node_id,
                ent.node_id,
                edge_type=EdgeType.CONTAINS_MEMBER,
                relation=f"member_of:{category.title or category.node_id}",
                src_node_type=GraphNodeType.CATEGORY.value,
                dst_node_type=GraphNodeType.ENTITY.value,
                evidence_refs=ev_refs,
                source=EdgeSource(
                    source_type=category.subtype,
                    url=category.source_url,
                    source_id=category.node_id,
                    run_id=run_id,
                    builder="structural_edge_builder",
                ),
                extractor="deterministic_membership",
                verification_status=VerificationStatus.VERIFIED,
                metadata={"entity_title": ent.title, "entity_subtype": ent.subtype},
            )
        )

        # Link EntityNode -> ArtifactNodes via its AssetRefs
        seen_art_ids: set[str] = set()
        for ref in ent.asset_refs:
            matched_art = None
            if ref.sha256 and ref.sha256 in art_by_sha:
                matched_art = art_by_sha[ref.sha256]
            elif ref.uri:
                matched_art = art_by_uri.get(str(Path(ref.uri).resolve()).lower())
            if matched_art is None or matched_art.node_id in seen_art_ids:
                continue
            seen_art_ids.add(matched_art.node_id)
            edges.append(
                Edge.create(
                    ent.node_id,
                    matched_art.node_id,
                    edge_type=EdgeType.BACKED_BY_ARTIFACT,
                    relation=f"backed_by:{ref.ref_type}",
                    src_node_type=GraphNodeType.ENTITY.value,
                    dst_node_type=GraphNodeType.ARTIFACT.value,
                    evidence_refs=[
                        EvidenceRef(
                            doc_id=matched_art.doc_id,
                            artifact_node_id=matched_art.node_id,
                            asset_uri=matched_art.local_path,
                            url=matched_art.original_url,
                            sha256=matched_art.sha256,
                        )
                    ],
                    source=EdgeSource(
                        source_type="asset_ref",
                        url=matched_art.original_url,
                        run_id=run_id,
                        builder="structural_edge_builder",
                    ),
                    extractor="deterministic_asset_link",
                    verification_status=VerificationStatus.VERIFIED,
                )
            )
    return edges


def write_edges_jsonl(path: Path, edges: Iterable[Edge]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for edge in edges:
            fh.write(json.dumps(jsonify(edge.to_dict()), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_edges_jsonl(path: Path) -> list[Edge]:
    out: list[Edge] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(Edge.from_dict(json.loads(line)))
    return out
