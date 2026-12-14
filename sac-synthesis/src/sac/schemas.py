"""Core data schemas for Complex Single-Hop (Heavy-Edge) synthesis and Paired Probe evaluation.

Design principles:
1. Metadata vs. payload separation: raw webpages/tables/files live in external assets
   referenced via AssetRef rather than being embedded inline in graph records.
2. Type-level role isolation: ProbePrompt (given to solver/teacher) is strictly separated
   from ProbeGold and oracle_evidence so answers and verifier hints cannot leak into prompts.
3. Tri-state candidate verification: satisfied / not_satisfied / insufficient_evidence.
   Missing evidence must never be conflated with negative evidence.
4. Full cost accounting: UsageMetrics explicitly tracks auxiliary LLM calls alongside
   primary agent tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(*parts: object, length: int = 16) -> str:
    payload = "||".join("" if part is None else str(part) for part in parts)
    return sha256(payload.encode("utf-8")).hexdigest()[:length]


def jsonify(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonify(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(key): jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonify(item) for item in value]
    return value


def _dc_to_dict(obj: Any) -> dict[str, Any]:
    return {f.name: jsonify(getattr(obj, f.name)) for f in fields(obj)}


class NodeType(str, Enum):
    ENTITY = "entity"
    SET = "set"
    ARTIFACT = "artifact"


class RelationArchetype(str, Enum):
    """Four intra-hop complexity archetypes orthogonal to serial chain depth."""

    CROSS_SOURCE_ALIGNMENT = "cross_source_alignment"
    STRUCTURED_ARTIFACT_SLICE = "structured_artifact_slice"
    CANDIDATE_FUNNEL = "candidate_funnel"
    COMPUTATION_AND_CONSTRAINT = "computation_and_constraint"
    OTHER = "other"


class CandidateVerdict(str, Enum):
    """Tri-state verdict required when checking set members or exclusions."""

    SATISFIED = "satisfied"
    NOT_SATISFIED = "not_satisfied"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class VerificationStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class ExecutionMode(str, Enum):
    STRONG_REACT = "strong_react"
    MINIMAL_SAC = "minimal_sac"


class BehaviorLabel(str, Enum):
    """Multi-label behavioral taxonomy for human trace auditing."""

    DIRECT_RETRIEVAL = "direct_retrieval"
    BASIC_ORCHESTRATION = "basic_orchestration"
    EVIDENCE_LOCATING = "evidence_locating"
    DATA_PROCESSING = "data_processing"
    FEEDBACK_DRIVEN_REVISION = "feedback_driven_revision"
    RESULT_DRIVEN_RETRIEVAL = "result_driven_retrieval"


class ProbeBucket(str, Enum):
    """Phase 1 paired-probe triage bucket."""

    A_BASELINE_EQUIVALENT = "A_baseline_equivalent"
    B_SAC_ADVANTAGE = "B_sac_advantage"
    C_CODING_TAX_FAILURE = "C_coding_tax_failure"
    D_BOTH_FAILED_OR_MATERIAL_ISSUE = "D_both_failed_or_material_issue"
    UNCLASSIFIED = "unclassified"


@dataclass(slots=True)
class AssetRef:
    """Pointer to an external raw payload (HTML, Markdown, CSV, JSON, screenshot)."""

    ref_type: str
    uri: str
    original_url: str | None = None
    sha256: str | None = None
    captured_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class EntityRef:
    """Stable reference to a concrete entity node."""

    entity_id: str
    name: str
    node_type: NodeType = NodeType.ENTITY
    canonical_url: str | None = None
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        name: str,
        *,
        canonical_url: str | None = None,
        aliases: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EntityRef":
        key = canonical_url or name.strip().lower()
        return cls(
            entity_id=f"entity_{stable_hash(key)}",
            name=name.strip(),
            canonical_url=canonical_url,
            aliases=aliases or [],
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class SetMember:
    """One member captured inside a SetNode snapshot."""

    member_id: str
    name: str
    url: str | None = None
    is_subcategory: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        name: str,
        *,
        url: str | None = None,
        is_subcategory: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> "SetMember":
        key = url or name.strip().lower()
        return cls(
            member_id=f"member_{stable_hash(key)}",
            name=name.strip(),
            url=url,
            is_subcategory=is_subcategory,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class SetNode:
    """First-class set node (e.g., Wikipedia Category, structured list, official registry)."""

    set_id: str
    name: str
    source_type: str
    source_url: str
    definition: str
    include_subcategories: bool = False
    members: list[SetMember] = field(default_factory=list)
    asset_refs: list[AssetRef] = field(default_factory=list)
    captured_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def member_count(self) -> int:
        return len(self.members)

    @classmethod
    def create(
        cls,
        name: str,
        *,
        source_type: str,
        source_url: str,
        definition: str,
        include_subcategories: bool = False,
        members: list[SetMember] | None = None,
        asset_refs: list[AssetRef] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "SetNode":
        return cls(
            set_id=f"set_{stable_hash(source_type, source_url, include_subcategories)}",
            name=name.strip(),
            source_type=source_type,
            source_url=source_url,
            definition=definition.strip(),
            include_subcategories=include_subcategories,
            members=members or [],
            asset_refs=asset_refs or [],
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        data = _dc_to_dict(self)
        data["node_type"] = NodeType.SET.value
        data["member_count"] = self.member_count
        return data


@dataclass(slots=True)
class EvidenceItem:
    """One traceable piece of open-web or structured evidence."""

    evidence_id: str
    url: str
    source_kind: str
    title: str | None = None
    locator: str | None = None
    quote: str | None = None
    asset_ref: AssetRef | None = None
    captured_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        url: str,
        *,
        source_kind: str,
        title: str | None = None,
        locator: str | None = None,
        quote: str | None = None,
        asset_ref: AssetRef | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "EvidenceItem":
        return cls(
            evidence_id=f"ev_{stable_hash(url, source_kind, locator, (quote or '')[:120])}",
            url=url,
            source_kind=source_kind,
            title=title,
            locator=locator,
            quote=quote,
            asset_ref=asset_ref,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class CandidateCheck:
    """Tri-state evaluation of one candidate within a set or comparison scope."""

    candidate_name: str
    verdict: CandidateVerdict
    candidate_id: str | None = None
    extracted_value: Any = None
    raw_quote: str | None = None
    source_url: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class VerificationCheck:
    """Atomic pass/fail check emitted by the independent Verifier."""

    name: str
    passed: bool
    detail: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class ShortcutAudit:
    """Multi-branch shortcut screening results."""

    closed_book_solved: bool | None = None
    direct_search_solved: bool | None = None
    closed_book_answer: str | None = None
    direct_search_answer: str | None = None
    direct_search_query: str | None = None
    detail: str | None = None

    @property
    def has_shortcut(self) -> bool | None:
        results = (self.closed_book_solved, self.direct_search_solved)
        if any(value is True for value in results):
            return True
        if all(value is False for value in results):
            return False
        return None

    def to_dict(self) -> dict[str, Any]:
        data = _dc_to_dict(self)
        data["has_shortcut"] = self.has_shortcut
        return data


@dataclass(slots=True)
class EvidenceBundle:
    """Role-isolated evidence views inspired by ModalSearcher's multi-view bundle."""

    oracle_evidence: list[EvidenceItem] = field(default_factory=list)
    verifier_evidence: list[EvidenceItem] = field(default_factory=list)
    computation_notes: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class HeavyEdgeRecord:
    """One verified (or candidate) complex single-hop relation record."""

    edge_id: str
    src_node_id: str
    src_node_type: NodeType
    dst_entity: EntityRef
    archetype: RelationArchetype
    relation_nl: str
    scope_and_criteria: dict[str, Any]
    set_node_id: str | None = None
    candidate_checks: list[CandidateCheck] = field(default_factory=list)
    computation_record: dict[str, Any] = field(default_factory=dict)
    evidence_bundle: EvidenceBundle = field(default_factory=EvidenceBundle)
    verification_status: VerificationStatus = VerificationStatus.PENDING
    verification_checks: list[VerificationCheck] = field(default_factory=list)
    shortcut_audit: ShortcutAudit = field(default_factory=ShortcutAudit)
    uncertainties: list[str] = field(default_factory=list)
    expected_processing_hypothesis: str | None = None
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        src_node_id: str,
        src_node_type: NodeType,
        dst_entity: EntityRef,
        *,
        archetype: RelationArchetype,
        relation_nl: str,
        scope_and_criteria: dict[str, Any],
        set_node_id: str | None = None,
        candidate_checks: list[CandidateCheck] | None = None,
        computation_record: dict[str, Any] | None = None,
        evidence_bundle: EvidenceBundle | None = None,
        uncertainties: list[str] | None = None,
        expected_processing_hypothesis: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "HeavyEdgeRecord":
        return cls(
            edge_id=f"hedge_{stable_hash(src_node_id, dst_entity.entity_id, archetype.value, relation_nl)}",
            src_node_id=src_node_id,
            src_node_type=src_node_type,
            dst_entity=dst_entity,
            archetype=archetype,
            relation_nl=relation_nl.strip(),
            scope_and_criteria=scope_and_criteria,
            set_node_id=set_node_id,
            candidate_checks=candidate_checks or [],
            computation_record=computation_record or {},
            evidence_bundle=evidence_bundle or EvidenceBundle(),
            uncertainties=uncertainties or [],
            expected_processing_hypothesis=expected_processing_hypothesis,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class ProbePrompt:
    """Strictly isolated solver input: contains ZERO gold answers or construction hints."""

    probe_id: str
    edge_id: str
    archetype: RelationArchetype
    question: str
    output_format_hint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        edge_id: str,
        *,
        archetype: RelationArchetype,
        question: str,
        output_format_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ProbePrompt":
        return cls(
            probe_id=f"probe_{stable_hash(edge_id, question.strip())}",
            edge_id=edge_id,
            archetype=archetype,
            question=question.strip(),
            output_format_hint=output_format_hint,
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class ProbeGold:
    """Answer key kept strictly separate from ProbePrompt during solver execution."""

    probe_id: str
    edge_id: str
    gold_answer: str
    acceptable_aliases: list[str] = field(default_factory=list)
    grading_notes: str | None = None
    key_source_urls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class UsageMetrics:
    """Complete cost and token accounting, explicitly including auxiliary model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    aux_input_tokens: int = 0
    aux_output_tokens: int = 0
    wall_time_s: float = 0.0
    turns: int = 0
    search_calls: int = 0
    fetch_calls: int = 0
    find_in_page_calls: int = 0
    code_exec_calls: int = 0
    code_error_count: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.aux_input_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.output_tokens + self.aux_output_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def to_dict(self) -> dict[str, Any]:
        data = _dc_to_dict(self)
        data["total_input_tokens"] = self.total_input_tokens
        data["total_output_tokens"] = self.total_output_tokens
        data["total_tokens"] = self.total_tokens
        return data


@dataclass(slots=True)
class TraceRecord:
    """Full reproducible trajectory for one (probe, execution_mode, model) run."""

    trace_id: str
    probe_id: str
    mode: ExecutionMode
    model_name: str
    final_answer: str | None = None
    finished_reason: str = "unknown"
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    metrics: UsageMetrics = field(default_factory=UsageMetrics)
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        probe_id: str,
        *,
        mode: ExecutionMode,
        model_name: str,
        run_tag: str = "default",
    ) -> "TraceRecord":
        ts = utc_now()
        return cls(
            trace_id=f"trace_{stable_hash(probe_id, mode.value, model_name, run_tag, ts)}",
            probe_id=probe_id,
            mode=mode,
            model_name=model_name,
            created_at=ts,
        )

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class CodeEvidenceSnippet:
    """Four-stage verifiable audit snippet: material -> code -> stdout -> subsequent use."""

    input_material_ref: str
    generated_code: str
    execution_output: str
    subsequent_usage: str
    turn_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)


@dataclass(slots=True)
class TraceAnnotation:
    """Human behavioral audit record for Phase 1 & Phase 2 analysis."""

    probe_id: str
    trace_id: str
    mode: ExecutionMode
    answer_correct: bool
    evidence_supported: bool
    code_ran_ok: bool | None = None
    code_output_used: bool | None = None
    behavior_labels: list[BehaviorLabel] = field(default_factory=list)
    snippets: list[CodeEvidenceSnippet] = field(default_factory=list)
    paired_bucket: ProbeBucket = ProbeBucket.UNCLASSIFIED
    notes: str = ""
    reviewer: str = ""
    annotated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)
