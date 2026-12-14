"""EntityNode -> CategoryNode edge construction with strict endpoint anonymity.

Completes the bidirectional SaC knowledge graph:
    Entity_0 --[ENTITY_TO_CATEGORY]--> CategoryNode --[HEAVY_RELATION]--> Entity_2

Supports two clean, domain-agnostic relation patterns:
1. `anchor_defines_set`: A scope-anchor entity (e.g., country `Armenia`, regulator
   `Central Bank of Armenia`, river `Nescopeck Creek`) maps anonymously to the closed set
   it defines (e.g., "all commercial banks operating in this country").
2. `member_lifts_to_set`: A non-target member entity inside the set (e.g., `Hoover Dam`)
   lifts anonymously to its closed set (e.g., "the group of power stations that, like this
   member, have held the record as the world's largest power station").

Strict anti-leakage guarantees:
- The `Edge.relation` NEVER names the starting entity (`src_node`) or any other member entity.
- When paired with a downstream `CategoryNode -> EntityNode` Heavy Edge, `src_entity != dst_entity`.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codex_researcher import (
    _find_codex_executable,
    _read_codex_user_defaults,
    parse_codex_jsonl_usage,
)
from .edges import Edge, EdgeSource, EdgeType, EvidenceRef, write_edges_jsonl
from .heavy_edge_builder import _clean_natural_set_phrase
from .nodes import CategoryNode, EntityNode, GraphNodeType, read_nodes_jsonl
from .schemas import VerificationCheck, VerificationStatus


# Patterns to detect natural scope anchors from Category titles like:
# "Banks in Armenia: Commercial banks", "National parks of Algeria", "Tributaries of Nescopeck Creek"
_ANCHOR_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"^(?P<head>.+?)\s+in\s+(?P<anchor>[A-Z][A-Za-z0-9\s\-']{2,40}?)(?:\s*\(.*\))?$"),
        "in",
        "this location",
    ),
    (
        re.compile(r"^(?P<head>.+?)\s+of\s+(?:the\s+)?(?P<anchor>[A-Z][A-Za-z0-9\s\-']{2,40}?)(?:\s*\(.*\))?$"),
        "of",
        "this entity",
    ),
]

_NON_ANCHOR_PHRASES = {
    "the world",
    "world",
    "history",
    "all time",
    "the united nations",
    "music",
    "film",
    "television",
}


_E2C_GENERIC_STOP = {
    "film", "films", "movie", "movies", "festival", "awards", "award", "annual",
    "international", "national", "world", "power", "station", "stations", "plant",
    "plants", "bank", "banks", "commercial", "central", "united", "states",
    "squad", "squads", "team", "club", "city", "river", "creek", "lake",
    "parks", "park", "republic", "kingdom", "league", "series", "season",
    "competition", "edition", "summer", "winter", "olympics", "group", "member",
    "members", "closed", "largest", "first", "second", "third", "north", "south",
    "east", "west", "state", "county", "province", "football", "soccer", "cup",
}

_E2C_META_ARTIFACT_TERMS = (
    "wikipedia", "infobox", "infoboxes", "encyclopedia", "encyclopaedia",
    "wiki page", "wiki article", "wiki list", "wiki table", "archived document",
    "local archive", "corpus", "category page", "list page",
)


def _check_e2c_anonymity(
    relation: str,
    *,
    src_entity_name: str,
    member_names: list[str],
    forbidden_anchor_tokens: list[str] | None = None,
) -> list[str]:
    """Ensure Entity->Category relation leaks neither the starting entity, its distinctive tokens,
    nor any set member, nor meta-corpus wording."""
    low = (relation or "").lower()
    leaked: list[str] = []

    # 1. Meta-corpus / artifact wording check
    for term in _E2C_META_ARTIFACT_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", low):
            leaked.append(f"meta_artifact_wording:{term}")

    # 2. Starting entity full name + distinctive tokens (including exact years in event anchors like "2025")
    src_clean = re.sub(r"\([^)]*\)", "", src_entity_name or "").strip()
    if len(src_clean) >= 4 and re.search(rf"\b{re.escape(src_clean.lower())}\b", low):
        leaked.append(f"src_entity:{src_entity_name}")
    else:
        for tok in re.split(r"[\s\-_/,:]+", src_clean):
            tl = tok.lower().strip("'\"")
            if len(tl) >= 4 and tl not in _E2C_GENERIC_STOP:
                if re.search(rf"\b{re.escape(tl)}\b", low):
                    leaked.append(f"src_token:{tok}")

    # 3. Optional extra forbidden anchor tokens (e.g. hide country/team name on member_lifts_to_set)
    for ftok in (forbidden_anchor_tokens or []):
        tl = ftok.lower().strip()
        if len(tl) >= 4 and tl not in _E2C_GENERIC_STOP:
            if re.search(rf"\b{re.escape(tl)}\b", low):
                leaked.append(f"anchor_token:{ftok}")

    # 4. Any member entity full name
    for name in member_names:
        clean = re.sub(r"\([^)]*\)", "", name or "").strip()
        if len(clean) >= 4 and re.search(rf"\b{re.escape(clean.lower())}\b", low):
            leaked.append(f"member:{name}")

    return leaked


def _infer_anchor_placeholder(anchor_name: str, head_phrase: str) -> str:
    hl = head_phrase.lower()
    al = anchor_name.lower()
    if any(k in al for k in ("creek", "river", "lake", "sea", "bay")):
        return "this waterway"
    if any(k in al for k in ("bank", "ministry", "commission", "agency", "university")):
        return "this institution"
    if any(k in hl for k in ("banks", "parks", "airports", "bridges", "elections", "constituencies", "establishments", "films", "stations")):
        return "this territory"
    return "this entity"


def extract_scope_anchor(
    category: CategoryNode,
    *,
    natural_set_phrase: str = "",
) -> tuple[EntityNode, str] | None:
    """Heuristically extract a scope-anchor EntityNode and anonymous `defines_set` relation if applicable."""
    raw_title = (category.title or "").strip()
    # Handle "Banks in Armenia: Commercial banks" -> inspect left side for anchor + right side for head
    sub_head = ""
    if ":" in raw_title:
        left, right = [p.strip() for p in raw_title.split(":", 1)]
        target_str = left
        sub_head = right
    else:
        target_str = raw_title

    cleaned = re.sub(r"^(?:category\s*:|list of|timeline of(?: the)?)\s+", "", target_str, flags=re.I).strip()
    for pat, prep, _ in _ANCHOR_PATTERNS:
        m = pat.match(cleaned)
        if not m:
            continue
        head = m.group("head").strip()
        anchor = m.group("anchor").strip()
        if anchor.lower() in _NON_ANCHOR_PHRASES or len(anchor) < 3:
            continue
        # Combine sub_head cleanly when descriptive (e.g. "Commercial banks" + "in this territory")
        entity_group = sub_head.lower() if (sub_head and len(sub_head.split()) <= 4) else head.lower()
        placeholder = _infer_anchor_placeholder(anchor, entity_group)
        relation = f"All {entity_group} {prep} {placeholder}."
        # Create canonical Wikipedia-linked anchor EntityNode
        slug = anchor.replace(" ", "_")
        anchor_node = EntityNode.from_wiki_article(
            title=anchor,
            wiki_url=f"https://en.wikipedia.org/wiki/{slug}",
            wiki_lang="en",
            summary=f"Scope anchor entity for category '{category.title}'.",
            metadata={"role": "category_scope_anchor", "anchored_category_id": category.node_id},
        )
        return anchor_node, relation

    # Pattern C: "<Tournament> squads: <Country/Team>" -> anchor = <Country/Team>
    if sub_head and re.search(r"\b(?:squads|rosters|delegations)\b$", cleaned, flags=re.I):
        anchor = sub_head.strip()
        if len(anchor) >= 3 and anchor.lower() not in _NON_ANCHOR_PHRASES:
            event_head = re.sub(r"\s+(?:squads|rosters|delegations)$", "", cleaned, flags=re.I).strip()
            relation = f"All squad members representing this team at the {event_head}."
            slug = anchor.replace(" ", "_")
            anchor_node = EntityNode.from_wiki_article(
                title=anchor,
                wiki_url=f"https://en.wikipedia.org/wiki/{slug}",
                wiki_lang="en",
                summary=f"Team/country scope anchor entity for category '{category.title}'.",
                metadata={"role": "category_scope_anchor", "anchored_category_id": category.node_id},
            )
            return anchor_node, relation

    # Pattern D: "<Festival / Awards Edition>: <Competition/Section>" -> anchor = <Festival / Awards Edition>
    if sub_head and re.search(r"\b(?:film festival|awards)\b", cleaned, flags=re.I):
        anchor = cleaned
        placeholder = "this festival" if "festival" in cleaned.lower() else "this awards ceremony"
        relation = f"All entries in the {sub_head.strip()} lineup of {placeholder}."
        slug = anchor.replace(" ", "_")
        anchor_node = EntityNode.from_wiki_article(
            title=anchor,
            wiki_url=f"https://en.wikipedia.org/wiki/{slug}",
            wiki_lang="en",
            summary=f"Event scope anchor entity for category '{category.title}'.",
            metadata={"role": "category_scope_anchor", "anchored_category_id": category.node_id},
        )
        return anchor_node, relation
    return None


@dataclass(slots=True)
class EntityToCategoryBundle:
    anchor_nodes: list[EntityNode]
    edges: list[Edge]


def build_entity_to_category_edges(
    category: CategoryNode,
    member_entities: list[EntityNode],
    *,
    natural_set_phrase: str = "",
    max_member_lifts: int = 4,
    excluded_member_ids: set[str] | None = None,
    run_id: str | None = None,
) -> EntityToCategoryBundle:
    """Build strictly anonymous EntityNode -> CategoryNode edges (anchor + member lifts)."""
    excluded = excluded_member_ids or set()
    member_names = [e.title or "" for e in member_entities if e.title]
    clean_phrase = _clean_natural_set_phrase(category.title or category.node_id, natural_set_phrase)

    anchor_nodes: list[EntityNode] = []
    edges: list[Edge] = []

    # 1. Pattern A: AnchorEntity --[defines_set]--> CategoryNode
    anchor_res = extract_scope_anchor(category, natural_set_phrase=natural_set_phrase)
    if anchor_res is not None:
        anchor_ent, anchor_rel = anchor_res
        leaked = _check_e2c_anonymity(anchor_rel, src_entity_name=anchor_ent.title or "", member_names=member_names)
        if not leaked:
            anchor_nodes.append(anchor_ent)
            edges.append(
                Edge.create(
                    anchor_ent.node_id,
                    category.node_id,
                    edge_type=EdgeType.ENTITY_TO_CATEGORY,
                    relation=anchor_rel,
                    src_node_type=GraphNodeType.ENTITY.value,
                    dst_node_type=GraphNodeType.CATEGORY.value,
                    evidence_refs=[
                        EvidenceRef(
                            url=category.source_url,
                            quote=f"Category scope: {category.title}",
                        )
                    ],
                    source=EdgeSource(
                        source_type="anchor_defines_set",
                        url=category.source_url,
                        source_id=category.node_id,
                        run_id=run_id,
                        builder="entity_to_category_builder",
                    ),
                    extractor="scope_anchor_extractor",
                    verification_status=VerificationStatus.VERIFIED,
                    verification_checks=[
                        VerificationCheck(
                            name="e2c_endpoint_anonymity",
                            passed=True,
                            detail="Verified anchor entity name and set members do not leak into relation.",
                        )
                    ],
                    metadata={
                        "e2c_pattern": "anchor_defines_set",
                        "src_entity_name": anchor_ent.title,
                        "dst_category_title": category.title,
                        "natural_set_phrase": clean_phrase,
                    },
                    evidence_key="anchor_defines_set",
                )
            )

    # 2. Pattern B: MemberEntity --[lifts_to_set]--> CategoryNode
    # Pick well-grounded members (preferring real Wikipedia entities with highest prose_word_count)
    eligible_members = [
        e for e in member_entities
        if e.node_id not in excluded
        and e.subtype in ("wiki_article", "mini_wiki")
        and (e.title or "").strip()
    ]
    eligible_members.sort(key=lambda e: (e.has_wikipedia, e.prose_word_count), reverse=True)

    # Build a clean anonymous lift wording that uniquely identifies the closed set without naming src_entity!
    lift_phrase = re.sub(r"^the\s+", "", clean_phrase, flags=re.I).strip() or clean_phrase
    lift_rel = f"The closed group of {lift_phrase} to which this member belongs."
    for ent in eligible_members[:max_member_lifts]:
        leaked = _check_e2c_anonymity(lift_rel, src_entity_name=ent.title or "", member_names=member_names)
        if leaked:
            continue
        edges.append(
            Edge.create(
                ent.node_id,
                category.node_id,
                edge_type=EdgeType.ENTITY_TO_CATEGORY,
                relation=lift_rel,
                src_node_type=GraphNodeType.ENTITY.value,
                dst_node_type=GraphNodeType.CATEGORY.value,
                evidence_refs=[
                    EvidenceRef(
                        url=category.source_url,
                        quote=str(ent.metadata.get("row_quote") or f"Member: {ent.title}")[:240],
                    )
                ],
                source=EdgeSource(
                    source_type="member_lifts_to_set",
                    url=category.source_url,
                    source_id=category.node_id,
                    run_id=run_id,
                    builder="entity_to_category_builder",
                ),
                extractor="member_lift_builder",
                verification_status=VerificationStatus.VERIFIED,
                verification_checks=[
                    VerificationCheck(
                        name="e2c_endpoint_anonymity",
                        passed=True,
                        detail="Verified starting member name and peer names do not leak into relation.",
                    )
                ],
                metadata={
                    "e2c_pattern": "member_lifts_to_set",
                    "src_entity_name": ent.title,
                    "dst_category_title": category.title,
                    "natural_set_phrase": clean_phrase,
                },
                evidence_key=f"member_lift:{ent.node_id}",
            )
        )

    return EntityToCategoryBundle(anchor_nodes=anchor_nodes, edges=edges)


def compose_two_hop_paths(
    e2c_edges: list[Edge],
    heavy_edges: list[Edge],
) -> list[dict[str, Any]]:
    """Compose valid leak-free 2-hop paths: Entity_0 --[E2C]--> CategoryNode --[HeavyEdge]--> Entity_2.

    Enforces `Entity_0 != Entity_2` (no trivial cycle back to the starting entity!).
    """
    paths: list[dict[str, Any]] = []
    for e1 in e2c_edges:
        if e1.edge_type != EdgeType.ENTITY_TO_CATEGORY:
            continue
        for e2 in heavy_edges:
            if e2.edge_type != EdgeType.HEAVY_RELATION:
                continue
            if e1.dst_node_id != e2.src_node_id:
                continue
            if e1.src_node_id == e2.dst_node_id:
                continue
            paths.append(
                {
                    "start_entity_id": e1.src_node_id,
                    "start_entity_name": e1.metadata.get("src_entity_name", e1.src_node_id),
                    "category_node_id": e1.dst_node_id,
                    "category_title": e1.metadata.get("dst_category_title", e1.dst_node_id),
                    "end_entity_id": e2.dst_node_id,
                    "end_entity_name": e2.metadata.get("dst_entity_name", e2.dst_node_id),
                    "hop1_pattern": e1.metadata.get("e2c_pattern"),
                    "hop1_edge_id": e1.edge_id,
                    "hop1_relation": e1.relation,
                    "hop2_style": e2.metadata.get("operator_family") or e2.metadata.get("relation_style"),
                    "hop2_edge_id": e2.edge_id,
                    "hop2_relation": e2.relation,
                }
            )
    return paths


# ---------------------------------------------------------------------------
# Lightweight LLM-backed natural EntityNode -> CategoryNode relation writer
# ---------------------------------------------------------------------------

E2C_WRITER_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["category_title", "edges"],
    "properties": {
        "category_title": {"type": "string"},
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "src_entity_id",
                    "src_entity_name",
                    "e2c_pattern",
                    "relation_nl",
                    "disambiguation_note",
                ],
                "properties": {
                    "src_entity_id": {"type": "string"},
                    "src_entity_name": {"type": "string"},
                    "e2c_pattern": {
                        "type": "string",
                        "enum": ["anchor_defines_set", "member_lifts_to_set"],
                    },
                    "relation_nl": {"type": "string"},
                    "disambiguation_note": {"type": "string"},
                },
            },
        },
    },
}


@dataclass(slots=True)
class E2CEdgeAudit:
    src_entity_id: str
    src_entity_name: str
    e2c_pattern: str
    relation_nl: str
    passed: bool
    reject_reasons: list[str]


@dataclass(slots=True)
class E2CWriterResult:
    job_dir: Path
    category: CategoryNode
    anchor_nodes: list[EntityNode]
    edges: list[Edge]
    audits: list[E2CEdgeAudit]
    edges_jsonl_path: Path
    report_md_path: Path
    exit_code: int
    elapsed_s: float
    usage: dict[str, Any]
    stderr_preview: str = ""


def select_e2c_candidates(
    category: CategoryNode,
    member_entities: list[EntityNode],
    *,
    max_member_lifts: int = 5,
    excluded_member_ids: set[str] | None = None,
) -> tuple[EntityNode | None, list[EntityNode]]:
    """Select the optional scope-anchor entity plus top well-grounded member entities."""
    excluded = excluded_member_ids or set()
    anchor_res = extract_scope_anchor(category)
    anchor_node = anchor_res[0] if anchor_res is not None else None

    eligible = [
        e for e in member_entities
        if e.node_id not in excluded
        and e.subtype in ("wiki_article", "mini_wiki")
        and (e.title or "").strip()
    ]
    eligible.sort(key=lambda e: (e.has_wikipedia, e.prose_word_count), reverse=True)
    return anchor_node, eligible[:max_member_lifts]


def _forbidden_member_lift_tokens(category: CategoryNode, anchor_node: EntityNode | None) -> list[str]:
    """Tokens that should NOT leak into `member_lifts_to_set` (e.g. country/team anchor or exact year)."""
    toks: list[str] = []
    if anchor_node and anchor_node.title:
        title = anchor_node.title.strip()
        # Hide exact 4-digit year from event anchors (e.g. '2025' from '2025 Cannes Film Festival')
        for yr in re.findall(r"\b(?:19|20)\d{2}\b", title):
            toks.append(yr)
        # If anchor is a territory/team/waterway/institution (not a festival/awards event), hide its proper tokens too
        if not re.search(r"\b(?:festival|awards)\b", title, flags=re.I):
            for t in re.split(r"[\s\-_/,:]+", title):
                if len(t) >= 4 and t.lower() not in _E2C_GENERIC_STOP:
                    toks.append(t)
    return toks


def build_e2c_writer_prompt(
    category: CategoryNode,
    anchor_node: EntityNode | None,
    member_candidates: list[EntityNode],
    *,
    natural_set_phrase: str = "",
) -> str:
    clean_phrase = _clean_natural_set_phrase(category.title or category.node_id, natural_set_phrase)
    cand_lines: list[str] = []
    if anchor_node is not None:
        cand_lines.append(
            f"  - `anchor_defines_set` | id=`{anchor_node.node_id}` | name=**{anchor_node.title}**"
        )
    for ent in member_candidates:
        cand_lines.append(
            f"  - `member_lifts_to_set` | id=`{ent.node_id}` | name=**{ent.title}**"
        )
    forbidden_hint = _forbidden_member_lift_tokens(category, anchor_node)
    forbidden_line = (
        f"- **EXTRA ANTI-LEAKAGE FOR `member_lifts_to_set`**: Do NOT include `{', '.join(forbidden_hint)}` inside `relation_nl` — "
        f"a solver who already knows the starting member will infer that country/year from the member itself!\n"
        if forbidden_hint
        else ""
    )

    return f"""You are a Knowledge-Graph Relation Writer crafting **natural, varied, strictly endpoint-anonymous `Entity -> Category` relationships**.

## Target Closed Category (SetNode)
- Category Title: {category.title}
- Definition: {category.definition}
- Natural Set Description (for your context ONLY — do NOT copy verbatim if it leaks anchor words!): {clean_phrase}

## Starting Entities ({len(cand_lines)} total)
{chr(10).join(cand_lines)}

## Strict Writing Rules (Verified by Automated Anti-Leakage Code!)
1. **Write ONE natural, unambiguous `relation_nl` for EVERY starting entity listed above** (preserve exact `src_entity_id`, `src_entity_name`, and `e2c_pattern`).
2. **Natural Linguistic Variety**: Do NOT copy-paste the exact same phrasing across all `member_lifts_to_set` edges! Vary phrasing naturally while keeping every description concise (12–30 words), crisp, and unambiguous.
3. **Strict Endpoint Anonymity (ZERO Leakage!)**:
   - NEVER mention `src_entity_name` or ANY distinctive word/year from `src_entity_name` inside `relation_nl`! Always refer to the starting entity anonymously (e.g., *"this country"*, *"this team"*, *"this festival"*, *"this player"*, *"this film"*, *"this power station"*, *"this member"*).
   - NEVER mention ANY member entity name from the set!
{forbidden_line}   - NEVER use meta-corpus / Wikipedia artifact words (`Wikipedia`, `list`, `table`, `category`, `infobox`, `archived`, `corpus`)!
4. **Unambiguous Target Set Boundary**:
   - Once a solver knows the starting entity, `relation_nl` MUST uniquely pin down this exact closed set (no ambiguity about which tournament, competition section, or institution scope).
   - Good `anchor_defines_set` examples:
     * (`Mexico` -> 2026 WC squad): *"The full squad of players selected to represent this nation at the 2026 FIFA World Cup."*
     * (`2025 Cannes Film Festival` -> In Competition): *"The official slate of feature films competing for the top prize in the main competition of this festival."*
   - Good `member_lifts_to_set` examples (notice BOTH member AND anchor country/year stay hidden!):
     * (`Raúl Jiménez` -> Mexico 2026 WC squad): *"The national team roster selected alongside this player for the 2026 FIFA World Cup."*
     * (`The Secret Agent` -> 2025 Cannes In Competition): *"The main-competition lineup of films vying for the Palme d'Or alongside this film in its competition year."*
     * (`Hoover Dam` -> Timeline of largest power plants): *"The group of power stations that, like this facility, have held the world record for electricity-generating capacity."*

Return ONLY valid JSON matching `--output-schema`.
"""


def validate_e2c_writer_output(
    raw_json: dict[str, Any],
    category: CategoryNode,
    anchor_node: EntityNode | None,
    member_entities: list[EntityNode],
    *,
    natural_set_phrase: str = "",
    run_id: str | None = None,
) -> tuple[list[Edge], list[E2CEdgeAudit]]:
    """Deterministic zero-trust validator for LLM-written Entity -> Category edges."""
    clean_phrase = _clean_natural_set_phrase(category.title or category.node_id, natural_set_phrase)
    member_by_id = {e.node_id: e for e in member_entities}
    member_by_name = {(e.title or "").strip().lower(): e for e in member_entities}
    all_member_names = [e.title or "" for e in member_entities if e.title]
    forbidden_lift_toks = _forbidden_member_lift_tokens(category, anchor_node)

    accepted: list[Edge] = []
    audits: list[E2CEdgeAudit] = []
    seen_src_ids: set[str] = set()

    for item in raw_json.get("edges") or []:
        raw_id = str(item.get("src_entity_id") or "").strip()
        raw_name = str(item.get("src_entity_name") or "").strip()
        pattern = str(item.get("e2c_pattern") or "").strip()
        rel_nl = str(item.get("relation_nl") or "").strip()
        disamb_note = str(item.get("disambiguation_note") or "").strip()

        reasons: list[str] = []
        src_ent: EntityNode | None = None
        if pattern == "anchor_defines_set":
            if anchor_node is not None and (
                raw_id == anchor_node.node_id or raw_name.lower() == (anchor_node.title or "").lower()
            ):
                src_ent = anchor_node
            else:
                reasons.append(f"unmatched_anchor_entity:{raw_name or raw_id}")
        elif pattern == "member_lifts_to_set":
            src_ent = member_by_id.get(raw_id) or member_by_name.get(raw_name.lower())
            if src_ent is None:
                reasons.append(f"entity_not_verified_member:{raw_name or raw_id}")
        else:
            reasons.append(f"invalid_e2c_pattern:{pattern}")

        if src_ent is not None and src_ent.node_id in seen_src_ids:
            reasons.append("duplicate_src_entity")

        if not rel_nl or len(rel_nl) < 15:
            reasons.append("relation_too_short_or_empty")
        elif len(rel_nl) > 300:
            reasons.append("relation_too_long")
        elif src_ent is not None:
            extra_forb = forbidden_lift_toks if pattern == "member_lifts_to_set" else None
            leaks = _check_e2c_anonymity(
                rel_nl,
                src_entity_name=src_ent.title or "",
                member_names=all_member_names,
                forbidden_anchor_tokens=extra_forb,
            )
            if leaks:
                reasons.append(f"e2c_leakage:{leaks}")

        passed = len(reasons) == 0 and src_ent is not None
        audits.append(
            E2CEdgeAudit(
                src_entity_id=src_ent.node_id if src_ent else raw_id,
                src_entity_name=src_ent.title if (src_ent and src_ent.title) else raw_name,
                e2c_pattern=pattern,
                relation_nl=rel_nl,
                passed=passed,
                reject_reasons=reasons,
            )
        )
        if not passed or src_ent is None:
            continue

        seen_src_ids.add(src_ent.node_id)
        ev_quote = (
            f"Category scope: {category.title}"
            if pattern == "anchor_defines_set"
            else str(src_ent.metadata.get("row_quote") or f"Verified member: {src_ent.title}")[:240]
        )
        accepted.append(
            Edge.create(
                src_ent.node_id,
                category.node_id,
                edge_type=EdgeType.ENTITY_TO_CATEGORY,
                relation=rel_nl,
                src_node_type=GraphNodeType.ENTITY.value,
                dst_node_type=GraphNodeType.CATEGORY.value,
                evidence_refs=[
                    EvidenceRef(
                        url=category.source_url,
                        quote=ev_quote,
                    )
                ],
                source=EdgeSource(
                    source_type=pattern,
                    url=category.source_url,
                    source_id=category.node_id,
                    run_id=run_id,
                    builder="e2c_llm_writer",
                ),
                extractor="e2c_llm_writer",
                verification_status=VerificationStatus.VERIFIED,
                verification_checks=[
                    VerificationCheck(
                        name="e2c_membership_and_anonymity",
                        passed=True,
                        detail="Verified entity ground-truth link, endpoint anonymity, and zero meta-corpus wording.",
                    )
                ],
                metadata={
                    "e2c_pattern": pattern,
                    "src_entity_name": src_ent.title,
                    "dst_category_title": category.title,
                    "natural_set_phrase": clean_phrase,
                    "disambiguation_note": disamb_note,
                    "writer": "llm_anonymous_e2c",
                },
                evidence_key=f"{pattern}:{src_ent.node_id}",
            )
        )

    return accepted, audits


def render_e2c_report(
    category: CategoryNode,
    edges: list[Edge],
    audits: list[E2CEdgeAudit],
    *,
    two_hop_paths: list[dict[str, Any]] | None = None,
) -> str:
    lines = [
        f"# Entity → Category Relation Report: {category.title}",
        "",
        f"- **CategoryNode**: `{category.node_id}`",
        f"- **Proposed E2C Edges**: **{len(audits)}** | **Verified & Accepted**: **{len(edges)}**",
        "",
        "## Verified `Entity → Category` Edges (Natural & Endpoint-Anonymous)",
    ]
    for idx, e in enumerate(edges, 1):
        pat = e.metadata.get("e2c_pattern", "")
        src_name = e.metadata.get("src_entity_name", e.src_node_id)
        note = e.metadata.get("disambiguation_note", "")
        lines.extend(
            [
                f"{idx}. **{src_name}** (`{pat}`) ──▶ `{category.title}`",
                f"   - **Anonymous Relation**: {e.relation}",
                f"   - **Boundary Note**: {note or '-'}",
            ]
        )
    rejected = [a for a in audits if not a.passed]
    if rejected:
        lines.extend(["", "## Rejected Proposals (Zero-Trust Anti-Leakage Gate)"])
        for a in rejected:
            lines.append(
                f"- **{a.src_entity_name}** (`{a.e2c_pattern}`): rejected for `{', '.join(a.reject_reasons)}` | draft=*{a.relation_nl}*"
            )
    if two_hop_paths:
        lines.extend(["", f"## Sample Composed 2-Hop Paths ({len(two_hop_paths)} total)"])
        for p in two_hop_paths[:6]:
            lines.append(
                f"- **{p['start_entity_name']}** ──[{p['hop1_relation']}]──▶ `{p['category_title']}` ──[{p['hop2_relation']}]──▶ **{p['end_entity_name']}**"
            )
    lines.append("")
    return "\n".join(lines)


class EntityToCategoryWriterRunner:
    """Lightweight single-turn Codex runner writing natural, anonymous Entity -> Category edges."""

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        ignore_user_config: bool = True,
        ephemeral: bool = True,
        timeout_s: int = 180,
    ) -> None:
        default_model, _ = _read_codex_user_defaults()
        self.codex_bin = codex_bin or _find_codex_executable()
        self.model = model or default_model
        self.ignore_user_config = ignore_user_config
        self.ephemeral = ephemeral
        self.timeout_s = timeout_s

    def run(
        self,
        *,
        snapshot_nodes_jsonl: Path,
        job_dir: Path,
        max_member_lifts: int = 5,
        natural_set_phrase: str = "",
        heavy_edges: list[Edge] | None = None,
        run_id: str | None = None,
    ) -> E2CWriterResult:
        job_dir.mkdir(parents=True, exist_ok=True)
        all_nodes = read_nodes_jsonl(snapshot_nodes_jsonl)
        categories = [n for n in all_nodes if isinstance(n, CategoryNode)]
        entities = [n for n in all_nodes if isinstance(n, EntityNode)]
        if not categories:
            raise ValueError(f"No CategoryNode found in {snapshot_nodes_jsonl}")
        category = categories[0]

        anchor_node, member_cands = select_e2c_candidates(
            category, entities, max_member_lifts=max_member_lifts
        )
        schema_path = job_dir / "e2c_schema.json"
        schema_path.write_text(json.dumps(E2C_WRITER_OUTPUT_SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_out_path = job_dir / "raw_e2c_edges.json"
        prompt = build_e2c_writer_prompt(
            category,
            anchor_node,
            member_cands,
            natural_set_phrase=natural_set_phrase,
        )
        (job_dir / "e2c_prompt.md").write_text(prompt, encoding="utf-8")

        cmd: list[str] = [
            self.codex_bin,
            "exec",
            "--skip-git-repo-check",
            "-C",
            str(job_dir),
            "-s",
            "read-only",
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(raw_out_path),
        ]
        if self.ignore_user_config:
            cmd.append("--ignore-user-config")
            cmd.extend(["-c", "features.respect_system_proxy=true"])
        if self.ephemeral:
            cmd.append("--ephemeral")
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.append("-")

        events_path = job_dir / "codex_e2c_events.jsonl"
        stderr_path = job_dir / "codex_e2c_stderr.log"
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=self.timeout_s,
            cwd=str(job_dir),
        )
        elapsed = round(time.monotonic() - t0, 2)
        events_path.write_text(proc.stdout or "", encoding="utf-8")
        stderr_path.write_text(proc.stderr or "", encoding="utf-8")
        usage = parse_codex_jsonl_usage(events_path)

        edges: list[Edge] = []
        audits: list[E2CEdgeAudit] = []
        edges_jsonl_path = job_dir / "e2c_edges.jsonl"
        report_md_path = job_dir / "e2c_report.md"

        if raw_out_path.exists():
            raw_json = json.loads(raw_out_path.read_text(encoding="utf-8"))
            edges, audits = validate_e2c_writer_output(
                raw_json,
                category,
                anchor_node,
                entities,
                natural_set_phrase=natural_set_phrase,
                run_id=run_id,
            )
            write_edges_jsonl(edges_jsonl_path, edges)
            two_hop = compose_two_hop_paths(edges, heavy_edges or []) if heavy_edges else []
            if two_hop:
                (job_dir / "two_hop_paths.json").write_text(
                    json.dumps(two_hop, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            report_md_path.write_text(
                render_e2c_report(category, edges, audits, two_hop_paths=two_hop),
                encoding="utf-8",
            )

        return E2CWriterResult(
            job_dir=job_dir,
            category=category,
            anchor_nodes=[anchor_node] if anchor_node else [],
            edges=edges,
            audits=audits,
            edges_jsonl_path=edges_jsonl_path,
            report_md_path=report_md_path,
            exit_code=proc.returncode,
            elapsed_s=elapsed,
            usage=usage,
            stderr_preview=(proc.stderr or "")[:600],
        )
