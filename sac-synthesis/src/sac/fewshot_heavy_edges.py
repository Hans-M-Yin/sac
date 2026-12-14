"""Few-Shot Guided Open Heavy-Edge Generator with Zero-Trust Tri-State Validation,
Bidirectional Anonymity Guard, Construction-Trace Coding Pre-Review, and E2C Integration.

Design philosophy:
- Instead of locking relations into a rigid fixed set of hardcoded Python templates,
  we provide 8 diverse, endpoint-anonymous, zero-fingerprint Few-Shot examples in the
  prompt as inspiration, letting the Research Agent adapt naturally to each CategoryNode
  (choosing or inventing the 2–4 cleanest, most coding-worthy relations that fit the set).
- The Agent self-verifies uniqueness across all N members with Python in the workspace.
- Our external deterministic validator enforces 3 universal, template-free invariants:
    1. Zero-trust verbatim quote grounding (`doc_id` + `verbatim_quote` + ±450-char
       shared-doc entity co-occurrence guard + deterministic closed-registry absence proof).
    2. Complete tri-state uniqueness (1 `satisfied` == dst_entity, N-1 `not_satisfied`,
       0 `insufficient_evidence` masquerading as exclusion).
    3. Bidirectional anonymity & anti-fingerprint (`_check_bidirectional_leakage`: leaks
       neither start CategoryNode nor any member entity nor exact dates/codes).
- Also parses `codex_events.jsonl` to produce a Construction-Trace Coding Pre-Review so
  humans can inspect how the Agent verified the relations and whether coding was genuinely useful.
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
from .edges import (
    Edge,
    EdgeSource,
    EdgeType,
    EvidenceRef,
    build_structural_edges,
    write_edges_jsonl,
)
from .entity_to_category import build_entity_to_category_edges, compose_two_hop_paths
from .evidence_store import EvidenceVault
from .heavy_edge_builder import (
    HeavyEdgeDiscoveryRunner,
    _check_bidirectional_leakage,
    _clean_natural_set_phrase,
)
from .low_salience_table import DocTextIndex
from .mini_wiki_validator import (
    COOCCURRENCE_WINDOW_CHARS,
    MIN_QUOTE_CHARS,
    _entity_anchor_tokens,
    _norm_for_substring,
)
from .nodes import ArtifactNode, CategoryNode, EntityNode
from .schemas import (
    CandidateCheck,
    CandidateVerdict,
    RelationArchetype,
    VerificationCheck,
    VerificationStatus,
)


FEWSHOT_EDGES_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "category_title",
        "natural_set_phrase",
        "temporal_anchor",
        "external_source_attempt",
        "shared_sources_used",
        "excluded_noise_entities",
        "edges",
    ],
    "properties": {
        "category_title": {"type": "string"},
        "natural_set_phrase": {"type": "string"},
        "temporal_anchor": {"type": "string"},
        "external_source_attempt": {"type": "string"},
        "shared_sources_used": {"type": "array", "items": {"type": "string"}},
        "excluded_noise_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["entity_name", "reason"],
                "properties": {
                    "entity_name": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "relation_style",
                    "archetype",
                    "primary_attribute_dimension",
                    "is_numeric_edge",
                    "stability_type",
                    "runner_up_gap_note",
                    "dst_entity_id",
                    "dst_entity_name",
                    "relation_nl",
                    "coding_suitability_rationale",
                    "verification_script_summary",
                    "candidate_checks",
                ],
                "properties": {
                    "relation_style": {"type": "string"},
                    "archetype": {
                        "type": "string",
                        "enum": [
                            "cross_source_alignment",
                            "structured_artifact_slice",
                            "candidate_funnel",
                            "computation_and_constraint",
                            "other",
                        ],
                    },
                    "primary_attribute_dimension": {"type": "string"},
                    "is_numeric_edge": {"type": "boolean"},
                    "stability_type": {
                        "type": "string",
                        "enum": ["static_fact", "frozen_snapshot_metric"],
                    },
                    "runner_up_gap_note": {"type": "string"},
                    "dst_entity_id": {"type": "string"},
                    "dst_entity_name": {"type": "string"},
                    "relation_nl": {"type": "string"},
                    "coding_suitability_rationale": {"type": "string"},
                    "verification_script_summary": {"type": "string"},
                    "candidate_checks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "entity_id",
                                "entity_name",
                                "verdict",
                                "extracted_value",
                                "doc_id",
                                "verbatim_quote",
                                "is_closed_registry_absence",
                                "note",
                            ],
                            "properties": {
                                "entity_id": {"type": "string"},
                                "entity_name": {"type": "string"},
                                "verdict": {
                                    "type": "string",
                                    "enum": [
                                        "satisfied",
                                        "not_satisfied",
                                        "insufficient_evidence",
                                    ],
                                },
                                "extracted_value": {"type": "string"},
                                "doc_id": {"type": "string"},
                                "verbatim_quote": {"type": "string"},
                                "is_closed_registry_absence": {"type": "boolean"},
                                "note": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}


FEWSHOT_SEMANTIC_EXAMPLES = """
## Few-Shot Inspiration Library — Pure Semantic & Relational Mode (Zero Math/Date-Arithmetic!)
Notice FOUR core principles across EVERY strong example below:
(a) **Pure Semantic & Relational Focus**: ALL proposed edges MUST be **rich semantic / relational Heavy Edges** (`is_numeric_edge=false`) — grounded in real-world biographies, geography, career trajectories, institutional/production histories, or shared affiliations across members! **NEVER** propose arithmetic means, medians, adjacent numerical gaps, or pure calendar-date arithmetic in this mode!
(b) **Multi-Dimension Diversity**: The proposed edges MUST cover **at least 3 distinct `primary_attribute_dimension`s** (e.g., birthplace-position network, cross-national youth/senior career, club/collaborator affiliation network, production/institutional history).
(c) **Set-Level Global Coupling & Bidirectional Anonymity**: ALWAYS refer to the set ONLY as `"this set"` / `"members of this set"` (NEVER name the set, its country/event/year, or any member, and NEVER use exact `YYYY-MM-DD` dates or unrounded 4+ digit fingerprints). Prefer globally coupled relations or multi-fact semantic networks that cannot be answered by 1 trivial headline Google search!
(d) **Timeless Hard Facts & Cross-Source Robustness**: Prefer static, objective real-world facts (birthplace country/city, career clubs/leagues, youth/senior national team history, director/writer/composer credits, sovereign countries, official registry membership) over drifting live counters or subjective editorial sub-labels.

### Strong Pure-Semantic Patterns:
1. **[semantic_intra_set_network | non-numeric / real-world affiliation join]**:
   - *"Within this set, the unique defender who shares his birth city with a goalkeeper in this set."*
   - *"Within this set, the unique member whose listed city shares its name with the listed city of two other members, both located in a different country from it."*
   - *"Within this set, the unique member who, by the time this roster was announced, had played senior club football for a club also represented by another member of this set who played under-20 international football for two different countries."*
2. **[semantic_profile_contrast | non-numeric / biographical-geographical]**:
   - *"Within this set, the unique member who played senior international football for another country whose under-20 team he and another member of this set both represented."*
   - *"Within this set, the unique member directed by someone whose nationality differs from the film's primary dialogue language and whose production involves more than one country."*
3. **[biographical_or_institutional_semantics | non-numeric / multi-attribute real-world profile]**:
   - *"Within this set, the unique member whose director is also credited as the sole screenwriter and whose production involves only a single country."*
   - *"Within this set, the unique member whose senior club career spans clubs in at least three different countries and who never played for a club in the capital city of the represented country."*
4. **[implicit_frequency_semantics | non-numeric / set-level grouping]**:
   - *"Within this set, the unique member whose dialogue includes both of the languages tied for the greatest number of appearances across members."*
   - *"Within the largest operational status group in this set, the unique member located in Europe."*
5. **[cross_source_semantic_alignment | non-numeric / cross-source]**:
   - *"Within this set, the unique member not listed in the current official regulatory directory."*
   - *"Within this set, the unique member whose corporate legal form in historical records differs from the current official registry."*

### ❌ Anti-Patterns (AVOID in Semantic Mode!):
- ❌ **NO math / date-arithmetic puzzles**: Do NOT propose mean/median proximity, adjacent numeric/date gaps, or birthday-pair age comparisons in Semantic Mode!
- ❌ **NO single-entity 1-search headline trivia**: AVOID obvious 1-query facts easily answered without inspecting the other N-1 members.
- ❌ **NO unanchored drifting live counters** and **NO fragile editorial/soft-taxonomy tags** (e.g., dialect splits like `German` + `Low German`, or fine-grained secondary role tags like `both centre-back and right-back`).
""".strip()


FEWSHOT_COMPUTE_EXAMPLES = """
## Few-Shot Inspiration Library — Quantitative & Computational Mode (Coding-Heavy Aggregation!)
Notice FOUR core principles across EVERY strong example below:
(a) **Pure Quantitative / Computational Focus**: ALL (or at least 3 of 4) proposed edges MUST require **programmatic aggregation, sorting, exact arithmetic, ratio/duration computation, or set-wide statistical comparison** across all N members!
(b) **Multi-Dimension Diversity (CRITICAL — Do NOT Repeat One Field!)**: The proposed edges MUST span **at least 2–3 distinct quantitative/temporal/metric `primary_attribute_dimension`s** (e.g., construction duration / opening year / installed capacity / unit count; OR runtime / premiere timing / country-count / box-office; OR birth date / height / senior-debut year / tournament-snapshot caps). **NEVER** build more than 1–2 edges on `date_of_birth` (or any other single numeric/date field)!
(c) **Strong Safety Margins & Global Coupling**: Every numeric/statistical edge MUST depend on all (or a large cohort of) members so it cannot be sniped by 1 search, AND MUST have a **clear winner-vs-runner-up safety margin** documented in `runner_up_gap_note` so minor cross-source rounding differences cannot flip the winner!
(d) **Bidirectional Anonymity & No Fingerprints**: ALWAYS refer to the set ONLY as `"this set"` / `"members of this set"` — NEVER name the set, its country/event/year, or any member, NEVER use exact `YYYY-MM-DD` dates or unrounded 4+ digit numbers (only coarse 5-year/decade boundaries like `1940` or `1995` when needed), and NEVER use drifting live counters unless anchored anonymously to a publicly frozen snapshot (*"entering that tournament"*).

### Strong Quantitative & Computational Patterns:
1. **[maximum_adjacent_gap | numeric]**:
   - *"Among members of this set, the one whose running time exceeds the next shorter running time in the set by the largest margin."*
   - *"Within this set, the younger member of the pair separated by the largest gap between consecutive birth dates in chronological order."*
2. **[distribution_anchored | numeric]**:
   - *"Among members of this set, the one whose running time is closest to the arithmetic mean running time of the entire set."*
   - *"Among members of this set outside Russia, the one whose opening year is closest to the group's average opening year."*
3. **[derived_duration_or_ratio | numeric]**:
   - *"Among members of this set opened in or after 1940, the one with the longest construction duration (opening year minus construction start year)."*
   - *"Among members of this set with fewer senior caps than the median entering that tournament, the one with the highest goals per cap entering that tournament."*
4. **[implicit_second_order_count_or_rank | numeric/hybrid]**:
   - *"Within this set, the only member born in the most common birth year whose birth month is shared with no other member of this set."*
   - *"Within this set, the younger of the only two members who share a birthday by month and day."*
5. **[filtered_order_stat_or_composite | numeric]**:
   - *"Among members of this set located in Europe, the one with the second-highest installed capacity."*
   - (Use at most 1 simple `2nd_highest` / `2nd_lowest` edge — combine with gap, mean/median, derived duration/ratio, or second-order frequency!)

### ❌ Anti-Patterns (AVOID in Compute Mode!):
- ❌ **Monotonous single-field collapse**: NEVER build all 4 edges on `date_of_birth` alone (spread across height, debut year, birth year, runtime, capacity, duration, counts, etc.!).
- ❌ **Unanchored drifting live counters**: NEVER use an active player/org's live career totals unless taken from a publicly frozen snapshot AND anchored anonymously in `relation_nl` (*"entering that tournament"*).
- ❌ **Razor-thin numerical ties**: Reject any candidate whose winner-vs-runner-up gap could flip under minor cross-source differences.
""".strip()


# Backward-compatible alias
FEWSHOT_RELATION_EXAMPLES = FEWSHOT_SEMANTIC_EXAMPLES


def build_fewshot_heavy_edge_prompt(
    category: CategoryNode,
    corpus_index: list[dict[str, Any]],
    *,
    target_edge_count: int = 4,
    mode: str = "semantic",
) -> str:
    clean_mode = (mode or "semantic").strip().lower()
    if clean_mode not in ("semantic", "compute"):
        raise ValueError(f"Unsupported Few-Shot mode {mode!r}; expected 'semantic' or 'compute'.")

    ent_lines = "\n".join(
        f"  - `{item['entity_id']}` | **{item['entity_name']}** (`{item['subtype']}`) | local_docs={item['local_doc_ids']} | url={item.get('url') or '-'}"
        for item in corpus_index
    )

    if clean_mode == "semantic":
        role_tagline = "semantically rich, diverse, timeless, cross-source-robust, non-arithmetic `Category -> Entity` Heavy-Edge relationships"
        examples_block = FEWSHOT_SEMANTIC_EXAMPLES
        workspace_tip = (
            "1. Start by inspecting **`infobox_summary.json`** and **reading full biographical/article prose in `corpus/src_NNN.txt`** — "
            "the richest semantic facts (career clubs, youth/senior international appearances, birthplace countries, historical background, "
            "shared collaborators, parent companies) live in the article text and structured tables!"
        )
        quota_bullets = f"""   - **Pure Semantic Focus**: ALL {target_edge_count} edges MUST be **rich semantic / relational Heavy Edges** (`is_numeric_edge=false`, ZERO arithmetic means, medians, adjacent numeric/date gaps, or birthday-math puzzles!).
   - **Strict Semantic-Dimension Diversity**: Your {target_edge_count} edges MUST span **at least 3 distinct `primary_attribute_dimension`s** (e.g., `birth_city_and_position_network`, `international_youth_and_senior_career`, `senior_club_affiliation_network`, `director_and_production_semantics`)."""
    else:
        role_tagline = "globally-coupled, multi-dimension, cross-source-robust, computationally rich `Category -> Entity` Heavy-Edge relationships"
        examples_block = FEWSHOT_COMPUTE_EXAMPLES
        workspace_tip = (
            "1. Start by inspecting **`infobox_summary.json`** and `corpus/src_NNN.txt` to inventory ALL reliable static quantitative, "
            "temporal, count, and measurement fields across the entire set (e.g. years, durations, heights, runtimes, capacities, multi-value counts)."
        )
        quota_bullets = f"""   - **Quantitative & Computational Focus**: At least **{max(2, target_edge_count - 1)} of {target_edge_count}** edges MUST be **globally-coupled quantitative / computational Heavy Edges** (`is_numeric_edge=true`, e.g., adjacent gaps, distribution-anchored mean/median proximity, derived durations/ratios, or second-order frequency/ranking).
   - **Strict Metric-Dimension Diversity**: Your {target_edge_count} edges MUST span **at least 2–3 distinct `primary_attribute_dimension`s** (NEVER build more than 1–2 edges on `date_of_birth` or any single numeric field!). Always report the exact winner-vs-runner-up safety margin in `runner_up_gap_note` and avoid razor-thin ties."""

    return f"""You are a rigorous Open-Web Research & Knowledge-Graph Synthesis Agent designing **{role_tagline}**.

## Category (SetNode) Context
- Category Title: {category.title}
- Definition: {category.definition}
- Source URL: {category.source_url or ''}
- Generation Mode: `{clean_mode}`

## Entities in Snapshot ({len(corpus_index)} total)
{ent_lines}

## Local Workspace & External Authoritative Source Quota
{workspace_tip}
2. **External Source Effort (Do NOT Skip Without Checking!)**: You have `sac_tool.py` (`fetch`, `batch_fetch`, `read`, `find`, `list`) AND live web search. Check whether **1 shared authoritative external source** (e.g., official federation/tournament roster, central bank registry, official awards/box-office list) can be fetched & archived via `sac_tool.py fetch` (keep to **≤2 external fetches and ≤10 shell commands total**).
   - You MUST record what you tried and what `doc_id` you archived (or why no suitable external source existed) in `external_source_attempt`.

{examples_block}

## Strict Construction & Self-Verification Requirements
1. **Clean Parsing Noise**: Put any stray non-member entry (e.g., footnote links) in `excluded_noise_entities` and omit it from `candidate_checks`.
2. **Propose {target_edge_count} Diverse, Globally-Coupled, Cross-Source-Robust Heavy Edges (Distinct Targets!)**:
{quota_bullets}
   - **Global Coupling & Distinct Targets**: Target **distinct `dst_entity_id`s** and avoid 1-search single-entity headline trivia.
   - Prefer `stability_type="static_fact"`. If you use a `frozen_snapshot_metric`, anchor it anonymously inside `relation_nl` (e.g., *"entering that tournament"* or *"at the time this roster was announced"*).
   - Avoid fragile editorial/soft-taxonomy tags (dialect splits, fine-grained secondary positions, subjective genres). Document uniqueness or numerical margin in `runner_up_gap_note`.
   - Fill `natural_set_phrase` with a natural plural noun phrase WITHOUT a leading `"the "` (for metadata ONLY — never put it inside `relation_nl`!).
3. **MANDATORY Bidirectional Anonymity, No Fingerprints, & No Meta-Corpus Wording (Checked by Automated Code!)**:
   - Every `relation_nl` MUST refer to the start set ONLY as `"this set"` / `"members of this set"` / `"this group"`.
   - **NEVER** include the Category title, country/event/year anchor words from the Category title, specific external institution names (say `"current official registry"` or `"official tournament roster"` instead), ANY member/target entity name, ANY exact `YYYY-MM-DD` date, or ANY unrounded 4+ digit numeric fingerprint (use coarse 5-year/decade boundaries like `1940` or `1995` only if needed!).
   - **NEVER** condition on data-artifact metadata such as `"whose encyclopedia infoboxes list..."`, `"whose Wikipedia page mentions..."`, `"in the archived document"`, or `"in the corpus"`! Every condition MUST be a real-world domain property.
4. **MANDATORY Python Self-Verification Across ALL Active Members**:
   - Write and run a compact Python verification script over `corpus/src_NNN.txt` (and any `docs/doc_NNN.txt`) to:
     (a) compute and prove **EXACTLY 1** active member has `verdict="satisfied"` (matching `dst_entity_id`), **ALL other N-1 active members** have `verdict="not_satisfied"`, and **0** active members have `verdict="insufficient_evidence"`;
     (b) verify EVERY `verbatim_quote` (≥12 chars) appears **character-for-character** inside its cited `doc_id` file (and within ±450 chars of the entity name on shared multi-entity docs, unless `is_closed_registry_absence=true` where the entity name is genuinely absent from an archived complete registry!).
   - Summarize your Python verification logic concisely in `verification_script_summary`, and explain in `coding_suitability_rationale` why solving this relation over the open web naturally benefits from Search as Code.

Return ONLY valid JSON matching `--output-schema`.
"""


def extract_construction_trace_summary(events_path: Path) -> dict[str, Any]:
    """Summarize Python & tool actions from `codex_events.jsonl` for coding-suitability pre-review."""
    if not events_path.exists():
        return {"command_count": 0, "python_command_count": 0, "detected_ops": [], "sample_scripts": []}

    commands: list[str] = []
    web_searches = 0
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            itype = str(item.get("type") or "")
            if itype == "command_execution":
                commands.append(str(item.get("command") or ""))
            elif itype == "web_search":
                web_searches += 1

    py_cmds = [c for c in commands if "python" in c.lower()]
    joined_py = "\n".join(py_cmds).lower()
    detected_ops: list[str] = []
    op_checks = [
        ("batch_corpus_loop", any(k in joined_py for k in ("for ", "glob(", "corpus_index", "infobox_summary"))),
        ("regex_or_text_parsing", any(k in joined_py for k in ("import re", "re.search", "re.findall", "split("))),
        ("grouping_or_counter", any(k in joined_py for k in ("counter", "groupby", "setdefault", "defaultdict"))),
        ("sorting_or_ranking", any(k in joined_py for k in ("sorted(", ".sort("))),
        ("math_or_statistics", any(k in joined_py for k in ("mean", "median", "statistics", "sum(", "abs("))),
        ("external_web_fetch", any("sac_tool.py" in c and "fetch" in c for c in commands)),
    ]
    for label, hit in op_checks:
        if hit:
            detected_ops.append(label)

    # Keep top 2 longest Python verification commands (trimmed cleanly) for human pre-review
    sample_scripts = [c.strip()[:600] for c in sorted(py_cmds, key=len, reverse=True)[:2]]
    return {
        "command_count": len(commands),
        "python_command_count": len(py_cmds),
        "web_searches": web_searches,
        "detected_ops": detected_ops,
        "sample_scripts": sample_scripts,
    }


@dataclass(slots=True)
class FewShotEdgeAudit:
    raw_style: str
    dst_entity_name: str
    relation_nl: str
    passed: bool
    reject_reasons: list[str]
    grounded_checks: int
    total_checks: int


@dataclass(slots=True)
class FewShotDiscoveryResult:
    job_dir: Path
    category: CategoryNode
    heavy_edges: list[Edge]
    e2c_edges: list[Edge]
    anchor_nodes: list[EntityNode]
    two_hop_paths: list[dict[str, Any]]
    audits: list[FewShotEdgeAudit]
    trace_summary: dict[str, Any]
    edges_jsonl_path: Path
    report_md_path: Path
    exit_code: int
    elapsed_s: float
    usage: dict[str, Any]
    stderr_preview: str = ""


def validate_fewshot_edges_output(
    raw_json: dict[str, Any],
    doc_index: DocTextIndex,
    category: CategoryNode,
    entities: list[EntityNode],
    *,
    prompt_mode: str = "semantic",
    trace_summary: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> tuple[list[Edge], list[FewShotEdgeAudit], list[EntityNode]]:
    """Zero-trust deterministic validator for Few-Shot proposed Heavy Edges."""
    noise_names = {
        str(x.get("entity_name") or "").strip().lower()
        for x in (raw_json.get("excluded_noise_entities") or [])
        if str(x.get("entity_name") or "").strip()
    }
    active_entities = [e for e in entities if (e.title or "").strip().lower() not in noise_names]
    active_by_id = {e.node_id: e for e in active_entities}
    active_by_name = {(e.title or "").strip().lower(): e for e in active_entities}
    all_active_names = [e.title or e.node_id for e in active_entities]

    shared_doc_ids = {str(x).strip() for x in (raw_json.get("shared_sources_used") or []) if str(x).strip()}
    # Auto-detect shared docs cited across >=2 entities
    doc_ents: dict[str, set[str]] = {}
    for re_item in raw_json.get("edges") or []:
        for cc in re_item.get("candidate_checks") or []:
            did = str(cc.get("doc_id") or "").strip()
            en = str(cc.get("entity_name") or "").strip().lower()
            if did and en:
                doc_ents.setdefault(did, set()).add(en)
    for did, ens in doc_ents.items():
        if len(ens) >= 2:
            shared_doc_ids.add(did)

    natural_set_phrase = str(raw_json.get("natural_set_phrase") or "").strip()
    temporal_anchor = str(raw_json.get("temporal_anchor") or "").strip()
    external_source_attempt = str(raw_json.get("external_source_attempt") or "").strip()
    clean_start_phrase = _clean_natural_set_phrase(category.title or category.node_id, natural_set_phrase)

    accepted_edges: list[Edge] = []
    audits: list[FewShotEdgeAudit] = []

    snapshot_anchor_cues = (
        "entering", "announced", "announcement", "start of", "as of", "prior to",
        "time of", "at the time", "edition", "tournament", "roster", "official registry",
        "current official", "regulatory", "season", "official list", "official squad",
    )

    for item in raw_json.get("edges") or []:
        style = str(item.get("relation_style") or "custom").strip()
        rel_nl = str(item.get("relation_nl") or "").strip()
        attr_dim = str(item.get("primary_attribute_dimension") or "").strip()
        stability_type = str(item.get("stability_type") or "static_fact").strip()
        runner_up_gap_note = str(item.get("runner_up_gap_note") or "").strip()
        raw_dst_id = str(item.get("dst_entity_id") or "").strip()
        raw_dst_name = str(item.get("dst_entity_name") or "").strip()
        dst_ent = active_by_id.get(raw_dst_id) or active_by_name.get(raw_dst_name.lower())

        reasons: list[str] = []
        if dst_ent is None:
            reasons.append(f"unknown_dst_entity:{raw_dst_name or raw_dst_id}")
        if not rel_nl:
            reasons.append("empty_relation_nl")
        else:
            leaks = _check_bidirectional_leakage(
                rel_nl,
                all_active_names,
                category_title=category.title or "",
                natural_set_phrase=natural_set_phrase,
            )
            if leaks:
                reasons.append(f"bidirectional_leakage:{leaks}")
            if stability_type == "frozen_snapshot_metric":
                rel_low = rel_nl.lower()
                if not any(cue in rel_low for cue in snapshot_anchor_cues):
                    reasons.append("unanchored_frozen_snapshot_metric")

        # Verify every active entity's candidate_check deterministically!
        raw_checks = item.get("candidate_checks") or []
        checks_by_eid: dict[str, dict[str, Any]] = {}
        for cc in raw_checks:
            ce = active_by_id.get(str(cc.get("entity_id") or "").strip()) or active_by_name.get(
                str(cc.get("entity_name") or "").strip().lower()
            )
            if ce is not None:
                checks_by_eid[ce.node_id] = cc

        verified_checks: list[CandidateCheck] = []
        grounded_cnt = 0
        sat_ids: list[str] = []
        insuff_ids: list[str] = []
        ev_refs: list[EvidenceRef] = []

        for ent in active_entities:
            eid = ent.node_id
            ename = ent.title or eid
            cc = checks_by_eid.get(eid)
            if cc is None:
                insuff_ids.append(eid)
                verified_checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=CandidateVerdict.INSUFFICIENT_EVIDENCE,
                        note="Missing candidate_check for active entity.",
                    )
                )
                continue

            verdict_str = str(cc.get("verdict") or "insufficient_evidence").strip().lower()
            if verdict_str not in ("satisfied", "not_satisfied", "insufficient_evidence"):
                verdict_str = "insufficient_evidence"
            did = str(cc.get("doc_id") or "").strip()
            quote = str(cc.get("verbatim_quote") or "").strip()
            is_reg_abs = bool(cc.get("is_closed_registry_absence", False))

            if verdict_str == "insufficient_evidence":
                insuff_ids.append(eid)
                verified_checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=CandidateVerdict.INSUFFICIENT_EVIDENCE,
                        extracted_value=cc.get("extracted_value"),
                        note=str(cc.get("note") or ""),
                    )
                )
                continue

            # Zero-trust substring & co-occurrence verification
            doc_obj = doc_index.get(did)
            fail_r: str | None = None
            if doc_obj is None:
                fail_r = f"doc_id_not_indexed:{did}"
            elif len(quote) < MIN_QUOTE_CHARS:
                fail_r = "quote_too_short"
            else:
                norm_doc = doc_index.get_norm_text(did)
                norm_q = _norm_for_substring(quote)
                if not norm_doc or not norm_q or norm_doc.find(norm_q) < 0:
                    fail_r = "quote_not_found_in_doc"
                elif did in shared_doc_ids:
                    tokens = _entity_anchor_tokens(ename)
                    if is_reg_abs:
                        if tokens and any(t in norm_doc for t in tokens):
                            fail_r = "entity_actually_present_in_registry"
                    elif tokens:
                        pos = 0
                        near = False
                        while True:
                            idx = norm_doc.find(norm_q, pos)
                            if idx < 0:
                                break
                            ws = max(0, idx - COOCCURRENCE_WINDOW_CHARS)
                            we = min(len(norm_doc), idx + len(norm_q) + COOCCURRENCE_WINDOW_CHARS)
                            if any(t in norm_doc[ws:we] for t in tokens):
                                near = True
                                break
                            pos = idx + 1
                        if not near:
                            fail_r = "quote_not_near_entity_in_shared_doc"

            if fail_r is not None:
                # Downgrade ungrounded check to insufficient_evidence (zero-trust!)
                insuff_ids.append(eid)
                verified_checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=CandidateVerdict.INSUFFICIENT_EVIDENCE,
                        note=f"Downgraded ungrounded check: {fail_r}",
                    )
                )
            else:
                grounded_cnt += 1
                v_enum = CandidateVerdict(verdict_str)
                if v_enum == CandidateVerdict.SATISFIED:
                    sat_ids.append(eid)
                    ev_refs.append(
                        EvidenceRef(
                            doc_id=did,
                            url=doc_obj.url if doc_obj else None,
                            quote=quote,
                            sha256=doc_obj.sha256 if doc_obj else None,
                        )
                    )
                verified_checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=v_enum,
                        extracted_value=cc.get("extracted_value"),
                        raw_quote=quote,
                        source_url=doc_obj.url if doc_obj else None,
                        note=str(cc.get("note") or ""),
                    )
                )

        if len(sat_ids) != 1:
            reasons.append(f"not_unique_satisfied:count={len(sat_ids)}")
        elif dst_ent is not None and sat_ids[0] != dst_ent.node_id:
            reasons.append("satisfied_entity_mismatch_with_dst")
        if len(insuff_ids) > 0:
            reasons.append(f"incomplete_tristate_exclusions:insufficient={len(insuff_ids)}")

        passed = len(reasons) == 0 and dst_ent is not None
        audits.append(
            FewShotEdgeAudit(
                raw_style=style,
                dst_entity_name=dst_ent.title if dst_ent else raw_dst_name,
                relation_nl=rel_nl,
                passed=passed,
                reject_reasons=reasons,
                grounded_checks=grounded_cnt,
                total_checks=len(active_entities),
            )
        )
        if not passed or dst_ent is None:
            continue

        raw_arch = str(item.get("archetype") or "other").strip().lower()
        try:
            arch = RelationArchetype(raw_arch)
        except ValueError:
            arch = RelationArchetype.OTHER

        vchecks = [
            VerificationCheck(
                name="zero_trust_verbatim_grounding",
                passed=True,
                detail=f"{grounded_cnt}/{len(active_entities)} active member checks verified verbatim against archived docs.",
                score=round(grounded_cnt / max(1, len(active_entities)), 4),
            ),
            VerificationCheck(
                name="tristate_uniqueness_and_falsifiability",
                passed=True,
                detail=f"1 satisfied, {len(active_entities)-1} deterministically falsified, 0 insufficient.",
            ),
            VerificationCheck(
                name="bidirectional_anonymity_and_no_fingerprint",
                passed=True,
                detail="Verified relation_nl leaks neither start CategoryNode nor any member entity nor exact fingerprints.",
            ),
        ]
        edge = Edge.create_heavy_relation(
            category.node_id,
            dst_ent.node_id,
            archetype=arch,
            relation_nl=rel_nl,
            scope_and_criteria={
                "generator": "fewshot_open_proposer",
                "prompt_mode": prompt_mode,
                "relation_style": style,
                "primary_attribute_dimension": attr_dim,
                "is_numeric_edge": bool(item.get("is_numeric_edge", False)),
                "stability_type": stability_type,
                "temporal_anchor": temporal_anchor,
            },
            candidate_checks=verified_checks,
            computation_record={
                "type": style,
                "stability_type": stability_type,
                "runner_up_gap_note": runner_up_gap_note,
                "verification_script_summary": str(item.get("verification_script_summary") or ""),
                "coding_suitability_rationale": str(item.get("coding_suitability_rationale") or ""),
                "active_member_count": len(active_entities),
            },
            evidence_refs=ev_refs,
            verification_status=VerificationStatus.VERIFIED,
            verification_checks=vchecks,
            source=EdgeSource(
                source_type="fewshot_open_proposer",
                url=category.source_url,
                source_id=category.node_id,
                run_id=run_id,
                builder="fewshot_heavy_edge_runner",
            ),
            metadata={
                "prompt_mode": prompt_mode,
                "relation_style": style,
                "primary_attribute_dimension": attr_dim,
                "is_numeric_edge": bool(item.get("is_numeric_edge", False)),
                "stability_type": stability_type,
                "runner_up_gap_note": runner_up_gap_note,
                "external_source_attempt": external_source_attempt,
                "dst_entity_name": dst_ent.title,
                "start_set_phrase": clean_start_phrase,
                "temporal_anchor": temporal_anchor,
                "coding_suitability_rationale": str(item.get("coding_suitability_rationale") or ""),
                "construction_trace_signal": trace_summary or {},
            },
        )
        accepted_edges.append(edge)

    return accepted_edges, audits, active_entities


def render_fewshot_report(
    category: CategoryNode,
    heavy_edges: list[Edge],
    e2c_edges: list[Edge],
    two_hop_paths: list[dict[str, Any]],
    audits: list[FewShotEdgeAudit],
    trace_summary: dict[str, Any],
    *,
    prompt_mode: str = "semantic",
    natural_set_phrase: str = "",
    external_source_attempt: str = "",
    external_docs_fetched: int = 0,
) -> str:
    non_num = sum(1 for e in heavy_edges if not e.metadata.get("is_numeric_edge"))
    num = len(heavy_edges) - non_num
    lines = [
        f"# Few-Shot Open Heavy-Edge & Bidirectional Graph Report: {category.title}",
        "",
        f"- **CategoryNode**: `{category.node_id}` | **Prompt Mode**: `{prompt_mode}` | Natural Set Phrase (metadata only): *{natural_set_phrase or '-'}*",
        f"- **Proposed Edges**: **{len(audits)}** | **Verified & Accepted**: **{len(heavy_edges)}** (non_numeric=**{non_num}**, numeric=**{num}**)",
        f"- **Entity → Category Inbound Edges**: **{len(e2c_edges)}** | **Valid Leak-Free 2-Hop Paths (`E0 → C → E2`)**: **{len(two_hop_paths)}**",
        f"- **External Source Attempt** (archived external docs=**{external_docs_fetched}**): {external_source_attempt or '(not reported)'}",
        "",
        "## Construction-Trace Coding Pre-Review",
        f"- Shell commands: **{trace_summary.get('command_count', 0)}** | Python commands: **{trace_summary.get('python_command_count', 0)}** | Web searches: **{trace_summary.get('web_searches', 0)}**",
        f"- Detected programmatic verification ops: `{', '.join(trace_summary.get('detected_ops') or ['none'])}`",
        "",
    ]
    if trace_summary.get("sample_scripts"):
        lines.append("### Sample Agent Verification Script (Pre-Review)")
        lines.append("```bash")
        lines.append(trace_summary["sample_scripts"][0])
        lines.append("```")
        lines.append("")

    lines.append("## Verified `Category → Entity` Heavy Edges (Endpoint-Anonymous)")
    for idx, edge in enumerate(heavy_edges, 1):
        mod = "numeric" if edge.metadata.get("is_numeric_edge") else "non_numeric"
        style = edge.metadata.get("relation_style", "")
        attr_dim = edge.metadata.get("primary_attribute_dimension", "")
        stab = edge.metadata.get("stability_type", "static_fact")
        gap_note = edge.metadata.get("runner_up_gap_note", "")
        dst_name = edge.metadata.get("dst_entity_name", edge.dst_node_id)
        sat = sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.SATISFIED)
        neg = sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.NOT_SATISFIED)
        lines.extend(
            [
                "---",
                f"### Heavy Edge #{idx}: `{edge.edge_id}` (`{style}` / `{mod}` / `{stab}` / `{edge.archetype.value if edge.archetype else 'other'}`)",
                f"- **Target EntityNode**: **{dst_name}** (`{edge.dst_node_id}`) | **Attribute Dimension**: `{attr_dim or '-'}`",
                f"- **Tri-State Coverage**: satisfied=**{sat}** | not_satisfied=**{neg}** | insufficient=**0**",
                f"- **Anonymous Relation (`Edge.relation`)**: {edge.relation}",
                f"- **Winner vs Runner-Up Margin**: {gap_note or '-'}",
                f"- **Coding Pre-Review Rationale**: {edge.metadata.get('coding_suitability_rationale', '')}",
                f"- **Agent Verification Summary**: {edge.computation_record.get('verification_script_summary', '')}",
                "",
            ]
        )

    rejected = [a for a in audits if not a.passed]
    if rejected:
        lines.append("## Rejected Proposals (Zero-Trust / Anti-Leakage Gate)")
        for a in rejected:
            lines.append(f"- `{a.raw_style}` → **{a.dst_entity_name}**: rejected for `{', '.join(a.reject_reasons)}` (grounded {a.grounded_checks}/{a.total_checks})")
        lines.append("")

    if e2c_edges:
        lines.append("## Verified `Entity → Category` Inbound Edges (Endpoint-Anonymous)")
        for e in e2c_edges:
            lines.append(
                f"- **{e.metadata.get('src_entity_name')}** (`{e.metadata.get('e2c_pattern')}`) ──▶ `{category.title}`: *{e.relation}*"
            )
        lines.append("")

    if two_hop_paths:
        lines.append("## Sample Leak-Free 2-Hop Paths (`Entity₀ → Category → Entity₂`)")
        for p in two_hop_paths[:6]:
            lines.append(
                f"- **{p['start_entity_name']}** ──[{p['hop1_relation']}]──▶ `{p['category_title']}` ──[{p['hop2_relation']}]──▶ **{p['end_entity_name']}**"
            )
        lines.append("")

    return "\n".join(lines)


class FewShotHeavyEdgeRunner:
    """Codex-backed Few-Shot Open Heavy-Edge + Entity-to-Category graph builder."""

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        sandbox_mode: str = "danger-full-access",
        enable_live_web_search: bool = True,
        ignore_user_config: bool = True,
        ephemeral: bool = True,
        timeout_s: int = 540,
    ) -> None:
        default_model, _ = _read_codex_user_defaults()
        self.codex_bin = codex_bin or _find_codex_executable()
        self.model = model or default_model
        self.sandbox_mode = sandbox_mode
        self.enable_live_web_search = enable_live_web_search
        self.ignore_user_config = ignore_user_config
        self.ephemeral = ephemeral
        self.timeout_s = timeout_s

    def run(
        self,
        *,
        snapshot_nodes_jsonl: Path,
        job_dir: Path,
        target_edge_count: int = 4,
        mode: str = "semantic",
        run_id: str | None = None,
    ) -> FewShotDiscoveryResult:
        # Reuse HeavyEdgeDiscoveryRunner's workspace setup (corpus/, infobox_summary.json, sac_tool.py)
        base_runner = HeavyEdgeDiscoveryRunner(codex_bin=self.codex_bin, model=self.model)
        category, entities, artifacts, doc_index, _, _, _ = base_runner.prepare_workspace(
            snapshot_nodes_jsonl, job_dir
        )
        corpus_index = json.loads((job_dir / "corpus_index.json").read_text(encoding="utf-8"))
        schema_path = job_dir / "fewshot_edges_schema.json"
        schema_path.write_text(json.dumps(FEWSHOT_EDGES_OUTPUT_SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_out_path = job_dir / "raw_fewshot_edges.json"
        prompt = build_fewshot_heavy_edge_prompt(
            category,
            corpus_index,
            target_edge_count=target_edge_count,
            mode=mode,
        )
        (job_dir / "prompt.md").write_text(prompt, encoding="utf-8")

        cmd: list[str] = [
            self.codex_bin,
            "exec",
            "--skip-git-repo-check",
            "-C",
            str(job_dir),
            "-s",
            self.sandbox_mode,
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
        if self.enable_live_web_search:
            cmd.extend(["-c", 'web_search="live"'])
        cmd.append("-")

        events_path = job_dir / "codex_events.jsonl"
        stderr_path = job_dir / "codex_stderr.log"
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
        trace_summary = extract_construction_trace_summary(events_path)

        heavy_edges: list[Edge] = []
        e2c_edges: list[Edge] = []
        anchor_nodes: list[EntityNode] = []
        two_hop_paths: list[dict[str, Any]] = []
        audits: list[FewShotEdgeAudit] = []
        edges_jsonl_path = job_dir / "edges.jsonl"
        report_md_path = job_dir / "fewshot_edges_report.md"

        if raw_out_path.exists():
            raw_json = json.loads(raw_out_path.read_text(encoding="utf-8"))
            vault = EvidenceVault(job_dir)
            doc_index.add_from_vault(vault, kind_override="external_webpage")
            heavy_edges, audits, active_entities = validate_fewshot_edges_output(
                raw_json,
                doc_index,
                category,
                entities,
                prompt_mode=mode,
                trace_summary=trace_summary,
                run_id=run_id,
            )
            nat_phrase = str(raw_json.get("natural_set_phrase") or "").strip()
            ext_attempt = str(raw_json.get("external_source_attempt") or "").strip()
            ext_docs_cnt = sum(1 for r in vault.list_docs() if r.kind != "search_results")
            e2c_bundle = build_entity_to_category_edges(
                category,
                active_entities,
                natural_set_phrase=nat_phrase,
                max_member_lifts=4,
                run_id=run_id,
            )
            e2c_edges = e2c_bundle.edges
            anchor_nodes = e2c_bundle.anchor_nodes
            two_hop_paths = compose_two_hop_paths(e2c_edges, heavy_edges)

            struct_edges = build_structural_edges(category, entities, artifacts, run_id=run_id)
            write_edges_jsonl(edges_jsonl_path, [*struct_edges, *e2c_edges, *heavy_edges])
            (job_dir / "two_hop_paths.json").write_text(
                json.dumps(two_hop_paths, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            report_md = render_fewshot_report(
                category,
                heavy_edges,
                e2c_edges,
                two_hop_paths,
                audits,
                trace_summary,
                prompt_mode=mode,
                natural_set_phrase=nat_phrase,
                external_source_attempt=ext_attempt,
                external_docs_fetched=ext_docs_cnt,
            )
            report_md_path.write_text(report_md, encoding="utf-8")

        return FewShotDiscoveryResult(
            job_dir=job_dir,
            category=category,
            heavy_edges=heavy_edges,
            e2c_edges=e2c_edges,
            anchor_nodes=anchor_nodes,
            two_hop_paths=two_hop_paths,
            audits=audits,
            trace_summary=trace_summary,
            edges_jsonl_path=edges_jsonl_path,
            report_md_path=report_md_path,
            exit_code=proc.returncode,
            elapsed_s=elapsed,
            usage=usage,
            stderr_preview=(proc.stderr or "")[:800],
        )
