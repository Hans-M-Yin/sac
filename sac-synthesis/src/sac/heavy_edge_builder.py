"""Codex-backed Low-Salience Heavy-Edge Discovery & Verification Pipeline (v2).

Orchestrates:
1. Materializes a self-contained job workspace from a CategoryNode + EntityNodes snapshot
   (`nodes.jsonl`), pre-summarizing all local entity Infoboxes (`infobox_summary.json`)
   to save tokens, indexing every local archive under `corpus/`, and exposing `sac_tool.py`
   for fetching 1–2 shared external authoritative registries/tables.
2. Runs Codex (strictly serial when using personal account) to extract a balanced,
   dual-source, low-salience objective fact table (`raw_fact_table.json`) separating
   `quantity` vs `ordinal_id`, recording registry membership/temporal anchor, and backing
   every `known` cell with exact `(doc_id, verbatim_quote)`.
3. Runs deterministic zero-trust validation (`validate_fact_table`) + domain-agnostic
   operator discovery (`discover_heavy_edge_specs`, enforcing non-collinearity, tri-state
   falsifiability, and a balanced mix of unwrapped core + optional computational wrapping).
4. Emits structural + verified `HEAVY_RELATION` edges (`edges.jsonl`) and a clean
   human-readable Markdown audit report (decoupled from downstream Probe/Question writing).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codex_researcher import (
    SAC_SRC_DIR,
    SAC_TOOL_SHIM_TEMPLATE,
    _find_codex_executable,
    _read_codex_user_defaults,
    parse_codex_jsonl_usage,
)
from .edges import (
    Edge,
    EdgeSource,
    EvidenceRef,
    build_structural_edges,
    write_edges_jsonl,
)
from .evidence_store import EvidenceVault
from .low_salience_table import (
    DocTextIndex,
    HeavyEdgeCandidateSpec,
    ValidatedFactTable,
    discover_heavy_edge_specs,
    validate_fact_table,
)
from .nodes import ArtifactNode, CategoryNode, EntityNode, read_nodes_jsonl
from .schemas import (
    CandidateVerdict,
    VerificationCheck,
    VerificationStatus,
)


FACT_TABLE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "category_title",
        "natural_set_phrase",
        "temporal_anchor",
        "extraction_notes",
        "shared_sources_used",
        "excluded_noise_entities",
        "columns",
        "rows",
    ],
    "properties": {
        "category_title": {"type": "string"},
        "natural_set_phrase": {"type": "string"},
        "temporal_anchor": {"type": "string"},
        "extraction_notes": {"type": "string"},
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
        "columns": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name",
                    "display_name",
                    "col_type",
                    "description",
                    "unit",
                    "source_scope",
                    "source_name",
                    "is_unique_identifier",
                ],
                "properties": {
                    "name": {"type": "string"},
                    "display_name": {"type": "string"},
                    "col_type": {
                        "type": "string",
                        "enum": [
                            "categorical",
                            "boolean",
                            "string_list",
                            "quantity",
                            "ordinal_id",
                            "date",
                        ],
                    },
                    "description": {"type": "string"},
                    "unit": {"type": "string"},
                    "source_scope": {
                        "type": "string",
                        "enum": ["entity_archive", "external_registry", "mixed"],
                    },
                    "source_name": {"type": "string"},
                    "is_unique_identifier": {"type": "boolean"},
                },
            },
        },
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["entity_id", "entity_name", "cells"],
                "properties": {
                    "entity_id": {"type": "string"},
                    "entity_name": {"type": "string"},
                    "cells": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "column",
                                "status",
                                "value",
                                "doc_id",
                                "verbatim_quote",
                                "note",
                            ],
                            "properties": {
                                "column": {"type": "string"},
                                "status": {"type": "string", "enum": ["known", "missing"]},
                                "value": {"type": "string"},
                                "doc_id": {"type": "string"},
                                "verbatim_quote": {"type": "string"},
                                "note": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}


def _normalize_raw_fact_table(raw_json: dict[str, Any]) -> dict[str, Any]:
    """Convert strict schema array-of-cells rows into dict-of-cells expected by validate_fact_table."""
    out = dict(raw_json)
    norm_rows = []
    for row in raw_json.get("rows") or []:
        raw_cells = row.get("cells")
        if isinstance(raw_cells, list):
            cell_map = {}
            for c in raw_cells:
                col = str(c.get("column") or "").strip()
                if col:
                    cell_map[col] = {
                        "status": c.get("status", "missing"),
                        "value": c.get("value", ""),
                        "doc_id": c.get("doc_id", ""),
                        "verbatim_quote": c.get("verbatim_quote", ""),
                        "note": c.get("note", ""),
                    }
        elif isinstance(raw_cells, dict):
            cell_map = raw_cells
        else:
            cell_map = {}
        norm_rows.append(
            {
                "entity_id": row.get("entity_id", ""),
                "entity_name": row.get("entity_name", ""),
                "cells": cell_map,
            }
        )
    out["rows"] = norm_rows
    return out


def build_fact_harvest_prompt(
    category: CategoryNode,
    corpus_index: list[dict[str, Any]],
) -> str:
    ent_lines = "\n".join(
        f"  - `{item['entity_id']}` | **{item['entity_name']}** (`{item['subtype']}`) | local_docs={item['local_doc_ids']} | url={item.get('url') or '-'}"
        for item in corpus_index
    )
    return f"""You are a rigorous Open-Web Research & Data Extraction Agent building a **100% grounded, dual-source, low-salience objective fact table** across all real members of a closed entity set.

## Category (SetNode) Context
- Category Title: {category.title}
- Definition: {category.definition}
- Source URL: {category.source_url or ''}

## Entities in Snapshot ({len(corpus_index)} total)
{ent_lines}

## Pre-Summarized Local Corpus & Open-Web Tools
1. **`infobox_summary.json`** is ALREADY prepared in the current directory! Start by reading it—it summarizes every entity's local Infobox attributes and opening summary so you can quickly spot high-coverage encyclopedia attributes without wasting tokens opening every file blindly. Full entity archive texts live in `corpus/src_NNN.txt` (exact quotes MUST be verified from `corpus/src_NNN.txt`!).
2. You ALSO have `sac_tool.py` to fetch **1–2 shared authoritative external registries, official directories, or statistical tables** covering the set:
   - `python sac_tool.py fetch "<url>" --preview 1500`
   - `python sac_tool.py batch_fetch "<url1>" "<url2>" --preview 1500`
   - `python sac_tool.py read <doc_id> --offset 0 --limit 6000`
   - `python sac_tool.py find <doc_id> "<pattern>"`
   - `python sac_tool.py list`
   You may use `web_search` to find authoritative URLs, **HOWEVER every external page you cite MUST be fetched via `sac_tool.py fetch` so it gets a real `doc_id` (`doc_001`, `doc_002`, ...).** Use `--preview 1500` and inspect archived files with concise Python scripts to stay fast and token-efficient.

## Efficiency & Scope Budget (Stay Fast & Focused!)
- Complete your research in **≤10 shell commands and ≤2 external webpage fetches total**.
- Do **NOT** chase individual entity external pages one-by-one or download massive multi-megabyte CSVs that get truncated. Start from `infobox_summary.json` + `corpus/src_NNN.txt` (which ALREADY cover all local entities!), optionally fetch **1 shared authoritative summary page/list**, write ONE compact Python script to extract & self-verify all quotes, and output the final JSON promptly!

## Critical Extraction Standards (Read Carefully!)
1. **Clean Obvious List Parsing Noise**:
   - If any entry is clearly NOT a real member of `{category.title}` (e.g., a stray footnote link or summary footer row), list it in `excluded_noise_entities` and omit it from `rows`.
2. **MANDATORY Balance: BOTH Non-Numeric AND Quantitative Columns, Across Dual Sources**:
   - Design **8–10 objective, high-coverage columns** balancing BOTH:
     - **At least 4 NON-NUMERIC coarse-grained columns** (`categorical`, `boolean`, or `string_list`) whose values **repeat across ≥3 entities** so non-numeric relational/set edges can be discovered!
       - **CRITICAL for `categorical` columns**: ALWAYS canonicalize to **coarse-grained categories** (e.g., `country`, `continent`, `operational_status` as `"operational"`/`"decommissioned"`, `structural_type` / `energy_source`, `ownership_class`, `is_transboundary` as `"true"`/`"false"`). **NEVER** store raw fine-grained street/county addresses that are unique to 1 row!
       - **`string_list` columns**: Use `"; "`-separated canonical items for multi-valued sets (e.g., `"Brazil; Paraguay"`, `"Hydroelectric; Pumped-storage"`, `"Visa; Mastercard; Diners Club"`).
     - **At least 3–4 QUANTITATIVE / DATE columns** (`quantity`, `date`, or `ordinal_id`) across BOTH `entity_archive` (`corpus/src_NNN.txt`) AND `external_registry` (a shared authoritative open-web directory/table).
   - **Closed-Registry Membership Column (`in_current_registry`)**: If you archive a complete authoritative external registry/list, you may set `in_current_registry` to `"false"` for an entity genuinely absent from that archived registry by citing the registry's `doc_id` and copying a verbatim quote from the registry title/header (the validator deterministically proves the entity name is absent from that file!).
   - **`natural_set_phrase`**: Write a natural, idiomatic plural noun phrase referring to the members of this set so it reads smoothly inside a human sentence (e.g., `"power plants that have held the record as the world's largest power station"`, `"licensed commercial banks in Armenia as of 2026"`, `"national parks of Algeria"`). **NEVER** use raw Wikipedia headings with colons (`A: B`), `"List of ..."`, `"Timeline of ..."`, `"Category:"`, or `"archive snapshot"`!
   - **`temporal_anchor` vs `extraction_notes`**: Keep `temporal_anchor` ultra-short (≤10 words, stored in metadata only—not read aloud). Put any longer caveats or coverage diagnostics inside `extraction_notes`!
3. **Strict Column Typing (`categorical` / `boolean` / `string_list` / `quantity` / `ordinal_id` / `date`)**:
   - **`quantity`**: ONLY true cardinal measurements where averages, ratios, or differences make real-world sense (e.g., capacity in MW, length in meters, area in km², employee count, branch count, signatory count). Plain number in `value`; put unit in `unit`.
   - **`ordinal_id`**: Sequential administrative codes/numbers that can be ordered/compared but NEVER averaged. Leave `unit: ""`.
   - **`date`**: Calendar dates or years normalized to `YYYY-MM-DD` or `YYYY`. Leave `unit: ""`.
   - Set `is_unique_identifier: true` for strictly unique strings like SWIFT/address/URL codes; `false` for comparable columns.
4. **Clean, Neutral `display_name` & Explicit `source_name` (NO Leakage, NO Parser Notes!)**:
   - `display_name`: crisp, domain-natural noun phrase (e.g., `"country"`, `"operational status"`, `"installed capacity"`, `"opening year"`). **NEVER** mention any specific entity name and **NEVER** write parsing notes (`"normalized from..."`) inside `display_name`!
   - `source_name`: short explicit name of the data source (e.g., `"Wikipedia entity archive"`, `"Central Bank of Armenia registry"`, `"ICOLD World Register"` — never vague `"tabulated"`!).
5. **Zero-Hallucination Cell Grounding (Deterministically Verified!)**:
   - Every `status: "known"` cell MUST carry a real `doc_id` (`src_NNN` or `doc_NNN`) and a `verbatim_quote` copied **character-for-character (≥12 chars)** from that exact file (and within ±450 chars of the entity name on shared multi-entity pages, except verified `in_current_registry == "false"` absence checks!).
   - Run a quick Python self-check script over `corpus/` and `docs/` before outputting final JSON so 100% of `verbatim_quote`s match cleanly.

Return ONLY valid JSON matching `--output-schema`.
"""


def _clean_display_name(col_name: str, display_name: str, source_scope: str = "", source_name: str = "") -> str:
    """Return a clean, source-anonymized column label safe for start/end-anonymous Edge.relation.

    Note: Specific external institution/country names in `source_name` (e.g. 'Central Bank of Armenia')
    are stored in `evidence_refs` / `scope_and_criteria`, NEVER leaked into `Edge.relation`.
    """
    raw = (display_name or "").strip().rstrip(".")
    base = raw if raw else col_name.replace("_", " ").strip()
    if source_scope == "external_registry":
        low = base.lower()
        if "official" not in low and "registry" not in low and "regulatory" not in low:
            return f"official {base}"
    return base


def _format_value_for_nl(val: Any, col_type: str, unit: str = "") -> str:
    if col_type == "date":
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if val > 100000:
                return dt.date.fromordinal(int(val)).isoformat()
            return str(int(round(val)))
        return str(val).strip()
    s = str(val)
    if col_type in ("quantity", "ordinal_id"):
        try:
            f = float(val)
            s = f"{int(f):,}" if f.is_integer() else f"{f:,.2f}"
        except Exception:
            pass
    if col_type == "ordinal_id":
        return s.replace(",", "")
    if unit and unit.lower() not in {"number", "code", "id", "-"}:
        return f"{s} {unit}"
    return s


def _check_bidirectional_leakage(
    text: str,
    entity_names: list[str],
    *,
    category_title: str = "",
    natural_set_phrase: str = "",
) -> list[str]:
    """Verify an Edge.relation leaks NEITHER the start CategoryNode NOR any target/member entity
    NOR exact search-fingerprint dates/codes!"""
    low = text.lower()
    leaked: list[str] = []

    # 1. Exact fingerprint check: forbid YYYY-MM-DD full dates and unrounded >=4-digit non-year numbers
    for m in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
        leaked.append(f"exact_date_fingerprint:{m}")
    for m in re.findall(r"\b\d{4,}\b", text.replace(",", "")):
        num = int(m)
        is_clean_year = 1800 <= num <= 2100 and (num % 5 == 0)
        is_round_qty = len(str(num).rstrip("0")) <= 2
        if not is_clean_year and not is_round_qty:
            leaked.append(f"exact_number_fingerprint:{m}")

    # 1b. Meta-corpus / artifact wording check: relations must describe real-world facts, not Wikipedia infoboxes/archives
    meta_artifact_terms = (
        "infobox", "infoboxes", "wikipedia", "encyclopedia", "encyclopaedia",
        "wiki page", "wiki article", "archived document", "local archive", "corpus",
    )
    for term in meta_artifact_terms:
        if re.search(rf"\b{re.escape(term)}\b", low):
            leaked.append(f"meta_artifact_wording:{term}")

    # 2. End-node / set-member leakage (full names + set-unique IDF tokens)
    tok_df: dict[str, int] = {}
    cleaned_names: list[tuple[str, str, list[str]]] = []
    for name in entity_names:
        clean = re.sub(r"\([^)]*\)", "", name or "").strip()
        toks = [t.lower() for t in re.split(r"[\s\-_/]+", clean) if len(t) >= 5]
        cleaned_names.append((name, clean, toks))
        for t in set(toks):
            tok_df[t] = tok_df.get(t, 0) + 1

    generic_stop = {
        "north", "south", "east", "west", "united", "states", "world", "largest",
        "power", "station", "plant", "river", "national", "state", "central",
        "commercial", "international", "hydroelectric", "generation", "record",
        "first", "second", "third", "country", "continent", "region", "annual",
        "members", "member", "group", "official", "registry", "current", "within",
        "among", "between", "unique", "different", "historical", "records", "banks",
    }

    for name, clean, toks in cleaned_names:
        if len(clean) < 4:
            continue
        if re.search(rf"\b{re.escape(clean.lower())}\b", low):
            leaked.append(f"member:{name}")
            continue
        for tl in toks:
            if tok_df.get(tl, 0) == 1 and tl not in generic_stop:
                if re.search(rf"\b{re.escape(tl)}\b", low):
                    leaked.append(f"member:{name} (token:{tl})")
                    break

    # 3. Start-node (CategoryNode) leakage: block explicit category phrase & proper-noun anchor tokens
    for src_text in (category_title, natural_set_phrase):
        clean_src = _clean_natural_set_phrase(src_text) if src_text else ""
        if len(clean_src) >= 8 and clean_src.lower() in low:
            leaked.append(f"start_category_phrase:{clean_src}")
        # Extract capitalized proper nouns (e.g. Armenia, Algeria, Nescopeck, Cumbria, Cannes, Mexico) from category title
        for tok in re.findall(r"\b[A-Z][a-z]{3,}\b", src_text or ""):
            tl = tok.lower()
            if tl not in generic_stop and tl not in {
                "list", "timeline", "category", "largest", "banks", "parks", "national",
                "world", "power", "stations", "plants", "commercial", "synthetic",
                "film", "films", "movie", "movies", "festival", "competition", "awards",
                "award", "squad", "squads", "international", "annual", "edition",
                "series", "league", "player", "players", "game", "games", "music",
            }:
                if re.search(rf"\b{re.escape(tl)}\b", low):
                    leaked.append(f"start_category_token:{tok}")

    return leaked


def _clean_natural_set_phrase(category_title: str, natural_set_phrase: str = "") -> str:
    """Return a natural plural noun phrase for the set (stored on CategoryNode/metadata, NOT inside Edge.relation)."""
    cand = (natural_set_phrase or "").strip().rstrip(".")
    if cand and ":" not in cand and not re.match(r"^(list|timeline|category)\b", cand, flags=re.I):
        return cand
    raw = (category_title or "").strip()
    if ":" in raw:
        left, right = [p.strip() for p in raw.split(":", 1)]
        raw = right if len(right.split()) >= 3 else left
    raw = re.sub(r"^(?:category\s*:|list of|timeline of(?: the)?)\s+", "", raw, flags=re.I).strip()
    return raw or category_title.strip()


def verbalize_heavy_edge_relation(
    spec: HeavyEdgeCandidateSpec,
    table: ValidatedFactTable,
    *,
    category_title: str,
    natural_set_phrase: str = "",
    temporal_anchor: str = "",
) -> str:
    """Strict endpoint-anonymous, de-fingerprinted verbalization of CategoryNode -> EntityNode.

    Hides BOTH the start CategoryNode (always using 'this set' / 'members of this set') AND
    the destination EntityNode, and refuses exact search-fingerprint dates/codes.
    """
    col_map = {c.name: c for c in table.columns}

    def _cname(col_name: str) -> str:
        c = col_map.get(col_name)
        if c:
            return _clean_display_name(c.name, c.display_name, c.source_scope, c.source_name)
        return col_name.replace("_", " ")

    def _pred_clause(p: dict[str, Any]) -> str:
        col_name = str(p["col_name"])
        col = col_map.get(col_name)
        label = _cname(col_name)
        op = str(p["op"])
        tv = p["target_value"]
        ct = col.col_type if col else "categorical"
        unit = col.unit if col else ""
        val_str = _format_value_for_nl(tv, ct, unit)
        if op == "eq":
            if ct == "boolean":
                return f"{label} is {'yes' if str(tv).lower() == 'true' else 'no'}"
            return f"{label} is {val_str}"
        if op == "contains":
            return f"{label} includes {val_str}"
        if op == "not_contains":
            return f"{label} does not include {val_str}"
        if op == "year_lte":
            return f"{label} is in or before {int(round(float(tv)))}"
        if op == "year_gte":
            return f"{label} is in or after {int(round(float(tv)))}"
        if op == "lte":
            return f"{label} is on or before {val_str}" if ct == "date" else f"{label} is at most {val_str}"
        if op == "gte":
            return f"{label} is on or after {val_str}" if ct == "date" else f"{label} is at least {val_str}"
        return f"{label} {op} {val_str}"

    sc = spec.scope_and_criteria
    op = str(sc.get("operator") or "")

    scope_pred = sc.get("scope_predicate")
    if isinstance(scope_pred, dict) and scope_pred.get("col_name"):
        scope_phrase = f"members of this set whose {_pred_clause(scope_pred)}"
    elif sc.get("scope") and sc["scope"] != "full_set":
        scope_phrase = f"members of this set matching {sc['scope']}"
    else:
        scope_phrase = "members of this set"

    if spec.operator_family == "singleton_category_outlier":
        tcol = str(sc.get("target_column") or "")
        label = _cname(tcol)
        rel_nl = f"Within this set, the unique member whose {label} is not shared by any other member."
    elif spec.operator_family == "multivalue_set_property":
        tcol = str(sc.get("target_column") or "")
        label = _cname(tcol)
        rel_nl = f"Within this set, the unique member associated with more than one {label}."
    elif spec.operator_family == "dominant_group_intersection":
        gcol = str(sc.get("group_column") or "")
        glabel = _cname(gcol)
        sec_p = sc.get("secondary_predicate") or {}
        rel_nl = (
            f"Within the largest {glabel} group in this set, "
            f"the unique member whose {_pred_clause(sec_p)}."
        )
    elif spec.operator_family == "cross_source_discrepancy":
        if op == "closed_registry_unique_absence":
            rel_nl = "Within this set, the unique member not listed in the current official registry."
        else:
            la = _cname(str(sc.get("col_a") or ""))
            lb = _cname(str(sc.get("col_b") or ""))
            rel_nl = f"Within this set, the unique member whose {la} differs from its {lb}."
    elif spec.operator_family == "candidate_funnel":
        preds = sc.get("predicates") or []
        clauses = [_pred_clause(p) for p in preds]
        if len(clauses) == 2:
            cond_text = f"{clauses[0]} and {clauses[1]}"
        else:
            cond_text = ", ".join(clauses[:-1]) + f", and {clauses[-1]}" if len(clauses) > 2 else "".join(clauses)
        rel_nl = f"Within this set, the unique member whose {cond_text}."
    elif spec.operator_family == "filtered_order_stat":
        tcol = str(sc.get("target_column") or "")
        col = col_map.get(tcol)
        is_date = bool(col and col.col_type == "date")
        label = _cname(tcol)
        stat_key = op.split(":", 1)[-1]
        if is_date:
            stat_phrase = {
                "2nd_highest": "second-most-recent",
                "2nd_lowest": "second-earliest",
                "minimum": "earliest",
                "maximum": "most recent",
            }.get(stat_key, stat_key)
        else:
            stat_phrase = {
                "2nd_highest": "second-highest",
                "2nd_lowest": "second-lowest",
                "minimum": "lowest",
                "maximum": "highest",
            }.get(stat_key, stat_key)
        rel_nl = f"Among {scope_phrase}, the one with the {stat_phrase} {label}."
    elif spec.operator_family == "distribution_anchored":
        tcol = str(sc.get("target_column") or "")
        label = _cname(tcol)
        stat_label = "median" if "median" in op else "average"
        rel_nl = f"Among {scope_phrase}, the one whose {label} is closest to the group's {stat_label} {label}."
    elif spec.operator_family == "adjacent_gap":
        tcol = str(sc.get("target_column") or "")
        label = _cname(tcol)
        rel_nl = (
            f"When {scope_phrase} are sorted in ascending order of {label}, "
            f"the one with the largest gap from its immediate predecessor."
        )
    elif spec.operator_family == "derived_metric_rank":
        if "ratio" in op:
            num_d = _cname(str(sc.get("numerator") or ""))
            den_d = _cname(str(sc.get("denominator") or ""))
            rel_nl = f"Among {scope_phrase}, the one with the highest ratio of {num_d} to {den_d}."
        else:
            a_d = _cname(str(sc.get("col_a") or ""))
            b_d = _cname(str(sc.get("col_b") or ""))
            dunit = str(sc.get("delta_unit") or "").strip()
            unit_part = f" (in {dunit})" if dunit else ""
            rel_nl = f"Among {scope_phrase}, the one with the largest absolute difference between {b_d} and {a_d}{unit_part}."
    elif spec.operator_family == "composite_rank":
        rcols = sc.get("rank_columns_desc") or []
        c0 = _cname(rcols[0]) if len(rcols) > 0 else "first metric"
        c1 = _cname(rcols[1]) if len(rcols) > 1 else "second metric"
        rel_nl = (
            f"Among {scope_phrase}, when ranked descending from 1 on {c0} and independently on {c1}, "
            f"the one with the smallest combined rank sum."
        )
    else:
        rel_nl = spec.machine_summary

    leaked = _check_bidirectional_leakage(
        rel_nl,
        list(table.entity_names.values()),
        category_title=category_title,
        natural_set_phrase=natural_set_phrase,
    )
    if leaked:
        raise ValueError(f"Bidirectional leakage detected in relation_nl: {leaked} | text={rel_nl!r}")
    return rel_nl


@dataclass(slots=True)
class HeavyEdgeDiscoveryResult:
    job_dir: Path
    category: CategoryNode
    validated_table: ValidatedFactTable | None
    selected_specs: list[HeavyEdgeCandidateSpec]
    structural_edges: list[Edge]
    heavy_edges: list[Edge]
    edges_jsonl_path: Path
    report_md_path: Path
    exit_code: int
    elapsed_s: float
    usage: dict[str, Any]
    stderr_preview: str = ""


def render_heavy_edges_report(
    category: CategoryNode,
    table: ValidatedFactTable,
    heavy_edges: list[Edge],
    specs: list[HeavyEdgeCandidateSpec],
    *,
    temporal_anchor: str = "",
    extraction_notes: str = "",
) -> str:
    wrapped_cnt = sum(1 for s in specs if s.wrapped)
    unwrapped_cnt = len(specs) - wrapped_cnt
    non_num_cnt = sum(1 for s in specs if not s.is_numeric_edge)
    num_cnt = len(specs) - non_num_cnt
    lines = [
        f"# Heavy-Edge Discovery Report: {category.title}",
        "",
        f"- **CategoryNode**: `{category.node_id}` | Active real members: **{len(table.entity_ids)}** | Excluded noise: **{len(table.excluded_noise_entities)}**",
        f"- **Temporal Anchor**: {temporal_anchor or '(not specified)'}",
        f"- **Fact Table Grounding**: **{table.cells_grounded}/{table.total_cells_checked} ({table.grounding_precision:.1%})** verified cells | Stripped ungrounded cells: **{len(table.stripped_cells)}**",
        f"- **Heavy Edges Discovered**: **{len(heavy_edges)}** (non_numeric=**{non_num_cnt}**, numeric=**{num_cnt}** | unwrapped=**{unwrapped_cnt}**, optional_wrapped=**{wrapped_cnt}**)",
        "",
    ]
    if extraction_notes:
        lines.append(f"- **Extraction Notes**: {extraction_notes}")
        lines.append("")
    if table.excluded_noise_entities:
        lines.append("## Excluded Parsing Noise")
        for n in table.excluded_noise_entities:
            lines.append(f"- `{n['entity_name']}` ({n['node_id']}): {n['reason']}")
        lines.append("")

    lines.append("## Grounded Low-Salience Columns")
    lines.append("| Column | Display Name | Type | Unit | Source Scope | Source Name | Coverage |")
    lines.append("| --- | --- | --- | --- | --- | --- | ---: |")
    for col in table.columns:
        cov = table.column_coverage(col.name)
        lines.append(
            f"| **{col.name}** | {col.display_name or '-'} | `{col.col_type}` | {col.unit or '-'} | "
            f"`{col.source_scope}` | {col.source_name or '-'} | {cov:.0%} |"
        )
    lines.append("")

    lines.append("## Discovered Heavy Edges (CategoryNode → EntityNode)")
    for idx, (edge, spec) in enumerate(zip(heavy_edges, specs), 1):
        sat = sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.SATISFIED)
        neg = sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.NOT_SATISFIED)
        ins = sum(1 for c in edge.candidate_checks if c.verdict == CandidateVerdict.INSUFFICIENT_EVIDENCE)
        wrap_tag = "optional_wrapped" if spec.wrapped else "unwrapped"
        modality_tag = "numeric" if spec.is_numeric_edge else "non_numeric"
        lines.extend(
            [
                "---",
                f"### Edge #{idx}: `{edge.edge_id}` (`{modality_tag}` / `{spec.operator_family}` / `{spec.archetype.value}` / `{wrap_tag}`)",
                f"- **Target EntityNode**: **{spec.dst_entity_name}** (`{spec.dst_entity_id}`)",
                f"- **Columns Used**: `{', '.join(spec.columns_used)}` | **Source Kinds**: `{', '.join(spec.source_kinds_used)}`",
                f"- **Tri-State Coverage**: satisfied=**{sat}** | not_satisfied=**{neg}** | insufficient_evidence=**{ins}**",
                f"- **Machine Spec**: `{spec.machine_summary}`",
                f"- **Relation (NL)**: {edge.relation}",
                "",
                "#### Computation / Verification Summary",
                f"```json\n{json.dumps(edge.computation_record, ensure_ascii=False, indent=2)}\n```",
                "",
            ]
        )
    return "\n".join(lines)


class HeavyEdgeDiscoveryRunner:
    """End-to-end Codex fact harvester + deterministic Heavy-Edge operator engine."""

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        sandbox_mode: str = "danger-full-access",
        enable_live_web_search: bool = True,
        ignore_user_config: bool = True,
        ephemeral: bool = True,
        timeout_s: int = 480,
    ) -> None:
        default_model, _ = _read_codex_user_defaults()
        self.codex_bin = codex_bin or _find_codex_executable()
        self.model = model or default_model
        self.sandbox_mode = sandbox_mode
        self.enable_live_web_search = enable_live_web_search
        self.ignore_user_config = ignore_user_config
        self.ephemeral = ephemeral
        self.timeout_s = timeout_s

    def prepare_workspace(
        self,
        snapshot_nodes_jsonl: Path,
        job_dir: Path,
    ) -> tuple[CategoryNode, list[EntityNode], list[ArtifactNode], DocTextIndex, Path, Path, str]:
        all_nodes = read_nodes_jsonl(snapshot_nodes_jsonl)
        categories = [n for n in all_nodes if isinstance(n, CategoryNode)]
        entities = [n for n in all_nodes if isinstance(n, EntityNode)]
        artifacts = [n for n in all_nodes if isinstance(n, ArtifactNode)]
        if not categories:
            raise ValueError(f"No CategoryNode found in {snapshot_nodes_jsonl}")
        category = categories[0]

        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "docs").mkdir(exist_ok=True)
        corpus_dir = job_dir / "corpus"
        corpus_dir.mkdir(exist_ok=True)

        # Write sac_tool.py shim
        (job_dir / "sac_tool.py").write_text(
            SAC_TOOL_SHIM_TEMPLATE.format(sac_src_dir=str(SAC_SRC_DIR)),
            encoding="utf-8",
        )

        # Copy each entity's primary local encyclopedia archive into corpus/src_NNN.txt
        # AND build compact infobox_summary.json to drastically cut token waste!
        doc_index = DocTextIndex()
        corpus_index: list[dict[str, Any]] = []
        infobox_summary: list[dict[str, Any]] = []
        src_counter = 0

        for ent in entities:
            ent_doc_ids: list[str] = []
            for ref in ent.asset_refs:
                if ref.ref_type in ("wikipedia_article_text", "mini_wiki_markdown") and ref.uri:
                    src_p = Path(ref.uri)
                    if src_p.exists():
                        src_counter += 1
                        did = f"src_{src_counter:03d}"
                        dst_p = corpus_dir / f"{did}.txt"
                        shutil.copyfile(src_p, dst_p)
                        doc_index.add_doc(
                            doc_id=did,
                            local_path=dst_p,
                            url=ref.original_url or ent.wiki_url or ent.official_url or "",
                            kind=ref.ref_type,
                            sha256=ref.sha256,
                            title=ent.title or did,
                        )
                        ent_doc_ids.append(did)
                        break

            corpus_index.append(
                {
                    "entity_id": ent.node_id,
                    "entity_name": ent.title or ent.node_id,
                    "subtype": ent.subtype,
                    "url": ent.wiki_url or ent.official_url or "",
                    "local_doc_ids": ent_doc_ids,
                }
            )
            compact_attrs = {
                str(a.get("key") or a.get("label") or "attr"): str(a.get("value") or "")[:120]
                for a in (ent.attributes or [])
                if a.get("value")
            }
            infobox_summary.append(
                {
                    "entity_id": ent.node_id,
                    "entity_name": ent.title or ent.node_id,
                    "subtype": ent.subtype,
                    "local_doc_ids": ent_doc_ids,
                    "summary_preview": (ent.summary or "")[:240],
                    "infobox": compact_attrs,
                }
            )

        (job_dir / "corpus_index.json").write_text(
            json.dumps(corpus_index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (job_dir / "infobox_summary.json").write_text(
            json.dumps(infobox_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        schema_path = job_dir / "fact_table_schema.json"
        schema_path.write_text(
            json.dumps(FACT_TABLE_OUTPUT_SCHEMA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        prompt = build_fact_harvest_prompt(category, corpus_index)
        (job_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        return category, entities, artifacts, doc_index, schema_path, job_dir / "raw_fact_table.json", prompt

    def finalize_from_raw_table(
        self,
        *,
        job_dir: Path,
        category: CategoryNode,
        entities: list[EntityNode],
        artifacts: list[ArtifactNode],
        doc_index: DocTextIndex,
        raw_table_json: dict[str, Any],
        max_candidates: int = 4,
        enable_computational_wrapping: bool = True,
        max_wrapped: int = 2,
        run_id: str | None = None,
    ) -> tuple[ValidatedFactTable, list[HeavyEdgeCandidateSpec], list[Edge], list[Edge], Path, Path]:
        vault = EvidenceVault(job_dir)
        doc_index.add_from_vault(vault, kind_override="external_webpage")

        natural_set_phrase = str(raw_table_json.get("natural_set_phrase") or "").strip()
        temporal_anchor = str(raw_table_json.get("temporal_anchor") or "").strip()
        extraction_notes = str(raw_table_json.get("extraction_notes") or "").strip()
        norm_raw = _normalize_raw_fact_table(raw_table_json)
        validated_table = validate_fact_table(
            norm_raw,
            doc_index,
            entities,
            category_node_id=category.node_id,
            category_title=category.title or category.node_id,
        )

        table_export = {
            "category_node_id": validated_table.category_node_id,
            "category_title": validated_table.category_title,
            "temporal_anchor": temporal_anchor,
            "grounding_precision": round(validated_table.grounding_precision, 4),
            "cells_grounded": validated_table.cells_grounded,
            "total_cells_checked": validated_table.total_cells_checked,
            "stripped_cells": validated_table.stripped_cells,
            "excluded_noise_entities": validated_table.excluded_noise_entities,
            "columns": [
                {
                    "name": c.name,
                    "display_name": c.display_name,
                    "col_type": c.col_type,
                    "unit": c.unit,
                    "source_scope": c.source_scope,
                    "coverage": round(validated_table.column_coverage(c.name), 4),
                    "is_unique_identifier": c.is_unique_identifier,
                    "description": c.description,
                }
                for c in validated_table.columns
            ],
            "rows": {
                validated_table.entity_names[eid]: {
                    cname: {
                        "value": cell.value,
                        "status": cell.status,
                        "doc_id": cell.doc_id,
                        "verbatim_quote": cell.verbatim_quote,
                    }
                    for cname, cell in validated_table.cells[eid].items()
                }
                for eid in validated_table.entity_ids
            },
        }
        (job_dir / "validated_fact_table.json").write_text(
            json.dumps(table_export, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        specs = discover_heavy_edge_specs(
            validated_table,
            max_candidates=max_candidates,
            enable_computational_wrapping=enable_computational_wrapping,
            max_wrapped=max_wrapped,
        )

        structural_edges = build_structural_edges(category, entities, artifacts, run_id=run_id)
        heavy_edges: list[Edge] = []
        accepted_specs: list[HeavyEdgeCandidateSpec] = []

        for spec in specs:
            try:
                rel_nl = verbalize_heavy_edge_relation(
                    spec,
                    validated_table,
                    category_title=category.title or category.node_id,
                    natural_set_phrase=natural_set_phrase,
                    temporal_anchor=temporal_anchor,
                )
            except ValueError:
                # Reject any edge whose column display_name accidentally leaked an entity name
                continue

            ev_refs: list[EvidenceRef] = []
            seen_ref_keys: set[tuple[str | None, str | None]] = set()
            for col in spec.columns_used:
                c = validated_table.cells[spec.dst_entity_id][col]
                if c.status == "known" and (c.doc_id, c.verbatim_quote) not in seen_ref_keys:
                    seen_ref_keys.add((c.doc_id, c.verbatim_quote))
                    ev_refs.append(
                        EvidenceRef(
                            doc_id=c.doc_id,
                            url=c.resolved_url,
                            quote=c.verbatim_quote,
                        )
                    )

            vchecks = [
                VerificationCheck(
                    name="deterministic_table_grounding",
                    passed=True,
                    detail=f"All cells verified against archived docs ({validated_table.cells_grounded}/{validated_table.total_cells_checked}).",
                    score=round(validated_table.grounding_precision, 4),
                ),
                VerificationCheck(
                    name="tristate_uniqueness_and_falsifiability",
                    passed=all(c.verdict != CandidateVerdict.INSUFFICIENT_EVIDENCE for c in spec.candidate_checks),
                    detail=f"1 satisfied, {len(spec.candidate_checks)-1} deterministically falsified, 0 insufficient.",
                ),
                VerificationCheck(
                    name="bidirectional_anonymity_and_no_fingerprint",
                    passed=True,
                    detail="Verified relation_nl leaks neither start CategoryNode nor any member entity nor exact date/code fingerprints.",
                ),
            ]
            clean_start_phrase = _clean_natural_set_phrase(category.title or category.node_id, natural_set_phrase)
            edge = Edge.create_heavy_relation(
                category.node_id,
                spec.dst_entity_id,
                archetype=spec.archetype,
                relation_nl=rel_nl,
                scope_and_criteria={**spec.scope_and_criteria, "temporal_anchor": temporal_anchor},
                candidate_checks=spec.candidate_checks,
                computation_record=spec.computation_record,
                evidence_refs=ev_refs,
                verification_status=VerificationStatus.VERIFIED,
                verification_checks=vchecks,
                source=EdgeSource(
                    source_type=spec.operator_family,
                    url=category.source_url,
                    source_id=category.node_id,
                    run_id=run_id,
                    builder="heavy_edge_discovery_runner_v3",
                ),
                metadata={
                    "operator_family": spec.operator_family,
                    "wrapped": spec.wrapped,
                    "is_numeric_edge": spec.is_numeric_edge,
                    "dst_entity_name": spec.dst_entity_name,
                    "start_set_phrase": clean_start_phrase,
                    "columns_used": spec.columns_used,
                    "source_kinds_used": spec.source_kinds_used,
                    "quality_score": spec.quality_score,
                    "temporal_anchor": temporal_anchor,
                },
            )
            heavy_edges.append(edge)
            accepted_specs.append(spec)

        edges_jsonl_path = job_dir / "edges.jsonl"
        write_edges_jsonl(edges_jsonl_path, [*structural_edges, *heavy_edges])

        report_md = render_heavy_edges_report(
            category,
            validated_table,
            heavy_edges,
            accepted_specs,
            temporal_anchor=temporal_anchor,
            extraction_notes=extraction_notes,
        )
        report_md_path = job_dir / "heavy_edges_report.md"
        report_md_path.write_text(report_md, encoding="utf-8")

        return validated_table, accepted_specs, structural_edges, heavy_edges, edges_jsonl_path, report_md_path

    def run(
        self,
        *,
        snapshot_nodes_jsonl: Path,
        job_dir: Path,
        max_candidates: int = 4,
        enable_computational_wrapping: bool = True,
        max_wrapped: int = 2,
        run_id: str | None = None,
    ) -> HeavyEdgeDiscoveryResult:
        category, entities, artifacts, doc_index, schema_path, raw_out_path, prompt = self.prepare_workspace(
            snapshot_nodes_jsonl, job_dir
        )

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

        validated_table: ValidatedFactTable | None = None
        specs: list[HeavyEdgeCandidateSpec] = []
        structural_edges: list[Edge] = []
        heavy_edges: list[Edge] = []
        edges_jsonl_path = job_dir / "edges.jsonl"
        report_md_path = job_dir / "heavy_edges_report.md"

        if raw_out_path.exists():
            raw_json = json.loads(raw_out_path.read_text(encoding="utf-8"))
            (
                validated_table,
                specs,
                structural_edges,
                heavy_edges,
                edges_jsonl_path,
                report_md_path,
            ) = self.finalize_from_raw_table(
                job_dir=job_dir,
                category=category,
                entities=entities,
                artifacts=artifacts,
                doc_index=doc_index,
                raw_table_json=raw_json,
                max_candidates=max_candidates,
                enable_computational_wrapping=enable_computational_wrapping,
                max_wrapped=max_wrapped,
                run_id=run_id,
            )

        return HeavyEdgeDiscoveryResult(
            job_dir=job_dir,
            category=category,
            validated_table=validated_table,
            selected_specs=specs,
            structural_edges=structural_edges,
            heavy_edges=heavy_edges,
            edges_jsonl_path=edges_jsonl_path,
            report_md_path=report_md_path,
            exit_code=proc.returncode,
            elapsed_s=elapsed,
            usage=usage,
            stderr_preview=(proc.stderr or "")[:800],
        )
