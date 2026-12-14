"""Zero-trust Low-Salience Fact Table Validator & Heavy-Edge Operator Engine.

Implements the Low-Salience, High-Falsifiability principle:
1. Every `known` cell in an extracted fact table MUST carry a `(doc_id, verbatim_quote)`
   deterministically verified against archived local documents (Wikipedia pages,
   EntityMiniWikis, or newly archived open-web external registries/tables).
   Ungrounded cells are deterministically downgraded to `missing`.
2. Operators strictly enforce tri-state falsifiability: `missing` NEVER counts as
   `not_satisfied` (preventing false uniqueness / false superlatives).
3. Unwrapped operators (cross-source alignment, multi-facet low-salience funnel,
   direct/filtered order-statistics) form the default core; computational wrapping
   (derived metrics, distribution-anchored median/mean proximity, adjacent-gap,
   composite Borda rank) is strictly OPTIONAL and balanced with unwrapped edges.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .evidence_store import EvidenceVault
from .mini_wiki_validator import (
    COOCCURRENCE_WINDOW_CHARS,
    MIN_QUOTE_CHARS,
    _entity_anchor_tokens,
    _norm_for_substring,
)
from .nodes import ArtifactNode, EntityNode
from .schemas import CandidateCheck, CandidateVerdict, RelationArchetype


@dataclass(slots=True)
class IndexedDoc:
    doc_id: str
    url: str
    kind: str  # "wikipedia_page" | "mini_wiki_markdown" | "external_webpage" | "vault_webpage"
    local_path: str
    sha256: str | None = None
    title: str = ""
    norm_text: str | None = None


class DocTextIndex:
    """Unified lookup over all local archived documents (graph artifacts + vault docs)."""

    def __init__(self) -> None:
        self._docs: dict[str, IndexedDoc] = {}

    def add_doc(
        self,
        *,
        doc_id: str,
        local_path: str | Path,
        url: str = "",
        kind: str = "external_webpage",
        sha256: str | None = None,
        title: str = "",
    ) -> None:
        did = str(doc_id).strip()
        if not did:
            return
        self._docs[did] = IndexedDoc(
            doc_id=did,
            url=url,
            kind=kind,
            local_path=str(local_path),
            sha256=sha256,
            title=title,
        )

    def add_from_vault(self, vault: EvidenceVault, *, kind_override: str = "external_webpage") -> None:
        for rec in vault.list_docs():
            if rec.kind == "search_results":
                continue
            self.add_doc(
                doc_id=rec.doc_id,
                local_path=vault.job_dir / rec.text_path,
                url=rec.url,
                kind=kind_override,
                sha256=rec.sha256,
                title=rec.title,
            )

    def add_from_artifacts(self, artifacts: list[ArtifactNode]) -> None:
        for idx, art in enumerate(artifacts, 1):
            if not art.local_path:
                continue
            did = art.doc_id or f"art_{idx:03d}"
            # Avoid overwriting vault docs if identical doc_id already registered
            if did in self._docs:
                continue
            self.add_doc(
                doc_id=did,
                local_path=art.local_path,
                url=art.original_url or "",
                kind=art.subtype or "webpage",
                sha256=art.sha256,
                title=art.title or "",
            )

    def get(self, doc_id: str) -> IndexedDoc | None:
        return self._docs.get(str(doc_id or "").strip())

    def list_docs(self) -> list[IndexedDoc]:
        return list(self._docs.values())

    def get_norm_text(self, doc_id: str) -> str | None:
        doc = self.get(doc_id)
        if doc is None:
            return None
        if doc.norm_text is None:
            p = Path(doc.local_path)
            if not p.exists():
                return None
            doc.norm_text = _norm_for_substring(p.read_text(encoding="utf-8", errors="replace"))
        return doc.norm_text


def _normalize_col_type(col_type: str) -> str:
    ct = (col_type or "categorical").strip().lower()
    if ct == "numeric":
        return "quantity"  # backwards-compatible alias
    return ct


def parse_typed_value(raw_value: Any, col_type: str) -> tuple[Any, float | None]:
    """Return `(normalized_value, comparable_numeric_key)` for a cell value."""
    if raw_value is None:
        return None, None
    ct = _normalize_col_type(col_type)
    if ct == "boolean":
        if isinstance(raw_value, bool):
            return raw_value, (1.0 if raw_value else 0.0)
        s = str(raw_value).strip().lower()
        if s in {"true", "yes", "1"}:
            return True, 1.0
        if s in {"false", "no", "0"}:
            return False, 0.0
        return None, None
    if ct in ("quantity", "ordinal_id"):
        if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
            v = float(raw_value)
            return v, v
        s = str(raw_value).replace(",", "").strip()
        try:
            v = float(s)
            return v, v
        except ValueError:
            return None, None
    if ct == "date":
        s = str(raw_value).strip()
        if not s:
            return None, None
        # Support YYYY, YYYY-MM, YYYY-MM-DD
        parts = s.split("-")
        try:
            year = int(parts[0])
            if len(parts) == 1:
                return year, float(year)
            month = int(parts[1])
            day = int(parts[2]) if len(parts) >= 3 else 1
            d = dt.date(year, month, day)
            # Store ISO string + exact ordinal day for sorting/comparison
            return d.isoformat(), float(d.toordinal())
        except Exception:
            return None, None
    if ct == "string_list":
        items: list[str] = []
        if isinstance(raw_value, (list, tuple, set)):
            raw_items = list(raw_value)
        else:
            s = str(raw_value).strip()
            if not s:
                return None, None
            if s.startswith("[") and s.endswith("]"):
                import json as _json
                try:
                    parsed_list = _json.loads(s)
                    raw_items = parsed_list if isinstance(parsed_list, list) else [s]
                except Exception:
                    raw_items = [x for x in s.strip("[]").split(";")]
            else:
                sep = ";" if ";" in s else ("|" if "|" in s else ",")
                raw_items = s.split(sep)
        seen_low: set[str] = set()
        for it in raw_items:
            clean_it = str(it or "").strip().strip('"').strip("'")
            if clean_it and clean_it.lower() not in seen_low:
                seen_low.add(clean_it.lower())
                items.append(clean_it)
        return (items if items else None), None
    # categorical
    s = str(raw_value).strip()
    return (s if s else None), None


def _extract_year_from_date_val(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(int(val))
    s = str(val or "").strip()
    if not s:
        return None
    parts = s.split("-")
    try:
        return float(int(parts[0]))
    except ValueError:
        return None


def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks (handling ties properly) for Spearman correlation."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and math.isclose(values[order[j + 1]], values[order[i]], rel_tol=1e-9, abs_tol=1e-9):
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rank_corr(xs: list[float], ys: list[float]) -> float:
    """Pure-stdlib Spearman rank correlation coefficient in [-1, 1]."""
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 1.0  # constant column -> treat as degenerate/collinear
    return num / (dx * dy)


@dataclass(slots=True)
class ValidatedCell:
    value: Any
    numeric_key: float | None
    status: str  # "known" | "missing"
    doc_id: str | None = None
    doc_kind: str | None = None
    resolved_url: str | None = None
    verbatim_quote: str | None = None
    note: str = ""


@dataclass(slots=True)
class ColumnSpec:
    name: str
    col_type: str  # "categorical" | "boolean" | "string_list" | "quantity" | "ordinal_id" | "date"
    display_name: str = ""
    description: str = ""
    unit: str = ""
    source_scope: str = "entity_archive"  # "entity_archive" | "external_registry" | "mixed"
    source_name: str = ""
    is_unique_identifier: bool = False


@dataclass(slots=True)
class ValidatedFactTable:
    category_node_id: str
    category_title: str
    columns: list[ColumnSpec]
    entity_ids: list[str]
    entity_names: dict[str, str]
    cells: dict[str, dict[str, ValidatedCell]]  # entity_id -> col_name -> ValidatedCell
    total_cells_checked: int
    cells_grounded: int
    stripped_cells: list[dict[str, Any]] = field(default_factory=list)
    excluded_noise_entities: list[dict[str, Any]] = field(default_factory=list)

    @property
    def grounding_precision(self) -> float:
        return self.cells_grounded / max(1, self.total_cells_checked)

    def column_coverage(self, col_name: str, entity_subset: list[str] | None = None) -> float:
        eids = entity_subset if entity_subset is not None else self.entity_ids
        if not eids:
            return 0.0
        known = sum(1 for eid in eids if self.cells[eid][col_name].status == "known")
        return known / len(eids)


def validate_fact_table(
    raw_table: dict[str, Any],
    doc_index: DocTextIndex,
    entities: list[EntityNode],
    *,
    category_node_id: str,
    category_title: str,
) -> ValidatedFactTable:
    """Deterministically verify every cell's `(doc_id, verbatim_quote)` against archived docs."""
    entity_by_name = {(e.title or "").strip().lower(): e for e in entities}
    entity_by_id = {e.node_id: e for e in entities}

    noise_names = {
        str(x.get("entity_name") or "").strip().lower(): str(x.get("reason") or "noise")
        for x in (raw_table.get("excluded_noise_entities") or [])
        if str(x.get("entity_name") or "").strip()
    }
    excluded_noise = [
        {"entity_name": e.title, "node_id": e.node_id, "reason": noise_names[(e.title or "").strip().lower()]}
        for e in entities
        if (e.title or "").strip().lower() in noise_names
    ]
    active_entities = [e for e in entities if (e.title or "").strip().lower() not in noise_names]

    columns: list[ColumnSpec] = []
    for c in raw_table.get("columns") or []:
        cname = str(c.get("name") or "").strip()
        if not cname:
            continue
        columns.append(
            ColumnSpec(
                name=cname,
                col_type=_normalize_col_type(str(c.get("col_type") or "categorical")),
                display_name=str(c.get("display_name") or "").strip(),
                description=str(c.get("description") or "").strip(),
                unit=str(c.get("unit") or "").strip(),
                source_scope=str(c.get("source_scope") or "entity_archive").strip().lower(),
                source_name=str(c.get("source_name") or "").strip(),
                is_unique_identifier=bool(c.get("is_unique_identifier", False)),
            )
        )
    col_by_name = {c.name: c for c in columns}

    # Auto-detect shared multi-entity docs for ±450-char entity co-occurrence guard
    shared_doc_ids = {str(x).strip() for x in (raw_table.get("shared_sources_used") or []) if str(x).strip()}
    doc_entity_hits: dict[str, set[str]] = {}
    for row in raw_table.get("rows") or []:
        rname = str(row.get("entity_name") or "").strip().lower()
        for cell in (row.get("cells") or {}).values():
            if isinstance(cell, dict) and cell.get("doc_id"):
                doc_entity_hits.setdefault(str(cell["doc_id"]).strip(), set()).add(rname)
    for did, enames in doc_entity_hits.items():
        if len(enames) >= 2:
            shared_doc_ids.add(did)

    raw_rows_by_eid: dict[str, dict[str, Any]] = {}
    for row in raw_table.get("rows") or []:
        rid = str(row.get("entity_id") or "").strip()
        rname = str(row.get("entity_name") or "").strip().lower()
        ent = entity_by_id.get(rid) or entity_by_name.get(rname)
        if ent is not None:
            raw_rows_by_eid[ent.node_id] = row

    cells: dict[str, dict[str, ValidatedCell]] = {}
    total_checked = 0
    grounded = 0
    stripped: list[dict[str, Any]] = []

    for ent in active_entities:
        eid = ent.node_id
        ename = ent.title or eid
        row = raw_rows_by_eid.get(eid) or {}
        raw_cells = row.get("cells") or {}
        cells[eid] = {}

        for col in columns:
            rc = raw_cells.get(col.name)
            if not isinstance(rc, dict) or str(rc.get("status") or "missing").strip().lower() != "known":
                cells[eid][col.name] = ValidatedCell(
                    value=None,
                    numeric_key=None,
                    status="missing",
                    note=str(rc.get("note") or "") if isinstance(rc, dict) else "not_provided",
                )
                continue

            total_checked += 1
            did = str(rc.get("doc_id") or "").strip()
            quote = str(rc.get("verbatim_quote") or "").strip()
            val, num_key = parse_typed_value(rc.get("value"), col.col_type)

            fail_reason: str | None = None
            doc_obj = doc_index.get(did)
            if val is None:
                fail_reason = f"unparseable_value_for_{col.col_type}"
            elif doc_obj is None:
                fail_reason = "doc_id_not_indexed"
            elif len(quote) < MIN_QUOTE_CHARS:
                fail_reason = f"quote_too_short(<{MIN_QUOTE_CHARS})"
            else:
                norm_doc = doc_index.get_norm_text(did)
                norm_q = _norm_for_substring(quote)
                if not norm_doc or not norm_q or norm_doc.find(norm_q) < 0:
                    fail_reason = "quote_not_found_in_archived_doc"
                elif did in shared_doc_ids:
                    tokens = _entity_anchor_tokens(ename)
                    # Deterministic closed-registry absence check: for boolean external_registry membership
                    # columns with value=False, prove the entity is genuinely absent from the archived registry!
                    is_registry_absence = (
                        col.col_type == "boolean"
                        and val is False
                        and col.source_scope == "external_registry"
                    )
                    if is_registry_absence:
                        if tokens and any(t in norm_doc for t in tokens):
                            fail_reason = "entity_actually_present_in_registry_doc"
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
                            fail_reason = "quote_not_near_entity_in_shared_doc"

            if fail_reason is not None:
                stripped.append(
                    {
                        "entity_name": ename,
                        "column": col.name,
                        "reason": fail_reason,
                        "raw_value": rc.get("value"),
                        "doc_id": did,
                    }
                )
                cells[eid][col.name] = ValidatedCell(
                    value=None,
                    numeric_key=None,
                    status="missing",
                    note=f"stripped:{fail_reason}",
                )
            else:
                grounded += 1
                cells[eid][col.name] = ValidatedCell(
                    value=val,
                    numeric_key=num_key,
                    status="known",
                    doc_id=did,
                    doc_kind=doc_obj.kind if doc_obj else None,
                    resolved_url=doc_obj.url if doc_obj else None,
                    verbatim_quote=quote,
                    note=str(rc.get("note") or ""),
                )

    return ValidatedFactTable(
        category_node_id=category_node_id,
        category_title=category_title,
        columns=columns,
        entity_ids=[e.node_id for e in active_entities],
        entity_names={e.node_id: (e.title or e.node_id) for e in active_entities},
        cells=cells,
        total_cells_checked=total_checked,
        cells_grounded=grounded,
        stripped_cells=stripped,
        excluded_noise_entities=excluded_noise,
    )


@dataclass(slots=True)
class PredicateSpec:
    col_name: str
    op: str  # "eq" | "gte" | "lte" | "lt" | "gt" | "year_lte" | "year_gte" | "contains" | "not_contains"
    target_value: Any
    display_label: str
    match_count: int

    def evaluate(self, cell: ValidatedCell) -> CandidateVerdict:
        if cell.status != "known" or cell.value is None:
            return CandidateVerdict.INSUFFICIENT_EVIDENCE
        if self.op == "eq":
            ok = str(cell.value).strip().lower() == str(self.target_value).strip().lower()
            return CandidateVerdict.SATISFIED if ok else CandidateVerdict.NOT_SATISFIED
        if self.op in ("contains", "not_contains"):
            if not isinstance(cell.value, (list, tuple, set)):
                return CandidateVerdict.INSUFFICIENT_EVIDENCE
            low_items = {str(x).strip().lower() for x in cell.value}
            present = str(self.target_value).strip().lower() in low_items
            ok = present if self.op == "contains" else (not present)
            return CandidateVerdict.SATISFIED if ok else CandidateVerdict.NOT_SATISFIED
        if self.op in ("year_lte", "year_gte"):
            yr = _extract_year_from_date_val(cell.value)
            if yr is None:
                return CandidateVerdict.INSUFFICIENT_EVIDENCE
            tv = float(self.target_value)
            ok = (yr <= tv) if self.op == "year_lte" else (yr >= tv)
            return CandidateVerdict.SATISFIED if ok else CandidateVerdict.NOT_SATISFIED
        if cell.numeric_key is None:
            return CandidateVerdict.INSUFFICIENT_EVIDENCE
        tv = float(self.target_value)
        if self.op == "gte":
            ok = cell.numeric_key >= tv
        elif self.op == "lte":
            ok = cell.numeric_key <= tv
        elif self.op == "gt":
            ok = cell.numeric_key > tv
        elif self.op == "lt":
            ok = cell.numeric_key < tv
        else:
            return CandidateVerdict.INSUFFICIENT_EVIDENCE
        return CandidateVerdict.SATISFIED if ok else CandidateVerdict.NOT_SATISFIED


def _coarsen_quantity(val: float) -> float:
    """Round a numeric threshold to a clean 1-2 significant-digit boundary (anti-fingerprinting)."""
    if val == 0:
        return 0.0
    sign = -1.0 if val < 0 else 1.0
    av = abs(val)
    exp = math.floor(math.log10(av))
    step = 10.0 ** max(0, exp - 1)
    if step >= 10:
        # Snap to clean multiples of 5 * step (e.g. 50, 100, 500, 1000, 5000, 10000)
        nice_step = 5.0 * step if av / step >= 20 else step
        return sign * round(av / nice_step) * nice_step
    if av >= 10:
        return sign * round(av / 5.0) * 5.0
    return sign * round(av)


@dataclass(slots=True)
class HeavyEdgeCandidateSpec:
    operator_family: str  # "candidate_funnel" | "filtered_order_stat" | "derived_metric_rank" | "distribution_anchored" | "adjacent_gap" | "composite_rank"
    archetype: RelationArchetype
    wrapped: bool
    dst_entity_id: str
    dst_entity_name: str
    columns_used: list[str]
    source_kinds_used: list[str]
    scope_and_criteria: dict[str, Any]
    candidate_checks: list[CandidateCheck]
    computation_record: dict[str, Any]
    quality_score: float
    machine_summary: str
    is_numeric_edge: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archetype"] = self.archetype.value
        for c in d["candidate_checks"]:
            if isinstance(c.get("verdict"), CandidateVerdict):
                c["verdict"] = c["verdict"].value
        return d


def _build_low_salience_predicates(
    table: ValidatedFactTable,
    *,
    min_matches: int = 3,
    max_match_ratio: float = 0.85,
) -> list[PredicateSpec]:
    """Generate candidate low-salience predicates (every predicate matches >= min_matches)."""
    n = len(table.entity_ids)
    max_matches = max(min_matches, int(math.floor(n * max_match_ratio)))
    preds: list[PredicateSpec] = []

    for col in table.columns:
        if col.is_unique_identifier:
            continue
        known_cells = [table.cells[eid][col.name] for eid in table.entity_ids if table.cells[eid][col.name].status == "known"]
        if len(known_cells) < min_matches + 1:
            continue

        if col.col_type == "string_list":
            item_counts: dict[str, tuple[str, int]] = {}
            for c in known_cells:
                if not isinstance(c.value, (list, tuple, set)):
                    continue
                for it in c.value:
                    k = str(it).strip().lower()
                    if not k:
                        continue
                    if k not in item_counts:
                        item_counts[k] = (str(it).strip(), 0)
                    item_counts[k] = (item_counts[k][0], item_counts[k][1] + 1)
            known_n = len(known_cells)
            for _, (disp_item, cnt) in item_counts.items():
                if min_matches <= cnt <= max_matches:
                    preds.append(
                        PredicateSpec(
                            col_name=col.name,
                            op="contains",
                            target_value=disp_item,
                            display_label=f"{col.name} contains {disp_item}",
                            match_count=cnt,
                        )
                    )
                absent_cnt = known_n - cnt
                if min_matches <= absent_cnt <= max_matches and cnt >= 2:
                    preds.append(
                        PredicateSpec(
                            col_name=col.name,
                            op="not_contains",
                            target_value=disp_item,
                            display_label=f"{col.name} excludes {disp_item}",
                            match_count=absent_cnt,
                        )
                    )
        elif col.col_type in ("categorical", "boolean"):
            counts: dict[str, tuple[Any, int]] = {}
            for c in known_cells:
                k = str(c.value).strip().lower()
                if k not in counts:
                    counts[k] = (c.value, 0)
                counts[k] = (counts[k][0], counts[k][1] + 1)
            for _, (disp_val, cnt) in counts.items():
                if min_matches <= cnt <= max_matches:
                    preds.append(
                        PredicateSpec(
                            col_name=col.name,
                            op="eq",
                            target_value=disp_val,
                            display_label=f"{col.name} == {disp_val}",
                            match_count=cnt,
                        )
                    )
        elif col.col_type == "date":
            # Anti-fingerprinting: ONLY use coarse 5-year boundaries (e.g. 1965, 1970, 1995), NEVER exact YYYY-MM-DD!
            years = sorted(
                {
                    int(_extract_year_from_date_val(c.value))
                    for c in known_cells
                    if _extract_year_from_date_val(c.value) is not None
                }
            )
            if len(years) < 4:
                continue
            raw_qs = [years[len(years) // 3], years[len(years) // 2], years[(2 * len(years)) // 3]]
            coarse_years: list[int] = []
            for y in raw_qs:
                cy = int(round(y / 5.0) * 5)
                if cy not in coarse_years:
                    coarse_years.append(cy)
            for cy in coarse_years:
                for op, sym in (("year_lte", "<="), ("year_gte", ">=")):
                    cnt = 0
                    for eid in table.entity_ids:
                        yr = _extract_year_from_date_val(table.cells[eid][col.name].value)
                        if yr is None:
                            continue
                        if (yr <= cy) if op == "year_lte" else (yr >= cy):
                            cnt += 1
                    if min_matches <= cnt <= max_matches:
                        preds.append(
                            PredicateSpec(
                                col_name=col.name,
                                op=op,
                                target_value=cy,
                                display_label=f"{col.name} {sym} {cy}",
                                match_count=cnt,
                            )
                        )
        elif col.col_type == "quantity":
            # Anti-fingerprinting: NEVER emit ordinal_id thresholds (e.g. bank_code >= 16600)
            # and coarsen quantity thresholds to clean 1-2 sig-digit round numbers!
            nums = sorted({c.numeric_key for c in known_cells if c.numeric_key is not None})
            if len(nums) < 4:
                continue
            quantiles = [
                nums[len(nums) // 3],
                nums[len(nums) // 2],
                nums[(2 * len(nums)) // 3],
            ]
            seen_thr: set[float] = set()
            for raw_thr in quantiles:
                thr = _coarsen_quantity(raw_thr)
                if thr in seen_thr:
                    continue
                seen_thr.add(thr)
                disp_thr = str(int(thr)) if float(thr).is_integer() else f"{thr:.2f}"
                for op, sym in (("lte", "<="), ("gte", ">=")):
                    cnt = sum(
                        1
                        for eid in table.entity_ids
                        if table.cells[eid][col.name].numeric_key is not None
                        and (
                            table.cells[eid][col.name].numeric_key <= thr
                            if op == "lte"
                            else table.cells[eid][col.name].numeric_key >= thr
                        )
                    )
                    if min_matches <= cnt <= max_matches:
                        preds.append(
                            PredicateSpec(
                                col_name=col.name,
                                op=op,
                                target_value=thr,
                                display_label=f"{col.name} {sym} {disp_thr}",
                                match_count=cnt,
                            )
                        )
    return preds


def _collect_source_kinds(table: ValidatedFactTable, eids: list[str], cols: list[str]) -> list[str]:
    kinds: set[str] = set()
    for eid in eids:
        for col in cols:
            c = table.cells[eid][col]
            if c.status == "known" and c.doc_kind:
                kinds.add(c.doc_kind)
    return sorted(kinds)


def _is_cross_source(table: ValidatedFactTable, cols: list[str], source_kinds: list[str]) -> bool:
    col_scopes = {c.source_scope for c in table.columns if c.name in cols}
    if len(col_scopes - {"mixed"}) >= 2 or ("mixed" in col_scopes and len(col_scopes) >= 2):
        return True
    has_ext = any("external" in k or "webpage" in k for k in source_kinds)
    has_wiki = any("wiki" in k for k in source_kinds)
    return has_ext and has_wiki


def _infer_archetype(default_arch: RelationArchetype, table: ValidatedFactTable, cols: list[str], source_kinds: list[str]) -> RelationArchetype:
    if _is_cross_source(table, cols, source_kinds):
        if default_arch in (RelationArchetype.CANDIDATE_FUNNEL, RelationArchetype.COMPUTATION_AND_CONSTRAINT):
            return RelationArchetype.CROSS_SOURCE_ALIGNMENT if default_arch == RelationArchetype.CANDIDATE_FUNNEL else default_arch
    return default_arch


def _discover_candidate_funnels(
    table: ValidatedFactTable,
    predicates: list[PredicateSpec],
    *,
    min_loo_matches: int = 2,
) -> list[HeavyEdgeCandidateSpec]:
    """Find minimal low-salience conjunctions (2–3 predicates) with 100% deterministic exclusions."""
    results: list[HeavyEdgeCandidateSpec] = []
    # Keep search snappy by capping predicates per column
    by_col: dict[str, list[PredicateSpec]] = {}
    for p in predicates:
        by_col.setdefault(p.col_name, []).append(p)
    pruned: list[PredicateSpec] = []
    for col_preds in by_col.values():
        pruned.extend(col_preds[:4])

    for k in (2, 3):
        for combo in itertools.combinations(pruned, k):
            # Must use distinct columns
            cols = [p.col_name for p in combo]
            if len(set(cols)) != k:
                continue

            satisfied_eids: list[str] = []
            ambiguous_eids: list[str] = []
            checks: list[CandidateCheck] = []

            for eid in table.entity_ids:
                ename = table.entity_names[eid]
                verdicts = [p.evaluate(table.cells[eid][p.col_name]) for p in combo]
                if all(v == CandidateVerdict.SATISFIED for v in verdicts):
                    satisfied_eids.append(eid)
                    cell0 = table.cells[eid][cols[0]]
                    checks.append(
                        CandidateCheck(
                            candidate_name=ename,
                            candidate_id=eid,
                            verdict=CandidateVerdict.SATISFIED,
                            extracted_value={c: table.cells[eid][c].value for c in cols},
                            raw_quote=cell0.verbatim_quote,
                            source_url=cell0.resolved_url,
                            note="Satisfies all predicates.",
                        )
                    )
                elif any(v == CandidateVerdict.NOT_SATISFIED for v in verdicts):
                    # Pick the first falsifying column for concrete negative evidence!
                    neg_idx = next(i for i, v in enumerate(verdicts) if v == CandidateVerdict.NOT_SATISFIED)
                    neg_col = cols[neg_idx]
                    neg_cell = table.cells[eid][neg_col]
                    checks.append(
                        CandidateCheck(
                            candidate_name=ename,
                            candidate_id=eid,
                            verdict=CandidateVerdict.NOT_SATISFIED,
                            extracted_value={neg_col: neg_cell.value},
                            raw_quote=neg_cell.verbatim_quote,
                            source_url=neg_cell.resolved_url,
                            note=f"Falsified by {combo[neg_idx].display_label}",
                        )
                    )
                else:
                    ambiguous_eids.append(eid)
                    checks.append(
                        CandidateCheck(
                            candidate_name=ename,
                            candidate_id=eid,
                            verdict=CandidateVerdict.INSUFFICIENT_EVIDENCE,
                            note="Missing evidence on remaining predicates; cannot prove exclusion.",
                        )
                    )

            # Strict uniqueness + ZERO ambiguous false exclusions!
            if len(satisfied_eids) != 1 or len(ambiguous_eids) > 0:
                continue

            # Leave-one-out minimality check: dropping ANY predicate must leave >= min_loo_matches
            loo_counts: list[int] = []
            minimal = True
            for drop_i in range(k):
                sub = [combo[j] for j in range(k) if j != drop_i]
                cnt = sum(
                    1
                    for eid in table.entity_ids
                    if all(p.evaluate(table.cells[eid][p.col_name]) == CandidateVerdict.SATISFIED for p in sub)
                )
                loo_counts.append(cnt)
                if cnt < min_loo_matches:
                    minimal = False
                    break
            if not minimal:
                continue

            dst_eid = satisfied_eids[0]
            src_kinds = _collect_source_kinds(table, table.entity_ids, cols)
            arch = _infer_archetype(RelationArchetype.CANDIDATE_FUNNEL, table, cols, src_kinds)
            col_types_used = {c.col_type for c in table.columns if c.name in cols}
            is_numeric = any(ct in ("quantity", "ordinal_id", "date") for ct in col_types_used)
            cross_bonus = 1.5 if arch == RelationArchetype.CROSS_SOURCE_ALIGNMENT else 0.0
            non_num_bonus = 0.8 if not is_numeric else 0.0
            score = 1.2 + cross_bonus + non_num_bonus + 0.3 * min(p.match_count for p in combo) + 0.2 * min(loo_counts)
            results.append(
                HeavyEdgeCandidateSpec(
                    operator_family="candidate_funnel",
                    archetype=arch,
                    wrapped=False,
                    dst_entity_id=dst_eid,
                    dst_entity_name=table.entity_names[dst_eid],
                    columns_used=cols,
                    source_kinds_used=src_kinds,
                    scope_and_criteria={
                        "operator": "minimal_conjunction",
                        "wrapped": False,
                        "is_numeric_edge": is_numeric,
                        "predicates": [asdict(p) for p in combo],
                        "leave_one_out_counts": loo_counts,
                    },
                    candidate_checks=checks,
                    computation_record={
                        "type": "set_intersection",
                        "is_numeric_edge": is_numeric,
                        "total_candidates": len(table.entity_ids),
                        "satisfied_count": 1,
                        "falsified_count": len(table.entity_ids) - 1,
                        "insufficient_count": 0,
                        "leave_one_out_counts": loo_counts,
                    },
                    quality_score=round(score, 3),
                    machine_summary=" AND ".join(p.display_label for p in combo)
                    + f" -> {table.entity_names[dst_eid]} (LOO={loo_counts})",
                    is_numeric_edge=is_numeric,
                )
            )
    return results


def _discover_order_and_wrapped_specs(
    table: ValidatedFactTable,
    predicates: list[PredicateSpec],
    *,
    enable_computational_wrapping: bool = True,
    min_subset_size: int = 4,
    max_collinearity_rho: float = 0.80,
) -> list[HeavyEdgeCandidateSpec]:
    """Discover unwrapped order-stat edges AND optional computationally-wrapped edges.

    Guards:
    - `ordinal_id` columns may ONLY be used in unwrapped `filtered_order_stat` (NEVER averaged,
      differenced, ratioed, or used in Borda composite rank).
    - Two-column wrapped operators strictly reject collinear column pairs (|Spearman rho| > 0.80).
    - Cross-source edges combining entity encyclopedias + external registries receive a priority bonus.
    """
    results: list[HeavyEdgeCandidateSpec] = []
    orderable_cols = [c for c in table.columns if c.col_type in ("quantity", "ordinal_id", "date") and not c.is_unique_identifier]
    cardinal_cols = [c for c in orderable_cols if c.col_type in ("quantity", "date")]
    if not orderable_cols:
        return results

    # Candidate scopes: full set + clean single-predicate subsets (where all non-members are strictly falsified!)
    scopes: list[tuple[str, PredicateSpec | None, list[str]]] = [("full_set", None, list(table.entity_ids))]
    for p in predicates:
        in_eids = [eid for eid in table.entity_ids if p.evaluate(table.cells[eid][p.col_name]) == CandidateVerdict.SATISFIED]
        ambig = [eid for eid in table.entity_ids if p.evaluate(table.cells[eid][p.col_name]) == CandidateVerdict.INSUFFICIENT_EVIDENCE]
        # Only allow clean scopes with ZERO ambiguous exclusions!
        if len(in_eids) >= min_subset_size and len(ambig) == 0:
            scopes.append((p.display_label, p, in_eids))

    def _build_checks_for_ranked(
        scope_pred: PredicateSpec | None,
        scope_eids: list[str],
        val_by_eid: dict[str, float],
        target_eid: str,
        value_cols: list[str],
        metric_label: str,
    ) -> list[CandidateCheck]:
        scope_set = set(scope_eids)
        checks: list[CandidateCheck] = []
        for eid in table.entity_ids:
            ename = table.entity_names[eid]
            if eid not in scope_set:
                assert scope_pred is not None
                sc_cell = table.cells[eid][scope_pred.col_name]
                checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=CandidateVerdict.NOT_SATISFIED,
                        extracted_value={scope_pred.col_name: sc_cell.value},
                        raw_quote=sc_cell.verbatim_quote,
                        source_url=sc_cell.resolved_url,
                        note=f"Excluded by scope filter: {scope_pred.display_label}",
                    )
                )
            else:
                v0 = table.cells[eid][value_cols[0]]
                verdict = CandidateVerdict.SATISFIED if eid == target_eid else CandidateVerdict.NOT_SATISFIED
                checks.append(
                    CandidateCheck(
                        candidate_name=ename,
                        candidate_id=eid,
                        verdict=verdict,
                        extracted_value={
                            **{c: table.cells[eid][c].value for c in value_cols},
                            metric_label: round(val_by_eid[eid], 4),
                        },
                        raw_quote=v0.verbatim_quote,
                        source_url=v0.resolved_url,
                        note=("Selected target." if eid == target_eid else f"In scope; {metric_label}={val_by_eid[eid]:.4g}"),
                    )
                )
        return checks

    for scope_label, scope_pred, scope_eids in scopes:
        # 1. Single-column operators (requires 100% known coverage across scope_eids!)
        for col in orderable_cols:
            if scope_pred is not None and scope_pred.col_name == col.name:
                continue
            if table.column_coverage(col.name, scope_eids) < 1.0:
                continue
            vals = {eid: float(table.cells[eid][col.name].numeric_key) for eid in scope_eids}
            ordered = sorted(scope_eids, key=lambda e: vals[e])
            distinct_vals = sorted(set(vals.values()))
            if len(distinct_vals) < 4:
                continue

            cols_used = ([scope_pred.col_name] if scope_pred else []) + [col.name]
            src_kinds = _collect_source_kinds(table, scope_eids, cols_used)
            cross_bonus = 1.2 if _is_cross_source(table, cols_used, src_kinds) else 0.0
            arch = (
                RelationArchetype.CROSS_SOURCE_ALIGNMENT
                if cross_bonus > 0 and scope_pred is not None
                else RelationArchetype.COMPUTATION_AND_CONSTRAINT
            )

            # 1a. UNWRAPPED: 2nd_highest, 2nd_lowest, minimum (allowed for quantity, date, and ordinal_id)
            order_ops: list[tuple[str, int, float]] = [
                ("2nd_highest", -2, 2.2),
                ("2nd_lowest", 1, 2.0),
                ("minimum", 0, 1.5),
            ]
            if scope_pred is not None:
                order_ops.append(("maximum", -1, 1.7))

            for op_name, idx_pos, base_score in order_ops:
                target_eid = ordered[idx_pos]
                tv = vals[target_eid]
                # Tie-free uniqueness check
                if sum(1 for v in vals.values() if math.isclose(v, tv, rel_tol=1e-9, abs_tol=1e-9)) != 1:
                    continue
                checks = _build_checks_for_ranked(scope_pred, scope_eids, vals, target_eid, [col.name], col.name)
                ordinal_penalty = -0.35 if col.col_type == "ordinal_id" else 0.0
                results.append(
                    HeavyEdgeCandidateSpec(
                        operator_family="filtered_order_stat",
                        archetype=arch,
                        wrapped=False,
                        dst_entity_id=target_eid,
                        dst_entity_name=table.entity_names[target_eid],
                        columns_used=cols_used,
                        source_kinds_used=src_kinds,
                        scope_and_criteria={
                            "operator": f"order_stat:{op_name}",
                            "wrapped": False,
                            "scope": scope_label,
                            "scope_predicate": asdict(scope_pred) if scope_pred else None,
                            "target_column": col.name,
                            "unit": col.unit,
                        },
                        candidate_checks=checks,
                        computation_record={
                            "type": "order_stat",
                            "op": op_name,
                            "scope_size": len(scope_eids),
                            "sorted_values": [(table.entity_names[e], table.cells[e][col.name].value) for e in ordered],
                            "selected_value": table.cells[target_eid][col.name].value,
                        },
                        quality_score=round(base_score + cross_bonus + ordinal_penalty + (0.6 if scope_pred else 0.0) + 0.05 * len(scope_eids), 3),
                        machine_summary=f"[{scope_label}] {op_name}({col.name}) -> {table.entity_names[target_eid]} ({table.cells[target_eid][col.name].value})",
                    )
                )

            # 1b. OPTIONAL WRAPPED: distribution_anchored & adjacent_gap ONLY on cardinal quantity/date (NEVER ordinal_id!)
            if enable_computational_wrapping and col.col_type in ("quantity", "date") and len(scope_eids) >= 5:
                mean_v = statistics.fmean(vals.values())
                med_v = statistics.median(vals.values())
                for stat_name, ref_v in (("closest_to_median", med_v), ("closest_to_mean", mean_v)):
                    # Mean of calendar ordinal days is awkward; allow median for dates, mean+median for quantities
                    if col.col_type == "date" and stat_name == "closest_to_mean" and mean_v > 100000:
                        continue
                    dists = {e: abs(vals[e] - ref_v) for e in scope_eids}
                    by_dist = sorted(scope_eids, key=lambda e: dists[e])
                    d0, d1 = dists[by_dist[0]], dists[by_dist[1]]
                    # Strict margin so rounding / slight noise never flips the winner
                    if d1 - d0 <= max(1e-6, 0.02 * abs(ref_v) if col.col_type == "quantity" else 1.0):
                        continue
                    target_eid = by_dist[0]
                    checks = _build_checks_for_ranked(scope_pred, scope_eids, dists, target_eid, [col.name], f"abs_diff_{stat_name}")
                    results.append(
                        HeavyEdgeCandidateSpec(
                            operator_family="distribution_anchored",
                            archetype=RelationArchetype.COMPUTATION_AND_CONSTRAINT,
                            wrapped=True,
                            dst_entity_id=target_eid,
                            dst_entity_name=table.entity_names[target_eid],
                            columns_used=cols_used,
                            source_kinds_used=src_kinds,
                            scope_and_criteria={
                                "operator": f"wrapped:{stat_name}",
                                "wrapped": True,
                                "scope": scope_label,
                                "scope_predicate": asdict(scope_pred) if scope_pred else None,
                                "target_column": col.name,
                                "unit": col.unit,
                            },
                            candidate_checks=checks,
                            computation_record={
                                "type": stat_name,
                                "scope_size": len(scope_eids),
                                "reference_stat": round(ref_v, 4),
                                "winner_value": table.cells[target_eid][col.name].value,
                                "winner_abs_diff": round(d0, 4),
                                "runner_up_abs_diff": round(d1, 4),
                            },
                            quality_score=round(2.4 + cross_bonus + (0.4 if scope_pred else 0.0) + 0.05 * len(scope_eids), 3),
                            machine_summary=f"[{scope_label}] {stat_name}({col.name}, ref={ref_v:.2f}) -> {table.entity_names[target_eid]} ({table.cells[target_eid][col.name].value})",
                        )
                    )

                # Adjacent-gap wrapping: largest gap from immediate predecessor in ascending order
                gaps: dict[str, float] = {ordered[0]: 0.0}
                for i in range(1, len(ordered)):
                    gaps[ordered[i]] = vals[ordered[i]] - vals[ordered[i - 1]]
                by_gap = sorted(ordered[1:], key=lambda e: gaps[e], reverse=True)
                if len(by_gap) >= 2 and gaps[by_gap[0]] > gaps[by_gap[1]] * 1.15 and gaps[by_gap[0]] > 0:
                    target_eid = by_gap[0]
                    checks = _build_checks_for_ranked(scope_pred, scope_eids, gaps, target_eid, [col.name], "gap_from_prev")
                    results.append(
                        HeavyEdgeCandidateSpec(
                            operator_family="adjacent_gap",
                            archetype=RelationArchetype.COMPUTATION_AND_CONSTRAINT,
                            wrapped=True,
                            dst_entity_id=target_eid,
                            dst_entity_name=table.entity_names[target_eid],
                            columns_used=cols_used,
                            source_kinds_used=src_kinds,
                            scope_and_criteria={
                                "operator": "wrapped:largest_adjacent_gap",
                                "wrapped": True,
                                "scope": scope_label,
                                "scope_predicate": asdict(scope_pred) if scope_pred else None,
                                "target_column": col.name,
                                "unit": col.unit,
                            },
                            candidate_checks=checks,
                            computation_record={
                                "type": "largest_adjacent_gap",
                                "scope_size": len(scope_eids),
                                "sorted_values": [(table.entity_names[e], table.cells[e][col.name].value) for e in ordered],
                                "winner_gap": round(gaps[target_eid], 4),
                                "runner_up_gap": round(gaps[by_gap[1]], 4),
                            },
                            quality_score=round(2.3 + cross_bonus + 0.04 * len(scope_eids), 3),
                            machine_summary=f"[{scope_label}] largest_adjacent_gap({col.name}) -> {table.entity_names[target_eid]} (gap={gaps[target_eid]:.2f})",
                        )
                    )

        # 2. OPTIONAL WRAPPED: Two-column derived metrics (ratio / delta) & composite Borda rank (cardinal cols only + non-collinear!)
        if enable_computational_wrapping and len(cardinal_cols) >= 2:
            for c1, c2 in itertools.combinations(cardinal_cols, 2):
                if table.column_coverage(c1.name, scope_eids) < 1.0 or table.column_coverage(c2.name, scope_eids) < 1.0:
                    continue
                v1 = {e: float(table.cells[e][c1.name].numeric_key) for e in scope_eids}
                v2 = {e: float(table.cells[e][c2.name].numeric_key) for e in scope_eids}
                rho = spearman_rank_corr([v1[e] for e in scope_eids], [v2[e] for e in scope_eids])

                cols_used = ([scope_pred.col_name] if scope_pred else []) + [c1.name, c2.name]
                src_kinds = _collect_source_kinds(table, scope_eids, cols_used)
                cross_bonus = 1.4 if _is_cross_source(table, cols_used, src_kinds) else 0.0

                # 2a. Derived ratio (only when both are positive cardinal quantity columns & non-collinear)
                if (
                    c1.col_type == "quantity"
                    and c2.col_type == "quantity"
                    and abs(rho) <= max_collinearity_rho
                    and all(x > 0 for x in v2.values())
                ):
                    ratios = {e: v1[e] / v2[e] for e in scope_eids}
                    ord_r = sorted(scope_eids, key=lambda e: ratios[e], reverse=True)
                    if len(ord_r) >= 3 and ratios[ord_r[0]] > ratios[ord_r[1]] * 1.03:
                        target_eid = ord_r[0]
                        checks = _build_checks_for_ranked(scope_pred, scope_eids, ratios, target_eid, [c1.name, c2.name], f"{c1.name}_per_{c2.name}")
                        results.append(
                            HeavyEdgeCandidateSpec(
                                operator_family="derived_metric_rank",
                                archetype=RelationArchetype.COMPUTATION_AND_CONSTRAINT,
                                wrapped=True,
                                dst_entity_id=target_eid,
                                dst_entity_name=table.entity_names[target_eid],
                                columns_used=cols_used,
                                source_kinds_used=src_kinds,
                                scope_and_criteria={
                                    "operator": "wrapped:derived_ratio_max",
                                    "wrapped": True,
                                    "scope": scope_label,
                                    "scope_predicate": asdict(scope_pred) if scope_pred else None,
                                    "numerator": c1.name,
                                    "denominator": c2.name,
                                    "spearman_rho": round(rho, 4),
                                },
                                candidate_checks=checks,
                                computation_record={
                                    "type": "derived_ratio_max",
                                    "expression": f"{c1.name} / {c2.name}",
                                    "spearman_rho": round(rho, 4),
                                    "ranked": [(table.entity_names[e], round(ratios[e], 4)) for e in ord_r],
                                },
                                quality_score=round(2.8 + cross_bonus + 0.05 * len(scope_eids), 3),
                                machine_summary=f"[{scope_label}] max({c1.name}/{c2.name}) -> {table.entity_names[target_eid]} ({ratios[target_eid]:.3f})",
                            )
                        )

                # 2b. Derived delta (dates normalized cleanly to years when mixed YYYY vs YYYY-MM-DD, or same-unit quantities)
                if c1.col_type == c2.col_type and (c1.col_type == "date" or (c1.unit and c1.unit == c2.unit)):
                    delta_unit = c1.unit
                    if c1.col_type == "date":
                        # If either column has year-only values (<100000), compare cleanly in calendar years!
                        mixed_or_year = any(x < 100000 for x in v1.values()) or any(x < 100000 for x in v2.values())
                        if mixed_or_year:
                            y1 = {e: _extract_year_from_date_val(table.cells[e][c1.name].value) for e in scope_eids}
                            y2 = {e: _extract_year_from_date_val(table.cells[e][c2.name].value) for e in scope_eids}
                            if any(x is None for x in y1.values()) or any(x is None for x in y2.values()):
                                deltas = {}
                            else:
                                deltas = {e: abs(float(y2[e]) - float(y1[e])) for e in scope_eids}
                                delta_unit = "years"
                        else:
                            deltas = {e: abs(v2[e] - v1[e]) for e in scope_eids}
                            delta_unit = "days"
                    else:
                        deltas = {e: abs(v2[e] - v1[e]) for e in scope_eids}

                    if deltas:
                        ord_d = sorted(scope_eids, key=lambda e: deltas[e], reverse=True)
                        if len(ord_d) >= 3 and deltas[ord_d[0]] > deltas[ord_d[1]] * 1.03 and deltas[ord_d[0]] > 0:
                            target_eid = ord_d[0]
                            checks = _build_checks_for_ranked(scope_pred, scope_eids, deltas, target_eid, [c1.name, c2.name], f"abs_delta_{c2.name}_{c1.name}")
                            results.append(
                                HeavyEdgeCandidateSpec(
                                    operator_family="derived_metric_rank",
                                    archetype=RelationArchetype.COMPUTATION_AND_CONSTRAINT,
                                    wrapped=True,
                                    dst_entity_id=target_eid,
                                    dst_entity_name=table.entity_names[target_eid],
                                    columns_used=cols_used,
                                    source_kinds_used=src_kinds,
                                    scope_and_criteria={
                                        "operator": "wrapped:derived_delta_max",
                                        "wrapped": True,
                                        "scope": scope_label,
                                        "scope_predicate": asdict(scope_pred) if scope_pred else None,
                                        "col_a": c1.name,
                                        "col_b": c2.name,
                                        "delta_unit": delta_unit,
                                        "spearman_rho": round(rho, 4),
                                    },
                                    candidate_checks=checks,
                                    computation_record={
                                        "type": "derived_delta_max",
                                        "expression": f"|{c2.name} - {c1.name}| ({delta_unit})",
                                        "spearman_rho": round(rho, 4),
                                        "ranked": [(table.entity_names[e], round(deltas[e], 4)) for e in ord_d],
                                    },
                                    quality_score=round(2.9 + cross_bonus + 0.05 * len(scope_eids), 3),
                                    machine_summary=f"[{scope_label}] max(|{c2.name}-{c1.name}| in {delta_unit}) -> {table.entity_names[target_eid]} ({deltas[target_eid]:.2f})",
                                )
                            )

                # 2c. Composite Borda rank ONLY across genuinely non-collinear cardinal columns (|rho| <= 0.80!)
                if abs(rho) <= max_collinearity_rho:
                    r1_order = sorted(scope_eids, key=lambda e: v1[e], reverse=True)
                    r2_order = sorted(scope_eids, key=lambda e: v2[e], reverse=True)
                    r1 = {e: i + 1 for i, e in enumerate(r1_order)}
                    r2 = {e: i + 1 for i, e in enumerate(r2_order)}
                    borda = {e: float(r1[e] + r2[e]) for e in scope_eids}
                    ord_b = sorted(scope_eids, key=lambda e: borda[e])
                    if len(ord_b) >= 4 and borda[ord_b[0]] < borda[ord_b[1]]:
                        target_eid = ord_b[0]
                        checks = _build_checks_for_ranked(scope_pred, scope_eids, borda, target_eid, [c1.name, c2.name], "borda_rank_sum")
                        results.append(
                            HeavyEdgeCandidateSpec(
                                operator_family="composite_rank",
                                archetype=RelationArchetype.COMPUTATION_AND_CONSTRAINT,
                                wrapped=True,
                                dst_entity_id=target_eid,
                                dst_entity_name=table.entity_names[target_eid],
                                columns_used=cols_used,
                                source_kinds_used=src_kinds,
                                scope_and_criteria={
                                    "operator": "wrapped:borda_composite_rank",
                                    "wrapped": True,
                                    "scope": scope_label,
                                    "scope_predicate": asdict(scope_pred) if scope_pred else None,
                                    "rank_columns_desc": [c1.name, c2.name],
                                    "spearman_rho": round(rho, 4),
                                },
                                candidate_checks=checks,
                                computation_record={
                                    "type": "borda_composite_rank",
                                    "spearman_rho": round(rho, 4),
                                    "ranked": [(table.entity_names[e], int(borda[e]), r1[e], r2[e]) for e in ord_b],
                                },
                                quality_score=round(2.4 + cross_bonus + 0.04 * len(scope_eids), 3),
                                machine_summary=f"[{scope_label}] min_borda_rank({c1.name}, {c2.name}, rho={rho:.2f}) -> {table.entity_names[target_eid]} (sum={int(borda[target_eid])})",
                            )
                        )
    return results


def _discover_non_ranking_structural_specs(
    table: ValidatedFactTable,
    predicates: list[PredicateSpec],
) -> list[HeavyEdgeCandidateSpec]:
    """Discover 4 non-ranking, zero-fingerprint, purely relational/set primitives:

    1. `singleton_category_outlier`: unique member whose category value occurs only once (count==1).
    2. `multivalue_set_property`: unique member with >1 items in a `string_list` column (e.g. transboundary).
    3. `dominant_group_intersection`: within the strictly largest group of a column (group name hidden!),
       the unique member satisfying a second low-salience non-numeric predicate.
    4. `cross_source_discrepancy`: unique member absent from a closed external registry (`False`) OR
       unique member with differing categorical values across entity_archive vs external_registry.
    """
    results: list[HeavyEdgeCandidateSpec] = []
    n = len(table.entity_ids)
    if n < 5:
        return results

    # 1. Singleton Category Outlier (hides the outlier category name completely!)
    for col in table.columns:
        if col.is_unique_identifier or col.col_type not in ("categorical", "boolean"):
            continue
        if table.column_coverage(col.name) < 1.0:
            continue
        groups: dict[str, list[str]] = {}
        for eid in table.entity_ids:
            k = str(table.cells[eid][col.name].value).strip().lower()
            groups.setdefault(k, []).append(eid)
        singletons = [eids[0] for eids in groups.values() if len(eids) == 1]
        max_group_sz = max(len(eids) for eids in groups.values())
        # Must have EXACTLY ONE singleton outlier, and at least one main cluster of size >= 3
        if len(singletons) == 1 and max_group_sz >= 3 and len(groups) >= 2:
            target_eid = singletons[0]
            # Special case: closed external registry boolean absence -> tag as cross_source_discrepancy!
            is_reg_absence = (
                col.col_type == "boolean"
                and col.source_scope == "external_registry"
                and table.cells[target_eid][col.name].value is False
            )
            fam = "cross_source_discrepancy" if is_reg_absence else "singleton_category_outlier"
            arch = (
                RelationArchetype.CROSS_SOURCE_ALIGNMENT
                if is_reg_absence or col.source_scope == "external_registry"
                else RelationArchetype.CANDIDATE_FUNNEL
            )
            checks: list[CandidateCheck] = []
            for eid in table.entity_ids:
                c = table.cells[eid][col.name]
                gsize = len(groups[str(c.value).strip().lower()])
                checks.append(
                    CandidateCheck(
                        candidate_name=table.entity_names[eid],
                        candidate_id=eid,
                        verdict=CandidateVerdict.SATISFIED if eid == target_eid else CandidateVerdict.NOT_SATISFIED,
                        extracted_value={col.name: c.value, "group_size": gsize},
                        raw_quote=c.verbatim_quote,
                        source_url=c.resolved_url,
                        note=("Unique singleton value in set." if eid == target_eid else f"Shared by {gsize} members."),
                    )
                )
            src_kinds = _collect_source_kinds(table, table.entity_ids, [col.name])
            results.append(
                HeavyEdgeCandidateSpec(
                    operator_family=fam,
                    archetype=arch,
                    wrapped=False,
                    dst_entity_id=target_eid,
                    dst_entity_name=table.entity_names[target_eid],
                    columns_used=[col.name],
                    source_kinds_used=src_kinds,
                    scope_and_criteria={
                        "operator": "closed_registry_unique_absence" if is_reg_absence else "singleton_category_outlier",
                        "wrapped": False,
                        "is_numeric_edge": False,
                        "target_column": col.name,
                    },
                    candidate_checks=checks,
                    computation_record={
                        "type": fam,
                        "group_counts": {k: len(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))},
                        "target_value": table.cells[target_eid][col.name].value,
                    },
                    quality_score=round(2.85 if is_reg_absence else 2.75, 3),
                    machine_summary=f"{fam}({col.name}) -> {table.entity_names[target_eid]} (unique={table.cells[target_eid][col.name].value})",
                    is_numeric_edge=False,
                )
            )

    # 2. Multi-Value Set Cardinality (`string_list` with unique len > 1, e.g., transboundary entity!)
    for col in table.columns:
        if col.is_unique_identifier or col.col_type != "string_list":
            continue
        if table.column_coverage(col.name) < 1.0:
            continue
        multi_eids = [
            eid for eid in table.entity_ids
            if isinstance(table.cells[eid][col.name].value, list) and len(table.cells[eid][col.name].value) > 1
        ]
        if len(multi_eids) == 1:
            target_eid = multi_eids[0]
            checks = []
            for eid in table.entity_ids:
                c = table.cells[eid][col.name]
                cnt = len(c.value) if isinstance(c.value, list) else 0
                checks.append(
                    CandidateCheck(
                        candidate_name=table.entity_names[eid],
                        candidate_id=eid,
                        verdict=CandidateVerdict.SATISFIED if eid == target_eid else CandidateVerdict.NOT_SATISFIED,
                        extracted_value={col.name: c.value, "item_count": cnt},
                        raw_quote=c.verbatim_quote,
                        source_url=c.resolved_url,
                        note=("Unique multi-valued member (count > 1)." if eid == target_eid else f"Single value (count={cnt})."),
                    )
                )
            src_kinds = _collect_source_kinds(table, table.entity_ids, [col.name])
            results.append(
                HeavyEdgeCandidateSpec(
                    operator_family="multivalue_set_property",
                    archetype=RelationArchetype.CANDIDATE_FUNNEL,
                    wrapped=False,
                    dst_entity_id=target_eid,
                    dst_entity_name=table.entity_names[target_eid],
                    columns_used=[col.name],
                    source_kinds_used=src_kinds,
                    scope_and_criteria={
                        "operator": "unique_multi_valued",
                        "wrapped": False,
                        "is_numeric_edge": False,
                        "target_column": col.name,
                    },
                    candidate_checks=checks,
                    computation_record={
                        "type": "multivalue_cardinality_gt_1",
                        "total_candidates": n,
                        "target_items": table.cells[target_eid][col.name].value,
                    },
                    quality_score=2.8,
                    machine_summary=f"unique_multi_valued({col.name}) -> {table.entity_names[target_eid]} ({table.cells[target_eid][col.name].value})",
                    is_numeric_edge=False,
                )
            )

    # 3. Dominant-Group Intersection (hides the dominant group name via argmax Counter!)
    non_num_preds = [
        p for p in predicates
        if any(c.name == p.col_name and c.col_type in ("categorical", "boolean", "string_list") for c in table.columns)
    ]
    for col in table.columns:
        if col.is_unique_identifier or col.col_type not in ("categorical", "string_list"):
            continue
        if table.column_coverage(col.name) < 1.0:
            continue
        val_to_eids: dict[str, set[str]] = {}
        for eid in table.entity_ids:
            v = table.cells[eid][col.name].value
            items = v if isinstance(v, list) else [v]
            for it in items:
                k = str(it).strip().lower()
                if k:
                    val_to_eids.setdefault(k, set()).add(eid)
        ranked_groups = sorted(val_to_eids.items(), key=lambda kv: -len(kv[1]))
        if len(ranked_groups) < 2:
            continue
        dom_key, dom_eids = ranked_groups[0]
        second_cnt = len(ranked_groups[1][1])
        # Dominant group must be strictly largest and have >= 3 members (and not the entire set!)
        if len(dom_eids) < 3 or len(dom_eids) <= second_cnt or len(dom_eids) >= n - 1:
            continue

        for p in non_num_preds:
            if p.col_name == col.name:
                continue
            sat_eids: list[str] = []
            ambig = False
            checks = []
            for eid in table.entity_ids:
                c_dom = table.cells[eid][col.name]
                if eid not in dom_eids:
                    checks.append(
                        CandidateCheck(
                            candidate_name=table.entity_names[eid],
                            candidate_id=eid,
                            verdict=CandidateVerdict.NOT_SATISFIED,
                            extracted_value={col.name: c_dom.value},
                            raw_quote=c_dom.verbatim_quote,
                            source_url=c_dom.resolved_url,
                            note=f"Not in dominant {col.name} group.",
                        )
                    )
                    continue
                v_p = p.evaluate(table.cells[eid][p.col_name])
                if v_p == CandidateVerdict.INSUFFICIENT_EVIDENCE:
                    ambig = True
                    break
                c_p = table.cells[eid][p.col_name]
                if v_p == CandidateVerdict.SATISFIED:
                    sat_eids.append(eid)
                checks.append(
                    CandidateCheck(
                        candidate_name=table.entity_names[eid],
                        candidate_id=eid,
                        verdict=v_p,
                        extracted_value={col.name: c_dom.value, p.col_name: c_p.value},
                        raw_quote=c_p.verbatim_quote,
                        source_url=c_p.resolved_url,
                        note=("Matches dominant group and secondary condition." if v_p == CandidateVerdict.SATISFIED else f"In dominant group; falsified by {p.display_label}"),
                    )
                )
            if ambig or len(sat_eids) != 1:
                continue
            target_eid = sat_eids[0]
            cols_used = [col.name, p.col_name]
            src_kinds = _collect_source_kinds(table, table.entity_ids, cols_used)
            arch = _infer_archetype(RelationArchetype.CANDIDATE_FUNNEL, table, cols_used, src_kinds)
            results.append(
                HeavyEdgeCandidateSpec(
                    operator_family="dominant_group_intersection",
                    archetype=arch,
                    wrapped=False,
                    dst_entity_id=target_eid,
                    dst_entity_name=table.entity_names[target_eid],
                    columns_used=cols_used,
                    source_kinds_used=src_kinds,
                    scope_and_criteria={
                        "operator": "dominant_group_intersection",
                        "wrapped": False,
                        "is_numeric_edge": False,
                        "group_column": col.name,
                        "secondary_predicate": asdict(p),
                    },
                    candidate_checks=checks,
                    computation_record={
                        "type": "dominant_group_intersection",
                        "dominant_group_hidden": dom_key,
                        "dominant_group_size": len(dom_eids),
                        "runner_up_group_size": second_cnt,
                        "secondary_condition": p.display_label,
                    },
                    quality_score=2.9,
                    machine_summary=f"dominant_group({col.name}={dom_key}, n={len(dom_eids)}) AND {p.display_label} -> {table.entity_names[target_eid]}",
                    is_numeric_edge=False,
                )
            )

    # 4. Cross-Source Categorical Mismatch (two categorical columns from different source_scopes)
    cat_cols = [c for c in table.columns if c.col_type == "categorical" and not c.is_unique_identifier and table.column_coverage(c.name) == 1.0]
    for c1, c2 in itertools.combinations(cat_cols, 2):
        if c1.source_scope == c2.source_scope:
            continue
        matches = 0
        mismatches: list[str] = []
        for eid in table.entity_ids:
            v1 = str(table.cells[eid][c1.name].value).strip().lower()
            v2 = str(table.cells[eid][c2.name].value).strip().lower()
            if v1 == v2:
                matches += 1
            else:
                mismatches.append(eid)
        if matches >= 3 and len(mismatches) == 1:
            target_eid = mismatches[0]
            checks = []
            for eid in table.entity_ids:
                cell1, cell2 = table.cells[eid][c1.name], table.cells[eid][c2.name]
                checks.append(
                    CandidateCheck(
                        candidate_name=table.entity_names[eid],
                        candidate_id=eid,
                        verdict=CandidateVerdict.SATISFIED if eid == target_eid else CandidateVerdict.NOT_SATISFIED,
                        extracted_value={c1.name: cell1.value, c2.name: cell2.value},
                        raw_quote=cell2.verbatim_quote,
                        source_url=cell2.resolved_url,
                        note=("Values differ across sources." if eid == target_eid else "Consistent across both sources."),
                    )
                )
            cols_used = [c1.name, c2.name]
            src_kinds = _collect_source_kinds(table, table.entity_ids, cols_used)
            results.append(
                HeavyEdgeCandidateSpec(
                    operator_family="cross_source_discrepancy",
                    archetype=RelationArchetype.CROSS_SOURCE_ALIGNMENT,
                    wrapped=False,
                    dst_entity_id=target_eid,
                    dst_entity_name=table.entity_names[target_eid],
                    columns_used=cols_used,
                    source_kinds_used=src_kinds,
                    scope_and_criteria={
                        "operator": "cross_source_field_mismatch",
                        "wrapped": False,
                        "is_numeric_edge": False,
                        "col_a": c1.name,
                        "col_b": c2.name,
                    },
                    candidate_checks=checks,
                    computation_record={
                        "type": "cross_source_field_mismatch",
                        "consistent_count": matches,
                        "target_values": [table.cells[target_eid][c1.name].value, table.cells[target_eid][c2.name].value],
                    },
                    quality_score=2.95,
                    machine_summary=f"cross_source_mismatch({c1.name} != {c2.name}) -> {table.entity_names[target_eid]}",
                    is_numeric_edge=False,
                )
            )
    return results


def discover_heavy_edge_specs(
    table: ValidatedFactTable,
    *,
    max_candidates: int = 4,
    enable_computational_wrapping: bool = True,
    max_wrapped: int = 2,
    min_predicate_matches: int = 3,
) -> list[HeavyEdgeCandidateSpec]:
    """Select a genuinely diverse, non-mode-collapsed mix of Heavy-Edge specs."""
    preds = _build_low_salience_predicates(table, min_matches=min_predicate_matches)
    all_specs: list[HeavyEdgeCandidateSpec] = []
    all_specs.extend(_discover_non_ranking_structural_specs(table, preds))
    all_specs.extend(_discover_candidate_funnels(table, preds))
    all_specs.extend(
        _discover_order_and_wrapped_specs(
            table,
            preds,
            enable_computational_wrapping=enable_computational_wrapping,
        )
    )
    if not all_specs:
        return []

    # Sort deterministically by score desc, then distinct operator family / target name
    all_specs.sort(key=lambda s: (-s.quality_score, s.operator_family, s.dst_entity_name))

    selected: list[HeavyEdgeCandidateSpec] = []
    used_targets: set[str] = set()
    used_target_families: set[tuple[str, str]] = set()
    used_families: set[str] = set()
    wrapped_count = 0
    family_counts: dict[str, int] = {}

    def _try_pick(
        pool: list[HeavyEdgeCandidateSpec],
        *,
        require_new_target: bool,
        require_new_family: bool,
        max_per_family: int = 1,
        cap_total: int | None = None,
    ) -> None:
        nonlocal wrapped_count
        limit = min(max_candidates, cap_total) if cap_total is not None else max_candidates
        for spec in pool:
            if len(selected) >= limit:
                break
            if spec in selected:
                continue
            if (spec.dst_entity_id, spec.operator_family) in used_target_families:
                continue
            if family_counts.get(spec.operator_family, 0) >= max_per_family:
                continue
            if spec.wrapped and wrapped_count >= max_wrapped:
                continue
            if require_new_target and spec.dst_entity_id in used_targets:
                continue
            if require_new_family and spec.operator_family in used_families:
                continue
            selected.append(spec)
            used_targets.add(spec.dst_entity_id)
            used_target_families.add((spec.dst_entity_id, spec.operator_family))
            used_families.add(spec.operator_family)
            family_counts[spec.operator_family] = family_counts.get(spec.operator_family, 0) + 1
            if spec.wrapped:
                wrapped_count += 1

    non_numeric_pool = [s for s in all_specs if not s.is_numeric_edge]
    unwrapped_numeric_pool = [s for s in all_specs if s.is_numeric_edge and not s.wrapped]
    wrapped_pool = [s for s in all_specs if s.wrapped]

    # Pass 1: Reserve up to half of slots for DIVERSE PURE NON-NUMERIC edges (distinct families & targets!)
    non_num_cap = max(1, max_candidates // 2)
    _try_pick(non_numeric_pool, require_new_target=True, require_new_family=True, max_per_family=1, cap_total=non_num_cap)
    # Pass 2: Pick at most 1 unwrapped numeric/order-stat edge (so ranking NEVER dominates!)
    _try_pick(unwrapped_numeric_pool, require_new_target=True, require_new_family=True, max_per_family=1)
    # Pass 3: Pick at most 1 optional wrapped edge of a distinct family
    if enable_computational_wrapping:
        _try_pick(wrapped_pool, require_new_target=True, require_new_family=True, max_per_family=1)
    # Pass 4: Fill remaining slots preferring distinct families & distinct targets
    _try_pick(all_specs, require_new_target=True, require_new_family=True, max_per_family=1)
    fill_cap = max(2, max_candidates // 2)
    _try_pick(all_specs, require_new_target=True, require_new_family=False, max_per_family=fill_cap)
    _try_pick(all_specs, require_new_target=False, require_new_family=False, max_per_family=fill_cap)

    return selected
