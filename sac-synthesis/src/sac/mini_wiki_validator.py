"""Zero-trust deterministic validator for Codex-generated EntityMiniWiki articles.

Enforces five anti-hallucination guarantees:
1. Every cited `doc_id` MUST exist in `<job_dir>/docs/docs_manifest.json`
   (canonical URL & sha256 are injected from the manifest, never trusted from LLM text).
2. Every `verbatim_quote` MUST appear verbatim (after whitespace/quote normalization)
   inside the archived raw text `docs/<doc_id>.txt`.
3. Local co-occurrence guard on shared multi-entity directories: checks whether the
   entity's core name token appears within ±450 chars of the quote in multi-entity docs
   (preventing accidental row mix-ups across table entries).
4. Every verified entity MUST have a grounded `identity_anchor` plus verified summary/body/attributes.
5. Entities with insufficient evidence are preserved cleanly as `insufficient_web_evidence`
   rather than filled from LLM memory.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.parse
from dataclasses import asdict, dataclass, field
from typing import Any

from .evidence_store import EvidenceVault


MIN_QUOTE_CHARS = 10
COOCCURRENCE_WINDOW_CHARS = 450


def _norm_for_substring(text: str) -> str:
    """Normalize unicode punctuation and whitespace while preserving exact words/numbers."""
    s = unicodedata.normalize("NFKC", text or "")
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("–", "-").replace("—", "-").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _entity_anchor_tokens(entity_name: str) -> list[str]:
    """Extract distinctive tokens (e.g., 'arm', 'armeniabank', 'aeb') for local co-occurrence check."""
    cleaned = re.sub(r"[()\"'.,]+", " ", entity_name or "")
    stop = {"bank", "the", "of", "in", "and", "for", "cjsc", "ojsc", "jsc", "llc", "inc", "corp", "ltd", "sanctuary", "bridge"}
    tokens = [t.lower() for t in cleaned.split() if len(t) >= 3 and t.lower() not in stop]
    if not tokens:
        tokens = [t.lower() for t in cleaned.split() if len(t) >= 2]
    return tokens


def _registered_host(url: str | None) -> str:
    if not url:
        return ""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


@dataclass(slots=True)
class CitationAudit:
    doc_id: str
    verbatim_quote: str
    passed: bool
    reason: str
    resolved_url: str | None = None
    doc_sha256: str | None = None
    near_entity_match: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _one_line_cell(text: str, max_len: int | None = None) -> str:
    """Collapse newlines/whitespace and escape Markdown table pipes cleanly."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_len is not None and len(s) > max_len:
        s = s[:max_len]
    return s.replace("|", "\\|")


def _count_prose_words(summary: str, sections: list[dict[str, Any]]) -> int:
    parts = [summary or ""]
    for sec in sections or []:
        for f in sec.get("facts") or []:
            parts.append(str(f.get("statement") or ""))
    joined = " ".join(parts).strip()
    return len(joined.split()) if joined else 0


@dataclass(slots=True)
class ValidatedEntityMiniWiki:
    entity_name: str
    evidence_status: str  # "verified" | "insufficient_web_evidence" | "failed_validation"
    official_url: str | None
    summary: str
    identity_anchor: dict[str, Any] | None
    summary_citations: list[dict[str, Any]]
    attributes: list[dict[str, Any]]
    sections: list[dict[str, Any]] = field(default_factory=list)
    related_entities: list[str] = field(default_factory=list)
    stripped_claims: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    prose_word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MiniWikiValidationReport:
    set_name: str
    total_entities: int
    verified_count: int
    insufficient_count: int
    failed_validation_count: int
    total_citations_checked: int
    citations_passed: int
    stripped_claim_count: int
    vault_doc_count: int
    entities: list[ValidatedEntityMiniWiki] = field(default_factory=list)

    @property
    def citation_precision(self) -> float:
        return self.citations_passed / max(1, self.total_citations_checked)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citation_precision"] = round(self.citation_precision, 4)
        return d

    def to_markdown(self) -> str:
        lines = [
            f"# EntityMiniWiki Validation Report: {self.set_name}",
            "",
            f"- Entities: total=**{self.total_entities}** | verified=**{self.verified_count}** | "
            f"insufficient_web_evidence=**{self.insufficient_count}** | failed_validation=**{self.failed_validation_count}**",
            f"- Citations grounded: **{self.citations_passed}/{self.total_citations_checked} ({self.citation_precision:.1%})** | "
            f"Stripped ungrounded claims: **{self.stripped_claim_count}** | Vault docs archived: **{self.vault_doc_count}**",
            "",
        ]
        for ent in self.entities:
            lines.append("---")
            wc_tag = f", ~{ent.prose_word_count} words" if ent.prose_word_count else ""
            lines.append(f"## {ent.entity_name} (`{ent.evidence_status}`{wc_tag})")
            if ent.official_url:
                lines.append(f"- **Official Website**: {ent.official_url}")
            if ent.identity_anchor:
                anchor_q = _one_line_cell(ent.identity_anchor.get("verbatim_quote", ""), 160)
                lines.append(
                    f"- **Identity Anchor**: `{ent.identity_anchor.get('doc_id')}` "
                    f"({ent.identity_anchor.get('resolved_url', '')}) — \"{anchor_q}\""
                )
            if ent.summary:
                cits = ", ".join(sorted({c["doc_id"] for c in ent.summary_citations}))
                lines.append("")
                lines.append(f"{ent.summary} `[{cits}]`")
            if ent.attributes:
                lines.append("")
                lines.append("### Infobox")
                lines.append("| Field | Value | Source |")
                lines.append("| --- | --- | --- |")
                for attr in ent.attributes:
                    val = _one_line_cell(attr["value"])
                    q = _one_line_cell(attr["verbatim_quote"], 90)
                    lines.append(f"| **{attr['key']}** | {val} | `{attr['doc_id']}` (\"{q}\") |")
            for sec in ent.sections:
                facts = sec.get("facts") or []
                if not facts:
                    continue
                lines.append("")
                lines.append(f"### {sec['heading']}")
                para = " ".join(f"{f['statement']} `[{f['doc_id']}]`" for f in facts)
                lines.append(para)
            if ent.related_entities:
                lines.append("")
                lines.append(f"- **Related Entities**: {', '.join(ent.related_entities)}")
            if ent.stripped_claims:
                lines.append("")
                lines.append(f"- **Stripped Ungrounded Claims ({len(ent.stripped_claims)})**:")
                for sc in ent.stripped_claims:
                    lines.append(f"  - `{sc.get('field')}` rejected: {sc.get('reason')}")
            if ent.notes:
                lines.append(f"- **Notes**: {ent.notes}")
            lines.append("")
        return "\n".join(lines)


def _verify_one_citation(
    vault: EvidenceVault,
    doc_text_cache: dict[str, str],
    *,
    doc_id: str,
    verbatim_quote: str,
    entity_name: str = "",
    shared_doc_ids: set[str] | None = None,
    allow_search_snapshot: bool = False,
) -> CitationAudit:
    did = str(doc_id or "").strip()
    quote = str(verbatim_quote or "").strip()
    if not did:
        return CitationAudit(doc_id=did, verbatim_quote=quote, passed=False, reason="missing_doc_id")
    rec = vault.get_doc(did)
    if rec is None:
        return CitationAudit(doc_id=did, verbatim_quote=quote, passed=False, reason="doc_id_not_in_manifest")
    if rec.kind == "search_results" and not allow_search_snapshot:
        return CitationAudit(
            doc_id=did,
            verbatim_quote=quote,
            passed=False,
            reason="search_snippet_not_full_source_page",
            resolved_url=rec.url,
            doc_sha256=rec.sha256,
        )
    if len(quote) < MIN_QUOTE_CHARS:
        return CitationAudit(
            doc_id=did,
            verbatim_quote=quote,
            passed=False,
            reason=f"quote_too_short(<{MIN_QUOTE_CHARS} chars)",
            resolved_url=rec.url,
            doc_sha256=rec.sha256,
        )
    if did not in doc_text_cache:
        doc_text_cache[did] = _norm_for_substring(vault.get_doc_text(did) or "")
    norm_doc = doc_text_cache[did]
    norm_quote = _norm_for_substring(quote)
    pos = norm_doc.find(norm_quote) if norm_quote else -1
    if pos < 0:
        return CitationAudit(
            doc_id=did,
            verbatim_quote=quote,
            passed=False,
            reason="quote_not_found_in_archived_doc",
            resolved_url=rec.url,
            doc_sha256=rec.sha256,
        )

    # Local co-occurrence guard on shared multi-entity directory docs
    near_match: bool | None = None
    if shared_doc_ids and did in shared_doc_ids and entity_name:
        tokens = _entity_anchor_tokens(entity_name)
        if tokens:
            # Check all occurrences of norm_quote in case the same value appears twice
            search_from = 0
            near_match = False
            while True:
                idx = norm_doc.find(norm_quote, search_from)
                if idx < 0:
                    break
                win_start = max(0, idx - COOCCURRENCE_WINDOW_CHARS)
                win_end = min(len(norm_doc), idx + len(norm_quote) + COOCCURRENCE_WINDOW_CHARS)
                window = norm_doc[win_start:win_end]
                if any(tok in window for tok in tokens):
                    near_match = True
                    break
                search_from = idx + 1
            if not near_match:
                return CitationAudit(
                    doc_id=did,
                    verbatim_quote=quote,
                    passed=False,
                    reason="quote_not_near_entity_in_shared_doc",
                    resolved_url=rec.url,
                    doc_sha256=rec.sha256,
                    near_entity_match=False,
                )

    return CitationAudit(
        doc_id=did,
        verbatim_quote=quote,
        passed=True,
        reason="exact_substring_match",
        resolved_url=rec.url,
        doc_sha256=rec.sha256,
        near_entity_match=near_match,
    )


def validate_mini_wiki_output(
    raw_output: dict[str, Any],
    vault: EvidenceVault,
    *,
    set_name: str = "",
    allow_search_snapshot: bool = False,
) -> MiniWikiValidationReport:
    """Deterministically verify every claim, Infobox attribute, and section fact."""
    doc_text_cache: dict[str, str] = {}
    entities_raw = raw_output.get("entities") or []
    shared_doc_ids = {str(x).strip() for x in (raw_output.get("shared_sources_used") or []) if str(x).strip()}

    # Also auto-detect docs cited by >=2 distinct entities as shared docs
    doc_to_entity_count: dict[str, set[str]] = {}
    for item in entities_raw:
        ename = str(item.get("entity_name") or "").strip()
        for did in (
            [str((item.get("identity_anchor") or {}).get("doc_id") or "")]
            + [str(a.get("doc_id") or "") for a in (item.get("attributes") or [])]
        ):
            if did:
                doc_to_entity_count.setdefault(did, set()).add(ename)
    for did, enames in doc_to_entity_count.items():
        if len(enames) >= 2:
            shared_doc_ids.add(did)

    archived_webpage_docs = [d for d in vault.list_docs() if d.kind == "webpage"]
    archived_hosts = {_registered_host(d.url) for d in archived_webpage_docs if _registered_host(d.url)}

    verified_count = 0
    insufficient_count = 0
    failed_count = 0
    total_cit = 0
    passed_cit = 0
    stripped_total = 0
    validated_entities: list[ValidatedEntityMiniWiki] = []

    for item in entities_raw:
        name = str(item.get("entity_name") or "").strip()
        raw_status = str(item.get("evidence_status") or "insufficient_web_evidence").strip()
        notes = str(item.get("notes") or "").strip()

        if raw_status == "insufficient_web_evidence":
            insufficient_count += 1
            validated_entities.append(
                ValidatedEntityMiniWiki(
                    entity_name=name,
                    evidence_status="insufficient_web_evidence",
                    official_url=None,
                    summary="",
                    identity_anchor=None,
                    summary_citations=[],
                    attributes=[],
                    sections=[],
                    related_entities=[],
                    stripped_claims=[],
                    notes=notes or "Marked insufficient_web_evidence by researcher.",
                )
            )
            continue

        stripped: list[dict[str, Any]] = []

        # 1. Verify identity_anchor (mandatory for verified status)
        raw_anchor = item.get("identity_anchor") or {}
        total_cit += 1
        anchor_audit = _verify_one_citation(
            vault,
            doc_text_cache,
            doc_id=str(raw_anchor.get("doc_id") or ""),
            verbatim_quote=str(raw_anchor.get("verbatim_quote") or ""),
            entity_name=name,
            shared_doc_ids=shared_doc_ids,
            allow_search_snapshot=allow_search_snapshot,
        )
        verified_anchor: dict[str, Any] | None = None
        if anchor_audit.passed:
            passed_cit += 1
            verified_anchor = anchor_audit.to_dict()
        else:
            stripped.append({"field": "identity_anchor", "reason": anchor_audit.reason, "raw": raw_anchor})

        # 2. Verify summary citations
        verified_summary_cits: list[dict[str, Any]] = []
        for idx, sc in enumerate(item.get("summary_citations") or []):
            total_cit += 1
            aud = _verify_one_citation(
                vault,
                doc_text_cache,
                doc_id=str(sc.get("doc_id") or ""),
                verbatim_quote=str(sc.get("verbatim_quote") or ""),
                entity_name=name,
                shared_doc_ids=shared_doc_ids,
                allow_search_snapshot=allow_search_snapshot,
            )
            if aud.passed:
                passed_cit += 1
                verified_summary_cits.append(aud.to_dict())
            else:
                stripped.append({"field": f"summary_citations[{idx}]", "reason": aud.reason, "raw": sc})

        # 3. Verify Infobox attributes
        verified_attrs: list[dict[str, Any]] = []
        for attr in item.get("attributes") or []:
            total_cit += 1
            aud = _verify_one_citation(
                vault,
                doc_text_cache,
                doc_id=str(attr.get("doc_id") or ""),
                verbatim_quote=str(attr.get("verbatim_quote") or ""),
                entity_name=name,
                shared_doc_ids=shared_doc_ids,
                allow_search_snapshot=allow_search_snapshot,
            )
            if aud.passed:
                passed_cit += 1
                verified_attrs.append(
                    {
                        "key": str(attr.get("key") or "").strip(),
                        "value": str(attr.get("value") or "").strip(),
                        "doc_id": aud.doc_id,
                        "resolved_url": aud.resolved_url,
                        "doc_sha256": aud.doc_sha256,
                        "verbatim_quote": aud.verbatim_quote,
                    }
                )
            else:
                stripped.append(
                    {
                        "field": f"attribute:{attr.get('key')}",
                        "reason": aud.reason,
                        "raw": attr,
                    }
                )

        # 4. Verify encyclopedia body sections & atomic facts
        verified_sections: list[dict[str, Any]] = []
        for sec in item.get("sections") or []:
            heading = str(sec.get("heading") or "").strip() or "Overview"
            sec_facts: list[dict[str, Any]] = []
            for f_idx, fact in enumerate(sec.get("facts") or []):
                total_cit += 1
                aud = _verify_one_citation(
                    vault,
                    doc_text_cache,
                    doc_id=str(fact.get("doc_id") or ""),
                    verbatim_quote=str(fact.get("verbatim_quote") or ""),
                    entity_name=name,
                    shared_doc_ids=shared_doc_ids,
                    allow_search_snapshot=allow_search_snapshot,
                )
                if aud.passed:
                    passed_cit += 1
                    sec_facts.append(
                        {
                            "statement": str(fact.get("statement") or "").strip(),
                            "doc_id": aud.doc_id,
                            "resolved_url": aud.resolved_url,
                            "doc_sha256": aud.doc_sha256,
                            "verbatim_quote": aud.verbatim_quote,
                        }
                    )
                else:
                    stripped.append(
                        {
                            "field": f"section:{heading}[{f_idx}]",
                            "reason": aud.reason,
                            "raw": fact,
                        }
                    )
            if sec_facts:
                verified_sections.append({"heading": heading, "facts": sec_facts})

        stripped_total += len(stripped)

        # 5. Domain-level official_url validation (preserves entity homepage if any subpage on that domain was archived!)
        raw_official = str(item.get("official_url") or "").strip() or None
        safe_official_url: str | None = None
        if raw_official and _registered_host(raw_official) in archived_hosts:
            # Don't accidentally label a shared regulator directory as the entity's own official_url unless no entity domain exists
            shared_hosts = {_registered_host(vault.get_doc(did).url) for did in shared_doc_ids if vault.get_doc(did)}
            if _registered_host(raw_official) not in shared_hosts:
                safe_official_url = raw_official

        # Entity passes ONLY if identity_anchor is grounded AND at least 1 grounded summary/attribute/section exists
        if verified_anchor is not None and (verified_summary_cits or verified_attrs or verified_sections):
            final_status = "verified"
            verified_count += 1
            summary_text = str(item.get("summary") or "").strip() if verified_summary_cits else ""
        else:
            final_status = "failed_validation"
            failed_count += 1
            summary_text = ""

        related = [str(x).strip() for x in (item.get("related_entities") or []) if str(x).strip()]

        validated_entities.append(
            ValidatedEntityMiniWiki(
                entity_name=name,
                evidence_status=final_status,
                official_url=safe_official_url,
                summary=summary_text,
                identity_anchor=verified_anchor,
                summary_citations=verified_summary_cits,
                attributes=verified_attrs,
                sections=verified_sections,
                related_entities=related,
                stripped_claims=stripped,
                notes=notes,
                prose_word_count=_count_prose_words(summary_text, verified_sections),
            )
        )

    return MiniWikiValidationReport(
        set_name=set_name or str(raw_output.get("set_name") or ""),
        total_entities=len(validated_entities),
        verified_count=verified_count,
        insufficient_count=insufficient_count,
        failed_validation_count=failed_count,
        total_citations_checked=total_cit,
        citations_passed=passed_cit,
        stripped_claim_count=stripped_total,
        vault_doc_count=len(vault.list_docs()),
        entities=validated_entities,
    )
