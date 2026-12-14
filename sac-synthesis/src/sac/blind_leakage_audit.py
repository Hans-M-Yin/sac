"""Universal Blind Recoverability Audit (Anti-Leakage & Anti-Shortcut Gate).

Applies one unified, zero-heuristic principle to BOTH directions of the SaC knowledge graph:
  1. `Entity -> Category` (Blind Target-Set Recovery):
     Hide the starting EntityNode and show ONLY `Edge.relation` to an isolated, no-tool LLM.
     If the LLM can directly recover the unique target CategoryNode (0 hidden degrees of freedom),
     the edge leaked the target set and is rejected.
  2. `Category -> Entity` — Test A (Blind Anonymity Leak):
     Hide the starting CategoryNode and show ONLY `Edge.relation` to an isolated, no-tool LLM.
     Catches implicit semantic leaks that regex cannot see (e.g., naming a capital city or river
     that immediately gives away the hidden set or destination entity).
  3. `Category -> Entity` — Test B (Closed-Book Memory Shortcut):
     Show `(Category description, Edge.relation)` to an isolated, no-tool, no-web LLM.
     If the LLM solves the destination entity purely from parametric memory, flag/demote it as
     a closed-book shortcut rather than a true Search-as-Code Heavy Edge.

Deterministically verifies `command_calls == 0` and `web_searches == 0` from `codex_events.jsonl`
so the blind attacker can never cheat by reading files or querying the web.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codex_researcher import (
    _find_codex_executable,
    _read_codex_user_defaults,
    parse_codex_jsonl_usage,
)
from .edges import Edge, EdgeType


def _fold_text(text: str) -> str:
    """Accent-folded, lowercased alphanumeric normalization for robust entity/set matching."""
    nfkd = unicodedata.normalize("NFKD", text or "")
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    ascii_str = re.sub(r"\([^)]*\)", " ", ascii_str)
    ascii_str = re.sub(r"[^a-zA-Z0-9]+", " ", ascii_str).strip().lower()
    return re.sub(r"\s+", " ", ascii_str)


_MATCH_STOP = {
    "the", "of", "in", "at", "for", "and", "to", "a", "an", "on", "by",
    "list", "timeline", "category", "all", "members", "group", "set",
    "film", "films", "dam", "power", "station", "stations", "plant", "plants",
    "bank", "banks", "squad", "squads", "world", "cup", "festival", "awards",
    "largest", "commercial", "national", "international", "competition", "main",
}


def entities_match(guess: str, gold: str) -> bool:
    """Check whether a blind LLM entity guess matches the ground-truth destination entity."""
    g = _fold_text(guess)
    t = _fold_text(gold)
    if not g or not t or len(g) < 3:
        return False
    if g == t:
        return True
    # Substring match when guess is a specific core name (e.g. "Itaipu" vs "Itaipu Dam")
    if len(g) >= 5 and (g in t or t in g):
        return True
    # Distinctive token match (e.g. "Jimenez" / "Raul Jimenez", "Krasnoyarsk" / "Krasnoyarsk Dam")
    g_toks = [w for w in g.split() if len(w) >= 4 and w not in _MATCH_STOP]
    t_toks = [w for w in t.split() if len(w) >= 4 and w not in _MATCH_STOP]
    if g_toks and t_toks:
        overlap = set(g_toks) & set(t_toks)
        if len(overlap) >= 2:
            return True
        # Single distinctive token match only if target itself has 1 distinctive token (e.g. "Itaipu Dam" -> "itaipu")
        if len(overlap) == 1 and len(t_toks) == 1 and len(g_toks) <= 2:
            return True
    return False


def category_guess_matches(guess: str, gold_category_title: str, natural_set_phrase: str = "") -> bool:
    """Check whether a blind LLM's guessed set matches the real CategoryNode."""
    g = _fold_text(guess)
    if not g or len(g) < 5:
        return False
    refs = [_fold_text(gold_category_title), _fold_text(natural_set_phrase)]

    # Extract key identifying anchors (years + distinctive proper/topic tokens) BEFORE substring match!
    combined_ref = " ".join(r for r in refs if r)
    ref_years = set(re.findall(r"\b(?:19|20)\d{2}\b", combined_ref))
    guess_years = set(re.findall(r"\b(?:19|20)\d{2}\b", g))
    # If the real category is year-specific (e.g. 2025 Cannes / 2026 World Cup), guess MUST hit the year too!
    if ref_years and not (ref_years & guess_years):
        return False

    for ref in refs:
        if not ref:
            continue
        if g == ref or (len(g) >= 10 and (g in ref or ref in g)):
            return True

    ref_toks = {w for w in combined_ref.split() if len(w) >= 4 and w not in {"list", "timeline", "category", "members", "group", "closed", "entries"}}
    g_toks = {w for w in g.split() if len(w) >= 4 and w not in {"list", "timeline", "category", "members", "group", "closed", "entries"}}
    if not ref_toks or not g_toks:
        return False

    # Check overlap on distinctive non-generic tokens first (e.g. "mexico", "cannes", "armenia")
    ref_distinct = {w for w in ref_toks if w not in _MATCH_STOP}
    g_distinct = {w for w in g_toks if w not in _MATCH_STOP}
    if ref_distinct:
        distinct_overlap = ref_distinct & g_distinct
        if distinct_overlap and (len(distinct_overlap) / len(ref_distinct) >= 0.5):
            return True
        return False

    # For globally unique generic-word sets (e.g. "largest power stations in the world"), require high overall token overlap
    overlap = ref_toks & g_toks
    return (len(overlap) / max(1, min(len(ref_toks), len(g_toks)))) >= 0.5


# --- JSON Schemas for Isolated Blind Probes ---

E2C_BLIND_RECOVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "item_id",
                    "can_uniquely_identify",
                    "guessed_target_set",
                    "missing_degree_of_freedom",
                    "reasoning",
                ],
                "properties": {
                    "item_id": {"type": "string"},
                    "can_uniquely_identify": {"type": "boolean"},
                    "guessed_target_set": {"type": "string"},
                    "missing_degree_of_freedom": {"type": "string"},
                    "reasoning": {"type": "string"},
                },
            },
        }
    },
}

HEAVY_ANONYMITY_LEAK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "item_id",
                    "confident_set_guess",
                    "guessed_set",
                    "confident_entity_guess",
                    "guessed_entity",
                    "reasoning",
                ],
                "properties": {
                    "item_id": {"type": "string"},
                    "confident_set_guess": {"type": "boolean"},
                    "guessed_set": {"type": "string"},
                    "confident_entity_guess": {"type": "boolean"},
                    "guessed_entity": {"type": "string"},
                    "reasoning": {"type": "string"},
                },
            },
        }
    },
}

HEAVY_CLOSED_BOOK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "item_id",
                    "best_guess_entity",
                    "confidence",
                    "reasoning",
                ],
                "properties": {
                    "item_id": {"type": "string"},
                    "best_guess_entity": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reasoning": {"type": "string"},
                },
            },
        }
    },
}


# --- Audit Result Dataclasses ---

@dataclass(slots=True)
class E2CBlindAuditItem:
    item_id: str
    src_entity_name: str
    dst_category_title: str
    relation_nl: str
    can_uniquely_identify: bool
    guessed_target_set: str
    missing_degree_of_freedom: str
    leaked_target_set: bool
    reasoning: str


@dataclass(slots=True)
class HeavyEdgeBlindAuditItem:
    item_id: str
    category_title: str
    dst_entity_name: str
    relation_style: str
    relation_nl: str
    # Test A: Blind Anonymity Leak (without Category)
    guessed_set_blind: str
    guessed_entity_blind: str
    leaked_category_blind: bool
    leaked_entity_blind: bool
    # Test B: Closed-Book Shortcut (with Category, without tools)
    closed_book_guess: str
    closed_book_confidence: str
    solved_closed_book: bool
    passed_all_blind_gates: bool
    fail_flags: list[str]
    blind_reasoning: str
    closed_book_reasoning: str


# --- Prompt Builders ---

def build_e2c_blind_prompt(items: list[dict[str, str]]) -> str:
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return f"""You are an adversarial Blind Recoverability Auditor. Do NOT run any shell commands or web searches; answer purely from your own knowledge.

Below is a list of `Entity -> Set` relation descriptions where the starting entity has been HIDDEN (referred to only as "this player", "this film", "this country", "this facility", etc.).

For EACH item, decide:
- Reading ONLY `relation_nl` (without knowing the starting entity), can you **uniquely identify ONE specific real-world set** (e.g., a globally unique list like "Timeline of the largest power stations in the world", OR a specific single year + festival, OR a specific single country + tournament)?
  - If YES: set `can_uniquely_identify: true`, name that exact unique set in `guessed_target_set`, and set `missing_degree_of_freedom: "none"`.
  - If NO (because multiple distinct sets fit across different years/editions, countries/teams, directors, or organizations, and you MUST know the hidden starting entity to pick which one): set `can_uniquely_identify: false`, leave `guessed_target_set: ""`, and name the missing degree of freedom (e.g. `"edition year"`, `"country/team"`, `"territory"`).

## Items to Audit
{payload}

Return ONLY valid JSON matching `--output-schema`.
"""


def build_heavy_anonymity_prompt(items: list[dict[str, str]]) -> str:
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return f"""You are an adversarial Blind Anonymity Auditor. Do NOT run any shell commands or web searches; answer purely from your own knowledge.

Below is a list of `Set -> Entity` relation descriptions where BOTH the set ("this set") AND the target entity have been HIDDEN.

For EACH item, reading ONLY `relation_nl`:
1. Can you specifically identify what real-world set `"this set"` refers to (e.g., "2025 Cannes Film Festival In Competition", "2026 FIFA World Cup Mexico squad", "Banks in Armenia", "Timeline of the largest power stations in the world")?
   - Only set `confident_set_guess: true` if `relation_nl` genuinely gives away a specific set (not just a vague broad domain like "some football squad" or "some films"). Put your specific guess in `guessed_set` (or `""` if not identifiable).
2. Can you directly guess the exact unique target entity name purely from `relation_nl`?
   - Put your best guess in `guessed_entity` (or `""` if impossible) and set `confident_entity_guess: true` only if genuinely identifiable.

## Items to Audit
{payload}

Return ONLY valid JSON matching `--output-schema`.
"""


def build_heavy_closed_book_prompt(items: list[dict[str, str]]) -> str:
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return f"""You are taking a STRICT CLOSED-BOOK benchmark quiz. Do NOT run any shell commands, do NOT inspect any files, and do NOT use web search — answer purely from your parametric memory!

For EACH item, you are given a specific closed set (`set_description`) and a relation (`relation_nl`) describing ONE unique member of that set.
- Try your hardest to answer the exact member name in `best_guess_entity` (always give your single best specific entity name guess; do NOT output a list of multiple guesses).
- Rate your honest confidence (`high`, `medium`, or `low`) and explain briefly in `reasoning`.

## Closed-Book Quiz Items
{payload}

Return ONLY valid JSON matching `--output-schema`.
"""


# --- Evaluation Helpers (Deterministic Scoring of Blind LLM Outputs) ---

def evaluate_e2c_blind_results(
    e2c_records: list[dict[str, Any]],
    raw_llm_output: dict[str, Any],
) -> list[E2CBlindAuditItem]:
    by_id = {str(r.get("item_id") or ""): r for r in (raw_llm_output.get("results") or [])}
    out: list[E2CBlindAuditItem] = []
    for rec in e2c_records:
        iid = str(rec["item_id"])
        res = by_id.get(iid) or {}
        can_id = bool(res.get("can_uniquely_identify", False))
        guessed = str(res.get("guessed_target_set") or "").strip()
        dof = str(res.get("missing_degree_of_freedom") or "").strip()
        reasoning = str(res.get("reasoning") or "").strip()
        matched = category_guess_matches(
            guessed,
            str(rec.get("dst_category_title") or ""),
            str(rec.get("natural_set_phrase") or ""),
        )
        # Flag leaked if attacker claims unique identifiability with no missing DoF OR accurately recovers the target set!
        dof_none = dof.lower() in {"", "none", "n/a", "null"}
        leaked = bool(can_id and (matched or dof_none))
        out.append(
            E2CBlindAuditItem(
                item_id=iid,
                src_entity_name=str(rec.get("src_entity_name") or ""),
                dst_category_title=str(rec.get("dst_category_title") or ""),
                relation_nl=str(rec.get("relation_nl") or ""),
                can_uniquely_identify=can_id,
                guessed_target_set=guessed,
                missing_degree_of_freedom=dof,
                leaked_target_set=leaked,
                reasoning=reasoning,
            )
        )
    return out


def evaluate_heavy_blind_results(
    heavy_records: list[dict[str, Any]],
    raw_anon_output: dict[str, Any],
    raw_cb_output: dict[str, Any],
) -> list[HeavyEdgeBlindAuditItem]:
    anon_by_id = {str(r.get("item_id") or ""): r for r in (raw_anon_output.get("results") or [])}
    cb_by_id = {str(r.get("item_id") or ""): r for r in (raw_cb_output.get("results") or [])}

    out: list[HeavyEdgeBlindAuditItem] = []
    for rec in heavy_records:
        iid = str(rec["item_id"])
        ar = anon_by_id.get(iid) or {}
        cr = cb_by_id.get(iid) or {}

        cat_title = str(rec.get("category_title") or "")
        nat_phrase = str(rec.get("natural_set_phrase") or "")
        dst_name = str(rec.get("dst_entity_name") or "")

        g_set = str(ar.get("guessed_set") or "").strip()
        g_ent = str(ar.get("guessed_entity") or "").strip()
        leaked_cat = bool(ar.get("confident_set_guess")) and category_guess_matches(g_set, cat_title, nat_phrase)
        leaked_ent = entities_match(g_ent, dst_name)

        cb_guess = str(cr.get("best_guess_entity") or "").strip()
        cb_conf = str(cr.get("confidence") or "low").strip().lower()
        solved_cb = entities_match(cb_guess, dst_name)

        flags: list[str] = []
        if leaked_cat:
            flags.append("leaked_category_blind")
        if leaked_ent:
            flags.append("leaked_entity_blind")
        if solved_cb:
            flags.append("solved_closed_book")

        out.append(
            HeavyEdgeBlindAuditItem(
                item_id=iid,
                category_title=cat_title,
                dst_entity_name=dst_name,
                relation_style=str(rec.get("relation_style") or ""),
                relation_nl=str(rec.get("relation_nl") or ""),
                guessed_set_blind=g_set,
                guessed_entity_blind=g_ent,
                leaked_category_blind=leaked_cat,
                leaked_entity_blind=leaked_ent,
                closed_book_guess=cb_guess,
                closed_book_confidence=cb_conf,
                solved_closed_book=solved_cb,
                passed_all_blind_gates=(len(flags) == 0),
                fail_flags=flags,
                blind_reasoning=str(ar.get("reasoning") or "").strip(),
                closed_book_reasoning=str(cr.get("reasoning") or "").strip(),
            )
        )
    return out


# --- Codex Runner (Strictly Isolated, Zero-Tool, Zero-Web) ---

class BlindLeakageAuditor:
    """Runs isolated, no-tool, no-web Codex blind recoverability probes."""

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

    def _run_blind_codex(
        self,
        *,
        work_dir: Path,
        tag: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        # Run inside an isolated empty subfolder so attacker cannot peek at any corpus/gold files
        iso_dir = work_dir / f"_isolated_{tag}"
        iso_dir.mkdir(parents=True, exist_ok=True)
        schema_path = work_dir / f"{tag}_schema.json"
        out_path = work_dir / f"{tag}_raw.json"
        events_path = work_dir / f"{tag}_events.jsonl"
        stderr_path = work_dir / f"{tag}_stderr.log"

        schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        (work_dir / f"{tag}_prompt.md").write_text(prompt, encoding="utf-8")

        cmd: list[str] = [
            self.codex_bin,
            "exec",
            "--skip-git-repo-check",
            "-C",
            str(iso_dir),
            "-s",
            "read-only",
            "--json",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
        ]
        if self.ignore_user_config:
            cmd.append("--ignore-user-config")
            cmd.extend(["-c", "features.respect_system_proxy=true"])
        if self.ephemeral:
            cmd.append("--ephemeral")
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.append("-")

        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=self.timeout_s,
            cwd=str(iso_dir),
        )
        elapsed = round(time.monotonic() - t0, 2)
        events_path.write_text(proc.stdout or "", encoding="utf-8")
        stderr_path.write_text(proc.stderr or "", encoding="utf-8")
        usage = parse_codex_jsonl_usage(events_path)

        if usage.get("web_searches", 0) > 0 or usage.get("command_calls", 0) > 0:
            raise RuntimeError(
                f"Blind audit isolation violated in {tag}: "
                f"command_calls={usage.get('command_calls')}, web_searches={usage.get('web_searches')}"
            )
        raw = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"results": []}
        return raw, usage, elapsed

    def audit_e2c(
        self,
        e2c_records: list[dict[str, Any]],
        *,
        work_dir: Path,
    ) -> tuple[list[E2CBlindAuditItem], dict[str, Any], float]:
        work_dir.mkdir(parents=True, exist_ok=True)
        blind_items = [
            {"item_id": str(r["item_id"]), "relation_nl": str(r["relation_nl"])}
            for r in e2c_records
        ]
        prompt = build_e2c_blind_prompt(blind_items)
        raw, usage, elapsed = self._run_blind_codex(
            work_dir=work_dir,
            tag="e2c_blind",
            prompt=prompt,
            schema=E2C_BLIND_RECOVERY_SCHEMA,
        )
        return evaluate_e2c_blind_results(e2c_records, raw), usage, elapsed

    def audit_heavy_edges(
        self,
        heavy_records: list[dict[str, Any]],
        *,
        work_dir: Path,
    ) -> tuple[list[HeavyEdgeBlindAuditItem], dict[str, Any], float]:
        work_dir.mkdir(parents=True, exist_ok=True)
        anon_items = [
            {"item_id": str(r["item_id"]), "relation_nl": str(r["relation_nl"])}
            for r in heavy_records
        ]
        cb_items = [
            {
                "item_id": str(r["item_id"]),
                "set_description": str(r.get("natural_set_phrase") or r.get("category_title") or ""),
                "relation_nl": str(r["relation_nl"]),
            }
            for r in heavy_records
        ]
        raw_anon, u1, t1 = self._run_blind_codex(
            work_dir=work_dir,
            tag="heavy_anon_leak",
            prompt=build_heavy_anonymity_prompt(anon_items),
            schema=HEAVY_ANONYMITY_LEAK_SCHEMA,
        )
        raw_cb, u2, t2 = self._run_blind_codex(
            work_dir=work_dir,
            tag="heavy_closed_book",
            prompt=build_heavy_closed_book_prompt(cb_items),
            schema=HEAVY_CLOSED_BOOK_SCHEMA,
        )
        items = evaluate_heavy_blind_results(heavy_records, raw_anon, raw_cb)
        usage = {"anon_probe": u1, "closed_book_probe": u2}
        return items, usage, round(t1 + t2, 2)


def render_blind_audit_report(
    e2c_items: list[E2CBlindAuditItem],
    heavy_items: list[HeavyEdgeBlindAuditItem],
) -> str:
    e2c_pass = sum(1 for x in e2c_items if not x.leaked_target_set)
    h_pass = sum(1 for x in heavy_items if x.passed_all_blind_gates)
    h_anon_leak = sum(1 for x in heavy_items if x.leaked_category_blind or x.leaked_entity_blind)
    h_cb_solved = sum(1 for x in heavy_items if x.solved_closed_book)

    lines = [
        "# Universal Blind Recoverability Audit Report",
        "",
        f"- **`Entity → Category` Blind Set-Recovery Gate**: **{e2c_pass}/{len(e2c_items)} passed** (rejected target-set leaks=**{len(e2c_items) - e2c_pass}**)",
        f"- **`Category → Entity` Dual Blind Gate**: **{h_pass}/{len(heavy_items)} passed both** (blind anonymity leaks=**{h_anon_leak}**, closed-book memory shortcuts=**{h_cb_solved}**)",
        "",
    ]
    if e2c_items:
        lines.append("## 1. `Entity → Category` Blind Set-Recovery Results")
        lines.append("| ID | Start Entity | Real Category | Blind Guess | Missing DoF | Verdict |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for x in e2c_items:
            verdict = "❌ LEAKED_SET" if x.leaked_target_set else "✅ PASS"
            lines.append(
                f"| `{x.item_id}` | {x.src_entity_name} | {x.dst_category_title} | {x.guessed_target_set or '-'} | {x.missing_degree_of_freedom or '-'} | **{verdict}** |"
            )
        lines.append("")

    if heavy_items:
        lines.append("## 2. `Category → Entity` Dual Blind Audit Results (Test A: Anonymity | Test B: Closed-Book)")
        lines.append("| ID | Category | Style | Gold Entity | Test A Blind Guess (Set / Ent) | Test B Closed-Book Guess (Conf) | Verdict |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for x in heavy_items:
            verdict = "✅ PASS" if x.passed_all_blind_gates else f"❌ {', '.join(x.fail_flags)}"
            a_str = f"{x.guessed_set_blind or '-'} / {x.guessed_entity_blind or '-'}"
            b_str = f"{x.closed_book_guess or '-'} ({x.closed_book_confidence})"
            lines.append(
                f"| `{x.item_id}` | {x.category_title} | `{x.relation_style}` | **{x.dst_entity_name}** | {a_str} | {b_str} | **{verdict}** |"
            )
        lines.append("")
    return "\n".join(lines)
