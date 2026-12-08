"""Codex-backed long-horizon Research Agent for building grounded EntityMiniWiki nodes.

Orchestrates non-interactive multi-turn `codex exec` runs inside an isolated per-set
job workspace, exposing an evidence-logging CLI (`sac_tool.py`) so every webpage
fetched by Codex is archived into `docs/doc_NNN.txt` + `docs/docs_manifest.json`.
After Codex finishes, `mini_wiki_validator.validate_mini_wiki_output` runs
deterministically to enforce zero-hallucination citation grounding.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evidence_store import EvidenceVault
from .mini_wiki_validator import MiniWikiValidationReport, validate_mini_wiki_output
from .schemas import stable_hash, utc_now


SAC_SRC_DIR = Path(__file__).resolve().parents[1]


MINI_WIKI_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["set_name", "shared_sources_used", "entities"],
    "properties": {
        "set_name": {"type": "string"},
        "shared_sources_used": {
            "type": "array",
            "items": {"type": "string"},
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "entity_name",
                    "evidence_status",
                    "official_url",
                    "identity_anchor",
                    "summary",
                    "summary_citations",
                    "attributes",
                    "sections",
                    "related_entities",
                    "notes",
                ],
                "properties": {
                    "entity_name": {"type": "string"},
                    "evidence_status": {
                        "type": "string",
                        "enum": ["verified", "insufficient_web_evidence"],
                    },
                    "official_url": {"type": "string"},
                    "identity_anchor": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["doc_id", "verbatim_quote"],
                        "properties": {
                            "doc_id": {"type": "string"},
                            "verbatim_quote": {"type": "string"},
                        },
                    },
                    "summary": {"type": "string"},
                    "summary_citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["doc_id", "verbatim_quote"],
                            "properties": {
                                "doc_id": {"type": "string"},
                                "verbatim_quote": {"type": "string"},
                            },
                        },
                    },
                    "attributes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["key", "value", "doc_id", "verbatim_quote"],
                            "properties": {
                                "key": {"type": "string"},
                                "value": {"type": "string"},
                                "doc_id": {"type": "string"},
                                "verbatim_quote": {"type": "string"},
                            },
                        },
                    },
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["heading", "facts"],
                            "properties": {
                                "heading": {"type": "string"},
                                "facts": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["statement", "doc_id", "verbatim_quote"],
                                        "properties": {
                                            "statement": {"type": "string"},
                                            "doc_id": {"type": "string"},
                                            "verbatim_quote": {"type": "string"},
                                        },
                                    },
                                },
                            },
                        },
                    },
                    "related_entities": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "notes": {"type": "string"},
                },
            },
        },
    },
}


SAC_TOOL_SHIM_TEMPLATE = '''"""Local evidence-vault tool shim for Codex Research Agent."""
import sys
sys.path.insert(0, r"{sac_src_dir}")
from sac.evidence_store import _cli_main

if __name__ == "__main__":
    # Automatically inject --job-dir . if caller omits it
    if "--job-dir" not in sys.argv:
        sys.argv = [sys.argv[0], "--job-dir", "."] + sys.argv[1:]
    _cli_main()
'''


def _read_codex_user_defaults() -> tuple[str | None, str | None]:
    """Read default `model` and bundled `CODEX_CLI_PATH` from `~/.codex/config.toml` if present."""
    cfg_path = Path.home() / ".codex" / "config.toml"
    if not cfg_path.exists():
        return None, None
    try:
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None, None
    import re
    m_model = re.search(r'^\s*model\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    m_cli = re.search(r"CODEX_CLI_PATH\s*=\s*'([^']+)'|CODEX_CLI_PATH\s*=\s*\"([^\"]+)\"", text)
    model = m_model.group(1).strip() if m_model else None
    cli_path = None
    if m_cli:
        cand = (m_cli.group(1) or m_cli.group(2) or "").strip()
        if cand and Path(cand).exists():
            cli_path = cand
    return model, cli_path


def _find_codex_executable() -> str:
    """Resolve the newest available codex executable cleanly on Windows or POSIX."""
    _, bundled_cli = _read_codex_user_defaults()
    if bundled_cli:
        return bundled_cli
    if os.name == "nt":
        for candidate in ("codex.cmd", "codex.exe"):
            found = shutil.which(candidate)
            if found:
                return found
        default_npm = Path(os.environ.get("APPDATA", "")) / "npm" / "codex.cmd"
        if default_npm.exists():
            return str(default_npm)
    found = shutil.which("codex")
    if found:
        return found
    raise FileNotFoundError("Could not locate `codex` / `codex.cmd` in PATH.")


def build_research_prompt(task_input: dict[str, Any]) -> str:
    entities_list = "\n".join(
        f"  - {e['name']}" + (f" (hint: {e['hint']})" if e.get("hint") else "")
        for e in task_input["target_entities"]
    )
    peers = ", ".join(task_input.get("peer_entities", [])[:8])
    return f"""You are a rigorous Open-Web Research Agent writing concise, **Wikipedia-grade**, hallucination-free mini-encyclopedia articles (`EntityMiniWiki`) for long-tail entities that lack English Wikipedia articles.

## Task Context
- Set Name: {task_input['set_name']}
- Set Definition: {task_input['set_definition']}
- Source Reference: {task_input.get('source_url', '')}
- Peer Entities in Same Set (for disambiguation): {peers}

## Target Entities to Research (ALL of them)
{entities_list}

## Available Evidence Tools (in current working directory)
Archive every source webpage you intend to cite using `sac_tool.py` (which writes full text to `docs/doc_NNN.txt` and `docs/docs_manifest.json`):
- `python sac_tool.py search "<query>" --limit 8`
- `python sac_tool.py fetch "<url>" --preview 5000`
- `python sac_tool.py batch_fetch "<url1>" "<url2>" "<url3>" --preview 3000`  (use this to fetch multiple pages in one call!)
- `python sac_tool.py read <doc_id> --offset 0 --limit 8000`
- `python sac_tool.py find <doc_id> "<pattern>"`
- `python sac_tool.py list`

You may use your native `web_search` to discover authoritative URLs, **HOWEVER you MUST fetch every URL you cite via `sac_tool.py fetch` or `batch_fetch` so it receives a real `doc_id` in `docs/docs_manifest.json`.**

## Research & Encyclopedia Writing Standards (Target: 400–600 words per verified entity)
Do NOT write a thin stub or bare bullet card! Write a **substantive, neutral, well-structured Wikipedia-grade article** (~400–600 words of verified encyclopedic prose per entity when open-web sources support it) by deeply reading multiple archived pages:
1. **Multi-Page Authoritative Research (2–4 substantive pages per entity)**:
   - First fetch 1–2 shared authoritative registries/directories covering multiple target entities (e.g., regulator list, government registry, award archive).
   - Then use `batch_fetch` to pull **2–4 substantive pages per entity**: e.g., official About / History, Governance / Shareholders / Leadership, Products / Network / Annual Highlights, plus authoritative third-party profiles (e.g., EBRD, Fitch/Moody's, regulator reports, trade press, or non-English Wikipedia if relevant). If an official site returns 403/timeout, pivot cleanly to authoritative third-party archives.
2. **Lead Section (`summary` — ~90–130 words)**:
   - Write a cohesive **4–6 sentence Wikipedia lead paragraph** summarizing what the entity is, its legal status and headquarters, its founding/predecessor lineage, core operations/scale, and major milestones or ownership/partnerships. Attach **3–5 `summary_citations`** covering the key claims in the lead.
3. **Rich Infobox (`attributes` — aim for 8–12 verified attributes when supported by archived docs)**:
   - Use consistent snake_case keys across entities in the same set whenever applicable, covering dimensions such as:
     `legal_form`, `founded_or_registered`, `predecessor`, `address`, `license_number`, `license_issued`, `swift_code`, `parent_or_major_shareholders`, `key_people`, `employees`, `scale_or_network` (branches/capacity/length with reporting date), `financial_scale` (assets/capital/revenue with currency & date), `primary_focus_or_services`, `memberships`, `credit_rating`.
   - Normalize dates to ISO (`YYYY-MM-DD` or `YYYY`) and always preserve exact units, currencies, and reporting dates.
4. **Encyclopedia Body (`sections` — 3–5 thematic sections, totaling ~310–470 words of prose)**:
   - Organize verified details into **3–5 natural Wikipedia sections** tailored to the entity (e.g., `"History"`, `"Ownership and Governance"`, `"Operations and Services"`, `"Network and Financial Profile"`, `"International Partnerships and Milestones"`).
   - Each section contains **4–6 cohesive encyclopedic sentences** in `facts`. Write each `statement` as a rich, complete, neutral Wikipedia prose sentence (~20–30 words) that **flows naturally into a paragraph** when read sequentially with neighboring sentences in the same section (avoid terse bullet fragments or repeating the same fact across sections).
   - Every single `statement` MUST still carry its own verified `(doc_id, verbatim_quote)`.
   - **Length discipline (400–600 words prose, ZERO padding)**: Aim for **400–600 words** combined across `summary` + all `sections[].facts[].statement` when verifiable open-web facts exist. **NEVER pad, repeat, or speculate to hit 400 words**—if an entity genuinely has sparse public coverage after thorough searching, write only what is directly supported by archived evidence and note the source scarcity in `notes`.
5. **Related Entities (`related_entities`)**:
   - List 5–12 concrete named entities explicitly mentioned in your verified quotes (e.g., predecessors, regulators, parent groups, shareholders, acquired entities, partner institutions, cities, exchanges) for downstream knowledge-graph linking.
6. **`official_url`**:
   - Set to the entity's own official website URL (if archived or sharing domain with an archived page), otherwise leave as `""` and explain briefly in `notes`.

## STRICT Anti-Hallucination Rules (Deterministically Verified!)
An automated Python validator checks EVERY single citation against `docs/docs_manifest.json` and `docs/doc_NNN.txt`:
1. **ONLY cite `doc_id` values from fetched webpages** (`kind="webpage"`, NOT search snippets!).
2. **Exact Verbatim Quotes**: Every `verbatim_quote` MUST be copied **character-for-character (at least 12 characters)** from the archived text of that `doc_id`. Never paraphrase quotes!
3. **Prevent Multi-Entity Row Mix-ups**: When citing a shared directory/table containing multiple entities, ensure your `verbatim_quote` comes from the exact entry for that entity (ideally spanning both the entity name and the attribute value when adjacent, or staying within the entity's entry block).
4. **Mandatory `identity_anchor`**: Every verified entity MUST include an `identity_anchor` proving the cited page refers to this exact entity in the context of `{task_input['set_name']}`.
5. **Honest `insufficient_web_evidence`**: If an entity has no reliable, verifiable open-web sources, set `evidence_status` to `"insufficient_web_evidence"`, set string fields to `""`, set arrays (`summary_citations`, `attributes`, `sections`, `related_entities`) to `[]`, and explain briefly in `notes`. **NEVER fabricate or rely on parametric memory!**

Return ONLY valid JSON matching the provided `--output-schema`.
"""


def parse_codex_jsonl_usage(events_path: Path) -> dict[str, Any]:
    """Extract token usage and turn/tool counts from `codex exec --json` JSONL output."""
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    turns = 0
    command_calls = 0
    web_searches = 0
    errors: list[str] = []

    if not events_path.exists():
        return {}

    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = str(ev.get("type") or "")
        if etype == "turn.completed":
            turns += 1
            usage = ev.get("usage") or {}
            input_tokens += int(usage.get("input_tokens") or 0)
            cached_input_tokens += int(usage.get("cached_input_tokens") or 0)
            output_tokens += int(usage.get("output_tokens") or 0)
        elif etype in ("item.completed", "item.started"):
            item = ev.get("item") or {}
            itype = str(item.get("type") or "")
            if etype == "item.completed":
                if itype == "command_execution":
                    command_calls += 1
                elif itype == "web_search":
                    web_searches += 1
        elif etype in ("error", "turn.failed"):
            errors.append(str(ev.get("message") or ev.get("error") or etype))

    return {
        "turns": turns,
        "command_calls": command_calls,
        "web_searches": web_searches,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "event_errors": errors,
    }


@dataclass(slots=True)
class CodexMiniWikiRunResult:
    job_dir: Path
    exit_code: int
    elapsed_s: float
    usage: dict[str, Any]
    validation_report: MiniWikiValidationReport | None
    raw_output_path: Path
    validated_output_path: Path
    report_md_path: Path
    stderr_preview: str = ""


class CodexMiniWikiRunner:
    """Launch & deterministically validate Codex multi-turn EntityMiniWiki research jobs."""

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
        extra_config: list[str] | None = None,
    ) -> None:
        default_model, _ = _read_codex_user_defaults()
        self.codex_bin = codex_bin or _find_codex_executable()
        self.model = model or default_model
        self.sandbox_mode = sandbox_mode
        self.enable_live_web_search = enable_live_web_search
        self.ignore_user_config = ignore_user_config
        self.ephemeral = ephemeral
        self.timeout_s = timeout_s
        self.extra_config = extra_config or []

    def prepare_job_workspace(
        self,
        job_dir: Path,
        *,
        set_name: str,
        set_definition: str,
        target_entities: list[dict[str, str]],
        source_url: str = "",
        peer_entities: list[str] | None = None,
    ) -> tuple[Path, Path, str]:
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "docs").mkdir(exist_ok=True)

        # Write local sac_tool.py shim
        shim_path = job_dir / "sac_tool.py"
        shim_path.write_text(
            SAC_TOOL_SHIM_TEMPLATE.format(sac_src_dir=str(SAC_SRC_DIR)),
            encoding="utf-8",
        )

        # Write task input & output JSON schema
        task_input = {
            "set_name": set_name,
            "set_definition": set_definition,
            "source_url": source_url,
            "peer_entities": peer_entities or [],
            "target_entities": target_entities,
            "created_at": utc_now(),
        }
        (job_dir / "task_input.json").write_text(
            json.dumps(task_input, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        schema_path = job_dir / "output_schema.json"
        schema_path.write_text(
            json.dumps(MINI_WIKI_OUTPUT_SCHEMA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        prompt = build_research_prompt(task_input)
        (job_dir / "prompt.md").write_text(prompt, encoding="utf-8")
        return schema_path, job_dir / "raw_mini_wikis.json", prompt

    def run_for_entities(
        self,
        *,
        runs_root: Path,
        set_name: str,
        set_definition: str,
        target_entities: list[dict[str, str]],
        source_url: str = "",
        peer_entities: list[str] | None = None,
        job_name: str | None = None,
    ) -> CodexMiniWikiRunResult:
        slug = job_name or f"job_{stable_hash(set_name, [e['name'] for e in target_entities], length=10)}"
        job_dir = runs_root / slug
        schema_path, raw_out_path, prompt = self.prepare_job_workspace(
            job_dir,
            set_name=set_name,
            set_definition=set_definition,
            target_entities=target_entities,
            source_url=source_url,
            peer_entities=peer_entities,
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
        if self.sandbox_mode == "workspace-write":
            cmd.extend(["-c", "sandbox_workspace_write.network_access=true"])
        for cfg in self.extra_config:
            cmd.extend(["-c", cfg])
        cmd.append("-")  # read prompt cleanly from stdin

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

        validated_path = job_dir / "mini_wikis_validated.json"
        report_md_path = job_dir / "validation_report.md"
        validation_report: MiniWikiValidationReport | None = None

        if raw_out_path.exists():
            try:
                raw_json = json.loads(raw_out_path.read_text(encoding="utf-8"))
                vault = EvidenceVault(job_dir)
                validation_report = validate_mini_wiki_output(
                    raw_json,
                    vault,
                    set_name=set_name,
                    allow_search_snapshot=False,
                )
                validated_path.write_text(
                    json.dumps(validation_report.to_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                report_md_path.write_text(validation_report.to_markdown(), encoding="utf-8")
            except Exception as exc:
                (job_dir / "validation_error.txt").write_text(str(exc), encoding="utf-8")

        run_meta = {
            "job_dir": str(job_dir),
            "set_name": set_name,
            "exit_code": proc.returncode,
            "elapsed_s": elapsed,
            "model": self.model or "default",
            "sandbox_mode": self.sandbox_mode,
            "usage": usage,
            "validation_summary": (
                {
                    "total_entities": validation_report.total_entities,
                    "verified_count": validation_report.verified_count,
                    "insufficient_count": validation_report.insufficient_count,
                    "failed_validation_count": validation_report.failed_validation_count,
                    "citation_precision": round(validation_report.citation_precision, 4),
                    "stripped_claim_count": validation_report.stripped_claim_count,
                    "vault_doc_count": validation_report.vault_doc_count,
                }
                if validation_report
                else None
            ),
        }
        (job_dir / "run_meta.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return CodexMiniWikiRunResult(
            job_dir=job_dir,
            exit_code=proc.returncode,
            elapsed_s=elapsed,
            usage=usage,
            validation_report=validation_report,
            raw_output_path=raw_out_path,
            validated_output_path=validated_path,
            report_md_path=report_md_path,
            stderr_preview=(proc.stderr or "")[:800],
        )

    def run_for_set_dict(
        self,
        set_dict: dict[str, Any],
        *,
        runs_root: Path,
        max_missing: int = 8,
        lang: str = "en",
        job_name: str | None = None,
    ) -> CodexMiniWikiRunResult | None:
        """Select unlinked real members from a SetNode dict and launch Codex research."""
        from .wiki_resolver import is_resolvable_entity_name, is_wiki_article_url

        missing: list[dict[str, str]] = []
        peers: list[str] = []
        for m in set_dict.get("members") or []:
            name = str(m.get("name") or "").strip()
            url = m.get("url")
            if is_wiki_article_url(url, lang=lang):
                if len(peers) < 10:
                    peers.append(name)
                continue
            if not is_resolvable_entity_name(name):
                continue
            hint_parts = []
            if url and str(url).startswith("http"):
                hint_parts.append(f"existing_url={url}")
            rq = (m.get("metadata") or {}).get("row_quote")
            if rq:
                hint_parts.append(f"table_row={str(rq)[:120]}")
            missing.append({"name": name, "hint": "; ".join(hint_parts)})

        if not missing:
            return None

        return self.run_for_entities(
            runs_root=runs_root,
            set_name=str(set_dict.get("name") or ""),
            set_definition=str(set_dict.get("definition") or set_dict.get("name") or ""),
            target_entities=missing[:max_missing],
            source_url=str(set_dict.get("source_url") or ""),
            peer_entities=peers,
            job_name=job_name,
        )
