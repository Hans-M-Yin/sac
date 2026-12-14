"""Settings for the search SDK (Python 3.11+ standard library only)."""

from collections.abc import Mapping
import os
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python <3.11 fallback
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None


def _env_bool(env: Mapping[str, str], name: str) -> bool:
    value = env[name].strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (0/1, false/true, no/yes, off/on)")


def load_tool_network_config(env: Mapping[str, str] | None = None) -> dict:
    """Load [tools] from SAC_TOOLS_CONFIG or optional ./sac-tools.toml.

    Explicitly configured files must exist. Environment values override TOML.
    SearchTools validates the final values before creating its workspace.
    """
    source_env = os.environ if env is None else env
    explicit = source_env.get("SAC_TOOLS_CONFIG")
    path = Path(explicit) if explicit else Path.cwd() / "sac-tools.toml"
    settings = {}
    if explicit or path.exists():
        with path.open("rb") as handle:
            document = tomllib.load(handle)
        if set(document) - {"tools"}:
            raise ValueError("Only the [tools] section is supported")
        settings = document.get("tools", {})
        allowed = {"timeout_s", "max_retries", "search_fetch_multiplier", "auto_save",
                   "max_concurrency", "max_batch_size", "max_resource_bytes"}
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ValueError("Unsupported [tools] setting")
        settings = dict(settings)
    if "SAC_TOOL_TIMEOUT_S" in source_env:
        settings["timeout_s"] = float(source_env["SAC_TOOL_TIMEOUT_S"])
    if "SAC_TOOL_MAX_RETRIES" in source_env:
        settings["max_retries"] = int(source_env["SAC_TOOL_MAX_RETRIES"])
    if "SAC_SEARCH_FETCH_MULTIPLIER" in source_env:
        settings["search_fetch_multiplier"] = int(source_env["SAC_SEARCH_FETCH_MULTIPLIER"])
    if "SAC_SANITIZE_SEARCH_QUERY" in source_env:
        settings["sanitize_search_query"] = _env_bool(source_env, "SAC_SANITIZE_SEARCH_QUERY")
    if "SAC_AUTO_SAVE" in source_env:
        settings["auto_save"] = _env_bool(source_env, "SAC_AUTO_SAVE")
    if "SAC_CACHE_FETCH" in source_env:
        settings["cache_fetch"] = _env_bool(source_env, "SAC_CACHE_FETCH")
    if "SAC_MAX_RESOURCE_BYTES" in source_env:
        settings["max_resource_bytes"] = int(source_env["SAC_MAX_RESOURCE_BYTES"])
    if "SAC_MAX_CONCURRENCY" in source_env:
        settings["max_concurrency"] = int(source_env["SAC_MAX_CONCURRENCY"])
    if "SAC_MAX_BATCH_SIZE" in source_env:
        settings["max_batch_size"] = int(source_env["SAC_MAX_BATCH_SIZE"])
    if "SAC_SEARCH_BLOCKED_DOMAINS" in source_env:
        settings["blocked_domains"] = tuple(
            domain.strip() for domain in source_env["SAC_SEARCH_BLOCKED_DOMAINS"].split(",")
            if domain.strip()
        )
    if "SAC_SEARCH_BLOCKED_URL_PATTERNS" in source_env:
        settings["blocked_url_patterns"] = tuple(
            pattern.strip() for pattern in source_env["SAC_SEARCH_BLOCKED_URL_PATTERNS"].split(",")
            if pattern.strip()
        )
    return settings
