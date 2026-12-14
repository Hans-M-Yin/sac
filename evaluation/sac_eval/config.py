"""Configuration dataclasses for sac-eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """OpenAI-compatible model endpoint configuration.

    Sampling parameters default to ``None`` and are omitted from request payloads
    unless explicitly configured (matching deepsearch's opt-in online inference rule).
    """

    base_url: str = "http://127.0.0.1:8000/v1"
    base_urls: list[str] = field(default_factory=list)
    model: str = "sac-model"
    api_key: str = ""
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    enable_thinking: bool | None = None
    api_max_retries: int = 2
    extra_body: dict[str, Any] = field(default_factory=dict)

    def resolved_base_urls(self) -> list[str]:
        """Return ordered list of configured OpenAI-compatible base URLs."""
        raw = self.base_urls if self.base_urls else [self.base_url]
        urls = [u.strip() for item in raw for u in str(item).split(",") if u.strip()]
        if not urls:
            raise ValueError("At least one model base_url must be configured")
        return urls

    def for_base_url(self, base_url: str) -> "ModelConfig":
        """Return a copy pinned to a single replica endpoint."""
        return ModelConfig(
            base_url=base_url,
            base_urls=[],
            model=self.model,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            presence_penalty=self.presence_penalty,
            enable_thinking=self.enable_thinking,
            api_max_retries=self.api_max_retries,
            extra_body=dict(self.extra_body),
        )


@dataclass
class DockerConfig:
    """Docker-specific container execution parameters."""

    image: str = "sac-base:latest"
    docker_bin: str = "docker"
    network: str = "bridge"
    cpus: float = 2.0
    memory: str = "4g"
    pids_limit: int = 256
    shm_size: str = "512m"
    container_workspace: str = "/workspace"
    user: str = ""
    extra_run_args: list[str] = field(default_factory=list)
    pull_if_missing: bool = False


@dataclass
class SandboxConfig:
    """Per-sample sandbox isolation settings."""

    backend: str = "docker"  # "docker" | "unshare" | "local"
    max_output_bytes: int = 16000
    env: dict[str, str] = field(default_factory=dict)
    passthrough_env_keys: list[str] = field(
        default_factory=lambda: [
            "SERPER_API_KEY",
            "SERPER_SEARCH_URL",
            "SAC_SEARCH_ENDPOINT",
            "ENHANCED_READER_URL",
            "JINA_READER_URL",
            "JINA_API_KEY",
            "FIRECRAWL_SCRAPE_URL",
            "FIRECRAWL_API_KEY",
            "SERPER_SCRAPE_URL",
            "SERPER_SCRAPE_API_KEY",
            "SAC_TOOLS_CONFIG",
            "SAC_TOOL_TIMEOUT_S",
            "SAC_TOOL_MAX_RETRIES",
            "SAC_MAX_SEARCH",
            "SAC_MAX_FETCH",
            "SAC_MAX_SEARCH_IMAGE",
            "SAC_MAX_REVERSE_IMAGE",
            "SAC_MAX_CONCURRENCY",
            "SAC_MAX_BATCH_SIZE",
            "SAC_SANITIZE_SEARCH_QUERY",
            "SAC_SEARCH_FETCH_MULTIPLIER",
            "SAC_SEARCH_BLOCKED_DOMAINS",
            "SAC_SEARCH_BLOCKED_URL_PATTERNS",
            "SAC_AUTO_SAVE",
            "SAC_CACHE_FETCH",
            "SAC_MAX_RESOURCE_BYTES",
            "OSS_RELAY_URL",
            "OSS_RELAY_TOKEN",
            "OSS_RELAY_TIMEOUT_S",
            "OSS_ACCESS_KEY_ID",
            "OSS_ACCESS_KEY_SECRET",
            "OSS_ENDPOINT",
            "OSS_BUCKET_NAME",
            "OSS_KEY_PREFIX",
            "OSS_PUBLIC_BASE_URL",
            "OSS_UPLOAD_MAX_DIM",
            "OSS_UPLOAD_MODE",
            "OSS_UPLOAD_USER",
        ]
    )
    unshare_bin: str = "unshare"
    unshare_memory_limit_mb: int | None = None
    unshare_max_procs: int | None = None
    docker: DockerConfig = field(default_factory=DockerConfig)

    def validate(self) -> None:
        if self.backend not in {"docker", "unshare", "local"}:
            raise ValueError(f"Unsupported sandbox backend: {self.backend!r}")
        if self.max_output_bytes < 1:
            raise ValueError("max_output_bytes must be positive")


@dataclass
class JudgeConfig:
    """Answer judging configuration."""

    mode: str = "none"  # "none" | "exact" | "contains" | "llm"
    prompt_style: str = "official"  # "official" | "local" | "json"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    timeout_s: float = 60.0
    concurrency: int = 8
    max_tokens: int = 1024
    enable_thinking: bool | None = None
    extract_answer: bool = True
    answer_file: str | None = None
    prompt_template: str | None = None

    def validate(self) -> None:
        if self.mode not in {"none", "exact", "contains", "llm"}:
            raise ValueError(f"Unsupported judge mode: {self.mode!r}")
        if self.prompt_style not in {"official", "local", "json"}:
            raise ValueError(f"Unsupported judge prompt_style: {self.prompt_style!r}")
        if self.concurrency < 1:
            raise ValueError("judge concurrency must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("judge timeout_s must be positive")


@dataclass
class EvalConfig:
    """Top-level evaluation run configuration."""

    dataset_path: str
    output_dir: str
    run_id: str = ""
    agent_mode: str = "sac"  # "sac" | "react"
    concurrency: int = 4
    resume: bool = True
    retry_errors: bool = False
    allow_config_mismatch: bool = False
    limit: int | None = None
    offset: int = 0
    sample_ids: list[str] = field(default_factory=list)
    category: str | None = None
    source: str | None = None
    max_steps: int = 100
    max_actions: int = 150
    shell_timeout_s: float = 60.0
    wall_timeout_s: float = 1800.0
    max_observation_chars: int = 16000
    attach_input_images: bool = True
    max_input_image_dim: int | None = 1600
    force_final_answer_on_limit: bool = True
    system_prompt: str | None = None
    sac_harness_path: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)

    def validate(self) -> None:
        if self.agent_mode not in {"sac", "react"}:
            raise ValueError(f"Unsupported agent_mode: {self.agent_mode!r}")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.offset < 0:
            raise ValueError("offset must be >= 0")
        if self.limit is not None and self.limit < 0:
            raise ValueError("limit must be >= 0")
        if self.model.api_max_retries < 0:
            raise ValueError("model.api_max_retries must be >= 0")
        self.model.resolved_base_urls()
        self.sandbox.validate()
        self.judge.validate()

    def to_redacted_dict(self) -> dict[str, Any]:
        """Serialize configuration with secrets redacted for safe persistence."""
        data = asdict(self)
        if data["model"].get("api_key"):
            data["model"]["api_key"] = "***REDACTED***"
        if data["judge"].get("api_key"):
            data["judge"]["api_key"] = "***REDACTED***"
        redacted_env: dict[str, str] = {}
        for k, v in data["sandbox"].get("env", {}).items():
            upper = k.upper()
            if any(tok in upper for tok in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                redacted_env[k] = "***REDACTED***" if v else ""
            else:
                redacted_env[k] = v
        data["sandbox"]["env"] = redacted_env
        return data

    def save_redacted(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_redacted_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
