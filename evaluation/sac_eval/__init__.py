"""Lightweight parallel sandboxed evaluation framework for Search as Code (SaC)."""

from .config import DockerConfig, EvalConfig, JudgeConfig, ModelConfig, SandboxConfig
from .dataset import EvalSample, ImageAsset, load_answer_map, load_dataset, resolve_dataset_files
from .judge import (
    LOCAL_JUDGE_PROMPT,
    OFFICIAL_JUDGE_PROMPT,
    evaluate_run,
    extract_final_answer,
    judge_prediction,
)
from .runner import EvalRunner, OpenAIChatModel, run_eval_set, summarize_run
from .sandbox import (
    BaseEvalEnvironment,
    DockerEnvironment,
    LocalSandboxEnvironment,
    UnshareEnvironment,
    cleanup_docker_containers,
    create_environment,
)

__all__ = [
    "BaseEvalEnvironment",
    "DockerConfig",
    "DockerEnvironment",
    "EvalConfig",
    "EvalRunner",
    "EvalSample",
    "ImageAsset",
    "JudgeConfig",
    "LOCAL_JUDGE_PROMPT",
    "LocalSandboxEnvironment",
    "ModelConfig",
    "OFFICIAL_JUDGE_PROMPT",
    "OpenAIChatModel",
    "SandboxConfig",
    "UnshareEnvironment",
    "cleanup_docker_containers",
    "create_environment",
    "evaluate_run",
    "extract_final_answer",
    "judge_prediction",
    "load_answer_map",
    "load_dataset",
    "resolve_dataset_files",
    "run_eval_set",
    "summarize_run",
]
