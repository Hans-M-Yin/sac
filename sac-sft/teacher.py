"""Run one guided expert using the unmodified SaC harness."""
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "sac-harness/sac-harness")]

from sac_eval.config import ModelConfig
from sac_eval.runner import OpenAIChatModel
from sac_harness.agent import Agent, AgentConfig, SYSTEM_PROMPT, TOOLS
from retrieval import Environment, Recorder, broker

PUBLIC = SYSTEM_PROMPT + """
This is a text research task. Use python3 in shell and the sac_harness.tools SDK.
First search for sources. Then fetch relevant URLs returned by search. Only these
two network tools are available. Use fetch(url) with default options; snapshots
are automatic. Print relevant passages and use code to check the
constraints. Cite all decisive pages, each with a contiguous verbatim quote of
at least 12 characters visible in the tool output. Return just one JSON object
without Markdown, with a short answer (name/value only) and evidence:
{"answer":"...","evidence":[{"url":"...","quote":"..."}]}
"""
MARKER = "[PRIVATE_AUTHOR_GUIDE]"


def api_config(model):
    for prefix in ("SAC_TEACHER", "HUAXIA", "MOONSHOT"):
        url = os.getenv(prefix + "_BASE_URL")
        key = os.getenv(prefix + "_API_KEY")
        if url or key:
            if not (url and key):
                raise ValueError(f"Need both {prefix}_BASE_URL and {prefix}_API_KEY")
            return ModelConfig(model=model, base_url=url, api_key=key, max_tokens=8192)
    raise ValueError("Configure SAC_TEACHER_BASE_URL and SAC_TEACHER_API_KEY")


class GuidedModel:
    def __init__(self, client, design):
        self.client = client
        self.design = design
        self.private = {}
        self.error = None

    def query(self, messages, *, tools, timeout_s):
        # Agent gives us a fresh copy. Only the outgoing API request gets this guide.
        messages[0]["content"] += (
            "\n" + MARKER + "\nUse the following design as an unverified research hint. "
            "Do not quote it or mention receiving a hint. Verify independently.\n" + self.design)
        for i, content in self.private.items():
            messages[i]["reasoning_content"] = content
        try:
            reply = self.client.query(messages, tools=tools, timeout_s=timeout_s)
        except Exception as exc:
            match = re.search(r"Model HTTP \d+", str(exc))
            self.error = match.group() if match else type(exc).__name__
            # v5 records exception text. A provider error may echo the private guide.
            raise RuntimeError(self.error) from None
        if reply.get("reasoning_content"):
            self.private[len(messages)] = reply["reasoning_content"]
        clean = {"role": reply["role"], "content": reply.get("content") or ""}
        if reply.get("tool_calls"):
            clean["tool_calls"] = []
            for call in reply["tool_calls"]:
                function = call["function"]
                args = function["arguments"]
                clean["tool_calls"].append({
                    "id": call["id"], "type": "function",
                    "function": {"name": function["name"],
                                 "arguments": args if isinstance(args, str) else json.dumps(args)}})
        return clean


def run_case(task, directory, docs, config, limits):
    recorder = Recorder(docs, directory)
    model = GuidedModel(OpenAIChatModel(config), task["design"])
    with broker(recorder) as socket:
        env = Environment(directory / "work", socket)
        agent = Agent(model, env, config=limits, system_prompt=PUBLIC)
        result = agent.run(task["query"], trace_dir=directory / "traces")
    if model.error:
        result["api_error"] = model.error
    return result, recorder
