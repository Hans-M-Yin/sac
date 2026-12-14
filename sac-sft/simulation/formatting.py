"""Validate an authored record and serialize it with the harness tool protocol.

No generated command, expression or import is executed here.
"""
import ast
import json
import re
from urllib.parse import urlsplit

from teacher import PUBLIC, TOOLS, AgentConfig, MARKER
from sac_harness.agent import execute_tool
from sac_harness.observations import split_observation
from quality import check, norm


class AuthoredOutput:
    """An inert substitute for Environment; no subprocess or network operations."""
    def __init__(self, stdout):
        self.stdout = stdout

    def execute(self, command, *, timeout_s):
        return dict(output=self.stdout, returncode=0, timed_out=False, truncated=False)


def contains(text, value):
    return re.search(r"(?<![a-z0-9])" + re.escape(norm(value)) + r"(?![a-z0-9])", norm(text))


def code_check(code, kind, answers):
    check("PY" not in code.splitlines() and "\0" not in code, "invalid_heredoc")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        raise ValueError("invalid_python") from None
    imports, calls = set(), set()
    permitted = {"json", "re", "collections", "itertools", "statistics", "math", "datetime",
                 "pathlib", "urllib.parse", "csv", "io", "decimal", "operator", "functools", "string", "unicodedata"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and kind in {"search", "fetch"}:
            literals = {s.value for s in ast.walk(node) if isinstance(s, ast.Constant)
                        and isinstance(s.value, str)}
            if "status" in literals:
                check(not literals.intersection({"success", "successful", "OK", "failed", "failure"}),
                      "invalid_sdk_status")
        if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Compare, ast.comprehension)):
            tests = node.ifs if isinstance(node, ast.comprehension) else [getattr(node, "test", node)]
            for test in tests:
                for part in ast.walk(test):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        literal = part.value.replace("_", " ").replace("%20", " ")
                        check(not any(contains(literal, a) for a in answers), "answer_specific_branch")
        if isinstance(node, ast.ImportFrom) and node.module == "sac_harness.tools":
            check(not node.level and all(n.name in {"search", "fetch"} and not n.asname
                                         for n in node.names), "unexpected_sdk_import")
            imports.update(n.name for n in node.names)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module]
            check(all(name in permitted for name in names), "unexpected_import")
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            check(name not in {"eval", "exec", "compile", "__import__", "breakpoint"}, "unsafe_call")
            calls.add(name)
        elif isinstance(node, ast.Attribute):
            check(not node.attr.startswith("__"), "unexpected_attribute")
    check("print" in calls, "missing_print")
    operations = {tool for tool in ("search", "fetch") if tool in calls or tool + ".many" in calls}
    if kind in ("search", "fetch"):
        check(operations == {kind} and kind in imports, "wrong_sdk_operation")
    else:
        check(not operations and any(isinstance(n, (ast.For, ast.comprehension, ast.Compare,
              ast.BinOp, ast.If, ast.IfExp)) or (isinstance(n, ast.Call) and
              ast.unparse(n.func) in {"sorted", "min", "max", "sum", "len", "next"})
              for n in ast.walk(tree)), "missing_computation")


def url_ok(url):
    p = urlsplit(url)
    return p.scheme in {"http", "https"} and p.hostname and not p.username and not re.search(r"\s", url)


def fetch_passages(stdout, links, sources):
    current, lines = None, []
    for line in [*stdout.splitlines(), None]:
        if line is None or line.strip() in links:
            if current:
                passage = "\n".join(lines).strip()
                check(passage, "empty_fetch")
                if not sources or any(passage in text for text in sources[current]):
                    yield current, passage
                else:
                    # Multiple archived excerpts on one page are not a single quotation.
                    excerpts = passage.splitlines()
                    check(all(part in sources[current] for part in excerpts), "fetch_not_in_source")
                    for part in excerpts:
                        yield current, part
            current, lines = line and line.strip(), []
        elif line.strip() or current:
            check(current, "fetch_must_start_with_searched_url")
            lines.append(line)


def render(raw, task, max_steps):
    try:
        draft = json.loads(raw.strip())
    except json.JSONDecodeError:
        raise ValueError("invalid_json") from None
    check(isinstance(draft, dict) and set(draft) == {"steps", "final"}, "bad_draft_schema")
    steps, final = draft["steps"], draft["final"]
    check(isinstance(steps, list) and 3 <= len(steps) <= max_steps, "bad_step_count")
    sources, fetched = {}, {}
    for src in task["sources"]:
        sources.setdefault(src["url"], []).append(src["text"])
    messages = [{"role": "system", "content": PUBLIC}, {"role": "user", "content": task["query"]}]
    answers = [task["answer"], *task["aliases"]]
    links, commands = set(), set()
    visible = task["query"]
    for i, step in enumerate(steps, 1):
        check(isinstance(step, dict) and set(step) == {"kind", "python", "stdout"} and
              all(isinstance(v, str) and v.strip() for v in step.values()), "bad_step")
        kind, code, stdout = step["kind"], step["python"].strip(), step["stdout"]
        check(kind in ("search", "fetch", "compute"), "bad_kind")
        check(i != 1 or kind == "search", "start_with_search")
        check(kind != "compute" or fetched, "compute_before_fetch")
        check(code not in commands, "duplicate_command")
        commands.add(code)
        code_check(code, kind, answers)
        for secret in (MARKER, "author_trajectory", "gold_answer", "candidate_checks",
                       "computation_record", "<think>", "</think>", "reasoning_content"):
            check(secret.casefold() not in (code + stdout).casefold(), "private_field_leak")
        for hint in (task["design"], task["author_trajectory"]):
            if hint:
                text = hint if isinstance(hint, str) else json.dumps(hint, ensure_ascii=False)
                if len(text) > 12:
                    check(norm(text) not in norm(code + stdout), "private_guide_leak")
        if kind == "search":
            # Catch a distinctive answer token hidden in a seeded search (e.g. a surname).
            candidates = task["construction"].get("candidate_checks", [])
            for token in re.findall(r"[a-z]{5,}", norm(task["answer"])):
                if sum(bool(contains(c["candidate_name"], token)) for c in candidates) != 1:
                    continue
                if not contains(visible, token):
                    check(not any(contains(s.value, token) for s in ast.walk(ast.parse(code))
                              if isinstance(s, ast.Constant) and isinstance(s.value, str)), "answer_seeded_search")
        for answer in answers:
            if contains(code, answer):
                check(contains(visible, answer) and kind != "compute", "answer_in_code")
        for url in re.findall(r'https?://[^\s\'"<>]+', code):
            check(url in links or url in task["query"], "unseen_url_in_code")
        if kind == "search":
            for url in map(str.strip, stdout.splitlines()):
                if url:
                    check(url_ok(url) and (not sources or url in sources), "unexpected_search_url")
                    links.add(url)
        elif kind == "fetch":
            passages = list(fetch_passages(stdout, links, sources))
            check(passages, "missing_fetch_content")
            for url, passage in passages:
                fetched.setdefault(url, []).append(passage)
        visible += "\n" + stdout
        command = "python3 - <<'PY'\n" + code + "\nPY"
        call = {"id": f"call_{i:04d}", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"command": command},
                                                                     ensure_ascii=False)}}
        # Use the same argument, output-limit and observation adapters as Agent.run.
        observation = execute_tool(AuthoredOutput(stdout), "shell", call["function"]["arguments"],
                                   max_output_chars=AgentConfig().max_observation_chars)
        check(not observation.get("error") and not observation.get("truncated"), "invalid_observation")
        tool, _ = split_observation(observation, call["id"])
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]}, tool])

    check(steps[-1]["kind"] == "compute" and fetched, "missing_compute_or_fetch")
    check(isinstance(final, dict) and set(final) == {"answer", "evidence"} and
          isinstance(final["answer"], str) and norm(final["answer"]) in {norm(a) for a in answers},
          "answer_mismatch")
    check(contains(steps[-1]["stdout"], final["answer"]), "answer_missing_in_compute")
    evidence = final["evidence"]
    check(isinstance(evidence, list) and evidence, "empty_evidence")
    cited = set()
    for ref in evidence:
        check(isinstance(ref, dict) and set(ref) == {"url", "quote"} and
              all(isinstance(v, str) for v in ref.values()), "bad_evidence")
        url, quote = ref["url"], ref["quote"]
        check(len(quote.strip()) >= 12 and any(quote in p for p in fetched.get(url, [])),
              "quote_not_in_matching_fetch")
        cited.add(url)
    check(set(task["required_urls"]) <= cited, "missing_required_source")
    messages.append({"role": "assistant", "content": json.dumps(final, ensure_ascii=False)})
    return dict(messages=messages, tools=TOOLS,
                provenance=dict(mode="simulated", executed=False, source_matched=bool(sources),
                                task_id=task["id"], edge_id=task["edge_id"]))
