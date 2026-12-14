"""Conservative acceptance checks for text-only expert trajectories."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing
import unicodedata

from teacher import MARKER, PUBLIC, TOOLS


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(path):
    for line in path.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def tasks_from(path, edges=None):
    # Only the verified relation and the operator name may cross into the guide.
    index = {}
    if edges:
        for edge in rows(edges):
            if (edge["edge_type"] == "heavy_relation" and edge["verification_status"] == "verified"
                    and edge.get("status") == "active"):
                check(edge["edge_id"] not in index, "duplicate_edge_id")
                index[edge["edge_id"]] = edge
    ids, questions = set(), set()
    for i, row in enumerate(rows(path), 1):
        key = row.get("id") or row.get("probe_id")
        query = row.get("query") or row.get("question")
        design = row.get("design") or row.get("idea")
        answer = row.get("answer") or row.get("gold_answer")
        if edges:
            edge = index.get(row.get("edge_id"))
            check(edge, f"row {i}: no active verified heavy edge")
            meta = edge["metadata"]
            if answer:
                check(norm(answer) == norm(meta["dst_entity_name"]), f"row {i}: conflicting answers")
            answer = meta["dst_entity_name"]
            design = design or f'{edge["relation"]}\nOperation: {meta["operator_family"]}'
        aliases = row.get("aliases", row.get("acceptable_aliases", []))
        urls = row.get("required_urls", [])
        check(all(isinstance(v, str) and v.strip() for v in (key, query, design, answer)),
              f"row {i}: expected id, query, design, answer")
        check(all(isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v)
                  for v in (aliases, urls)), f"row {i}: invalid aliases/required_urls")
        check(key not in ids and norm(query) not in questions, f"row {i}: duplicate id/query")
        for candidate in [answer, *aliases]:
            token = re.escape(norm(candidate))
            check(not re.search(r"(?<![a-z0-9])" + token + r"(?![a-z0-9])", norm(design)),
                  f"row {i}: design contains answer")
        ids.add(key)
        questions.add(norm(query))
        yield dict(id=key, query=query, design=design, answer=answer, aliases=aliases,
                   required_urls=urls, edge_id=row.get("edge_id"))


def sdk_calls(directory):
    db = directory / "work/.sac/tools.sqlite3"
    check(db.is_file() and db.resolve() == db.absolute(), "missing_sdk_log")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        for name, value in conn.execute("SELECT tool, result FROM calls ORDER BY rowid LIMIT 51"):
            check(value, "unfinished_sdk_call")
            data = json.loads(value)
            check(data["status"] == "ok", "failed_sdk_call")
            yield name, data


# Public system prompt emitted by wza before the v5 harness update (a1d8638).
# Keep archived demonstrations intact without allowing arbitrary system messages.
_LEGACY_PUBLIC_SHA256 = "536ea48d86d20bcc4f5682c378b9fe7ae52f45bf545a4d9764f17842abbd4fcc"


def public_system_message(message):
    if set(message) != {"role", "content"} or message["role"] != "system":
        return False
    text = message["content"]
    return isinstance(text, str) and (text == PUBLIC or sha256(text.encode()).hexdigest() == _LEGACY_PUBLIC_SHA256)


def trace_messages(events):
    """Recover the last model input and final reply from full or incremental logs."""
    messages = []
    reply = None
    for event in events:
        if event["event"] == "model_request":
            chunk = event["messages"]
            if event.get("delta"):
                check(messages and len(messages) + len(chunk) == event.get("message_count"),
                      "incomplete_trace_delta")
                messages.extend(chunk)
            else:
                messages = list(chunk)
            reply = None
        elif event["event"] == "model_response":
            reply = event["message"]
    check(messages and reply is not None, "incomplete_trace")
    return [*messages, reply]


def verify(task, result, recorder):
    check(result["termination_reason"] == "completed", result["termination_reason"])
    events = list(rows(Path(result["trace_path"])))
    actions = [e["tool_call"] for e in events if e["event"] == "action"]
    observations = [e for e in events if e["event"] == "observation"]
    check(actions and len(actions) == len(observations) == result["actions"], "incomplete_actions")
    messages = trace_messages(events)
    check(len(messages) >= 3 and public_system_message(messages[0])
          and messages[1] == {"role": "user", "content": task["query"]}, "unexpected_prompt")
    check(messages[-1] == {"role": "assistant", "content": result["answer"]}, "bad_final")
    seen, commands, outputs = set(), set(), []
    pending = []
    for message in messages[2:-1]:
        if message["role"] == "assistant":
            check(not pending and message.get("tool_calls"), "bad_sequence")
            pending = message["tool_calls"].copy()
            continue
        check(message["role"] == "tool" and pending, "unexpected_message")
        call = pending.pop(0)
        i = len(outputs)
        check(call == actions[i] and call["id"] == message["tool_call_id"] ==
              observations[i]["tool_call_id"] and call["id"] and call["id"] not in seen, "bad_call_id")
        seen.add(call["id"])
        cmd = json.loads(call["function"]["arguments"])["command"].strip()
        check(cmd not in commands, "repeated_command")
        commands.add(cmd)
        obs = json.loads(message["content"])
        check(obs == observations[i]["result"] and obs.get("returncode") == 0 and not
              (obs.get("error") or obs.get("timed_out") or obs.get("truncated")), "failed_shell")
        outputs.append(obs["output"])
    check(not pending and len(outputs) == len(actions), "incomplete_tools")
    transcript = norm(json.dumps(messages[2:], ensure_ascii=False))
    check(not any(norm(s) in transcript for s in (MARKER, "<think>", "</think>",
              json.dumps(task["design"], ensure_ascii=False)[1:-1])), "guide_or_reasoning_leak")
    check(recorder.links and recorder.pages and any("sac_harness" in cmd for cmd in commands),
          "no_sdk_retrieval")
    searched, fetched = set(), set()
    for name, data in sdk_calls(recorder.directory):
        if name == "search":
            searched.update(hit["url"] for hit in data["results"])
        elif name == "fetch" and data["url"] in searched and data.get("kind") == "text":
            fetched.update((data["url"], data["final_url"]))
    check(fetched, "no_successful_search_then_fetch")
    try:
        final = json.loads(result["answer"])
    except json.JSONDecodeError:
        raise ValueError("invalid_json") from None
    check(isinstance(final, dict) and set(final) == {"answer", "evidence"}, "invalid_final_schema")
    check(isinstance(final["answer"], str) and norm(final["answer"]) in
          {norm(x) for x in [task["answer"], *task["aliases"]]}, "answer_mismatch")
    evidence = final["evidence"]
    check(isinstance(evidence, list) and evidence, "missing_evidence")
    cited = set()
    for ref in evidence:
        check(isinstance(ref, dict) and set(ref) == {"url", "quote"} and
              all(isinstance(v, str) for v in ref.values()), "invalid_citation")
        url, quote = ref["url"], ref["quote"].strip()
        check(url in fetched and len(quote) >= 12 and any(quote in page for page in recorder.pages.get(url, [])),
              "unverified_citation")
        check(any(quote in output for output in outputs), "quote_not_observed")
        cited.add(url)
    check(set(task["required_urls"]) <= cited, "missing_required_sources")
    return {"messages": messages, "tools": TOOLS}
