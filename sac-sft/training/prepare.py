"""Audit the actual ms-swift/Qwen3.5 training representation before optimization."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from itertools import groupby
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teacher import PUBLIC, TOOLS
from quality import check, norm, public_system_message


LOSS_SCALE = "default+ignore_empty_think"


def validate(row, mode):
    meta = row.get("provenance")
    if mode == "simulated":
        check(isinstance(meta, dict) and meta.get("mode") == mode and meta.get("executed") is False
              and meta.get("source_matched") is True, "unverified or unmarked simulation")
    else:
        check(mode == "real" and "provenance" not in row, "wrong source flag")
    check(set(row) <= {"messages", "tools", "provenance"} and row["tools"] == TOOLS, "unexpected fields/tools")
    m = row["messages"]
    check(len(m) >= 5 and public_system_message(m[0]) and
          m[1]["role"] == "user" and set(m[1]) == {"role", "content"} and m[1]["content"].strip(),
          "bad runtime prompt")
    check(m[-1]["role"] == "assistant" and set(m[-1]) == {"role", "content"}, "bad final message")
    final = json.loads(m[-1]["content"])
    check(isinstance(final.get("answer"), str) and final["answer"].strip() and final.get("evidence"),
          "missing answer or evidence")
    pending, seen = [], set()
    for msg in m[2:-1]:
        if msg["role"] == "assistant":
            check(not pending and set(msg) == {"role", "content", "tool_calls"}
                  and isinstance(msg["content"], str) and msg["tool_calls"], "missing calls or responses")
            for call in msg["tool_calls"]:
                fn = call["function"]
                check(call["type"] == "function" and fn["name"] == "shell" and call["id"]
                      and call["id"] not in seen, "invalid tool call")
                args = json.loads(fn["arguments"])
                check(args["command"].strip() and set(args) <= {"command", "timeout_s"}, "invalid shell")
                pending.append(call["id"])
                seen.add(call["id"])
        else:
            check(msg["role"] == "tool" and pending and pending.pop(0) == msg["tool_call_id"]
                  and set(msg) == {"role", "tool_call_id", "content"}, "orphan or reordered result")
            obs = json.loads(msg["content"])
            check(obs.get("returncode") == 0 and not any(obs.get(k) for k in
                  ("timed_out", "truncated", "error")), "failed tool")
    check(seen and not pending, "incomplete trace")
    text = json.dumps(m, ensure_ascii=False)
    check(not any(s in text for s in ("[PRIVATE_AUTHOR_GUIDE]", "reasoning_content", "<|im_start|>",
                                       "<|im_end|>", "<|endoftext|>", "<think>", "</think>")),
          "private information or chat control tokens in sample")
    return norm(m[1]["content"])


def audit_mask(template, original, processed, max_length):
    encoded = template.encode(deepcopy(processed))
    ids, labels = encoded["input_ids"], encoded["labels"]
    check(len(ids) == len(labels) <= max_length, f"sequence length {len(ids)} exceeds limit {max_length}")
    check(all(b in (-100, a) for a, b in zip(ids, labels)), "label mismatch")
    blocks = [(learn, template.tokenizer.decode([a for a, _ in pairs]))
              for learn, pairs in groupby(zip(ids, labels), key=lambda pair: pair[1] != -100)]
    m = original["messages"]
    assistants = [x for x in m if x["role"] == "assistant"]
    check(len(blocks) == 2 * len(assistants) and not blocks[0][0], "wrong supervised turn count")
    check(m[0]["content"].strip() in blocks[0][1] and m[1]["content"].strip() in blocks[0][1],
          "system/user not masked")
    calls = 0
    cursor = 2
    for i, assistant in enumerate(assistants):
        target = blocks[2 * i + 1][1]
        check("<tool_response>" not in target and "<|im_start|>" not in target, "prompt learned")
        if not assistant.get("tool_calls"):
            check(assistant["content"] in target, "missing final answer")
            continue
        commands = assistant["tool_calls"]
        check(target.count("<function=shell>") == len(commands), "missing supervised calls")
        if assistant["content"].strip():
            check(assistant["content"].strip() in target, "missing assistant text")
        cursor += 1
        for call in commands:
            command = json.loads(call["function"]["arguments"])["command"]
            check(command.strip() in target, "command not supervised")
            check(m[cursor]["content"] in blocks[2 * i + 2][1], "tool output not masked")
            cursor += 1
            calls += 1
    return dict(tokens=len(ids), supervised=sum(b != -100 for b in labels),
                assistant_turns=len(assistants), tool_calls=calls)


def input_rows(real, simulated):
    seen = set()
    for mode, paths in [("real", real), ("simulated", simulated)]:
        for path in paths:
            with path.open() as src:
                for i, text in enumerate(src, 1):
                    if not text.strip():
                        continue
                    try:
                        row = json.loads(text)
                        key = validate(row, mode)
                        check(key not in seen, "duplicate query within or across sources")
                        seen.add(key)
                    except Exception as e:
                        raise ValueError(f"{path}:{i}: {e}") from e
                    yield {"messages": row["messages"], "tools": row["tools"]}, dict(
                        source=mode, file=str(path), line=i, sha256=sha256(text.encode()).hexdigest(),
                        provenance=row.get("provenance"))


def prepare(args):
    from swift.dataset import load_dataset
    from swift.model import get_processor
    from swift.template import get_template
    directory = args.out / "data"
    directory.mkdir()
    data, index = directory / "train.jsonl", directory / "sources.jsonl"
    counts = Counter()
    with data.open("x") as dest, index.open("x") as meta:
        for row, ref in input_rows(args.real, args.simulated):
            counts[ref["source"]] += 1
            print(json.dumps(row, ensure_ascii=False), file=dest)
            print(json.dumps(ref, ensure_ascii=False), file=meta)
    check(counts, "empty dataset")
    train, _ = load_dataset(str(data.resolve()), use_hf=True, strict=True, shuffle=False)
    check(len(train) == sum(counts.values()), "ms-swift dropped examples")
    template = get_template(get_processor(str(args.model)), enable_thinking=False, max_length=None,
                            loss_scale=LOSS_SCALE)
    template.set_mode("train")
    totals = Counter()
    maximum = 0
    with data.open() as raw, (directory / "masks.jsonl").open("x") as audit:
        for i, (line, processed) in enumerate(zip(raw, train, strict=True), 1):
            try:
                stats = audit_mask(template, json.loads(line), processed, args.max_length)
            except Exception as exc:
                raise ValueError(f"train.jsonl:{i}: {exc}") from exc
            totals.update(stats)
            maximum = max(maximum, stats["tokens"])
            print(json.dumps(stats), file=audit)
    with data.open("rb") as f:
        import hashlib
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    summary = dict(sources=counts, max_tokens=maximum, **totals, sha256=checksum, loss_scale=LOSS_SCALE,
                   model=str(args.model), versions={k: version(k) for k in
                   ("ms-swift", "transformers", "peft", "torch")})
    (directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return data
