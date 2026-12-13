"""Answer judging: exact match, substring, and concurrent LLM-as-a-Judge.

Includes the official OpenSearch-VL & strict VQA judge prompts, final-answer
extraction (`<answer>`, `\\boxed{}`, `<response>`, `</think>` stripping), and
optional external `--answer-file` reference lookup.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import JudgeConfig
from .dataset import load_answer_map

# Canonical prompt from OpenSearch-VL (`opensearch_vl/eval_infer_with_llm.py`).
OFFICIAL_JUDGE_PROMPT = (
    "You are an impartial judge evaluating whether a deep research report contains the correct answer.\n\n"
    "[Question]\n{question}\n\n"
    "[Correct Answer]\n{correct_answer}\n\n"
    "[Deep Research Report]\n{response}\n\n"
    "Task: Determine if the deep research report contains the correct answer anywhere in its content.\n\n"
    "Instructions:\n"
    "1. Read through the entire research report carefully\n"
    "2. Look for the correct answer anywhere in the report (it may be embedded in paragraphs, tables, or sections)\n"
    "3. Check if the information in the report is consistent with the correct answer\n"
    "4. The answer does NOT need to be in a specific format or labeled as \"final answer\"\n"
    "5. Provide your reasoning\n"
    "6. Answer with \"yes\" if the report contains the correct answer, \"no\" if it doesn't or contradicts it\n\n"
    "Output format:\n"
    "correct: [yes/no]\n"
    "reasoning: [your explanation]"
)

# 12-rule strict VQA judge prompt from `deepsearch/opensearch_vl/eval_infer_with_llm.py`.
LOCAL_JUDGE_PROMPT = (
    "You are an impartial evaluator for a visual question answering benchmark.\n\n"
    "[Question]\n{question}\n\n"
    "[Reference Answer]\n{correct_answer}\n\n"
    "[Model Answer]\n{response}\n\n"
    "Task: Determine whether the model provides the correct answer to the question.\n\n"
    "Evaluation rules:\n"
    "1. Treat the reference answer as the ground truth. Do not fact-check, reinterpret, or challenge it.\n"
    "2. Evaluate the model's final substantive answer, not the quality of its reasoning process.\n"
    "3. Ignore search descriptions, citations, intermediate reasoning, and extra context unless they "
    "directly change or contradict the final answer.\n"
    "4. Accept paraphrases, aliases, reordered names, capitalization differences, punctuation differences, "
    "unit conversions, and equivalent date formats.\n"
    "5. If the model gives a more specific answer that logically includes or entails the reference answer, "
    "mark it correct. For example, '6,500 light-years' satisfies 'over 2,900 light-years'.\n"
    "6. Do not require exact numerical string matching when the answer is an approximation, bound, range, "
    "or equivalent measurement. Reject materially different numerical values when exactness is required.\n"
    "7. Additional relevant information does not make an answer incorrect. Mark it incorrect only if the "
    "additional information contradicts the reference answer or changes the answer to the question.\n"
    "8. If the model gives a clear final answer but its surrounding explanation contains unrelated or minor "
    "factual errors, judge the final answer itself. Mark it incorrect only if the explanation creates a direct "
    "contradiction or makes the intended answer ambiguous.\n"
    "9. If the question is invalid or based on a false premise, the model must identify that invalidity; "
    "confidently answering it as an ordinary factual question is incorrect.\n"
    "10. Mark an answer incorrect if it gives the wrong entity, wrong attribute, wrong relation, materially "
    "wrong number/date, incomplete required items, or an answer that is too vague to answer the question.\n"
    "11. If the model answer is empty, evasive, or says the answer cannot be determined, mark it incorrect "
    "unless the reference answer itself indicates an invalid or unanswerable question.\n"
    "12. Provide a brief reason focused on the final answer.\n\n"
    "Output format:\n"
    "correct: [yes/no]\n"
    "reasoning: [your explanation]"
)

JSON_JUDGE_PROMPT = """You are an impartial, strict benchmark evaluator.
Determine whether the model's predicted answer is factually equivalent to the reference ground-truth answer for the given question.

Question:
{question}

Reference Answer:
{correct_answer}

Predicted Answer:
{response}

Respond ONLY with a valid JSON object using this exact schema:
{{"correct": true or false, "score": 1.0 or 0.0, "reason": "brief one-sentence explanation"}}
"""

JUDGE_PROMPTS = {
    "official": OFFICIAL_JUDGE_PROMPT,
    "local": LOCAL_JUDGE_PROMPT,
    "json": JSON_JUDGE_PROMPT,
}


def normalize_text(text: str) -> str:
    lowered = text.strip().lower()
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def extract_final_answer(text: str) -> str:
    """Extract clean final answer from tagged/boxed/thinking-prefixed model output."""
    if not text:
        return ""

    answer_tag = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_tag:
        return answer_tag.group(1).strip()

    boxed_idx = text.find("\\boxed{")
    if boxed_idx != -1:
        start = boxed_idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        boxed = text[start : i - 1].strip()
        boxed = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed)
        boxed = boxed.replace("\\#", "#").replace("\\%", "%")
        if boxed:
            return boxed

    response_tag = re.search(r"<response>(.*?)</response>", text, re.DOTALL)
    if response_tag:
        return response_tag.group(1).strip()

    parts = re.split(r"</think>|</thinking>", text)
    if len(parts) > 1:
        last_part = parts[-1].strip()
        last_part = re.sub(r"<tool_call>.*?</tool_call>", "", last_part, flags=re.DOTALL).strip()
        if last_part:
            return last_part[:4000]

    return text[-4000:] if len(text) > 4000 else text


def parse_llm_judge_output(raw_text: str) -> dict[str, Any]:
    """Parse either `correct: yes/no` + `reasoning: ...` or JSON judge replies."""
    text = raw_text.strip()

    # 1. Official/local key-value format (`correct: yes/no`).
    kv_match = re.search(r"correct\s*:\s*\[?\s*(yes|no|true|false)\s*\]?", text, re.IGNORECASE)
    if kv_match:
        token = kv_match.group(1).lower()
        correct = token in {"yes", "true"}
        reason_match = re.search(r"reason(?:ing)?\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        reason = reason_match.group(1).strip() if reason_match else ""
        return {"correct": correct, "score": 1.0 if correct else 0.0, "reason": reason, "raw": raw_text}

    # 2. Direct JSON or fenced/embedded JSON object.
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        candidates.insert(0, fenced.group(1))
    brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace:
        candidates.append(brace.group(0))

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and ("correct" in obj or "score" in obj):
                if "correct" in obj:
                    correct = bool(obj["correct"])
                else:
                    correct = float(obj["score"]) >= 0.5
                score = float(obj["score"]) if "score" in obj else (1.0 if correct else 0.0)
                reason = str(obj.get("reason") or obj.get("reasoning") or "").strip()
                return {"correct": correct, "score": score, "reason": reason, "raw": raw_text}
        except (ValueError, TypeError):
            continue

    lowered = text.lower()
    if re.search(r"\b(yes|correct|true)\b", lowered) and not re.search(r"\b(no|incorrect|false)\b", lowered):
        return {"correct": True, "score": 1.0, "reason": "parsed_from_text", "raw": raw_text}
    if re.search(r"\b(no|incorrect|false)\b", lowered):
        return {"correct": False, "score": 0.0, "reason": "parsed_from_text", "raw": raw_text}
    raise ValueError(f"Unable to parse judge output: {raw_text[:200]!r}")


def _call_openai_judge(
    question: str,
    reference_answer: str,
    predicted_answer: str,
    config: JudgeConfig,
) -> dict[str, Any]:
    template = config.prompt_template or JUDGE_PROMPTS[config.prompt_style]
    # Support both deepsearch placeholder names (`correct_answer`/`response`)
    # and generic names (`reference_answer`/`predicted_answer`).
    prompt = template.format(
        question=question,
        correct_answer=reference_answer,
        reference_answer=reference_answer,
        response=predicted_answer[:4000],
        predicted_answer=predicted_answer[:4000],
    )
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": config.max_tokens,
    }
    if config.enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    url = config.base_url.rstrip("/") + "/chat/completions"
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(req, timeout=config.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Judge HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Judge network error: {exc.reason}") from exc

    content = body["choices"][0]["message"].get("content") or ""
    return parse_llm_judge_output(content)


def judge_prediction(
    *,
    question: str,
    reference_answer: str,
    predicted_answer: str,
    config: JudgeConfig,
) -> dict[str, Any]:
    """Judge a single prediction according to `config.mode`."""
    config.validate()
    started = time.monotonic()

    if config.mode == "none":
        return {"mode": "none", "judged": False, "correct": None, "score": None, "reason": "judge_disabled"}

    if not reference_answer.strip():
        return {"mode": config.mode, "judged": False, "correct": None, "score": None, "reason": "missing_reference"}

    cleaned_pred = extract_final_answer(predicted_answer) if config.extract_answer else predicted_answer
    if not cleaned_pred.strip():
        return {
            "mode": config.mode,
            "prompt_style": config.prompt_style if config.mode == "llm" else "",
            "extracted_answer": "",
            "judged": True,
            "correct": False,
            "score": 0.0,
            "reason": "empty_prediction",
            "elapsed_s": round(time.monotonic() - started, 3),
        }

    if config.mode == "exact":
        ok = normalize_text(cleaned_pred) == normalize_text(reference_answer)
        return {
            "mode": "exact",
            "extracted_answer": cleaned_pred,
            "judged": True,
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "reason": "exact_match" if ok else "mismatch",
            "elapsed_s": round(time.monotonic() - started, 3),
        }

    if config.mode == "contains":
        ok = normalize_text(reference_answer) in normalize_text(cleaned_pred)
        return {
            "mode": "contains",
            "extracted_answer": cleaned_pred,
            "judged": True,
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "reason": "substring_match" if ok else "mismatch",
            "elapsed_s": round(time.monotonic() - started, 3),
        }

    try:
        verdict = _call_openai_judge(question, reference_answer, cleaned_pred, config)
        return {
            "mode": "llm",
            "prompt_style": config.prompt_style,
            "model": config.model,
            "extracted_answer": cleaned_pred,
            "judged": True,
            "correct": verdict["correct"],
            "score": verdict["score"],
            "reason": verdict["reason"],
            "raw": verdict.get("raw", ""),
            "elapsed_s": round(time.monotonic() - started, 3),
        }
    except Exception as exc:
        return {
            "mode": "llm",
            "prompt_style": config.prompt_style,
            "model": config.model,
            "extracted_answer": cleaned_pred,
            "judged": False,
            "correct": None,
            "score": None,
            "reason": f"judge_error: {exc}",
            "elapsed_s": round(time.monotonic() - started, 3),
        }


def _resolve_reference_answer(record: dict[str, Any], answer_map: dict[str, str]) -> str:
    direct = str(record.get("reference_answer", "") or "").strip()
    if direct:
        return direct
    if not answer_map:
        return ""
    meta = record.get("metadata") or {}
    for key in ("sample_id", "question_id", "data_id", "id", "case_id"):
        val = str(record.get(key) or meta.get(key) or "").strip()
        if val and val in answer_map:
            return answer_map[val]
    return ""


def evaluate_run(
    run_dir: str | Path,
    config: JudgeConfig,
    *,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Run judging concurrently over all completed samples in `run_dir/samples/`."""
    config.validate()
    run_path = Path(run_dir).resolve()
    samples_root = run_path / "samples"
    if not samples_root.is_dir():
        raise FileNotFoundError(f"No samples directory found under {run_path}")

    answer_map = load_answer_map(config.answer_file) if config.answer_file else {}
    sample_dirs = sorted(p for p in samples_root.iterdir() if p.is_dir() and (p / "result.json").is_file())
    verdicts: list[dict[str, Any]] = []

    def _judge_one(sample_dir: Path) -> dict[str, Any]:
        result_path = sample_dir / "result.json"
        judge_path = sample_dir / "judge.json"
        record = json.loads(result_path.read_text(encoding="utf-8"))
        if judge_path.is_file() and not overwrite:
            existing = json.loads(judge_path.read_text(encoding="utf-8"))
            same_mode = existing.get("mode") == config.mode
            same_style = config.mode != "llm" or existing.get("prompt_style") == config.prompt_style
            if same_mode and same_style and existing.get("judged") is True:
                return {"sample_id": record["sample_id"], **existing}

        ref_answer = _resolve_reference_answer(record, answer_map)
        verdict = judge_prediction(
            question=str(record.get("question", "")),
            reference_answer=ref_answer,
            predicted_answer=str(record.get("prediction", "")),
            config=config,
        )
        verdict["sample_id"] = record["sample_id"]
        tmp = judge_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(judge_path)
        return verdict

    if config.concurrency == 1 or len(sample_dirs) <= 1:
        for sample_dir in sample_dirs:
            verdicts.append(_judge_one(sample_dir))
    else:
        with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
            futures = {pool.submit(_judge_one, d): d for d in sample_dirs}
            for future in as_completed(futures):
                verdicts.append(future.result())

    verdicts.sort(key=lambda item: item.get("sample_id", ""))
    return verdicts
