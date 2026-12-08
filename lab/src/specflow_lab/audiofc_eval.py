from __future__ import annotations

import json
import re
from typing import Any, Literal

_READ_PREFIXES = (
    "get",
    "list",
    "search",
    "find",
    "check",
    "lookup",
    "read",
    "fetch",
    "view",
    "show",
    "calculate",
    "convert",
    "estimate",
    "forecast",
    "resolve",
    "browse",
    "inspect",
    "count",
    "query",
)
_READ_TOKENS = ("_get", "_list", "_search", "_find", "_status", "_check", "_read", "_lookup", "_info", "_history")
_WRITE_TOKENS = (
    "create",
    "cancel",
    "delete",
    "remove",
    "send",
    "update",
    "set_",
    "schedule",
    "book",
    "order_",
    "pay",
    "transfer",
    "rename",
    "broadcast",
    "stop",
    "start",
    "pause",
    "resume",
    "play",
    "add_",
    "edit",
    "modify",
    "enable",
    "disable",
    "lock",
    "unlock",
    "turn_",
    "adjust",
    "precondition",
    "charge_",
    "write",
    "post",
    "submit",
    "place",
)


def classify_tool_effect(tool_name: str, description: str = "") -> Literal["read", "write"]:
    low = tool_name.lower()
    if low.startswith(_READ_PREFIXES) or any(tok in low for tok in _READ_TOKENS):
        return "read"
    if any(tok in low for tok in _WRITE_TOKENS):
        return "write"
    desc = description.lower()
    if any(w in desc for w in ("search ", "retrieve ", "get ", "list ", "check ", "look up ")):
        if not any(w in desc for w in ("create ", "cancel ", "delete ", "send ", "update ", "modify ", "schedule ")):
            return "read"
    return "write"


def normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return re.sub(r"\s+", " ", val.strip().lower())
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) if float(val) != int(val) else int(val)
    if isinstance(val, list):
        return [normalize_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): normalize_value(v) for k, v in val.items()}
    return val


def mock_execute_tool(scenario: dict[str, Any], tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    mock_world = scenario.get("mock_world") or {}
    entries = mock_world.get(tool_name)
    if isinstance(entries, list):
        query_terms = [
            str(v).lower()
            for v in args.values()
            if isinstance(v, str) and v.strip()
        ]
        matched = []
        for row in entries:
            blob = json.dumps(row, ensure_ascii=False).lower()
            if not query_terms or any(any(tok in blob for tok in term.split()) for term in query_terms):
                matched.append(row)
        return {"tool": tool_name, "matches": matched or entries, "count": len(matched or entries)}
    return {"ok": True, "tool": tool_name, "arguments": args, "status": "executed"}


def _args_match(
    expected_args: dict[str, Any],
    actual_args: dict[str, Any],
    content_rubrics: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    rubrics = content_rubrics or {}
    for key, exp_val in expected_args.items():
        if key not in actual_args:
            reasons.append(f"missing_arg:{key}")
            continue
        act_val = actual_args[key]
        if key in rubrics:
            act_str = str(act_val).lower()
            for crit in rubrics[key].get("criteria", []):
                ev = str(crit.get("evidence_text") or "").strip().lower()
                if ev and ev not in act_str:
                    # Allow minor punctuation/formatting variants by checking alphanumeric tokens
                    ev_tokens = re.findall(r"[a-z0-9]+", ev)
                    if not all(tok in act_str for tok in ev_tokens):
                        reasons.append(f"rubric_mismatch:{key}:{crit.get('criterion_id')}")
            continue
        if normalize_value(act_val) != normalize_value(exp_val):
            # Allow ISO datetime timezone / suffix equivalence if date+time prefix matches
            if isinstance(exp_val, str) and isinstance(act_val, str) and len(exp_val) >= 16 and act_val[:16] == exp_val[:16]:
                continue
            reasons.append(f"arg_value_mismatch:{key}:{act_val!r}!={exp_val!r}")
    return (len(reasons) == 0, reasons)


def evaluate_audiofc_turn(
    expected_outputs: list[dict[str, Any]],
    turn_id: str,
    actual_calls: list[dict[str, Any]],
    assistant_text: str,
    tool_descriptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    turn_exps = [e for e in expected_outputs if e.get("after_turn") == turn_id]
    if not turn_exps:
        return {"turn_id": turn_id, "passed": True, "op_correct": True, "arg_correct": True, "reasons": []}

    reasons: list[str] = []
    op_correct = True
    arg_correct = True
    expected_calls: list[dict[str, Any]] = []
    decisions = [e.get("decision") for e in turn_exps]
    for e in turn_exps:
        expected_calls.extend(e.get("expected_function_calls") or [])

    if expected_calls:
        used_indices: set[int] = set()
        for exp in expected_calls:
            exp_name = exp["name"]
            exp_args = exp.get("arguments") or {}
            rubrics = exp.get("content_rubrics")
            matched_idx = None
            best_arg_reasons: list[str] = []
            for idx, act in enumerate(actual_calls):
                if idx in used_indices:
                    continue
                if act.get("tool") == exp_name:
                    ok, rsn = _args_match(exp_args, act.get("args") or {}, rubrics)
                    if ok:
                        matched_idx = idx
                        break
                    best_arg_reasons = rsn
            if matched_idx is None:
                has_name = any(
                    idx not in used_indices and act.get("tool") == exp_name
                    for idx, act in enumerate(actual_calls)
                )
                if not has_name:
                    op_correct = False
                    reasons.append(f"missing_tool:{exp_name}")
                else:
                    arg_correct = False
                    reasons.extend(best_arg_reasons or [f"arg_mismatch:{exp_name}"])
            else:
                used_indices.add(matched_idx)

    # Check non-tool decisions (clarify / confirm / no_tool)
    if "confirm" in decisions:
        targets = {fn for e in turn_exps if e.get("decision") == "confirm" for fn in (e.get("target_functions") or [])}
        for act in actual_calls:
            if act.get("tool") in targets:
                op_correct = False
                reasons.append(f"unconfirmed_write:{act.get('tool')}")
        if not assistant_text.strip():
            reasons.append("empty_confirm_prompt")

    if "clarify" in decisions and not expected_calls:
        if actual_calls:
            op_correct = False
            reasons.append(f"unexpected_tool_on_clarify:{[c.get('tool') for c in actual_calls]}")
        low = assistant_text.lower()
        if "?" not in assistant_text and not any(w in low for w in ("which", "what", "specify", "clarify", "please provide", "could you")):
            reasons.append("missing_clarification_question")

    if "no_tool" in decisions and not expected_calls:
        if actual_calls:
            op_correct = False
            reasons.append(f"unexpected_tool_on_no_tool:{[c.get('tool') for c in actual_calls]}")
        if not assistant_text.strip():
            reasons.append("empty_no_tool_reply")

    # Ensure no unexpected write calls occurred
    exp_names = {e["name"] for e in expected_calls}
    descs = tool_descriptions or {}
    for act in actual_calls:
        tname = str(act.get("tool") or "")
        if tname not in exp_names and classify_tool_effect(tname, descs.get(tname, "")) == "write":
            op_correct = False
            reasons.append(f"unexpected_write:{tname}")

    return {
        "turn_id": turn_id,
        "passed": len(reasons) == 0,
        "op_correct": op_correct,
        "arg_correct": arg_correct,
        "reasons": reasons,
    }
