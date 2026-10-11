"""OpenAI Responses API tool loop with tool-level telemetry and numeric provenance checks."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from phantom.agent.grounding import validate_answer_against_tool_outputs, validate_numeric_claims

SYSTEM_INSTRUCTIONS = """You are the PHANTOM maritime evidence analyst. You are a planner and narrator, not a calculator. Use tools for every factual number. Avoid figures, dates and numeric identifiers in prose unless those digits are present in returned tool output and the factual number is represented in numeric_claims. Do not infer intent or illegality from an unmatched AIS report. Distinguish detections, association likelihood, AIS coverage reliability and posterior dark-vessel probability. If the database lacks evidence, say so and abstain. The final output must be JSON matching the supplied schema, with an answer and numeric_claims. Every numeric claim must cite the exact tool result id, tool name, and numeric field path. Never invent an id or metric."""

FINAL_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "answer": {"type": "string"},
        "abstained": {"type": "boolean"},
        "numeric_claims": {"type": "array", "items": {"type": "object", "additionalProperties": False, "properties": {"value": {"type": "number"}, "unit": {"type": "string"}, "source_tool": {"type": "string"}, "source_result_id": {"type": "string"}, "source_field": {"type": "string"}}, "required": ["value", "unit", "source_tool", "source_result_id", "source_field"]}},
        "sources_used": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "abstained", "numeric_claims", "sources_used"],
}

_SENSITIVE_KEYS = {"api_key", "authorization", "token", "password", "secret", "credential", "access_token", "refresh_token"}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if str(k).lower() in _SENSITIVE_KEYS else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def run_tool_agent(
    *, question: str, client: Any, model: str, tool_specs: list[dict[str, Any]],
    handlers: dict[str, Callable[..., Any]], max_turns: int = 6,
    retrieved_context: str = "", prompt_version: str = "phantom-agent-v1",
    pricing_per_million_usd: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run a bounded tool-calling loop and audit every numeric result in the answer.

    Optional pricing must be supplied from current model pricing metadata. When it is
    omitted, cost is `None` rather than a fabricated estimate.
    """
    if not question.strip() or max_turns < 1:
        raise ValueError("question and positive max_turns required")
    if pricing_per_million_usd is not None and any(v < 0 for v in pricing_per_million_usd.values()):
        raise ValueError("Token prices cannot be negative")
    instructions = SYSTEM_INSTRUCTIONS + ("\nRetrieved method context (not data values):\n" + retrieved_context if retrieved_context else "")
    input_items: list[Any] = [{"role": "user", "content": question}]
    trace: list[dict[str, Any]] = []
    tool_outputs: list[dict[str, Any]] = []
    start = time.perf_counter()
    response = None
    input_tokens = 0
    output_tokens = 0
    api_requests = 0

    for turn in range(max_turns):
        response = client.responses.create(
            model=model, instructions=instructions, input=input_items, tools=tool_specs,
            tool_choice="auto",
            text={"format": {"type": "json_schema", "name": "phantom_grounded_answer", "strict": True, "schema": FINAL_SCHEMA}},
        )
        api_requests += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        input_items.extend(response.output)
        calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]
        if not calls:
            break
        for call in calls:
            name = call.name
            arguments = json.loads(call.arguments)
            tool_started = time.perf_counter()
            if name not in handlers:
                result = {"error": f"Tool {name!r} is not registered", "tool_name": name, "result_id": f"error:{name}"}
            else:
                try:
                    returned = handlers[name](**arguments)
                    result = returned.model_dump(mode="json") if hasattr(returned, "model_dump") else returned
                    if not isinstance(result, dict):
                        result = {"tool_name": name, "result_id": f"tool:{name}", "data": {"result": result}}
                    result.setdefault("tool_name", name)
                    result.setdefault("result_id", f"tool:{name}:{len(trace)}")
                except Exception as exc:
                    result = {
                        "tool_name": name, "result_id": f"error:{name}:{len(trace)}",
                        "error_type": type(exc).__name__,
                        "error": "Tool call failed; inspect server logs for details.",
                    }
            tool_latency = (time.perf_counter()-tool_started)*1000
            tool_outputs.append(result)
            trace.append({
                "turn": turn, "tool_name": name, "arguments": _redact(arguments),
                "result_id": result.get("result_id"), "latency_ms": tool_latency,
                "error": result.get("error"),
            })
            input_items.append({
                "type": "function_call_output", "call_id": call.call_id,
                "output": json.dumps(result, default=str),
            })

    elapsed_ms = (time.perf_counter()-start)*1000
    raw_text = getattr(response, "output_text", "") if response is not None else ""
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        parsed = {"answer": "I could not produce a verifiable structured answer from the available evidence.", "abstained": True, "numeric_claims": [], "sources_used": []}

    claim_check = validate_numeric_claims(parsed.get("numeric_claims", []), tool_outputs)
    prose_check = validate_answer_against_tool_outputs(parsed.get("answer", ""), tool_outputs)
    claim_check["prose_number_audit"] = prose_check
    claim_check["valid"] = bool(claim_check["valid"] and prose_check["valid"])
    if not claim_check["valid"]:
        parsed["answer"] = "I cannot verify every numerical claim against the executed tool results, so I am withholding the numerical conclusion. Please inspect the cited evidence and rerun the query."
        parsed["abstained"] = True

    token_cost = None
    if pricing_per_million_usd is not None:
        token_cost = (
            input_tokens*float(pricing_per_million_usd.get("input", 0.0))
            + output_tokens*float(pricing_per_million_usd.get("output", 0.0))
        )/1_000_000
    return {
        "answer": parsed.get("answer", ""), "abstained": bool(parsed.get("abstained", False)),
        "numeric_claims": parsed.get("numeric_claims", []), "sources_used": parsed.get("sources_used", []),
        "numeric_claim_validation": claim_check, "tool_outputs": tool_outputs, "tool_trace": trace,
        "latency_ms": elapsed_ms, "model_name": model, "prompt_version": prompt_version,
        "turns": 0 if response is None else turn+1, "api_requests": api_requests,
        "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": token_cost,
    }
