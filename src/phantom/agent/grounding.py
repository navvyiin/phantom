"""Structured numeric-claim provenance checks for LLM answers and briefs."""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
from typing import Any


@dataclass(frozen=True)
class NumericClaim:
    value: float
    unit: str
    source_tool: str
    source_result_id: str
    source_field: str


def _field_value(data: dict[str, Any], dotted_path: str) -> Any:
    current: Any = data
    for part in dotted_path.split("."):
        if isinstance(current, dict) and part in current: current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current): current = current[int(part)]
        else: raise KeyError(dotted_path)
    return current


def validate_numeric_claims(claims: list[NumericClaim | dict[str, Any]], tool_outputs: list[dict[str, Any]], *, rel_tol: float = 1e-8, abs_tol: float = 1e-9) -> dict[str, Any]:
    """Reject claims not exactly supported by a returned tool-result field."""
    index = {(o.get("tool_name"),o.get("result_id")): o for o in tool_outputs}
    issues: list[str] = []; verified = 0
    for i, claim_obj in enumerate(claims):
        c = claim_obj if isinstance(claim_obj, NumericClaim) else NumericClaim(**claim_obj)
        record = index.get((c.source_tool,c.source_result_id))
        if record is None:
            issues.append(f"claim[{i}] references missing tool result {c.source_tool}/{c.source_result_id}"); continue
        try: source = _field_value(record.get("data",{}),c.source_field)
        except KeyError:
            issues.append(f"claim[{i}] source field {c.source_field!r} is absent"); continue
        try: source_num = float(source)
        except (TypeError,ValueError):
            issues.append(f"claim[{i}] source field is not numeric"); continue
        if not math.isclose(c.value,source_num,rel_tol=rel_tol,abs_tol=abs_tol):
            issues.append(f"claim[{i}] value {c.value} does not match source {source_num}")
        else: verified += 1
    return {"valid": not issues, "verified_claims": verified, "total_claims": len(claims), "issues": issues}


def numeric_tokens(text: str) -> list[float]:
    """Extract possible numeric claims from answer prose for a conservative audit."""
    pattern = r"(?<![A-Za-z])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
    result=[]
    for token in re.findall(pattern,text):
        token=token.replace(",","").rstrip("%")
        try: result.append(float(token))
        except ValueError: continue
    return result


def validate_answer_text_numbers(answer: str, structured_tool_values: list[float], *, tolerance: float = 1e-6) -> dict[str, Any]:
    """Check every numeric token is present among tool values; intended as a guardrail.

    Dates, identifiers and version numbers should be rendered as citation metadata,
    not treated as answer facts. The structured claim validator is the authoritative check.
    """
    tokens = numeric_tokens(answer); unmatched=[]
    for value in tokens:
        if not any(math.isclose(value, float(src), rel_tol=tolerance, abs_tol=tolerance) for src in structured_tool_values): unmatched.append(value)
    return {"valid": not unmatched, "numeric_tokens": tokens, "unsupported_numeric_tokens": unmatched}


def validate_answer_against_tool_outputs(answer: str, tool_outputs: list[dict[str, Any]], *, tolerance: float = 1e-6) -> dict[str, Any]:
    """Audit every numeric token in prose against values returned by executed tools.

    Numeric fields are compared numerically. Digits that are part of dates or record
    identifiers are accepted only when those literal digit tokens occur in a tool
    result string. This is deliberately conservative: an unsupported figure causes
    abstention rather than a guessed correction.
    """
    numeric_values: list[float] = []
    source_digit_tokens: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            if math.isfinite(float(value)):
                numeric_values.append(float(value))
            return
        if isinstance(value, str):
            source_digit_tokens.update(str(int(float(t.replace(",", "").rstrip("%")))) if t.replace(",", "").rstrip("%").replace(".", "", 1).isdigit() else t
                                      for t in re.findall(r"(?<![A-Za-z])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", value))
            return
        if isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child)

    walk(tool_outputs)
    tokens = numeric_tokens(answer)
    unsupported: list[float] = []
    for value in tokens:
        numeric_match = any(math.isclose(value, source, rel_tol=tolerance, abs_tol=tolerance) for source in numeric_values)
        token = str(int(value)) if value.is_integer() else str(value)
        string_match = token in source_digit_tokens
        if not numeric_match and not string_match:
            unsupported.append(value)
    return {"valid": not unsupported, "numeric_tokens": tokens, "unsupported_numeric_tokens": unsupported,
            "tool_numeric_values_checked": len(numeric_values), "tool_digit_tokens_checked": len(source_digit_tokens)}
