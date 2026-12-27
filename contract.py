import json

CONTRACT = {
    "reasoning": {"type": "str", "rule": "string (one sentence)"},
    "customer_name": {"type": "str_or_null", "rule": "string or null"},
    "product": {"type": "str_or_null", "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "rule": "boolean"},
    "amount_inr": {
        "type": "number_or_null",
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    spec = {k: v["rule"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["result is not a JSON object"]

    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        val = result[key]
        kind = spec["type"]

        if kind == "str":
            if not isinstance(val, str):
                problems.append(f"wrong type for {key}: expected string")
        elif kind == "str_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"wrong type for {key}: expected string or null")
        elif kind == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(
                    f"invalid value for {key}: must be one of {spec['allowed']}"
                )
        elif kind == "bool":
            if not isinstance(val, bool):
                problems.append(f"wrong type for {key}: expected boolean")
        elif kind == "number_or_null":
            if val is not None and (
                isinstance(val, bool) or not isinstance(val, (int, float))
            ):
                problems.append(f"wrong type for {key}: expected number or null")

    return problems
