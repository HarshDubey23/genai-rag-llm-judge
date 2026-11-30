"""Robust extraction of a JSON object from LLM text: fences, prose around it, trailing commas,
smart quotes, Python literals. Returns (obj, how) or (None, 'unparseable')."""
import ast
import json
import re


def _balanced_objects(text: str):
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start:i + 1]


def _close_unbalanced(text: str) -> str | None:
    """Append the closers a truncated or under-closed object is missing (seen from Gemini on long pair prompts:
    one '}' short). Returns None if the text does not start an object or ends inside a string."""
    start = text.find("{")
    if start < 0:
        return None
    stack, in_str, esc = [], False, False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    # Only complete objects the model finished but under-closed. Text cut mid-value ('{"score": 1' may have been 10)
    # stays unparseable rather than becoming a wrong verdict.
    if in_str or not stack or text.rstrip()[-1:] not in "}]":
        return None
    return text[start:].rstrip().rstrip(",") + "".join(reversed(stack))


def parse_json_object(text: str):
    if not text:
        return None, "unparseable"
    t = text.strip().replace("“", '"').replace("”", '"').replace("’", "'")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I | re.M).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj, "direct"
    except json.JSONDecodeError:
        pass
    for cand in sorted(_balanced_objects(t), key=len, reverse=True):
        for how, fixer in (("extracted", lambda s: s),
                           ("trailing_comma_fixed", lambda s: re.sub(r",\s*([}\]])", r"\1", s))):
            try:
                obj = json.loads(fixer(cand))
                if isinstance(obj, dict):
                    return obj, how
            except json.JSONDecodeError:
                continue
        try:  # single quotes / True / None
            obj = ast.literal_eval(re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", cand))))
            if isinstance(obj, dict):
                return obj, "python_literal"
        except (ValueError, SyntaxError):
            continue
    closed = _close_unbalanced(t)
    if closed:
        try:
            obj = json.loads(closed)
            if isinstance(obj, dict):
                return obj, "closed_braces"
        except json.JSONDecodeError:
            pass
    return None, "unparseable"
