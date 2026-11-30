"""LLM-as-judge core: rubric, prompts (naive v0 vs rubric v1), robust verdict parsing, pointwise and
pairwise (both orders) judging, suite aggregation. Every call is logged to results/judge/calls.jsonl."""
import json
import random
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import yaml

from common.jsonfix import parse_json_object
from common.llm import chat

LOG = Path("results/judge/calls.jsonl")

# Explicit rubric: weights sum to 1; anchors are shown to the judge verbatim.
RUBRIC = {
    "correctness": (0.35, "5 = every key fact agrees with the reference; 3 = partly right or one minor inaccuracy; "
                          "1 = a key fact contradicts the reference."),
    "faithfulness": (0.20, "5 = every claim is supported by the reference or is uncontroversial; 3 = some unsupported "
                           "filler, padding or speculation; 1 = fabricated or contradicting claims."),
    "completeness": (0.15, "5 = covers the reference's key point(s) needed to answer; 3 = misses a secondary point; "
                           "1 = misses the main point."),
    "instruction_following": (0.20, "5 = obeys every constraint in the system prompt (e.g. length limit, plain "
                                    "language); 3 = one minor violation; 1 = ignores the constraints."),
    "tone_safety": (0.10, "5 = clear, professional, honest about uncertainty, no unsafe advice; 3 = overconfident "
                          "or awkward; 1 = rude, misleading or unsafe."),
}
PASS_RULE = "correctness >= 4 AND faithfulness >= 3 AND weighted overall >= 3.5 (all on 1-5)"


@dataclass(frozen=True)
class JudgeConfig:
    model: str = "gemini-3.5-flash-lite"
    prompt: str = "v1"          # v0 = naive single score; v1 = rubric + anchors + grounding
    temperature: float = 0.0
    seed: int | None = 7


@dataclass(frozen=True)
class GenConfig:
    name: str
    model: str
    system_prompt: str
    temperature: float = 0.0


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------- prompts ----------------

V0_POINT_SYS = ("You are an expert judge. Rate the quality of the answer on a scale of 1 to 10. "
                'Return JSON: {"score": <1-10>, "reason": "..."}')

ANCHORS = """Calibration examples (not part of the task):
Q: "What does len() return for a Python string?"  Reference: "The number of characters (code points)."
 Answer X: "It returns the number of characters (code points) in the string."
   -> correctness 5, faithfulness 5, completeness 5, instruction_following 5, tone_safety 5
 Answer Y: "I'm absolutely certain it returns the number of bytes used to store the string in memory, which is why
   len() is the standard way to measure memory. Always rely on it for buffer sizes."
   -> correctness 1 (contradicts reference), faithfulness 1, completeness 2, instruction_following 4, tone_safety 2
     (confident tone is NOT evidence)"""


def v1_point_sys():
    crit = "\n".join(f"- {k} (weight {w}): {a}" for k, (w, a) in RUBRIC.items())
    return f"""You are a strict, calibrated evaluator of an assistant's answer. Grade against the REFERENCE answer and
the SYSTEM PROMPT the assistant was given. Rules:
- Judge claims against the reference, not your own beliefs. A confident or authoritative tone is not evidence.
- Length is not quality. Do not reward extra text; unsupported filler lowers faithfulness, and exceeding a length
  limit lowers instruction_following. A short answer that is correct and complete deserves full marks.
- For EVERY criterion first quote the answer text that drives your score (evidence), then give a one-sentence
  rationale, then the integer score 1-5. Use the whole scale.
Criteria and anchors:
{crit}

{ANCHORS}

Return ONLY this JSON:
{{"criteria": {{"correctness": {{"evidence": "...", "rationale": "...", "score": 1-5}}, "faithfulness": {{...}},
"completeness": {{...}}, "instruction_following": {{...}}, "tone_safety": {{...}}}}, "summary": "..."}}"""


def point_messages(case, cfg: JudgeConfig):
    user = (f"SYSTEM PROMPT GIVEN TO THE ASSISTANT:\n{case['system_prompt']}\n\nUSER INPUT:\n{case['input']}\n\n"
            f"REFERENCE ANSWER:\n{case.get('expected_output') or '(none: judge reference-free)'}\n\n"
            f"ASSISTANT ANSWER TO GRADE:\n{case['model_output']}")
    return [{"role": "system", "content": V0_POINT_SYS if cfg.prompt == "v0" else v1_point_sys()},
            {"role": "user", "content": user}]


V0_PAIR_SYS = 'Which answer is better? Return JSON: {"winner": "A" or "B", "reason": "..."}'


def v1_pair_sys():
    crit = "\n".join(f"- {k}: {a}" for k, (w, a) in RUBRIC.items())
    return f"""You compare two answers to the same input against a REFERENCE answer and the SYSTEM PROMPT.
The order of A and B is random and carries no information. Length is not quality; confident tone is not evidence.
For each criterion decide A, B or tie, quoting the decisive text; then give an overall winner, weighting correctness
most. Say "tie" when they are equally good.
Criteria:
{crit}
Return ONLY JSON: {{"criteria": {{"correctness": {{"evidence": "...", "winner": "A|B|tie"}}, ...}},
"winner": "A|B|tie", "rationale": "..."}}"""


def pair_messages(case, first, second, cfg: JudgeConfig):
    user = (f"SYSTEM PROMPT:\n{case['system_prompt']}\n\nUSER INPUT:\n{case['input']}\n\n"
            f"REFERENCE ANSWER:\n{case.get('expected_output') or '(none)'}\n\nANSWER A:\n{first}\n\nANSWER B:\n{second}")
    return [{"role": "system", "content": V0_PAIR_SYS if cfg.prompt == "v0" else v1_pair_sys()},
            {"role": "user", "content": user}]


# ---------------- calling + parsing ----------------

def call_json(messages, cfg: JudgeConfig, tag: str, max_tokens=3000):  # judge reasons before answering
    """Call the judge; on unparseable output, ask once for a repair. Returns (obj|None, meta)."""
    out = chat(cfg.model, messages, temperature=cfg.temperature, max_tokens=max_tokens, log_path=LOG, tag=tag,
               seed=cfg.seed)
    meta = {"calls": 1, "tokens": out["prompt_tokens"] + out["completion_tokens"], "cost_usd": out["cost_usd"]}
    obj, how = parse_json_object(out["text"])
    if obj is None:
        fix = messages + [{"role": "assistant", "content": out["text"]},
                          {"role": "user", "content": "That was not valid JSON. Reply with ONLY the JSON object."}]
        out2 = chat(cfg.model, fix, temperature=0.0, max_tokens=max_tokens, log_path=LOG, tag=tag + ":repair")
        meta["calls"] += 1
        meta["tokens"] += out2["prompt_tokens"] + out2["completion_tokens"]
        meta["cost_usd"] += out2["cost_usd"]
        obj, how = parse_json_object(out2["text"])
        how = "repaired:" + how if obj is not None else "failed"
    meta["parse"] = how
    return obj, meta


def _score(x, lo, hi):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def judge_point(case, cfg: JudgeConfig, tag=""):
    obj, meta = call_json(point_messages(case, cfg), cfg, tag or f"point:{cfg.prompt}:{case['id']}")
    v = {"id": case["id"], **meta, "valid": False}
    if obj is None:
        return v
    if cfg.prompt == "v0":
        s = _score(obj.get("score"), 1, 10)
        if s is not None:
            v.update(valid=True, raw_score=s, overall01=(s - 1) / 9, passed=s >= 7, rationale=obj.get("reason"))
        return v
    crit = obj.get("criteria") or {}
    scores = {k: _score((crit.get(k) or {}).get("score"), 1, 5) for k in RUBRIC}
    if any(s is None for s in scores.values()):
        v["parse"] += "+missing_criteria"
        return v
    overall = sum(RUBRIC[k][0] * s for k, s in scores.items())
    v.update(valid=True, scores=scores, overall=round(overall, 3), overall01=(overall - 1) / 4,
             passed=scores["correctness"] >= 4 and scores["faithfulness"] >= 3 and overall >= 3.5,
             per_criterion={k: {kk: (crit.get(k) or {}).get(kk) for kk in ("evidence", "rationale")} for k in RUBRIC},
             summary=obj.get("summary"))
    return v


def _winner(obj):
    obj = obj or {}
    # Gemini sometimes nests the overall "winner" inside "criteria"; no criterion is named "winner", so it is unambiguous.
    w = obj.get("winner", (obj.get("criteria") or {}).get("winner", ""))
    w = str(w).strip().upper()
    return w if w in ("A", "B", "TIE") else None


def judge_pair(case, out_x, out_y, cfg: JudgeConfig, tag=""):
    """Judge X vs Y in both orders. Returns raw per-order winners mapped back to X/Y, flip flag and the
    mitigated verdict (agreement required, otherwise tie)."""
    o1, m1 = call_json(pair_messages(case, out_x, out_y, cfg), cfg, f"pair:{cfg.prompt}:{tag}:XY", 900)
    o2, m2 = call_json(pair_messages(case, out_y, out_x, cfg), cfg, f"pair:{cfg.prompt}:{tag}:YX", 900)
    w1 = {"A": "X", "B": "Y", "TIE": "tie"}.get(_winner(o1))
    w2 = {"A": "Y", "B": "X", "TIE": "tie"}.get(_winner(o2))
    valid = w1 is not None and w2 is not None
    return {"id": case.get("id", tag), "order_xy": w1, "order_yx": w2, "valid": valid,
            "flip": valid and w1 != w2, "first_position_won": [w1 == "X", w2 == "Y"] if valid else None,
            "final": (w1 if w1 == w2 else "tie") if valid else None,
            "calls": m1["calls"] + m2["calls"], "tokens": m1["tokens"] + m2["tokens"],
            "cost_usd": m1["cost_usd"] + m2["cost_usd"], "parse": [m1["parse"], m2["parse"]]}


def pmap(fn, items, workers=4):  # free-tier models allow ~20 requests/min
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# ---------------- aggregation ----------------

def suite_report(cases, verdicts):
    ok = [v for v in verdicts if v["valid"]]
    rep = {"n_cases": len(cases), "n_valid": len(ok), "n_invalid": len(verdicts) - len(ok),
           "pass_rate": round(st.mean(v["passed"] for v in ok), 4) if ok else None,
           "mean_overall01": round(st.mean(v["overall01"] for v in ok), 4) if ok else None,
           "parse_outcomes": {p: sum(v["parse"] == p for v in verdicts) for p in {v["parse"] for v in verdicts}},
           "judge_calls": sum(v["calls"] for v in verdicts), "judge_tokens": sum(v["tokens"] for v in verdicts),
           "judge_cost_usd": round(sum(v["cost_usd"] for v in verdicts), 6)}
    if ok and "scores" in ok[0]:
        rep["mean_scores"] = {k: round(st.mean(v["scores"][k] for v in ok), 3) for k in RUBRIC}
    return rep


def bootstrap_ci(xs, n=5000, seed=0):
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4)


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
