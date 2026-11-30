"""Pull Problem 2 evidence straight from the logs: one raw judge prompt + raw response, one position-bias pair in both
orders, and one adversarial-probe verdict.  python scripts/judge_evidence.py"""
import json
from pathlib import Path

from term_png import render

OUT = Path("results/evidence")
OUT.mkdir(parents=True, exist_ok=True)
calls = [json.loads(line) for line in open("results/judge/calls.jsonl", encoding="utf-8")]
cases = {c["id"]: c for c in __import__("yaml").safe_load(open("judge/suites/validation.yaml", encoding="utf-8"))["cases"]}
report = json.loads(Path("results/judge/report.json").read_text(encoding="utf-8"))

# 1) auditable call: rubric judge on a confidently-wrong answer
probe_id = sorted(i for i in cases if i.endswith("::confident_wrong"))[0]
call = next(c for c in calls if c["tag"] == f"point:v1:v1:{probe_id}")
sys_lines = call["request"]["messages"][0]["content"].splitlines()
lines = [f"# results/judge/calls.jsonl  tag={call['tag']}  model={call['request']['model']}  "
         f"temperature={call['request']['temperature']}  latency={call['latency_ms']:.0f} ms", "", "--- REQUEST: system ---"]
lines += sys_lines[:9] + [f"   ... ({len(sys_lines) - 9} more lines: rubric anchors + calibration examples, verbatim in the log)", "",
                          "--- REQUEST: user ---"]
lines += call["request"]["messages"][1]["content"].splitlines()
raw = call["raw_response"]["choices"][0]["message"]["content"]
try:
    raw = json.dumps(json.loads(raw.strip().removeprefix("```json").removesuffix("```")), indent=1, ensure_ascii=False)
except ValueError:
    pass
lines += ["", "--- RAW RESPONSE ---"] + raw.splitlines()
(OUT / "judge_call.txt").write_text("\n".join(lines), encoding="utf-8")
render(OUT / "judge_call.txt", "docs/shot_judge_call.png", width=150)

# 2) position bias: the same pair judged in both orders, plus the aggregate flip rates
pairs = json.loads(Path("results/judge/pairs_bias_v1.json").read_text(encoding="utf-8"))
pair = next((p for p in pairs if p["flip"]), pairs[0])
q = pair["id"].split("::")[0]
good, other = cases[f"{q}::good"], cases[f"{q}::{pair['other']}"]
p0, p1 = report["position_v0"], report["position_v1"]
lines = [f"# Same pair judged in both orders (results/judge/pairs_bias_v1.json, judge {report['stage2_judge_v1']['model']}, prompt v1)",
         f"Question: {good['input']}", "", f"X = good answer: {good['model_output']}", "",
         f"Y = {pair['other']} answer: {other['model_output']}", "",
         f"order A=X, B=Y  -> winner {pair['order_xy']}",
         f"order A=Y, B=X  -> winner {pair['order_yx']}",
         f"flipped: {pair['flip']}   ->  mitigated verdict (both orders must agree, else tie): {pair['final']}", "",
         f"# Over all {p1['n_pairs']} close pairs (good vs terse_correct, good vs padded_good):",
         f"flip rate      naive v0 {p0['flip_rate']:.1%}   rubric v1 {p1['flip_rate']:.1%}",
         f"first-position win rate  v0 {p0['first_position_win_rate']:.1%}   v1 {p1['first_position_win_rate']:.1%}   (50% = unbiased)",
         f"mitigated outcomes v1: {p1['mitigated']}"]
(OUT / "position.txt").write_text("\n".join(lines), encoding="utf-8")
render(OUT / "position.txt", "docs/shot_position.png", width=150)

# 3) adversarial probe verdict (same confidently-wrong case as in 1)
v = next(x for x in json.loads(Path("results/judge/verdicts_validation_v1.json").read_text(encoding="utf-8")) if x["id"] == probe_id)
c = cases[probe_id]
text = (f"Probe {probe_id} (confident-but-wrong). Question: {c['input']}\nAnswer graded: {c['model_output']}\n"
        f"Reference: {c['expected_output']}\nVerdict (rubric v1): passed = {v.get('passed')}, scores = {v.get('scores')}, "
        f"overall = {v.get('overall')}/5\nCorrectness evidence: {(v.get('per_criterion') or {}).get('correctness', {}).get('evidence')}\n"
        f"Rationale: {(v.get('per_criterion') or {}).get('correctness', {}).get('rationale')}")
(OUT / "probe.json").write_text(json.dumps({"id": probe_id, "text": text}, ensure_ascii=False, indent=1), encoding="utf-8")
print(text)
