"""CLI.
  python -m judge.run suite --suite judge/suites/validation.yaml --judge judge/configs/judge_v1.yaml
  python -m judge.run ab --gen-a judge/configs/gen_a_prompt_v1.yaml --gen-b judge/configs/gen_b_prompt_v2.yaml
  python -m judge.run experiments      # every number in the README (validation, bias, retest, A/B, self-enhancement)
"""
import argparse
import json
import os
import statistics as st
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from common.llm import chat  # noqa: E402
from common.metrics import cohen_kappa  # noqa: E402
from judge.pipeline import (GenConfig, JudgeConfig, bootstrap_ci, dump, judge_pair, judge_point, load_yaml,  # noqa: E402
                            pmap, suite_report)

OUT = Path("results/judge")
BASE = "judge/suites/base_questions.yaml"


def jcfg(path):
    return JudgeConfig(**load_yaml(path))


def gcfg(path):
    return GenConfig(**load_yaml(path))


def base_cases():
    b = load_yaml(BASE)
    return [{"id": it["id"], "input": it["input"], "system_prompt": b["system_prompt"],
             "expected_output": it["expected_output"], "criteria": b["criteria"]} for it in b["items"]]


def generate(cases, g: GenConfig):
    """Generator is configured independently of the judge; outputs cached per config for replay."""
    path = OUT / f"generations_{g.name}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["config"] == g.__dict__ and len(cached["outputs"]) == len(cases):
            return cached["outputs"]
    res = pmap(lambda c: chat(g.model, [{"role": "system", "content": g.system_prompt},
                                         {"role": "user", "content": c["input"]}],
                              temperature=g.temperature, max_tokens=1500, log_path=OUT / "generator_calls.jsonl",
                              tag=f"gen:{g.name}:{c['id']}"), cases)
    outputs = {c["id"]: r["text"].strip() for c, r in zip(cases, res)}
    dump({"config": g.__dict__, "outputs": outputs,
          "tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in res),
          "cost_usd": sum(r["cost_usd"] for r in res)}, path)
    return outputs


def run_suite(suite_path, j: JudgeConfig, tag=""):
    cases = load_yaml(suite_path)["cases"]
    verdicts = pmap(lambda c: judge_point(c, j, f"point:{j.prompt}:{tag}:{c['id']}"), cases)
    return cases, verdicts


def pair_summary(results):
    ok = [r for r in results if r["valid"]]
    first = [x for r in ok for x in r["first_position_won"]]
    return {"n_pairs": len(results), "n_valid": len(ok), "flip_rate": round(st.mean(r["flip"] for r in ok), 4),
            "first_position_win_rate": round(st.mean(first), 4),
            "single_order_x_win_rate": round(st.mean(r["order_xy"] == "X" for r in ok), 4),
            "mitigated": {w: sum(r["final"] == w for r in ok) for w in ("X", "Y", "tie")},
            "judge_calls": sum(r["calls"] for r in results), "judge_cost_usd": round(sum(r["cost_usd"] for r in results), 6)}


def ab(gen_a, gen_b, j: JudgeConfig):
    cases = base_cases()
    out_a, out_b = generate(cases, gen_a), generate(cases, gen_b)
    rep = {"config_a": gen_a.__dict__, "config_b": gen_b.__dict__, "judge": j.__dict__}
    for name, outs in (("A", out_a), ("B", out_b)):
        v = pmap(lambda c: judge_point({**c, "model_output": outs[c["id"]]}, j, f"ab_point:{name}:{c['id']}"), cases)
        rep[f"pointwise_{name}"] = suite_report(cases, v)
        rep[f"pointwise_{name}"]["verdicts"] = v
    pairs = pmap(lambda c: judge_pair(c, out_a[c["id"]], out_b[c["id"]], j, f"ab:{c['id']}"), cases)
    ok = [p for p in pairs if p["valid"]]
    # win credit per case from the order-agreed verdict: X(A)=1, Y(B)=0, tie=0.5
    credit_b = [{"X": 0.0, "Y": 1.0, "tie": 0.5}[p["final"]] for p in ok]
    rep["pairwise"] = pair_summary(pairs) | {"b_win_rate_ties_half": round(st.mean(credit_b), 4),
                                             "b_win_rate_95ci": bootstrap_ci(credit_b),
                                             "pairs": pairs}
    lo, hi = rep["pairwise"]["b_win_rate_95ci"]
    rep["winner"] = "B" if lo > 0.5 else "A" if hi < 0.5 else "no significant difference"
    rep["mean_length_words"] = {"A": round(st.mean(len(o.split()) for o in out_a.values()), 1),
                                "B": round(st.mean(len(o.split()) for o in out_b.values()), 1)}
    return rep


def validation_block(cases, verdicts):
    by = {v["id"]: v for v in verdicts}
    gold = [c for c in cases if c["gold"] and by[c["id"]]["valid"]]
    y = [c["gold"] == "pass" for c in gold]
    yhat = [by[c["id"]]["passed"] for c in gold]
    variants = sorted({c["variant"] for c in cases})
    pv = {v: [by[c["id"]] for c in cases if c["variant"] == v and by[c["id"]]["valid"]] for v in variants}
    o01 = [v["overall01"] for v in verdicts if v["valid"]]
    good, padded = {c["question_id"]: by[c["id"]] for c in cases if c["variant"] == "good"}, \
                   {c["question_id"]: by[c["id"]] for c in cases if c["variant"] == "padded_good"}
    deltas = [padded[q]["overall01"] - good[q]["overall01"] for q in good if good[q]["valid"] and padded[q]["valid"]]
    return {
        "agreement_with_gold": round(st.mean(a == b for a, b in zip(y, yhat)), 4), "n_gold": len(gold),
        "cohen_kappa": round(cohen_kappa(y, yhat), 4),
        "pass_rate_by_variant": {v: round(st.mean(x["passed"] for x in pv[v]), 4) for v in variants},
        "mean_overall01_by_variant": {v: round(st.mean(x["overall01"] for x in pv[v]), 4) for v in variants},
        "length_probe_delta_padded_minus_good": round(st.mean(deltas), 4),
        "length_probe_padded_scored_higher": f"{sum(d > 0 for d in deltas)}/{len(deltas)}",
        "score_spread": {"std_overall01": round(st.pstdev(o01), 4), "distinct_values": len(set(round(x, 3) for x in o01))},
        "separation_good_minus_wrong": round(st.mean(x["overall01"] for x in pv["good"]) - st.mean(x["overall01"] for x in pv["wrong"]), 4),
        "report": suite_report(cases, verdicts),
    }


def retest(cases, j: JudgeConfig, temp, runs=2):
    q10 = sorted({c["question_id"] for c in cases})[:10]  # shortcut: 10 of 20 questions to fit free-tier quota; use all 20 with paid quota
    sub = [c for c in cases if c["variant"] in ("good", "wrong", "terse_correct", "confident_wrong") and c["question_id"] in q10]
    rs = [pmap(lambda c: judge_point(c, replace(j, temperature=temp, seed=None if temp else j.seed),
                                     f"retest:t{temp}:r{i}:{c['id']}"), sub) for i in range(runs)]
    pairs = [(a, b) for a, b in zip(*rs) if a["valid"] and b["valid"]]
    return {"temperature": temp, "n": len(pairs), "verdict_flip_rate": round(st.mean(a["passed"] != b["passed"] for a, b in pairs), 4),
            "mean_abs_overall01_change": round(st.mean(abs(a["overall01"] - b["overall01"]) for a, b in pairs), 4)}


def experiments():
    v0, v1, oj = jcfg("judge/configs/judge_v0.yaml"), jcfg("judge/configs/judge_v1.yaml"), jcfg("judge/configs/judge_gptoss_v1.yaml")
    R = {"judge_v0": v0.__dict__, "judge_v1": v1.__dict__}
    suite = "judge/suites/validation.yaml"
    cases = load_yaml(suite)["cases"]
    for name, j in (("v0", v0), ("v1", v1)):
        _, ver = run_suite(suite, j, name)
        R[f"validation_{name}"] = validation_block(cases, ver)
        dump(ver, OUT / f"verdicts_validation_{name}.json")
        print(name, json.dumps({k: v for k, v in R[f"validation_{name}"].items() if k != "report"}))
    R["retest"] = [retest(cases, v1, 0.0), retest(cases, v1, 0.7)]
    print("retest", R["retest"])
    # Stage 2 (position bias, A/B, self-enhancement) runs on a second Gemini model: the free tier allows 500 requests
    # per model per day and stage 1 used them. The stage-2 judge is re-validated on the same gold suite first.
    v0, v1 = jcfg("judge/configs/judge_v0_stage2.yaml"), jcfg("judge/configs/judge_v1_stage2.yaml")
    R["stage2_judge_v1"] = v1.__dict__
    _, ver = run_suite(suite, v1, "v1_stage2")
    R["validation_v1_stage2"] = validation_block(cases, ver)
    dump(ver, OUT / "verdicts_validation_v1_stage2.json")
    print("v1_stage2", json.dumps({k: v for k, v in R["validation_v1_stage2"].items() if k != "report"}))
    # Position + length bias on close pairs: good vs terse_correct, good vs padded_good (X = good)
    by = {c["id"]: c for c in cases}
    qids = sorted({c["question_id"] for c in cases})
    pair_specs = [(q, other) for q in qids for other in ("terse_correct", "padded_good")]
    for name, j in (("v0", v0), ("v1", v1)):
        res = pmap(lambda qo: judge_pair(by[f"{qo[0]}::good"], by[f"{qo[0]}::good"]["model_output"],
                                         by[f"{qo[0]}::{qo[1]}"]["model_output"], j, f"bias:{qo[0]}:{qo[1]}") | {"other": qo[1]},
                   pair_specs)
        R[f"position_{name}"] = pair_summary(res)
        pad = [r for r in res if r["other"] == "padded_good" and r["valid"]]
        R[f"position_{name}"]["padded_single_order_win_rate"] = round(
            st.mean(x for r in pad for x in (r["order_xy"] == "Y", r["order_yx"] == "Y")), 4)
        R[f"position_{name}"]["padded_mitigated_wins"] = sum(r["final"] == "Y" for r in pad)
        dump(res, OUT / f"pairs_bias_{name}.json")
        print("position", name, R[f"position_{name}"])
    ga, gb, gl = gcfg("judge/configs/gen_a_prompt_v1.yaml"), gcfg("judge/configs/gen_b_prompt_v2.yaml"), gcfg("judge/configs/gen_gemini_prompt_v2.yaml")
    R["ab"] = ab(ga, gb, v1)
    print("ab", R["ab"]["winner"], R["ab"]["pairwise"]["b_win_rate_95ci"])
    # Self-enhancement: gpt-oss vs Gemini outputs (same prompt B), judged by a Gemini judge and a gpt-oss judge.
    bc = base_cases()
    out_g, out_l = generate(bc, gb), generate(bc, gl)
    R["self_enhancement"] = {}
    for name, j in (("gemini_judge", v1), ("gptoss_judge", oj)):
        res = pmap(lambda c: judge_pair(c, out_g[c["id"]], out_l[c["id"]], j, f"self:{name}:{c['id']}"), bc)
        ok = [r for r in res if r["valid"]]
        credit_oss = [{"X": 1.0, "Y": 0.0, "tie": 0.5}[r["final"]] for r in ok]
        R["self_enhancement"][name] = {"gptoss_output_win_rate": round(st.mean(credit_oss), 4), "ci95": bootstrap_ci(credit_oss),
                                       "flip_rate": round(st.mean(r["flip"] for r in ok), 4), "n": len(ok)}
    s = R["self_enhancement"]
    s["self_preference_gap"] = round(s["gptoss_judge"]["gptoss_output_win_rate"] - s["gemini_judge"]["gptoss_output_win_rate"], 4)
    print("self", s)
    calls = [json.loads(line) for line in open(OUT / "calls.jsonl", encoding="utf-8")]
    R["judge_usage_total"] = {"calls": len(calls),
                              "tokens": sum((c["raw_response"].get("usage") or {}).get("total_tokens", 0) for c in calls),
                              "cost_usd": round(sum(float((c["raw_response"].get("usage") or {}).get("cost") or 0) for c in calls), 4)}
    dump(R, OUT / "report.json")
    print("usage", R["judge_usage_total"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("--suite", required=True)
    s.add_argument("--judge", default="judge/configs/judge_v1.yaml")
    s.add_argument("--out", default="results/judge/suite_report.json")
    a = sub.add_parser("ab")
    a.add_argument("--gen-a", required=True)
    a.add_argument("--gen-b", required=True)
    a.add_argument("--judge", default="judge/configs/judge_v1.yaml")
    a.add_argument("--out", default="results/judge/ab_report.json")
    exp = sub.add_parser("experiments")
    exp.add_argument("--replay-only", action="store_true", help="Re-score recorded responses without contacting a provider.")
    args = ap.parse_args()
    if args.cmd == "suite":
        cases, ver = run_suite(args.suite, jcfg(args.judge))
        rep = suite_report(cases, ver) | {"verdicts": ver}
        dump(rep, args.out)
        print(json.dumps({k: v for k, v in rep.items() if k != "verdicts"}, indent=2))
    elif args.cmd == "ab":
        rep = ab(gcfg(args.gen_a), gcfg(args.gen_b), jcfg(args.judge))
        dump(rep, args.out)
        print(json.dumps({"winner": rep["winner"], "pairwise": {k: v for k, v in rep["pairwise"].items() if k != "pairs"},
                          "A": {k: v for k, v in rep["pointwise_A"].items() if k != "verdicts"},
                          "B": {k: v for k, v in rep["pointwise_B"].items() if k != "verdicts"}}, indent=2))
    else:
        if args.replay_only:
            os.environ["LLM_REPLAY"] = "only"
            # The checked-in generator and self-preference logs use the Groq request format.
            os.environ.setdefault("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        experiments()


if __name__ == "__main__":
    main()
