"""Negative control for the RAG faithfulness judge: if it scores real answers ~1.0, it must score deliberately corrupted
copies of the same answers clearly lower, otherwise the 1.0 means nothing.  python -m rag.judge_check"""
import json
import re
import statistics as st

from dotenv import load_dotenv

load_dotenv()

from rag import core  # noqa: E402
from rag.evaluate import OUT, judge_answer, load_questions  # noqa: E402

FAKE = " It was first demonstrated by Google DeepMind in 2015 on 40,000 documents [1]."


def corrupt(answer: str) -> str:
    """Change every number (so the claim contradicts the context) and add one fabricated, cited sentence."""
    changed = re.sub(r"\d+(?:\.\d+)?", lambda m: str(round(float(m.group()) * 3 + 7, 1)).removesuffix(".0"), answer)
    return changed.rstrip() + FAKE


def main():
    report = json.loads((OUT / "rag_eval.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in load_questions()}
    s = core.Settings()
    tbl = core.open_table(s)
    rows = []
    for x in report["answers"]["per_question"]:
        if x.get("faithfulness") is None:
            continue
        res = {"answer": corrupt(x["answer"]), "k": report["config"]["k"], "filter": None}
        v = judge_answer(qs[x["id"]], res, s, tbl)
        rows.append({"id": x["id"], "original": x["faithfulness"], "corrupted": v["faithfulness"],
                     "corrupted_answer": res["answer"]})
        print(rows[-1]["id"], rows[-1]["original"], rows[-1]["corrupted"], flush=True)
    ok = [r for r in rows if r["corrupted"] is not None]
    out = {"n": len(ok), "original_mean": round(st.mean(r["original"] for r in ok), 4),
           "corrupted_mean": round(st.mean(r["corrupted"] for r in ok), 4),
           "corrupted_still_fully_faithful": sum(r["corrupted"] == 1.0 for r in ok), "rows": rows}
    (OUT / "rag_judge_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
