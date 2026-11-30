"""Three-layer evaluation: retrieval (IR metrics), answers (LLM judge + EM/F1), latency. Writes results/rag_eval.{json,md}.

python -m rag.evaluate                 # full run (needs LLM key)
python -m rag.evaluate --retrieval-only
python -m rag.evaluate --sweep         # chunk-size/overlap sweep, retrieval metrics only
"""
import argparse
import json
import os
import re
import statistics as st
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from common import metrics as M  # noqa: E402
from common.jsonfix import parse_json_object  # noqa: E402
from common.llm import chat  # noqa: E402
from rag import core  # noqa: E402

JUDGE_MODEL = os.getenv("RAG_JUDGE_MODEL", "qwen/qwen3.8-27b")
OUT = Path("results")


def norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def load_questions(path="eval/rag_questions.jsonl"):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def relevant_sets(tbl, questions):
    """A chunk is relevant to a question iff it contains one of the question's evidence spans
    (compared alphanumerics-only, so PDF hyphenation / markdown emphasis do not matter)."""
    rows = tbl.search().select(["id", "text"]).limit(tbl.count_rows()).to_list()
    normed = [(r["id"], norm(r["text"])) for r in rows]
    return {q["id"]: {cid for cid, t in normed if any(norm(e) in t for e in q["evidence"])} for q in questions}


def retrieval_metrics(questions, rel, s, tbl, k, use_filter=False, mode="hybrid"):
    per = []
    for q in questions:
        if not q["answerable"]:
            continue
        where = core.build_filter(q.get("doc_type")) if use_filter else None
        ranked = [h["id"] for h in core.retrieve(q["question"], k, where, s, tbl, mode=mode)]
        R = rel[q["id"]]
        per.append({"id": q["id"], "n_relevant": len(R), "ranked": ranked,
                    "hit": M.hit_at_k(ranked, R, k), "recall": M.recall_at_k(ranked, R, k),
                    "rr": M.reciprocal_rank(ranked, R, k), "ndcg": M.ndcg_at_k(ranked, R, k),
                    "precision": M.precision_at_k(ranked, R, k), "ctx_precision": M.context_precision(ranked, R, k)})
    agg = {m: round(st.mean(p[m] for p in per), 4) for m in ("hit", "recall", "rr", "ndcg", "precision", "ctx_precision")}
    return agg, per


JUDGE_SYS = """You grade a RAG answer. Use ONLY the given context; ignore your own knowledge.
1) Split the ANSWER into atomic factual claims (ignore citation markers like [1]).
   For each claim decide if the CONTEXT explicitly supports it.
2) Rate ANSWER RELEVANCE to the QUESTION from 1 to 5:
   5 = directly and fully answers it; 3 = partially answers or adds much irrelevant text; 1 = does not address it.
Return ONLY JSON: {"claims":[{"claim":"...","supported":true}], "relevance": <1-5>, "relevance_reason":"..."}"""


def judge_answer(q, res, s, tbl):
    hits = core.retrieve(q["question"], res["k"], res["filter"], s, tbl)
    ctx = "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
    out = chat(JUDGE_MODEL, [{"role": "system", "content": JUDGE_SYS},
                             {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q['question']}\n\nANSWER: {res['answer']}"}],
               max_tokens=1200, log_path=OUT / "rag_judge_log.jsonl", tag=q["id"])  # Groq counts this cap against 8K tokens/min
    obj, how = parse_json_object(out["text"])
    claims = (obj or {}).get("claims") or []
    sup = [bool(c.get("supported")) for c in claims if isinstance(c, dict)]
    rel = (obj or {}).get("relevance")
    return {"faithfulness": (sum(sup) / len(sup)) if sup else None, "n_claims": len(sup),
            "relevance": (float(rel) - 1) / 4 if isinstance(rel, (int, float)) else None,
            "relevance_raw": rel, "parse": how, "judge_cost_usd": out["cost_usd"],
            "judge_tokens": out["prompt_tokens"] + out["completion_tokens"]}


def latency(questions, s, tbl, k, repeats, mode):
    core.retrieve("warm up", k, None, s, tbl, mode=mode)
    xs = []
    for _ in range(repeats):
        for q in questions:
            t0 = time.perf_counter()
            core.retrieve(q["question"], k, None, s, tbl, mode=mode)
            xs.append((time.perf_counter() - t0) * 1000)
    return {"n": len(xs), "p50_ms": round(M.percentile(xs, 50), 2), "p95_ms": round(M.percentile(xs, 95), 2),
            "mean_ms": round(st.mean(xs), 2)}


def sweep(questions, k):
    configs = [(100, 20), (200, 0), (200, 40), (250, 50), (400, 80)]
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for size, ov in configs:
            s = replace(core.Settings(), db_path=d, table=f"c{size}_{ov}", chunk_tokens=size, chunk_overlap=ov)
            st_ = core.ingest_path("corpus", s)
            tbl = core.open_table(s)
            R = relevant_sets(tbl, questions)
            for mode in ("hybrid", "dense"):
                agg, _ = retrieval_metrics(questions, R, s, tbl, k, mode=mode)
                rows.append({"chunk_tokens": size, "overlap": ov, "mode": mode, "vectors": st_["total_vectors"], **agg})
            print(rows[-1])
    (OUT / "rag_chunk_sweep.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--latency-repeats", type=int, default=20)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    s = core.Settings()
    qs = load_questions()
    if a.sweep:
        sweep(qs, a.k)
        return
    ing = core.ingest_path("corpus", s)
    tbl = core.open_table(s)
    rel = relevant_sets(tbl, qs)
    missing = [q["id"] for q in qs if q["answerable"] and not rel[q["id"]]]
    if missing:
        raise SystemExit(f"evidence span not found in any chunk for {missing}; fix eval/rag_questions.jsonl")
    report = {"config": {"k": a.k, "embed_model": s.embed_model, "dim": 384, "chunk_tokens": s.chunk_tokens,
                         "chunk_overlap": s.chunk_overlap, "min_score": s.min_score, "gen_model": s.gen_model,
                         "judge_model": JUDGE_MODEL, "store": "LanceDB (embedded, local disk)"},
              "corpus": {"files": ing["files"], "vectors": ing["total_vectors"]},
              "questions": {"total": len(qs), "answerable": sum(q["answerable"] for q in qs)}}
    rows_all = tbl.search().select(["text", "id", "source", "doc_type", "doc_hash"]).limit(tbl.count_rows()).to_list()
    meta_bytes = st.mean(sum(len(str(r[f]).encode()) for f in ("text", "id", "source", "doc_type", "doc_hash")) + 8 for r in rows_all)
    disk = sum(p.stat().st_size for p in Path(s.db_path).rglob("*") if p.is_file())
    report["storage"] = {"bytes_per_vector": round(384 * 4 + meta_bytes), "vector_bytes": 384 * 4,
                         "mean_text_and_metadata_bytes": round(meta_bytes),
                         "lancedb_dir_bytes": disk, "note": "dir size includes version manifests of a tiny table"}
    agg, per = retrieval_metrics(qs, rel, s, tbl, a.k)
    report["retrieval"] = {
        "hybrid": agg,
        "dense_only": retrieval_metrics(qs, rel, s, tbl, a.k, mode="dense")[0],
        "hybrid_with_doc_type_filter": retrieval_metrics(qs, rel, s, tbl, a.k, use_filter=True)[0],
        "hit_at": {m: {kk: retrieval_metrics(qs, rel, s, tbl, kk, mode=m)[0]["hit"] for kk in (1, 3, 5, 10)}
                   for m in ("hybrid", "dense")},
        "per_question": per}
    top1 = {q["id"]: core.retrieve(q["question"], 1, None, s, tbl, mode="dense")[0]["score"] for q in qs}
    report["top1_dense_score"] = {"answerable": sorted(top1[q["id"]] for q in qs if q["answerable"]),
                                  "unanswerable": sorted(top1[q["id"]] for q in qs if not q["answerable"])}
    report["latency_retrieval"] = {m: latency(qs, s, tbl, a.k, a.latency_repeats, m) for m in ("hybrid", "dense")}
    if not a.retrieval_only:
        with ThreadPoolExecutor(2) as ex:  # 2 parallel answers fit Groq's free 8K tokens/min
            answers = list(ex.map(lambda q: core.answer(q["question"], k=a.k, s=s, tbl=tbl), qs))
        to_judge = [(q, r) for q, r in zip(qs, answers) if not r["abstained"]]
        with ThreadPoolExecutor(4) as ex:
            verdicts = dict(zip([q["id"] for q, _ in to_judge], ex.map(lambda qr: judge_answer(*qr, s, tbl), to_judge)))
        rows = []
        for q, r in zip(qs, answers):
            v = verdicts.get(q["id"], {})
            clean = re.sub(r"\s*\[\d+\]", "", r["answer"])
            rows.append({"id": q["id"], "answerable": q["answerable"], "abstained": r["abstained"],
                         "answer": r["answer"], "gold": q["gold"], "citations": [c["id"] for c in r["citations"]],
                         "em": M.exact_match(clean, q["gold"]) if q["answerable"] else None,
                         "f1": M.token_f1(clean, q["gold"]) if q["answerable"] else None,
                         "total_ms": r["total_ms"], "gen_tokens": r["prompt_tokens"] + r["completion_tokens"],
                         "gen_cost_usd": r["cost_usd"], **v})
        ans = [x for x in rows if x["answerable"]]
        judged = [x for x in rows if x.get("faithfulness") is not None]
        rel_j = [x for x in rows if x.get("relevance") is not None and x["answerable"]]
        e2e = [x["total_ms"] for x in rows if not x["abstained"]]
        report["answers"] = {
            "faithfulness_mean": round(st.mean(x["faithfulness"] for x in judged), 4),
            "fully_faithful_rate": round(st.mean(x["faithfulness"] == 1.0 for x in judged), 4),
            "answer_relevance_mean_0to1": round(st.mean(x["relevance"] for x in rel_j), 4),
            "answer_relevance_mean_1to5": round(st.mean(x["relevance_raw"] for x in rel_j), 3),
            "n_judged": len(judged),
            "em": round(st.mean(x["em"] for x in ans), 4), "f1": round(st.mean(x["f1"] for x in ans), 4),
            "unanswerable_correctly_abstained": f"{sum(x['abstained'] for x in rows if not x['answerable'])}/{sum(not x['answerable'] for x in rows)}",
            "answerable_wrongly_abstained": f"{sum(x['abstained'] for x in ans)}/{len(ans)}",
            "judge_parse": {h: sum(x.get('parse') == h for x in judged) for h in {x.get('parse') for x in judged}},
            "e2e_p50_ms": round(M.percentile(e2e, 50), 1), "e2e_p95_ms": round(M.percentile(e2e, 95), 1),
            "gen_cost_usd_total": round(sum(x["gen_cost_usd"] for x in rows), 6),
            "judge_cost_usd_total": round(sum(x.get("judge_cost_usd", 0) for x in rows), 6),
            "per_question": rows,
        }
    (OUT / "rag_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({kk: v for kk, v in report.items() if kk not in ("retrieval",)} | {"retrieval": {kk: v for kk, v in report["retrieval"].items() if kk != "per_question"}},
                     indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
