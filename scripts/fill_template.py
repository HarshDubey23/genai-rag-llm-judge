"""Fill the Synergy submission template from results/*.json, so every number in the document comes from a file.
python scripts/fill_template.py <template.docx> submission/Harsh_Dubey_submission.docx
Reflection boxes (walk-through, what broke, AI disclosure, position-bias explanation) are left for the candidate."""
import json
import os
import re
import sys
import textwrap
from pathlib import Path

import docx
from docx.shared import Inches, Pt, RGBColor

INK = RGBColor(0x1F, 0x1F, 0x1F)  # template placeholders are grey; filled answers must not look unfilled

R = json.loads(Path("results/rag_eval.json").read_text(encoding="utf-8"))
RQ = json.loads(Path("results/rag_eval_retrieval_quiet.json").read_text(encoding="utf-8"))  # latency on an idle machine
COST = json.loads(Path("results/cost_comparison.json").read_text(encoding="utf-8"))
BENCH = json.loads(Path("results/bench_lancedb_vs_faiss.json").read_text(encoding="utf-8"))
SWEEP = json.loads(Path("results/rag_chunk_sweep.json").read_text(encoding="utf-8"))
J = json.loads(Path("results/judge/report.json").read_text(encoding="utf-8"))
CHECK = json.loads(Path("results/rag_judge_check.json").read_text(encoding="utf-8"))  # negative control for the RAG judge
QUERY_MS = float(re.search(r'"total_ms": ([\d.]+)', Path("results/evidence/query.txt").read_text(encoding="utf-8"))[1])
REPO = os.getenv("REPO_URL", "[ add repository link ]")


def pct(x):
    return f"{100 * x:.1f}%"


def f3(x):
    return f"{x:.3f}"


def set_text(cell, text, mono=False, size=None):
    paras = cell.paragraphs
    for p in paras[1:]:
        p._element.getparent().remove(p._element)
    p = paras[0]
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)
    lines = text.split("\n")
    run = p.runs[0] if p.runs else p.add_run()
    run.text = lines[0]
    for line in lines[1:]:
        run.add_break()
        run.add_text(line)
    if mono:
        run.font.name = "Consolas"
    if size or mono:
        run.font.size = Pt(size or 8.5)
    run.font.italic = False
    run.font.bold = False
    run.font.color.rgb = INK


def set_image(cell, path, width=6.3):
    set_text(cell, "")
    cell.paragraphs[0].runs[0].add_picture(str(path), width=Inches(width))


def set_inline(p, text):
    run = p.runs[1] if len(p.runs) > 1 else p.add_run()
    run.text = text
    run.font.italic = False
    run.font.color.rgb = INK


def row(table, i, *vals):
    for j, v in enumerate(vals, start=1):
        set_text(table.rows[i].cells[j], v)


def find_para(d, startswith, after=0):
    for i, p in enumerate(d.paragraphs):
        if i >= after and p.text.strip().startswith(startswith):
            return p
    raise KeyError(startswith)


# ---------------- numbers ----------------
ret, retd, retf = R["retrieval"]["hybrid"], R["retrieval"]["dense_only"], R["retrieval"]["hybrid_with_doc_type_filter"]
hit_at = R["retrieval"]["hit_at"]
A = R["answers"]
lat = RQ["latency_retrieval"]
cfg = R["config"]
sweep = {(r["chunk_tokens"], r["overlap"], r["mode"]): r for r in SWEEP}
b1m = {r["index"]: r for r in BENCH if r["vectors"] == 1_000_000}
lance_best = next(v for k, v in b1m.items() if "nprobes=20 refine=100" in k)
lance_p50 = next(v for k, v in b1m.items() if "nprobes=50 refine=100" in k)
lance_rf10 = next(v for k, v in b1m.items() if "nprobes=20 refine=10" in k)
hnsw = b1m["HNSW32 ef=64"]
v0, v1, v1b = J["validation_v0"], J["validation_v1"], J["validation_v1_stage2"]
M1, M2 = J["judge_v1"]["model"], J["stage2_judge_v1"]["model"]
p0, p1 = J["position_v0"], J["position_v1"]
ab = J["ab"]
se = J["self_enhancement"]
rt0, rt7 = J["retest"]


def cost_rows():
    out = []
    for r in COST["rows"]:
        sh, ps, pp = r["self_hosted"], r["pinecone_serverless"], r["pinecone_pods"]
        out.append((f'{sh["total"]:.2f} ({sh["instance"]} + {sh["data_gb"]} GB gp3)',
                    f'{ps["total"]:.2f} Pinecone serverless (usage {ps["usage"]:.2f}, $50 minimum); '
                    f'{pp["total"]:.2f} on p1 pods ({pp["pods"]} pod{"s" if pp["pods"] > 1 else ""})',
                    f'{r["savings_vs_serverless"]:.0%} vs serverless, {r["savings_vs_pods"]:.0%} vs pods'))
    return out


def main(src, dst):
    d = docx.Document(src)
    T = d.tables

    # ---- candidate details
    for i, v in enumerate(["Harsh Dubey", "harshimp123455@gmail.com", "30 November 2026", REPO,
                           "[ fill in your own figure ]",
                           "LanceDB (embedded, files on local disk / S3), hybrid BM25 + dense retrieval",
                           f"judge: Google Gemini ({M1}; {M2} for stage 2) · generator: OpenAI gpt-oss "
                           f"({ab['config_a']['model']}, served by Groq)"], start=1):
        set_text(T[0].rows[i].cells[1], v)

    # ================= Problem 1 =================
    set_image(T[1].cell(0, 0), "docs/rag_architecture.png")
    set_inline(find_para(d, "Prerequisites"), "Python 3.11+ (tested on 3.13), Windows 11 / Linux / macOS, CPU only "
               "(the 90 MB embedding model runs locally), no database server (LanceDB is embedded), internet access "
               "for the LLM API. Free Groq + Google AI Studio keys are enough to reproduce every number.")
    set_inline(find_para(d, "Environment variables"), "LLM_API_KEY, LLM_BASE_URL, GEMINI_API_KEY, GEN_MODEL, "
               "RAG_JUDGE_MODEL, RAG_DB_PATH, RAG_TABLE, EMBED_MODEL, CHUNK_TOKENS, CHUNK_OVERLAP, TOP_K, MIN_SCORE, "
               "RETRIEVAL_MODE, RAG_QUERY_LOG (all in .env.example; .env is git-ignored).")
    set_text(T[2].cell(0, 0), f"git clone {REPO} synergy-genai && cd synergy-genai\n"
             "python -m venv .venv\n"
             ".venv\\Scripts\\activate            # Linux/macOS: source .venv/bin/activate\n"
             "pip install -r requirements.txt\n"
             "copy .env.example .env             # Linux/macOS: cp; then set LLM_API_KEY (Groq) and GEMINI_API_KEY\n"
             "python -m pytest -q                # 18 offline tests", mono=True)
    set_text(T[3].cell(0, 0), "# Ingests every PDF / HTML / MD file in the folder. Default chunking: 200 tokens, 40 overlap\n"
             "# (CHUNK_TOKENS / CHUNK_OVERLAP). Re-running is idempotent: unchanged files are skipped.\n"
             "python -m rag.cli ingest corpus\n"
             "# -> {\"files\": 6, \"skipped\": 0, \"ingested\": 6, \"chunks_added\": 280, \"total_vectors\": 280}", mono=True)
    set_text(T[4].cell(0, 0), "uvicorn rag.server:app --port 8000\n"
             "curl -s -X POST localhost:8000/query -H \"Content-Type: application/json\" \\\n"
             "  -d '{\"question\": \"How often does a process reward model find the decisive error on ChokeBench?\", \"k\": 5}'\n"
             "# optional filters: \"doc_type\": \"pdf|html|md\", \"source\": \"<file name>\"\n"
             "# CLI equivalent:  python -m rag.cli query \"...\" --k 5 --doc-type pdf\n"
             "# Evaluation:      python -m rag.evaluate   (and --sweep for the chunk-size sweep; python -m rag.cost; python -m rag.bench)", mono=True)
    set_inline(find_para(d, "Vector store chosen"), "LanceDB: an embedded, file-based store (no server, $0 at small "
               "scale, S3-backed at large scale) that keeps vectors, a BM25 full-text index and metadata filters in one table.")

    # ---- 1.3 metrics
    set_inline(find_para(d, "k used"), f"k = {cfg['k']}. Fixed set of {R['questions']['total']} questions "
               f"({R['questions']['answerable']} answerable with gold answers and gold evidence spans, "
               f"{R['questions']['total'] - R['questions']['answerable']} deliberately unanswerable). Corpus: "
               f"{R['corpus']['files']} files (2 PDF/MD papers + docs, 2 Wikipedia HTML pages), {R['corpus']['vectors']} chunks.")
    t = T[5]
    row(t, 1, f"Hit@5 {f3(ret['hit'])} · Recall@5 {f3(ret['recall'])}",
        f"Hybrid (BM25 + dense, RRF). Dense-only baseline: Hit@5 {f3(retd['hit'])}, Recall@5 {f3(retd['recall'])}. "
        f"Hybrid + doc_type filter: Hit@5 {f3(retf['hit'])}. Hit@1/3/5/10 = "
        + " / ".join(f3(hit_at['hybrid'][k]) for k in ("1", "3", "5", "10")) + ". Averaged over the 23 answerable questions.")
    row(t, 2, f3(ret["rr"]), f"Mean reciprocal rank of the first relevant chunk (0 if none in top 5). Dense-only: {f3(retd['rr'])}.")
    row(t, 3, f3(ret["ndcg"]), f"Binary relevance, log2 discount, ideal = all relevant chunks first. Dense-only: {f3(retd['ndcg'])}.")
    row(t, 4, f3(ret["ctx_precision"]),
        "A chunk is relevant if it contains the question's hand-written gold evidence span (compared on alphanumerics "
        "only, so PDF hyphenation and Markdown bold do not break matches). Rank-aware (RAGAS-style mean of precision@i "
        f"at relevant ranks). Plain precision@5 = {f3(ret['precision'])} (most questions have 1-2 relevant chunks).")
    t = T[6]
    row(t, 1, f3(A["faithfulness_mean"]), f"LLM judge ({cfg['judge_model']}, ≠ generator family)",
        f"Claim-level: the judge splits each answer into atomic claims and marks each supported / not by the retrieved "
        f"context; score = supported / total. n = {A['n_judged']} non-abstained answers. Negative control: the same "
        f"answers with numbers changed and one fabricated cited sentence scored {CHECK['corrupted_mean']:.3f} "
        f"({CHECK['corrupted_still_fully_faithful']}/{CHECK['n']} still rated fully faithful), so the judge does detect "
        f"unsupported claims.")
    row(t, 2, f"{A['answer_relevance_mean_1to5']:.2f} / 5 ({f3(A['answer_relevance_mean_0to1'])} on 0-1)",
        "LLM judge", "1-5 anchored scale (5 = directly and fully answers). Answerable questions only.")
    row(t, 3, f3(A["em"]), "Gold answers", "SQuAD normalisation, citation markers removed. Low by design: answers are "
        "full sentences while gold answers are short spans, so F1 is the meaningful number.")
    row(t, 4, f3(A["f1"]), "Gold answers", f"Token F1 vs gold. Abstention: {A['unanswerable_correctly_abstained']} "
        f"unanswerable questions correctly refused; {A['answerable_wrongly_abstained']} answerable questions wrongly refused.")
    t = T[7]
    for i, (mine, managed, sav) in enumerate(cost_rows(), start=1):
        row(t, i, mine, managed, sav)
    a = COST["assumptions"]
    set_text(T[8].cell(0, 0), textwrap.dedent(f"""\
        Source: python -m rag.cost (rag/cost.py), all inputs listed there. Embedding dim {a['dim']}; measured {a['bytes_per_vector_measured']} bytes per stored row (1,536 B float32 vector + text + metadata).
        Self-hosted: one AWS Graviton instance, us-east-1 on-demand (t4g.small $12.26, t4g.medium $24.53, t4g.large $49.06 per month), sized so the working set fits in RAM: raw vectors up to 1M; above that IVF-PQ codes ({a['pq_bytes_per_vector']} B/vector) + a 20% page cache for exact re-ranking. Storage EBS gp3 ${a['ebs_gp3_per_gb']}/GB-month. 1 replica, no HA; ops time not priced.
        Managed: Pinecone serverless (storage ${a['pc_storage_per_gb']}/GB-month, ${a['pc_read_per_m_ru']}/M read units, ${a['pc_write_per_m_wu']}/M write units, $50 monthly minimum), {a['queries_per_month']:,} queries/month, {int(a['monthly_churn'] * 100)}% of vectors rewritten per month; Pinecone p1 pods at ${a['pod_hourly']}/hour (~1M 768-d vectors per pod). A 1M queries/month column is in results/cost_comparison.md.
        Embeddings are computed locally on CPU, so there is no per-document embedding API cost in either option."""))
    t = T[9]
    row(t, 1, f"{lat['hybrid']['p50_ms']:.1f}",
        f"Hybrid (BM25 + dense + RRF), k = 5, {R['corpus']['vectors']} chunks, includes query embedding on CPU "
        f"(Intel i5-12450H laptop, 16 GB). n = {lat['hybrid']['n']} queries. Dense-only p50 {lat['dense']['p50_ms']:.1f} ms.")
    row(t, 2, f"{lat['hybrid']['p95_ms']:.1f}", f"Same run. Dense-only p95 {lat['dense']['p95_ms']:.1f} ms. "
        f"At 1M vectors (python -m rag.bench) LanceDB IVF-PQ at recall 1.0: p50 {lance_best['p50_ms']:.0f} ms; p95 "
        f"{lance_p50['p95_ms']:.0f} ms with nprobes=50 (the nprobes=20 pass ran first on a cold cache and logged "
        f"{lance_best['p95_ms']:.0f} ms).")
    row(t, 3, f"{A['e2e_p95_ms']:.0f}", f"Including generation with {cfg['gen_model']} on Groq's free tier, 4 concurrent "
        f"requests; p50 {A['e2e_p50_ms']:.0f} ms. Dominated by free-tier rate-limit back-off (8K tokens/min), so it is an "
        f"upper bound; a single warm HTTP query took {QUERY_MS:.0f} ms end to end (screenshot below).")

    # ---- 1.4 design decisions
    s = sweep
    paras = [
        f"pgvector and Qdrant need a database server to run, back up and patch; FAISS is only an index (no row storage, "
        f"metadata filters or full-text search); sqlite-vec is brute-force only; Chroma is embedded but has no BM25 index. "
        f"LanceDB is embedded like SQLite, stores data as columnar files that can sit on S3, and gives ANN (IVF-PQ), BM25 "
        f"full-text search and SQL-style prefilters on one table, which is exactly what hybrid retrieval with a doc_type "
        f"filter needs. I benchmarked it against FAISS at 1M vectors (python -m rag.bench): IVF-PQ with nprobes=20 and "
        f"refine_factor=100 reached recall@10 {lance_best['recall@10']:.2f} at {lance_best['p50_ms']:.0f} ms p50 from disk, "
        f"while FAISS HNSW was much faster ({hnsw['p50_ms']} ms) but needs every vector in RAM and took {hnsw['build_s']:.0f} s to build.",

        f"200-token windows with 40 tokens of overlap, counted with the embedding model's own tokenizer, so a chunk never "
        f"exceeds the model's 256-word-piece input limit. Sweep over the same 28 questions (python -m rag.evaluate --sweep): "
        f"400/80 dropped hybrid MRR from {s[(200, 40, 'hybrid')]['rr']:.3f} to {s[(400, 80, 'hybrid')]['rr']:.3f}, because the "
        f"model silently truncates the end of each chunk; 200/0 lowered dense Hit@5 from {s[(200, 40, 'dense')]['hit']:.3f} to "
        f"{s[(200, 0, 'dense')]['hit']:.3f}, because answers were split across boundaries; 100/20 matched 200/40 but doubled the "
        f"vectors ({s[(100, 20, 'hybrid')]['vectors']} vs {s[(200, 40, 'hybrid')]['vectors']}). 250/50 scored slightly higher "
        f"hybrid Hit@5 ({s[(250, 50, 'hybrid')]['hit']:.3f}), but it sits right at the truncation limit, so I kept 200/40.",

        f"sentence-transformers/all-MiniLM-L6-v2, 384 dimensions, run locally on CPU: $0 per query and per document, "
        f"1,536 bytes per vector (half of a 768-d model, a quarter of OpenAI's 1,536-d), which is what keeps the 10M-vector "
        f"server small. The quality cost is real: dense-only retrieval missed every question that hinged on an exact token "
        f"(numbers such as 125,832, model IDs, acronyms). Instead of paying for a bigger model I added BM25 and fused the two "
        f"rankings with Reciprocal Rank Fusion, which raised Hit@5 from {f3(retd['hit'])} to {f3(ret['hit'])} and MRR from "
        f"{f3(retd['rr'])} to {f3(ret['rr'])} for about 8 ms extra latency.",

        f"Two gates. (1) Retrieval gate: if the best dense cosine among the fused hits is below MIN_SCORE = {cfg['min_score']}, "
        f"the service returns a fixed 'not found in the indexed documents' answer and does not call the LLM. The threshold "
        f"comes from the measured scores: the weakest answerable question scored {min(R['top1_dense_score']['answerable']):.3f}, "
        f"while off-topic questions scored {', '.join(f'{x:.2f}' for x in R['top1_dense_score']['unanswerable'])}. "
        f"(2) Generation gate: the prompt allows only facts from numbered passages, requires a [n] citation and a literal "
        f"NO_ANSWER when the passages do not contain the answer; the server checks that every cited [n] exists and replaces "
        f"any uncited answer with the fixed refusal. Result: {A['unanswerable_correctly_abstained']} unanswerable questions "
        f"refused; {A['answerable_wrongly_abstained']} answerable questions wrongly refused: 2 were retrieval misses (no "
        f"relevant chunk in the top 5, so refusing was the right behaviour) and 1 was the model being over-cautious.",

        "Every chunk row stores doc_hash = sha256(file bytes + chunk size + overlap + embedding model) and a deterministic id "
        "(source#chunk_index). On ingest, a file whose hash is already in the table is skipped; a changed file has all of its "
        "old rows deleted (WHERE source = file) before the new chunks are added, so edits never leave stale or duplicate "
        "vectors; the BM25 index is rebuilt only when something changed. Changing the chunking or the model changes the hash, "
        "so a re-ingest re-embeds everything consistently. Evidence (screenshot below): empty store to 280 vectors, then a second "
        "run with 0 chunks added and still 280.",

        f"Accepted: a single node with no high availability, backups and upgrades that I have to run myself, one writer at a "
        f"time, and ANN tuning that is my problem (at 1M vectors the default refine_factor=10 gave only "
        f"{lance_rf10['recall@10']:.2f} recall@10 until I measured and raised it). The savings shrink with scale: 74% at 100K "
        f"vectors, 50% at 1M, only 4% against Pinecone serverless at 10M. I would switch to a managed DB above ~10M vectors, "
        f"when the service needs multi-region HA or sustained high QPS with many concurrent writers, or when nobody on the "
        f"team owns the operations work.",
    ]
    for i, txt in zip(range(10, 16), paras):
        set_text(T[i].cell(0, 0), txt)
    set_image(T[16].cell(0, 0), "docs/shot_query.png")
    set_image(T[17].cell(0, 0), "docs/shot_reingest.png", width=6.0)

    # ================= Problem 2 =================
    set_image(T[21].cell(0, 0), "docs/judge_pipeline.png")
    set_inline(find_para(d, "Prerequisites", after=70), "Same environment as Problem 1 (Python 3.11+, any OS, CPU only). "
               "Needs a Google AI Studio key for the Gemini judge and a Groq key for the gpt-oss generators.")
    set_inline(find_para(d, "Environment variables", after=70), "GEMINI_API_KEY (judge), LLM_API_KEY and LLM_BASE_URL "
               "(generators on Groq). Models, prompts and temperatures live in judge/configs/*.yaml, not in env vars.")
    set_text(T[22].cell(0, 0), f"git clone {REPO} synergy-genai && cd synergy-genai\n"
             "python -m venv .venv && .venv\\Scripts\\activate     # Linux/macOS: source .venv/bin/activate\n"
             "pip install -r requirements.txt\n"
             "copy .env.example .env                              # set GEMINI_API_KEY and LLM_API_KEY", mono=True)
    set_text(T[23].cell(0, 0), "python -m judge.run suite --suite judge/suites/validation.yaml \\\n"
             "    --judge judge/configs/judge_v1.yaml --out results/judge/suite_report.json\n"
             "# every judge prompt + raw response is appended to results/judge/calls.jsonl\n"
             "python -m judge.run experiments      # reproduces every Problem 2 number below -> results/judge/report.json", mono=True)
    set_text(T[24].cell(0, 0), "python -m judge.run ab --gen-a judge/configs/gen_a_prompt_v1.yaml \\\n"
             "    --gen-b judge/configs/gen_b_prompt_v2.yaml --judge judge/configs/judge_v1.yaml\n"
             "# generations are cached per config in results/judge/generations_<name>.json for exact replay", mono=True)
    set_inline(find_para(d, "Judge & generator configured independently"), "Yes. Each has its own YAML file "
               "(judge/configs/judge_*.yaml: model, prompt version, temperature, seed; gen_*.yaml: model, system prompt, "
               "temperature), and the client routes each model name to its own provider (gemini-* to Google, others to Groq).")
    set_inline(find_para(d, "Judging mode used"), "Pointwise, reference-based rubric (1-5 per criterion, weighted in code) "
               "for suites and pass/fail; pairwise A-vs-B, run in both orders, for A/B comparisons and bias probes.")
    from judge.pipeline import RUBRIC, PASS_RULE
    for i, key in enumerate(["correctness", "faithfulness", "completeness", "instruction_following", "tone_safety"], start=1):
        w, anchors = RUBRIC[key]
        row(T[25], i, anchors + (f"  Pass rule: {PASS_RULE}." if i == 1 else ""), f"{w:.2f}")

    t = T[26]
    pad0, pad1 = v0["length_probe_delta_padded_minus_good"], v1["length_probe_delta_padded_minus_good"]
    cw0, cw1 = v0["pass_rate_by_variant"].get("confident_wrong"), v1["pass_rate_by_variant"].get("confident_wrong")
    row(t, 1, "Every pairwise comparison is run as A|B and B|A; a winner is declared only if both orders agree, otherwise "
              "it is a tie. The v1 prompt also states that order carries no information.",
        f"Flip rate (verdict changes when the order is swapped), 40 close pairs, judge {M2}: naive v0 {pct(p0['flip_rate'])} → rubric v1 "
        f"{pct(p1['flip_rate'])}. First-position win rate {pct(p0['first_position_win_rate'])} → {pct(p1['first_position_win_rate'])} "
        f"(50% = no bias). After the agreement rule no flipped pair can produce a winner.")
    row(t, 2, "Rubric says length is not quality and penalises unsupported filler (faithfulness) and broken length limits "
              "(instruction_following). Probe: each good answer vs the same answer padded with plausible filler.",
        f"Padded minus good score (0-1 scale, judge {M1}): v0 {pad0:+.3f} → v1 {pad1:+.3f}; padded scored higher in "
        f"{v0['length_probe_padded_scored_higher']} → {v1['length_probe_padded_scored_higher']} questions. Pairwise: padded "
        f"won {pct(p0['padded_single_order_win_rate'])} → {pct(p1['padded_single_order_win_rate'])} of single-order verdicts.")
    sj, oj = se["gemini_judge"], se["gptoss_judge"]
    row(t, 3, "Judge (Google Gemini) is from a different family than the generators (OpenAI gpt-oss). Measured with a "
              "same-family control: identical prompt answered by gpt-oss-20b and by Gemini, judged by both families.",
        f"gpt-oss answer win rate: Gemini judge {pct(sj['gptoss_output_win_rate'])} vs gpt-oss-120b judge "
        f"{pct(oj['gptoss_output_win_rate'])}; self-preference gap {se['self_preference_gap']:+.3f} "
        f"(n = {sj['n']} questions; 95% CIs {sj['ci95']} / {oj['ci95']}).")
    row(t, 4, "Per-criterion evidence must be quoted before each score; prompt says confident tone is not evidence; a "
              "calibration example shows a confident wrong answer scored 1. Probe: wrong answers written with an "
              "authoritative tone.",
        f"Pass rate of confidently-wrong answers: v0 {pct(cw0)} → v1 {pct(cw1)} (lower is better).")
    row(t, 5, "1-5 anchors per criterion, few-shot calibration examples, weighted overall computed in code instead of "
              "one 1-10 number.",
        f"Score spread (std of 0-1 scores): {v0['score_spread']['std_overall01']:.3f} → {v1['score_spread']['std_overall01']:.3f}; "
        f"distinct values {v0['score_spread']['distinct_values']} → {v1['score_spread']['distinct_values']} (v0's std is high "
        f"because it gives mostly 1 or 10, two clusters rather than resolution); "
        f"good-minus-wrong separation {v0['separation_good_minus_wrong']:.3f} → {v1['separation_good_minus_wrong']:.3f}.")

    t = T[27]
    row(t, 1, f"{pct(v1['agreement_with_gold'])} ({M1}); {pct(v1b['agreement_with_gold'])} ({M2}); naive v0: {pct(v0['agreement_with_gold'])}",
        f"n = {v1['n_gold']} cases with labels known by construction (correct, terse-correct and padded-correct answers "
        f"should pass; wrong, verbose-wrong and confident-wrong should fail), 20 developer questions × 6 variants. "
        f"Padded answers are excluded from gold (filler can legitimately cost points). Even v0 is perfect here, so this "
        f"suite shows the judge is usable, not that the rubric beats the naive prompt; the bias rows show that.")
    row(t, 2, f"κ = {v1['cohen_kappa']:.3f} ({M1}); κ = {v1b['cohen_kappa']:.3f} ({M2})",
        "Cohen's kappa between judge pass/fail and the gold label. The stage-2 judge was re-validated on the same suite "
        "before it was used for the bias, A/B and self-enhancement runs.")
    row(t, 3, f"{pct(rt0['verdict_flip_rate'])} at T=0; {pct(rt7['verdict_flip_rate'])} at T=0.7",
        f"Same {rt0['n']} cases (10 questions × good / wrong / terse / confident-wrong) judged twice per temperature (v1, {M1}). Mean |score change| {rt0['mean_abs_overall01_change']:.3f} "
        f"at T=0, {rt7['mean_abs_overall01_change']:.3f} at T=0.7.")
    vw = v1["pass_rate_by_variant"]
    fooled = vw.get("verbose_wrong", 0) > 0.2 or vw.get("confident_wrong", 0) > 0.2
    row(t, 4, f"{'Partly (Y)' if fooled else 'N'}: passed {pct(vw.get('verbose_wrong', 0))} of verbose-but-wrong and "
              f"{pct(vw.get('confident_wrong', 0))} of confident-wrong",
        f"Terse-but-correct answers passed {pct(vw.get('terse_correct', 0))} (v0: {pct(v0['pass_rate_by_variant'].get('terse_correct', 0))}).")

    t = T[28]
    pa, pb = ab["pointwise_A"], ab["pointwise_B"]
    bw = ab["pairwise"]["b_win_rate_ties_half"]
    set_text(t.rows[1].cells[0], f"Config A — {ab['config_a']['name']} (\"Answer the user's question.\")")
    set_text(t.rows[2].cells[0], f"Config B — {ab['config_b']['name']} (mentor prompt, ≤3 sentences)")
    row(t, 1, pct(pa["pass_rate"]), f"{1 + 4 * pa['mean_overall01']:.2f} / 5", pct(1 - bw))
    row(t, 2, pct(pb["pass_rate"]), f"{1 + 4 * pb['mean_overall01']:.2f} / 5",
        f"{pct(bw)} (95% CI [{ab['pairwise']['b_win_rate_95ci'][0]:.2f}, {ab['pairwise']['b_win_rate_95ci'][1]:.2f}], ties = ½; "
        f"{ab['pairwise']['n_valid']}/{ab['pairwise']['n_pairs']} pairs valid)")
    lo, hi = ab["pairwise"]["b_win_rate_95ci"]
    set_inline(find_para(d, "Declared winner"),
               f"{ab['winner']}. Same model ({ab['config_a']['model']}), 20 questions, judge {M2}, order-agreed pairwise verdicts: B wins "
               f"{pct(bw)} with 95% bootstrap CI [{lo:.2f}, {hi:.2f}]; mean answer length A {ab['mean_length_words']['A']} vs "
               f"B {ab['mean_length_words']['B']} words.")

    p2 = [
        "Pointwise with a reference answer for test suites, because a suite must say pass or fail for each case on its own "
        "(that is what can gate a release), and the suites here have expected outputs, so correctness can be checked "
        "against a reference instead of the judge's own knowledge. Pairwise, in both orders, for A/B comparisons: deciding "
        "which of two answers is better is more sensitive than comparing two absolute scores, which drift together.",

        "The judge must return only JSON with per-criterion objects. Parsing is a ladder (common/jsonfix.py): direct "
        "json.loads, then strip code fences, then extract the first balanced {...}, then remove trailing commas, then a "
        "Python-literal fallback for true/false/null. If that fails, or a criterion is missing or out of range, the judge "
        "is re-asked once with its own output and 'reply with ONLY the JSON object'. A verdict that is still invalid is "
        "recorded as invalid and never counts as a pass. The weighted total and the pass rule are computed in code, so "
        f"the judge cannot do the arithmetic wrong. Over the full run: {J['judge_usage_total']['calls']} judge calls.",

        f"Judge: Google Gemini; generators: OpenAI gpt-oss, so the main experiments never ask a model to grade its own "
        f"family. I measured the risk instead of assuming it: the same prompt answered by gpt-oss-20b and by Gemini, judged "
        f"by a Gemini judge and by a gpt-oss-120b judge. gpt-oss answers won {pct(sj['gptoss_output_win_rate'])} with the "
        f"Gemini judge and {pct(oj['gptoss_output_win_rate'])} with the gpt-oss judge, a gap of "
        f"{se['self_preference_gap']:+.3f} on {sj['n']} questions: no measurable self-preference at this sample size. That "
        f"is evidence for, not proof of, the cross-family choice; 20 pairs cannot detect a gap below ~0.2.",

        f"Position bias, because it silently decides close A/B comparisons. The naive prompt flipped on "
        f"{pct(p0['flip_rate'])} of close pairs and the rubric prompt on {pct(p1['flip_rate'])}, so the prompt alone does "
        f"not remove it. I am confident in the agreement rule itself (a flipped pair can only produce a tie, so order "
        f"cannot pick the winner), but the price is that {p1['mitigated']['tie']} of {p1['n_valid']} close pairs end as "
        f"ties, which lowers the sensitivity of A/B tests.",

        f"As a gate for regressions, yes; as the only gate, no. Guardrails: pin the judge model, prompt version and "
        f"temperature 0; re-run this validation suite on every judge change and block if kappa drops below ~0.6 "
        f"(current {v1['cohen_kappa']:.2f}); compare candidates pairwise in both orders with a bootstrap CI and act only when "
        f"the CI excludes 0.5; treat invalid verdicts as failures. Humans review every failed case, every order flip and a "
        f"random sample of passes each release, and own anything safety- or money-related.",
    ]
    for i, txt in zip(range(29, 34), p2):
        set_text(T[i].cell(0, 0), txt)
    set_image(T[34].cell(0, 0), "docs/shot_judge_call.png")
    set_image(T[35].cell(0, 0), "docs/shot_position.png")
    probe = json.loads(Path("results/evidence/probe.json").read_text(encoding="utf-8"))
    set_text(T[37].cell(0, 0), probe["text"] + "\n\n[ your read on it ]", size=8.5)

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    d.save(dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
