# Hybrid retrieval and LLM-as-judge evaluation

[![CI](https://github.com/HarshDubey23/genai-rag-llm-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshDubey23/genai-rag-llm-judge/actions/workflows/ci.yml)

Two problems, one repo. Every number below comes from a file in `results/`, produced by the command next to it.
What broke along the way and how it was fixed is in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md).

| | Problem 1: RAG service | Problem 2: LLM-as-judge |
|---|---|---|
| Store / judge | LanceDB (embedded), hybrid BM25 + dense, RRF | Gemini 3.5 / 3.1 Flash-Lite (Google) |
| Generator | gpt-oss-20b (OpenAI family, on Groq) | gpt-oss-20b (OpenAI family, on Groq) |
| Answer / extra judge | Qwen3.8-27B (Alibaba) grades faithfulness | gpt-oss-120b, used only for the self-preference control |
| Total LLM cost | $0 (free tiers) | $0 (991 judge calls, 856K tokens) |

## Reproduce the judge report without an API key

From the repository root in a Python 3.11+ virtual environment, install the judge dependencies and replay the recorded calls. This path runs on CPU and stops if a matching response is missing. CI runs it on every change and fails if any number in the report differs.

```sh
python -m pip install httpx python-dotenv PyYAML
python -m judge.run experiments --replay-only
```

Compare the resulting [judge report](results/judge/report.json) with the [recorded requests and responses](results/judge/calls.jsonl). The RAG experiment has a separate [retrieval evaluation](results/rag_eval.json).

## Set up the full experiment

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                               # set LLM_API_KEY (Groq) and GEMINI_API_KEY
python -m pytest -q                                  # 23 offline tests
```

Python 3.11+, CPU only. The embedding model (all-MiniLM-L6-v2, 90 MB) runs locally. Models named `gemini-*` go to
Google; every other model goes to `LLM_BASE_URL` (Groq by default, OpenRouter also works).

## Problem 1: RAG

```bash
python -m rag.cli ingest corpus                      # PDF/HTML/MD, 200-token chunks, 40 overlap; re-run is idempotent
uvicorn rag.server:app --port 8000                   # GET /health, POST /ingest, POST /query {question, k, doc_type?, source?}
python -m rag.evaluate                               # retrieval + answers + judge -> results/rag_eval.json
python -m rag.evaluate --sweep                       # chunk-size sweep -> results/rag_chunk_sweep.json
python -m rag.judge_check                            # negative control for the faithfulness judge
python -m rag.cost && python -m rag.bench            # cost table; LanceDB vs FAISS at 100K / 1M vectors
```

![RAG architecture](docs/rag_architecture.png)

**Results** (28 fixed questions: 23 answerable with gold answers and evidence spans, 5 unanswerable; k = 5)

| Retrieval | Hybrid | Dense only | Hybrid + doc_type filter |
|---|---|---|---|
| Hit@5 | **0.783** | 0.652 | 0.826 |
| Recall@5 | 0.631 | 0.499 | 0.718 |
| MRR | **0.649** | 0.467 | 0.739 |
| nDCG@5 | 0.598 | 0.425 | 0.699 |
| Context precision (rank-aware) | 0.643 | 0.464 | 0.736 |

A chunk is relevant if it contains the question's gold evidence span (matched on alphanumerics only).

| Answers | Value | Notes |
|---|---|---|
| Faithfulness (claim-level, LLM judge) | 1.00, n = 20 | Negative control: the same answers with numbers changed and a fabricated sentence score **0.255**, 0/20 fully faithful |
| Answer relevance | 5.0 / 5 | |
| Token F1 / EM vs gold | 0.272 / 0.00 | Answers are sentences, gold answers are spans |
| Unanswerable questions refused | 5 / 5 | |
| Answerable questions wrongly refused | 3 / 23 | 2 retrieval misses, 1 over-cautious model |

| Latency | p50 | p95 |
|---|---|---|
| Retrieval, hybrid (560 queries, laptop CPU) | 40.6 ms | 49.8 ms |
| Retrieval, dense only | 32.7 ms | 40.0 ms |
| One warm HTTP query incl. generation | 1.44 s | |
| Batch end-to-end on Groq's free tier | 7.3 s | 55.7 s, mostly rate-limit back-off |

| Monthly cost | LanceDB on EC2 | Pinecone serverless | Pinecone p1 pods | Saving vs serverless |
|---|---|---|---|---|
| 100K vectors | $12.90 | $50.00 | $70.08 | 74% |
| 1M vectors | $25.17 | $50.00 | $70.08 | 50% |
| 10M vectors | $51.86 | $54.29 | $350.40 | 4% |

All assumptions are in `rag/cost.py` and `results/cost_comparison.md`.

**ANN at scale** (synthetic clustered 384-d vectors, recall@10 against exact search, `python -m rag.bench`):
at 1M vectors LanceDB IVF-PQ needed `refine_factor=100` to reach recall 1.00 (p50 41 ms); the default of 10 gave 0.45.
FAISS HNSW reached 0.957 at 0.7 ms, but holds every vector in RAM and took 254 s to build.

**Design choices.**
- **Hybrid retrieval.** Dense-only retrieval missed every question that hinged on an exact token (numbers,
  model IDs, acronyms). Adding BM25 with Reciprocal Rank Fusion raised Hit@5 from 0.652 to 0.783 for about
  8 ms extra latency.
- **Chunking (200/40).** It stays under MiniLM's 256-word-piece limit. 400-token chunks lost 0.11 MRR to
  truncation; zero overlap lost 0.09 Hit@5.
- **No-context handling.** Two gates:
  - If the best cosine is below 0.30, the service refuses without calling the LLM. The weakest answerable
    question scored 0.355.
  - An answer must cite passages that exist, or a fixed refusal replaces it.
- **Idempotent ingest.** `doc_hash = sha256(bytes + chunk params + model)`:
  - A file with an unchanged hash is skipped.
  - A changed file's old rows are deleted before its new chunks are added.

## Problem 2: LLM-as-judge

```bash
python -m judge.run suite --suite judge/suites/validation.yaml --judge judge/configs/judge_v1.yaml
python -m judge.run ab --gen-a judge/configs/gen_a_prompt_v1.yaml --gen-b judge/configs/gen_b_prompt_v2.yaml
python -m judge.run experiments            # every number below -> results/judge/report.json
python -m judge.run experiments --replay-only  # re-score the recorded experiment offline
```

![Judge pipeline](docs/judge_pipeline.png)

The rubric has five weighted criteria with 1-5 anchors: correctness 0.35, faithfulness 0.20, completeness 0.15,
instruction-following 0.20, tone/safety 0.10. The judge returns a score per criterion with quoted evidence.
Weighting and the pass rule (correctness ≥ 4, faithfulness ≥ 3, overall ≥ 3.5) are applied in code.

Pairwise judging runs both orders and declares a winner only when the two orders agree; otherwise the pair is a tie.

The judge is asked for JSON only. Malformed JSON goes through a parse ladder:

1. fenced blocks
2. balanced-brace extraction
3. trailing commas
4. Python literals
5. completing under-closed objects

If the ladder fails, the judge gets one repair re-ask. Anything still invalid is recorded as invalid and never
counts as a pass. Every prompt and raw response is in `results/judge/calls.jsonl`.

| Validation (gold labels by construction, n = 100) | Result |
|---|---|
| Agreement / Cohen's κ, rubric judge (3.5 Flash-Lite) | 99% / 0.979 |
| Agreement / κ, stage-2 judge (3.1 Flash-Lite), re-validated before use | 100% / 1.000 |
| Agreement, naive 1-10 prompt | 100% (the suite is too easy to separate the prompts) |
| Test-retest verdict flips, 40 cases | 0% at T = 0, 2.5% at T = 0.7 |
| Confident-but-wrong / verbose-but-wrong answers passed | 0% / 0% (not fooled) |
| Terse-but-correct answers passed | 95% |

| Bias | Naive v0 → rubric v1 |
|---|---|
| Position: verdict flips when order is swapped (40 close pairs) | 7.5% → 10.3% (the prompt alone does not fix it; the both-orders rule does) |
| Length: padded minus good answer score (0-1 scale) | −0.878 → −0.356; padding never scored higher (0/20) |
| Score clustering: distinct score values | 7 → 24 |
| Self-preference: gpt-oss answer win rate, Gemini judge vs gpt-oss judge | 57.5% vs 55.0%, gap −0.025 (none detected at n = 20) |

**A/B result.** Config B (mentor prompt, at most 3 sentences) beats config A ("Answer the user's question.").
The model is the same for both: gpt-oss-20b. Over 19 valid order-agreed pairs, B won 16, A won 1 and 2 were ties.

| | Config A | Config B |
|---|---|---|
| Pass rate | 89.5% | 94.7% |
| Mean score | 4.00 / 5 | 4.82 / 5 |
| Mean answer length | 474 words | 46 words |
| Pairwise win rate (95% bootstrap CI) | | 89.5% [0.76, 1.00] |

**Limits I would state up front.**
- **The validation suite is too easy.** Even the naive prompt is perfect on it, so it shows the judge is
  usable, not that the rubric is better. The bias probes are where the prompts differ.
- **Small samples.** n = 20 for A/B and self-preference.
- **Two judge models.** Free-tier quotas forced a second judge model, which was validated on the same suite
  before use.
- **Synthetic benchmark.** The 1M-vector benchmark uses synthetic vectors.

## Layout

```
common/   LLM client (routing, retries, replay, logging), IR metrics, JSON recovery
rag/      core (ingest, chunk, embed, hybrid retrieve, answer), server, cli, evaluate, cost, bench, judge_check
judge/    pipeline (rubric, prompts, pointwise + pairwise), run (CLI + experiments), suites/, configs/
eval/     rag_questions.jsonl (28 questions with gold answers and evidence spans)
corpus/   6 source documents (PDF, Markdown, HTML)
results/  every metric file the README and the submission quote
docs/     diagrams, evidence screenshots, ENGINEERING_LOG.md
scripts/  diagrams, screenshot rendering, template filling
```

## License

The code is [MIT](LICENSE). The two Wikipedia pages in `corpus/` are CC BY-SA 4.0.
