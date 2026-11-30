# Engineering log

Facts only, in the order they happened, so every design decision can be traced to a measurement.

## Problem 1

1. **Dense-only retrieval was the weak link.** The first full retrieval run (dense cosine, k=5) gave
   Hit@5 0.652, MRR 0.467, nDCG@5 0.425. Per-question inspection showed that all 8 misses were
   exact-term questions: numbers (`125,832`, `26.6%`, `κ = 0.219`), identifiers (`Qwen2.5-Math-PRM-7B`,
   `DISABLED_ON_HUB`), acronyms (`TF-IDF`) and a year (`2020`). MiniLM embeddings blur these tokens.
2. **Fix: hybrid retrieval.** Added a LanceDB BM25 full-text index and fused dense top-20 with BM25
   top-20 using Reciprocal Rank Fusion (c = 60). Result: Hit@5 0.783, MRR 0.649, nDCG@5 0.598,
   at +8 ms p50 latency. Dense-only stays available (`RETRIEVAL_MODE=dense`) and is reported as the baseline.
3. **The no-context gate had to change with it.** The gate compared the *first* hit's cosine with
   MIN_SCORE. After fusion, the first hit can come only from BM25 and has no cosine score, so the gate
   now uses the best dense cosine among the fused hits.
4. **Chunk size sweep** (`python -m rag.evaluate --sweep`): 400-token chunks lost about 0.11 MRR
   (hybrid) because all-MiniLM-L6-v2 truncates input at 256 word-pieces, so the end of each chunk is
   never embedded. Removing overlap (200/0) lowered dense Hit@5 from 0.652 to 0.565, because answers
   split across a boundary. 100/20 matched 200/40 but doubled the vector count (557 vs 280).
5. **Evidence matching against PDF text.** PyMuPDF output hyphenates across line breaks ("fail- ure")
   and the Markdown has `**bold**` markers. Relevance labels therefore compare alphanumerics only.
   The eval refuses to run if any answerable question's evidence span is in no chunk.
6. **Cost model correction.** The first version sized the 10M-vector server on PQ codes alone (a
   t4g.small), which is not credible for IVF-PQ with re-ranking. It now also budgets a 20% page cache of
   the data, which moves 10M to a t4g.large. Self-hosting then saves only 4% against Pinecone
   serverless at low query volume, and the table reports that.
7. **ANN recall at 1M vectors** (`python -m rag.bench`, synthetic clustered 384-d vectors). LanceDB
   IVF_PQ with nprobes=20 and refine_factor=10 gave recall@10 of only 0.45. Raising nprobes to 200 left
   recall at 0.45 and only added latency, so the limit was not partition coverage. Each cluster holds
   ~1,000 near-equidistant points, PQ distances cannot order them, and refine_factor=10 re-ranks just
   100 candidates. Sweeping refine_factor moved recall from 0.45 (10) to 0.91 (50) to 1.00 (100), at p50
   17 → 26 → 41 ms. Operating point: nprobes=20, refine_factor=100. FAISS HNSW32 reached 0.957 at
   0.7 ms but took 254 s to build and keeps every vector in RAM.
8. **Reasoning model answered with empty strings.** With Nemotron-3.5-Super as the generator, 9 of 23
   answerable questions abstained with "no valid citation" although retrieval was fine (best cosine
   0.47-0.71). The log showed `completion_tokens` = 350 (the cap) and empty content: the model spent the
   whole budget on hidden reasoning tokens. The abstention gate did its job (no unsupported answer was
   shown), but these were false abstentions. Raised the answer cap to 1,500 tokens; answer length is still
   bounded by the prompt, and only tokens actually used are billed.
9. **Correct answers refused because of the citation format.** With gpt-oss-20b as the generator, 5 of 23
   answerable questions were refused. Two were genuine retrieval misses (no relevant chunk in the top 5), so
   refusing was right. For the other three the right chunk was retrieved at rank 1 or 5, and re-asking the
   model showed correct answers ("1.77× ... 1.36×", "Qwen2.5-Math-PRM-7B ... 73.2", "2020") cited as `【1】`
   instead of `[1]`. The citation check only accepted ASCII brackets. Fix: `normalize_citations()` maps `【n】`
   to `[n]` before validation (cited numbers must still exist), plus a unit test. The query log now keeps
   `raw_answer`, which would have shown this immediately.
10. **Groq counts `max_tokens` against the tokens-per-minute limit.** With 4 parallel answers each reserving
   1,500 tokens on top of a ~1,200-token prompt, the 8K TPM limit was exceeded constantly, and `retry-after`
   (often 1-2 s) used up all retries in seconds. Fix: wait `max(backoff, retry-after)`, answer with 2 threads,
   cap answers at 800 tokens and the judge at 1,200 (real usage: under 100 and about 300 tokens).
11. **Environment.** The first `pip install` into a fresh venv stalled downloading a second copy of
   PyTorch. The venv was recreated with `--system-site-packages` to reuse the installed torch.
   The embedding model loads offline from the Hugging Face cache (`HF_HUB_OFFLINE=1`).

## Problem 2

1. **A test caught a wrong expectation.** The first RRF unit test assumed that a document ranked 2nd in
   both lists beats one ranked 1st and 3rd. With c = 60 the second scores 1/61 + 1/63 = 0.03227, which
   is higher than 2/62 = 0.03226. The test was wrong, not the code, so it was rewritten with a
   hand-checked case.
2. Verdict scores are never trusted as totals. The judge returns per-criterion integers. Weighting and
   the pass rule are applied in code, and out-of-range or missing scores make the verdict invalid,
   which never counts as a pass.
3. **The run crashed half-way, and resuming must not fake repeatability.** After ~470 verdicts, a burst of
   Gemini per-minute 429s outlasted the retry budget. Re-running from scratch would have spent the free daily
   quota again. Fix: `LLM_REPLAY=1` returns the logged response for an identical (tag, request) pair. The tag
   includes the run index (`retest:t0.7:r0` vs `r1`), so the two runs of a test-retest check are never served
   the same response. A unit test checks both properties.
4. **The gold-label suite turned out to be easy for this judge.** Even the naive 1-10 prompt reached 100%
   agreement (κ = 1.0) on the 100 cases with known labels: wrong answers in the suite are clearly wrong. So
   agreement cannot show the rubric's value here. The differences show up where the labels are not
   obvious: padded answers, close pairs (position bias), and score spread. The report says this instead of
   claiming a before/after gain on agreement.
5. **12 of 20 A/B verdicts were invalid, and the parser was the cause.** The A/B winner rested on 8 pairs.
   The logs showed `finish_reason: stop` on every call, so nothing was truncated. On long prompts (config A
   averages 474 words) Gemini wrote valid-looking JSON one `}` short, with the overall `winner` inside
   `criteria`. The repair re-ask returned balanced JSON with the same nesting. Two fixes: (a) complete the
   missing closers, but only when the reply already ends in `}` or `]`; a reply cut mid-value such as
   `{"score": 1` (maybe 10) stays unparseable; (b) read `criteria.winner` when the top-level key is absent.
   No criterion is named `winner`, so this cannot be confused with a criterion verdict. All verdicts were
   re-scored from the logged responses through replay, with zero new calls: valid A/B pairs went from 8 to
   19, and the B win-rate CI narrowed from [0.56, 1.00] to [0.76, 1.00].
6. **The rubric did not reduce position bias.** On 40 close pairs the naive prompt flipped 7.5% of verdicts
   and the rubric prompt 10.3%, with the rubric judge favouring the second answer (first-position win rate
   39.7%). What controls position bias is the both-orders agreement rule, not the prompt wording.
