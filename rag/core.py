"""RAG core: load PDF/HTML/MD -> token-window chunks -> MiniLM embeddings -> LanceDB -> grounded answer.

Defaults (all overridable by env):
  CHUNK_TOKENS=200, CHUNK_OVERLAP=40   (MiniLM truncates at 256 word-pieces, so a chunk must fit)
  EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2 (384-d, cosine on normalised vectors)
  TOP_K=5, MIN_SCORE=0.30 (below this the top hit is treated as "no relevant context")
"""
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF
import lancedb
import pyarrow as pa
from bs4 import BeautifulSoup

from common.llm import chat

log = logging.getLogger("rag")
NO_ANSWER = "I could not find this in the indexed documents."


@dataclass(frozen=True)
class Settings:
    db_path: str = os.getenv("RAG_DB_PATH", "data/lancedb")
    table: str = os.getenv("RAG_TABLE", "chunks")
    embed_model: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_tokens: int = int(os.getenv("CHUNK_TOKENS", "200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "40"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.30"))
    gen_model: str = os.getenv("GEN_MODEL", "openai/gpt-oss-20b")
    query_log: str = os.getenv("RAG_QUERY_LOG", "results/rag_queries.jsonl")


# ---------- loading ----------

def load_document(path: Path) -> list[dict]:
    """Return [{'text', 'page'}] sections. PDFs keep page numbers for citations."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        with fitz.open(path) as pdf:
            return [{"text": p.get_text(), "page": i + 1} for i, p in enumerate(pdf)]
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if ext in (".html", ".htm"):
        soup = BeautifulSoup(raw, "html.parser")
        main = soup.select_one("#mw-content-text") or soup.select_one("main, article") or soup.body or soup
        for t in main.select("script, style, nav, footer, sup.reference, .navbox, .mw-editsection, .reflist"):
            t.decompose()
        text = "\n".join(el.get_text(" ", strip=True) for el in main.find_all(["h1", "h2", "h3", "p", "li"]))
        return [{"text": text, "page": None}]
    if ext in (".md", ".markdown", ".txt"):
        return [{"text": raw, "page": None}]
    raise ValueError(f"unsupported file type: {path}")


DOC_TYPES = {".pdf": "pdf", ".html": "html", ".htm": "html", ".md": "md", ".markdown": "md", ".txt": "md"}


# ---------- chunking + embedding ----------

@lru_cache(maxsize=2)
def embedder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def chunk_text(text: str, tokenizer, size: int, overlap: int) -> list[str]:
    """Sliding window over the embedding model's own tokens, cut back to exact source text."""
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offs = enc["offset_mapping"]
    chunks, step = [], size - overlap
    for start in range(0, len(offs), step):
        end = min(start + size, len(offs))
        chunks.append(text[offs[start][0]:offs[end - 1][1]].strip())
        if end == len(offs):
            break
    return [c for c in chunks if len(c) > 20]


def embed(texts: list[str], s: Settings):
    return embedder(s.embed_model).encode(texts, batch_size=64, normalize_embeddings=True,
                                          show_progress_bar=False)


# ---------- store ----------

def open_table(s: Settings, create: bool = False):
    db = lancedb.connect(s.db_path)
    if s.table in db.table_names():
        return db.open_table(s.table)
    if not create:
        raise RuntimeError(f"table '{s.table}' not found in {s.db_path}; run ingest first")
    dim = embedder(s.embed_model).get_sentence_embedding_dimension()
    schema = pa.schema([
        pa.field("id", pa.string()), pa.field("vector", pa.list_(pa.float32(), dim)),
        pa.field("text", pa.string()), pa.field("source", pa.string()),
        pa.field("doc_type", pa.string()), pa.field("page", pa.int32()),
        pa.field("chunk_idx", pa.int32()), pa.field("doc_hash", pa.string()),
    ])
    return db.create_table(s.table, schema=schema)


def _q(v: str) -> str:
    return v.replace("'", "''")


def ingest_path(root: str | Path, s: Settings = Settings()) -> dict:
    """Idempotent: a document's rows are keyed by doc_hash = sha256(bytes + chunking + model).
    Unchanged docs are skipped; changed docs have their old rows deleted before insert."""
    root = Path(root)
    files = sorted(p for p in ([root] if root.is_file() else root.rglob("*")) if p.suffix.lower() in DOC_TYPES)
    tbl = open_table(s, create=True)
    tok = embedder(s.embed_model).tokenizer
    stats = {"files": len(files), "skipped": 0, "ingested": 0, "chunks_added": 0}
    for p in files:
        src = p.name
        doc_hash = hashlib.sha256(p.read_bytes() + f"|{s.chunk_tokens}|{s.chunk_overlap}|{s.embed_model}".encode()).hexdigest()
        existing = tbl.search().where(f"source = '{_q(src)}'").select(["doc_hash"]).limit(1).to_list()
        if existing and existing[0]["doc_hash"] == doc_hash:
            stats["skipped"] += 1
            continue
        if existing:
            tbl.delete(f"source = '{_q(src)}'")
        rows, idx = [], 0
        for sec in load_document(p):
            for c in chunk_text(sec["text"], tok, s.chunk_tokens, s.chunk_overlap):
                rows.append({"id": f"{src}#{idx}", "text": c, "source": src, "doc_type": DOC_TYPES[p.suffix.lower()],
                             "page": sec["page"], "chunk_idx": idx, "doc_hash": doc_hash})
                idx += 1
        if rows:
            for r, v in zip(rows, embed([r["text"] for r in rows], s)):
                r["vector"] = v.tolist()
            tbl.add(rows)
        stats["ingested"] += 1
        stats["chunks_added"] += len(rows)
    if stats["ingested"] or not tbl.list_indices():
        tbl.create_fts_index("text", replace=True)  # BM25 side of hybrid retrieval; rebuilt only on change
    stats["total_vectors"] = tbl.count_rows()
    return stats


# ---------- retrieval + answer ----------

def normalize_citations(text: str) -> str:
    """gpt-oss writes citations as 【1】; map them to [1] so a format quirk is not treated as an uncited answer."""
    return re.sub(r"【\s*(\d+)\s*】", r"[\1]", text)


def build_filter(doc_type: str | None = None, source: str | None = None) -> str | None:
    parts = []
    if doc_type:
        parts.append(f"doc_type = '{_q(doc_type)}'")
    if source:
        parts.append(f"source = '{_q(source)}'")
    return " AND ".join(parts) or None


COLS = ["id", "text", "source", "doc_type", "page"]


def _dense(question, n, where, s, tbl):
    q = tbl.search(embed([question], s)[0]).metric("cosine").limit(n).select(COLS + ["_distance"])
    if where:
        q = q.where(where, prefilter=True)
    hits = q.to_list()
    for h in hits:
        h["score"] = round(1.0 - float(h.pop("_distance")), 4)
    return hits


def _bm25(question, n, where, tbl):
    terms = " ".join(re.findall(r"[A-Za-z0-9][A-Za-z0-9._+-]*", question))  # strip FTS query syntax
    q = tbl.search(terms, query_type="fts").limit(n).select(COLS + ["_score"])
    if where:
        q = q.where(where, prefilter=True)
    return q.to_list()


def rrf(rankings: list[list[str]], c: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (c + rank)."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (c + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def retrieve(question: str, k: int, where: str | None = None, s: Settings = Settings(), tbl=None,
             mode: str | None = None) -> list[dict]:
    """mode 'dense' = cosine only; 'hybrid' (default) = RRF over dense top-N and BM25 top-N.
    Every hit keeps its dense cosine 'score' (None if only BM25 found it) for the no-context gate."""
    tbl = tbl or open_table(s)
    mode = mode or os.getenv("RETRIEVAL_MODE", "hybrid")
    if mode == "dense":
        return _dense(question, k, where, s, tbl)
    n = max(20, 4 * k)
    dense, lex = _dense(question, n, where, s, tbl), _bm25(question, n, where, tbl)
    by_id = {h["id"]: h for h in lex} | {h["id"]: h for h in dense}
    fused = rrf([[h["id"] for h in dense], [h["id"] for h in lex]])[:k]
    out = []
    for i in fused:
        h = {c: by_id[i].get(c) for c in COLS}
        h["score"] = by_id[i].get("score")
        out.append(h)
    return out


SYSTEM = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite every sentence with the passage numbers it relies on, like [1] or [2][3]. "
    "If the passages do not contain the answer, reply with exactly: NO_ANSWER. "
    "Do not use outside knowledge. Be concise (at most 4 sentences)."
)


def answer(question: str, k: int | None = None, doc_type: str | None = None, source: str | None = None,
           s: Settings = Settings(), tbl=None) -> dict:
    k = k or s.top_k
    t0 = time.perf_counter()
    hits = retrieve(question, k, build_filter(doc_type, source), s, tbl)
    t_ret = (time.perf_counter() - t0) * 1000
    res = {"question": question, "k": k, "filter": build_filter(doc_type, source),
           "retrieved": [{kk: h[kk] for kk in ("id", "source", "page", "score")} for h in hits],
           "retrieval_ms": round(t_ret, 1), "chunks_used": 0, "prompt_tokens": 0,
           "completion_tokens": 0, "cost_usd": 0.0, "generation_ms": 0.0, "abstained": False}
    best = max((h["score"] for h in hits if h["score"] is not None), default=0.0)
    res["best_dense_score"] = best
    if not hits or best < s.min_score:
        res.update(answer=NO_ANSWER, citations=[], abstained=True, abstain_reason="below MIN_SCORE")
    else:
        ctx = "\n\n".join(f"[{i + 1}] (source: {h['source']}{', p.' + str(h['page']) if h['page'] else ''})\n{h['text']}"
                          for i, h in enumerate(hits))
        out = chat(s.gen_model, [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}],
                   max_tokens=800)  # reasoning models spend hidden tokens first: 350 left Nemotron answers empty
        text = normalize_citations(out["text"].strip())
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        abstained = "NO_ANSWER" in text or not cited
        res.update(prompt_tokens=out["prompt_tokens"], completion_tokens=out["completion_tokens"],
                   cost_usd=out["cost_usd"], generation_ms=out["latency_ms"], chunks_used=len(cited),
                   raw_answer=text, abstained=abstained,
                   abstain_reason=("model said NO_ANSWER" if "NO_ANSWER" in text else "no valid citation") if abstained else None,
                   answer=NO_ANSWER if abstained else text,
                   citations=[{"n": n, **{kk: hits[n - 1][kk] for kk in ("id", "source", "page")}} for n in cited])
    res["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    log.info("query k=%d chunks_retrieved=%d chunks_cited=%d retrieval_ms=%.1f total_ms=%.1f tokens=%d+%d cost=$%.6f",
             k, len(hits), res["chunks_used"], res["retrieval_ms"], res["total_ms"],
             res["prompt_tokens"], res["completion_tokens"], res["cost_usd"])
    if s.query_log:
        Path(s.query_log).parent.mkdir(parents=True, exist_ok=True)
        with open(s.query_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")  # raw_answer kept: it is how false refusals get debugged
    return res
