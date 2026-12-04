"""One OpenAI-compatible chat client (OpenRouter by default) shared by both problems.

Every call returns text plus token usage, USD cost and latency, and can append the
full request and raw response to a JSONL log so any verdict can be audited or replayed.
"""
import json
import os
import threading
import time
from pathlib import Path

import httpx

_lock = threading.Lock()


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def _route(model: str) -> tuple[str, str | None]:
    """(base_url, key). gemini-*/gemma-* go to Google's OpenAI-compatible endpoint; everything else to LLM_BASE_URL
    (Groq or OpenRouter), so a judge and a generator can live on different providers."""
    if model.startswith(("gemini", "gemma")):
        base, key = GEMINI_BASE, os.getenv("GEMINI_API_KEY")
    else:
        base = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    return base, key


_cache: dict = {}


def _replay(log_path, tag: str, body: dict):
    """LLM_REPLAY=1: reuse the logged response of an identical (tag, request) so a crashed experiment resumes without
    re-running finished calls. Tags differ between repeated runs (e.g. retest r0 / r1), so those are never merged."""
    if not (log_path and os.getenv("LLM_REPLAY") in ("1", "only") and Path(log_path).exists()):
        return None
    with _lock:
        if str(log_path) not in _cache:
            recs = (json.loads(line) for line in open(log_path, encoding="utf-8"))
            _cache[str(log_path)] = {(r["tag"], json.dumps(r["request"], sort_keys=True)): r for r in recs}
    return _cache[str(log_path)].get((tag, json.dumps(body, sort_keys=True)))


_pace_lock = threading.Lock()
_next_start = [0.0]


def _pace(interval: float):
    """Start requests at least `interval` s apart across threads (Gemini free tier: ~15 requests/min per model)."""
    with _pace_lock:
        now = time.monotonic()
        start = max(now, _next_start[0])
        _next_start[0] = start + interval
    time.sleep(start - now)


def _post(base: str, key: str, body: dict) -> dict:
    last_err = None
    for attempt in range(8):
        wait = min(60, 3 * 2 ** attempt)  # free-tier upstream 429s clear in ~30-60 s
        if base == GEMINI_BASE:
            _pace(float(os.getenv("GEMINI_MIN_INTERVAL_S", "4")))
        try:
            r = httpx.post(f"{base}/chat/completions", json=body, timeout=120,
                           headers={"Authorization": f"Bearer {key}"})
            if r.status_code in (429, 500, 502, 503, 504):
                wait = max(wait, float(r.headers.get("retry-after") or 0) + 1)  # retry-after alone (often 1-2 s) burned all retries
                raise httpx.HTTPStatusError(r.text[:200], request=r.request, response=r)
            r.raise_for_status()
            raw = r.json()
            if "choices" not in raw:
                raise RuntimeError(f"no choices in response: {str(raw)[:200]}")
            return raw
        except (httpx.HTTPError, RuntimeError) as e:
            last_err = e
            time.sleep(wait)
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def chat(model: str, messages: list[dict], temperature: float = 0.0, max_tokens: int = 700,
         log_path: str | Path | None = None, tag: str = "", seed: int | None = 7) -> dict:
    base, key = _route(model)
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens}
    if "openrouter" in base:
        body["usage"] = {"include": True}  # OpenRouter-only field: returns USD cost; others reject it
    if seed is not None and base != GEMINI_BASE:  # Gemini rejects "seed"; temperature 0 is the control there
        body["seed"] = seed
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"  # measured: ~25% fewer tokens per verdict, same JSON
    hit = _replay(log_path, tag, body)
    t0 = time.perf_counter()
    if hit is not None:
        raw = hit["raw_response"]
    else:
        if os.getenv("LLM_REPLAY") == "only":
            raise RuntimeError(f"No recorded response for {model} (tag {tag!r}, log {log_path}).")
        if not key:
            raise RuntimeError(f"No API key for {model}: set GEMINI_API_KEY or LLM_API_KEY in the environment or .env")
        raw = _post(base, key, body)
    latency_ms = hit["latency_ms"] if hit else (time.perf_counter() - t0) * 1000
    usage = raw.get("usage") or {}
    out = {
        "text": raw["choices"][0]["message"].get("content") or "",
        "model": raw.get("model", model),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cost_usd": float(usage.get("cost") or 0.0),
        "latency_ms": round(latency_ms, 1),
    }
    if log_path and not hit:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, "request": body,
               "raw_response": raw, "latency_ms": out["latency_ms"]}
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out
