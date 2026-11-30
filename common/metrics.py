"""Retrieval (binary-relevance IR), answer-overlap and agreement metrics. Pure functions, unit-tested."""
import math
import re
import string
from collections import Counter


def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return float(any(r in relevant for r in ranked[:k]))


def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list, relevant: set, k: int) -> float:
    for i, r in enumerate(ranked[:k], 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list, relevant: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], 1) if r in relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def precision_at_k(ranked: list, relevant: set, k: int) -> float:
    return sum(r in relevant for r in ranked[:k]) / k


def context_precision(ranked: list, relevant: set, k: int) -> float:
    """Rank-aware (RAGAS-style): mean of precision@i over the positions i that hold a relevant chunk."""
    hits, total = 0, 0.0
    for i, r in enumerate(ranked[:k], 1):
        if r in relevant:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def _norm_answer(s: str) -> list[str]:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def exact_match(pred: str, gold: str) -> float:
    return float(_norm_answer(pred) == _norm_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm_answer(pred), _norm_answer(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def cohen_kappa(a: list, b: list) -> float:
    assert len(a) == len(b) and a
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def percentile(xs: list[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
