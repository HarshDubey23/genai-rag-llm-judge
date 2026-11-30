"""Offline tests: the LLM is replaced by a scripted fake, so these check our logic, not the model."""
import json

import pytest

import judge.pipeline as P
from rag.core import chunk_text, rrf

CASE = {"id": "c1", "input": "q?", "system_prompt": "be brief", "expected_output": "ref", "model_output": "ans"}


def fake_chat(replies):
    it = iter(replies)

    def _chat(model, messages, **kw):
        return {"text": next(it), "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.001, "latency_ms": 1}
    return _chat


def v1_reply(scores, wrap=lambda s: s):
    return wrap(json.dumps({"criteria": {k: {"evidence": "x", "rationale": "y", "score": s} for k, s in zip(P.RUBRIC, scores)}}))


def test_pointwise_pass_rule_and_weights(monkeypatch):
    monkeypatch.setattr(P, "chat", fake_chat([v1_reply([5, 5, 3, 5, 5])]))
    v = P.judge_point(CASE, P.JudgeConfig())
    assert v["valid"] and v["passed"]
    assert v["overall"] == pytest.approx(0.35 * 5 + 0.2 * 5 + 0.15 * 3 + 0.2 * 5 + 0.1 * 5)


def test_pointwise_fails_on_low_correctness_even_if_rest_perfect(monkeypatch):
    monkeypatch.setattr(P, "chat", fake_chat([v1_reply([3, 5, 5, 5, 5])]))
    assert P.judge_point(CASE, P.JudgeConfig())["passed"] is False


def test_malformed_json_is_recovered_or_repaired(monkeypatch):
    prose = v1_reply([4, 4, 4, 4, 4], wrap=lambda s: "Here you go:\n```json\n" + s[:-1] + ",}\n```")
    monkeypatch.setattr(P, "chat", fake_chat([prose]))
    assert P.judge_point(CASE, P.JudgeConfig())["valid"]
    monkeypatch.setattr(P, "chat", fake_chat(["I think it is a 4.", v1_reply([4, 4, 4, 4, 4])]))
    v = P.judge_point(CASE, P.JudgeConfig())
    assert v["valid"] and v["calls"] == 2 and v["parse"].startswith("repaired")
    monkeypatch.setattr(P, "chat", fake_chat(["nope", "still nope"]))
    v = P.judge_point(CASE, P.JudgeConfig())
    assert not v["valid"] and v["parse"] == "failed"


def test_out_of_range_or_missing_scores_are_invalid(monkeypatch):
    monkeypatch.setattr(P, "chat", fake_chat([v1_reply([9, 5, 5, 5, 5])]))
    assert not P.judge_point(CASE, P.JudgeConfig())["valid"]


def test_pairwise_order_mapping_and_flip(monkeypatch):
    # Judge always says "A" (pure position bias): X wins in order XY, Y wins in order YX -> flip, final tie.
    monkeypatch.setattr(P, "chat", fake_chat(['{"winner": "A"}', '{"winner": "A"}']))
    r = P.judge_pair(CASE, "x", "y", P.JudgeConfig())
    assert r["order_xy"] == "X" and r["order_yx"] == "Y" and r["flip"] and r["final"] == "tie"
    # Consistent preference for X: "A" in XY order, "B" in YX order.
    monkeypatch.setattr(P, "chat", fake_chat(['{"winner": "A"}', '{"winner": "B"}']))
    r = P.judge_pair(CASE, "x", "y", P.JudgeConfig())
    assert not r["flip"] and r["final"] == "X"


def test_rrf_fuses_and_rewards_agreement():
    assert rrf([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"   # 2nd in both lists beats 1st in one
    assert set(rrf([["a"], ["d"]])) == {"a", "d"}


class _Tok:  # whitespace tokenizer with offsets, mimicking the HF fast-tokenizer API we use
    def __call__(self, text, **kw):
        import re
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


def test_chunking_window_overlap_and_coverage():
    text = " ".join(f"w{i:03d}" for i in range(50))
    chunks = chunk_text(text, _Tok(), size=20, overlap=5)
    assert chunks[0].split()[0] == "w000" and len(chunks[0].split()) == 20
    assert chunks[1].split()[0] == "w015"                    # step = size - overlap
    assert chunks[-1].split()[-1] == "w049"                  # nothing dropped at the end
    with pytest.raises(ValueError):
        chunk_text(text, _Tok(), size=10, overlap=10)


def test_cjk_citations_are_accepted_but_unknown_numbers_are_not():
    from rag.core import normalize_citations
    assert normalize_citations("First proposed in 2020【1】.") == "First proposed in 2020[1]."
    assert normalize_citations("x 【 12 】 y") == "x [12] y"
    assert normalize_citations("no citation here") == "no citation here"


def test_pair_winner_nested_in_criteria_is_read():
    from judge.pipeline import _winner
    assert _winner({"criteria": {"correctness": {"winner": "A"}, "winner": "b"}}) == "B"
    assert _winner({"winner": "tie", "criteria": {"winner": "A"}}) == "TIE"   # top level wins
    assert _winner({"criteria": {}}) is None
