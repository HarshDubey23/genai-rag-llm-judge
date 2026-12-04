import math

import pytest

from common.jsonfix import parse_json_object
from common.metrics import (cohen_kappa, context_precision, exact_match, hit_at_k, ndcg_at_k, percentile,
                            precision_at_k, recall_at_k, reciprocal_rank, token_f1)

RANKED = ["a", "b", "c", "d", "e"]


def test_ir_metrics_hand_computed():
    rel = {"b", "d", "z"}  # z is relevant but never retrieved
    assert hit_at_k(RANKED, rel, 5) == 1.0
    assert hit_at_k(RANKED, rel, 1) == 0.0
    assert recall_at_k(RANKED, rel, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(RANKED, rel, 5) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, rel, 5) == pytest.approx(dcg / idcg)
    assert precision_at_k(RANKED, rel, 5) == pytest.approx(0.4)
    assert context_precision(RANKED, rel, 5) == pytest.approx((1 / 2 + 2 / 4) / 2)


def test_ir_metrics_edges():
    assert ndcg_at_k(RANKED, {"a"}, 5) == 1.0          # perfect ranking
    assert reciprocal_rank(RANKED, {"q"}, 5) == 0.0     # nothing relevant retrieved
    assert recall_at_k(RANKED, set(), 5) == 0.0          # no relevant set: defined as 0
    assert context_precision(RANKED, {"e"}, 3) == 0.0   # relevant beyond the cutoff does not count


def test_answer_overlap():
    assert exact_match("The 2020.", "2020") == 1.0
    assert token_f1("restart recovers 44-66%", "44-66%") == pytest.approx(2 * (1 / 3) * 1 / (1 / 3 + 1))
    assert token_f1("", "") == 1.0


def test_kappa_and_percentile():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(101)), 95) == 95


@pytest.mark.parametrize("raw,how", [
    ('{"score": 4}', "direct"),
    ('```json\n{"score": 4}\n```', "direct"),
    ('Sure! Here is my verdict: {"score": 4, "why": "ok"} Hope it helps', "extracted"),
    ('{"score": 4, "items": [1, 2,],}', "trailing_comma_fixed"),
    ("{'score': 4, 'pass': true}", "python_literal"),
    ('{"why": "uses } and { inside", "score": 3}', "direct"),
])
def test_json_recovery(raw, how):
    obj, got = parse_json_object(raw)
    assert obj is not None and obj.get("score") in (3, 4) and got == how


def test_json_unrecoverable():
    assert parse_json_object("score: four out of five") == (None, "unparseable")
    assert parse_json_object('{"score": 4') == (None, "unparseable")  # truncated


def test_replay_reuses_logged_call_only_for_same_tag_and_request(tmp_path, monkeypatch):
    import common.llm as llm
    calls = []
    monkeypatch.setattr(llm, "_post", lambda base, key, body: calls.append(body) or
                        {"choices": [{"message": {"content": f"live{len(calls)}"}}], "usage": {}})
    monkeypatch.setenv("LLM_API_KEY", "test")
    log = tmp_path / "calls.jsonl"
    msgs = [{"role": "user", "content": "q"}]
    assert llm.chat("m", msgs, log_path=log, tag="t:r0")["text"] == "live1"
    monkeypatch.setenv("LLM_REPLAY", "1")
    llm._cache.clear()
    assert llm.chat("m", msgs, log_path=log, tag="t:r0")["text"] == "live1"   # replayed, no new call
    assert llm.chat("m", msgs, log_path=log, tag="t:r1")["text"] == "live2"   # different run tag -> live call
    assert len(calls) == 2 and len(log.read_text().splitlines()) == 2


def test_replay_only_works_without_keys_and_stops_on_miss(tmp_path, monkeypatch):
    import json
    import common.llm as llm

    monkeypatch.setenv("LLM_REPLAY", "only")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "_post", lambda *args: pytest.fail("offline replay made a network request"))
    messages = [{"role": "user", "content": "question"}]
    request = {"model": "gemini-test", "messages": messages, "temperature": 0.0, "max_tokens": 700}
    record = {"tag": "recorded", "request": request, "latency_ms": 12,
              "raw_response": {"choices": [{"message": {"content": "recorded answer"}}]}}
    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert llm.chat("gemini-test", messages, log_path=log, tag="recorded")["text"] == "recorded answer"
    with pytest.raises(RuntimeError, match="No recorded response"):
        llm.chat("gemini-test", messages, log_path=log, tag="missing")
    assert len(log.read_text().splitlines()) == 1


def test_under_closed_object_is_completed_not_guessed():
    from common.jsonfix import parse_json_object
    obj, how = parse_json_object('{"criteria": {"c": {"winner": "tie"}, "winner": "B", "rationale": "x"}')
    assert how == "closed_braces" and obj["criteria"]["winner"] == "B"
    assert parse_json_object('{"a": "unterminated string')[0] is None   # never invent a closing quote
    assert parse_json_object("no json at all")[0] is None
