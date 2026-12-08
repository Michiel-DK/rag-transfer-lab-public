"""Lane mtrag-turns: query variants, history truncation, the Fig. 5 rewrite cache, the ``turns`` method. No network."""
import json

import pytest

from ragexp import turns
from ragexp.data import Doc, Query, Task, TurnsCorpus, _maybe_literal, _task, parent_doc_id, user_tag
from ragexp.methods import Bm25, Turns, get_method


def _corpus():
    t1 = Task(turn=1, multi_turn="N/A", messages=(("user", "what is a stock split"),))
    t2 = Task(turn=2, multi_turn="Follow-up", messages=(("user", "what is a stock split"),
                                                         ("agent", "a split divides each share"),
                                                         ("user", "why do companies do it")))
    docs = [Doc("d1", "", "a stock split divides shares"), Doc("d2", "", "companies split to lower the share price"),
            Doc("d3", "", "bonds pay coupons")]
    released = {
        "lastturn": {"c<::>1": user_tag("what is a stock split"), "c<::>2": user_tag("why do companies do it")},
        "questions": {"c<::>1": user_tag("what is a stock split"),
                      "c<::>2": user_tag("what is a stock split") + "\n" + user_tag("why do companies do it")},
        "rewrite-mixtral": {"c<::>1": user_tag("what is a stock split"), "c<::>2": user_tag("why do companies split stock")},
    }
    queries = [Query(q, released["lastturn"][q]) for q in ("c<::>1", "c<::>2")]
    return TurnsCorpus(docs=docs, queries=queries, qrels={"c<::>1": {"d1": 1}, "c<::>2": {"d2": 1}}, name="mtrag/test",
                       tasks={"c<::>1": t1, "c<::>2": t2}, released=released)


def test_turn1_strings_identical_across_released_and_history():
    c = _corpus()
    v = {a: turns.variant_texts(c, a) for a in ("lastturn", "questions", "history", "rewrite-mixtral")}
    assert len({v[a]["c<::>1"] for a in v}) == 1  # H1 by construction
    assert v["history"]["c<::>2"] == "|user|: what is a stock split\n|agent|: a split divides each share\n|user|: why do companies do it"


def test_left_truncate_keeps_the_tail_at_a_word_start():
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(turns.TOKENIZER)
    long = " ".join(f"word{i} unbelievablyhyphenated" for i in range(300)) + " |user|: final question here"
    out = turns.left_truncate(long, tokenizer=tok)
    ids = tok(out, add_special_tokens=False)["input_ids"]
    assert len(ids) <= turns.HISTORY_WORDPIECES
    assert long.endswith(out) and out.endswith("final question here")
    assert not tok.convert_ids_to_tokens(ids)[0].startswith("##")
    assert turns.left_truncate("short text", tokenizer=tok) == "short text"


@pytest.mark.parametrize("reply,expected", [
    ('{"class": "non-standalone", "reworded version": "Why do companies split stock?"}', ("Why do companies split stock?", "non-standalone")),
    ('Here: ```json\n{"class": "standalone", "reworded version": "  a   b "}\n```', ("a b", "standalone")),
    ('{"reworded version": ""}', None),
    ("no json at all", None),
    ('{"class": "x"}', None),
])
def test_parse_rewrite(reply, expected):
    assert turns.parse_rewrite(reply) == expected


def test_prompt_is_fig5_with_the_untruncated_history():
    c = _corpus()
    p = turns.render_prompt(c.tasks["c<::>2"])
    assert p.startswith("Given the following conversation, please reword the final utterance")
    assert p.endswith("|user|: why do companies do it\nASSISTANT:")
    assert "{{conversation}}" not in p


class FakeRewriter:
    model = "fake"

    def __init__(self, replies, cost=0.01):
        self.replies, self.cost, self.calls = list(replies), cost, 0

    def reply(self, prompt):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, {"model": "fake", "cost_usd": self.cost, "input_tokens": 1, "output_tokens": 1, "thinking_tokens": 0,
                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def test_build_rewrites_retries_falls_back_and_never_reruns(tmp_path):
    c = _corpus()
    path = tmp_path / "rw.json"
    rw = FakeRewriter(['{"class": "standalone", "reworded version": "what is a stock split"}',
                       "garbage", RuntimeError("boom"), "still garbage"])
    data = turns.build_rewrites(list(c.tasks.items()), rw, path, verbose=False)
    assert data["rewrites"]["c<::>1"]["reworded"] == "what is a stock split"
    assert data["rewrites"]["c<::>2"] is None and data["attempts"] == 4 and rw.calls == 4
    assert abs(data["spent_usd"] - 0.03) < 1e-9  # the raising call reports no cost
    again = FakeRewriter([])
    turns.build_rewrites(list(c.tasks.items()), again, path, verbose=False)
    assert again.calls == 0
    sha = turns.sha256_file(path)
    v = turns.variant_texts(c, "rewrite-claude", sha, rewrites_path=path)
    assert v["c<::>1"] == user_tag("what is a stock split")
    assert v["c<::>2"] == c.released["lastturn"]["c<::>2"]  # fallback
    with pytest.raises(ValueError, match="sha256"):
        turns.variant_texts(c, "rewrite-claude", "0" * 64, rewrites_path=path)


def test_budget_guard_stops_before_the_ceiling(tmp_path):
    c = _corpus()
    rw = FakeRewriter(['{"reworded version": "a"}'] * 5, cost=0.4)
    with pytest.raises(turns.BudgetExceeded):
        turns.build_rewrites(list(c.tasks.items()), rw, tmp_path / "rw.json", ceiling_usd=1.0, verbose=False)
    assert rw.calls == 1  # 0.4 + 3 x 0.4 > 1.0 after the first call
    data = json.loads((tmp_path / "rw.json").read_text())
    assert list(data["rewrites"]) == ["c<::>1"]
    with pytest.raises(turns.BudgetExceeded):
        turns.build_rewrites(list(c.tasks.items()), FakeRewriter([]), tmp_path / "other.json", ceiling_usd=1.0,
                             spent_elsewhere_usd=0.998, verbose=False)


def test_turns_method_only_swaps_query_text():
    c = _corpus()
    got = Turns(queries="rewrite-mixtral", retriever="bm25").rank(c)
    from dataclasses import replace
    swapped = replace(c, queries=[Query(q.query_id, c.released["rewrite-mixtral"][q.query_id]) for q in c.queries])
    assert got == Bm25().rank(swapped)
    assert Turns(queries="lastturn", retriever="bm25").rank(c) == Bm25().rank(c)


def test_turns_method_validates_and_records_params():
    with pytest.raises(ValueError):
        Turns(queries="nope")
    with pytest.raises(ValueError):
        Turns(retriever="splade")
    with pytest.raises(ValueError):
        Turns(queries="rewrite-claude")
    with pytest.raises(ValueError):
        Turns(queries="lastturn", rewrites_sha256="ab")
    p = get_method("turns", queries="history", retriever="rrf").params()
    assert p["queries"] == "history" and p["retriever"] == "rrf" and p["retriever_params"]["k"] == 60


def test_turns_refuses_a_plain_corpus():
    from ragexp.data import Corpus

    with pytest.raises(ValueError, match="conversation corpus"):
        Turns().rank(Corpus(docs=[], queries=[], qrels={}, name="fiqa"))


def test_loader_helpers():
    assert parent_doc_id("471123-0-798") == "471123"
    with pytest.raises(ValueError):
        parent_doc_id("abc-def")
    assert _maybe_literal("['Clarification']") == ["Clarification"]
    t = _task({"task_id": "x<::>2", "turn": "2", "Multi-Turn": "['Follow-up']",
               "input": "[{'speaker': 'user', 'text': 'a'}, {'speaker': 'agent', 'text': 'b'}, {'speaker': 'user', 'text': 'c'}]"})
    assert t == Task(2, "Follow-up", (("user", "a"), ("agent", "b"), ("user", "c")))
    with pytest.raises(ValueError):
        _task({"task_id": "x", "turn": "1", "Multi-Turn": [], "input": [{"speaker": "agent", "text": "b"}]})
