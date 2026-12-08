"""MTRAG loader against the real, sha-pinned release (downloads ~60 MB on first use)."""
import pytest

pytestmark = pytest.mark.integration


def test_mtrag_counts_and_turn1_identity():
    from ragexp import data, turns

    n = t1 = 0
    for d in data.MTRAG_DOMAINS:
        c = data.load_mtrag(d)
        assert len(c.docs) == data.MTRAG_PASSAGES[d] and len(c.queries) == data.MTRAG_TASKS[d]
        for q in c.queries:
            task = c.tasks[q.query_id]
            # the released questions file is the user turns of reference.jsonl, in the released format
            assert c.released["questions"][q.query_id] == "\n".join(data.user_tag(t) for s, t in task.messages if s == "user")
            if task.turn == 1:
                t1 += 1
                assert len({c.released["lastturn"][q.query_id], c.released["questions"][q.query_id],
                            c.released["rewrite-mixtral"][q.query_id], turns.history_text(task)}) == 1
        n += len(c.queries)
    assert (n, t1) == (569, 74)


def test_fiqa_doc_anchor_collapses_to_beir_ids():
    from ragexp import data

    c = data.load_mtrag_fiqa_doc()
    assert len(c.docs) == 57638 and len(c.queries) == 180
    assert sum(len(v) for v in c.qrels.values()) == 532


def test_mtragun_heldout_counts():
    from ragexp import data

    assert [len(data.load_mtragun(d).queries) for d in data.MTRAG_DOMAINS] == [58, 105, 86]
