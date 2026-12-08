"""Method interface on a toy corpus. Exact reproduction of committed runs is in test_integration."""
import numpy as np
import pytest

import ragexp.embed
from ragexp.data import Corpus, Doc, Query
from ragexp.methods import Bm25, Dense, Method, Rrf, describe, get_method
from ragexp.retrieve import bm25, build_bm25, rrf

DOCS = [
    Doc("d1", "statins", "cholesterol statin drugs and cancer risk"),
    Doc("d2", "weather", "the weather in brussels is grey"),
    Doc("d3", "diet", "vegetables fibre and cholesterol"),
]
QUERIES = [Query("q1", "statin cholesterol"), Query("q2", "grey weather")]
CORPUS = Corpus(DOCS, QUERIES, {"q1": {"d1": 2}, "q2": {"d2": 1}})


class FakeEmbedder:
    """Bag-of-letters vectors: deterministic, normalized, no model download."""

    def __init__(self, model_name=None):
        self.model_name = model_name

    def encode(self, texts):
        m = np.zeros((len(texts), 26))
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    m[i, ord(ch) - 97] += 1
        return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.fixture
def fake_emb(monkeypatch):
    monkeypatch.setattr(ragexp.embed, "Embedder", FakeEmbedder)


def test_registered_methods_satisfy_protocol(fake_emb):
    for name in ("bm25", "dense", "rrf"):
        m = get_method(name)
        assert isinstance(m, Method) and m.name == name
        r = m.rank(CORPUS)
        assert set(r) == {"q1", "q2"}
        assert all(sorted(v) == ["d1", "d2", "d3"] for v in r.values())


def test_bm25_method_is_the_free_function():
    index, ids = build_bm25(DOCS)
    assert Bm25().rank(CORPUS) == {q.query_id: bm25(q.text, index, ids) for q in QUERIES}


def test_rrf_method_fuses_dense_then_bm25(fake_emb):
    d, b = Dense().rank(CORPUS), Bm25().rank(CORPUS)
    got = Rrf(depth=2).rank(CORPUS)
    assert got == {q: rrf([d[q], b[q]], k=60, depth=2) for q in d}


def test_defaults_match_committed_runs():
    # rrf.json is nb 03's depth=1000 config; dense.json is MiniLM-L6.
    assert describe(get_method("rrf"))["params"] == {
        "k": 60, "depth": 1000, "model": "sentence-transformers/all-MiniLM-L6-v2", "parts": ["dense", "bm25"],
    }
    assert get_method("dense").params() == {"model": "sentence-transformers/all-MiniLM-L6-v2"}


def test_unknown_method_lists_registry():
    with pytest.raises(KeyError, match="registered: bm25, bm25-lucene, bm25-params, bm25-stem, dense, dense-hyde, rerank-llm, rrf, rrf-lucene, rrf-stem, turns"):
        get_method("colbert")


# ── dense-hyde (lane fiqa-hyde, ported from rag-retrieval-lab 035f8f6): a committed model passage per query ──

import json

import ragexp.rewrite
from ragexp.manifest import init_params
from ragexp.methods import DenseHyde
from ragexp.rewrite import sha256_file


@pytest.fixture
def gens_file(tmp_path, monkeypatch):
    def write(passages):
        path = tmp_path / "generations.json"
        path.write_text(json.dumps({"generations": {q: (None if p is None else {"passage": p}) for q, p in passages.items()}}))
        monkeypatch.setattr(ragexp.rewrite, "GENERATIONS_FILE", path)
        return sha256_file(path)
    return write


def test_hyde_with_the_query_as_passage_reproduces_dense(fake_emb, gens_file):
    sha = gens_file({q.query_id: q.text for q in QUERIES})
    assert DenseHyde(sha256=sha).rank(CORPUS) == Dense().rank(CORPUS)


def test_failed_generation_falls_back_to_dense(fake_emb, gens_file):
    sha = gens_file({q.query_id: None for q in QUERIES})
    assert DenseHyde(sha256=sha).rank(CORPUS) == Dense().rank(CORPUS)


def test_hyde_averages_query_and_passage_vectors(fake_emb, gens_file):
    sha = gens_file({"q1": "grey weather brussels", "q2": "vegetables"})
    e = FakeEmbedder()
    docs = e.encode([d.full for d in DOCS])
    expected = {}
    for q, p in (("q1", "grey weather brussels"), ("q2", "vegetables")):
        v = e.encode([dict((x.query_id, x.text) for x in QUERIES)[q]])[0] + e.encode([p])[0]
        v /= np.linalg.norm(v)
        expected[q] = [DOCS[i].doc_id for i in np.argsort(-(docs @ v))]
    assert DenseHyde(sha256=sha).rank(CORPUS) == expected
    assert expected != Dense().rank(CORPUS)  # the passage moved at least one ranking


def test_hyde_refuses_a_changed_or_unpinned_file(fake_emb, gens_file):
    gens_file({q.query_id: "x" for q in QUERIES})
    with pytest.raises(ValueError, match="changed"):
        DenseHyde(sha256="0" * 64).rank(CORPUS)
    with pytest.raises(ValueError, match="sha256"):
        DenseHyde().rank(CORPUS)
    gens_file({"q1": "x"})  # q2 missing
    with pytest.raises(ValueError, match="no generation entry"):
        DenseHyde(sha256=sha256_file(ragexp.rewrite.GENERATIONS_FILE)).rank(CORPUS)


def test_hyde_defaults_and_relative_generations_path():
    m = get_method("dense-hyde", sha256="ab")
    assert isinstance(m, DenseHyde) and m.name == "dense-hyde"
    assert init_params(m) == {"sha256": "ab", "model": "sentence-transformers/all-MiniLM-L6-v2"}
    assert m.params()["generations"] == "rewrite/generations.json"  # corpus-relative: same in a worktree and main


def test_lucene_keys_at_rank_bm25_parameters():
    # lane wixqa-hybrid-lucene: the Lucene analyzer at rank_bm25's own k1 1.5 / b 0.75, and RRF of dense with it.
    from ragexp import methods

    assert get_method("bm25-lucene").params() == {"tokenizer": "lucene", "k1": 1.5, "b": 0.75, "epsilon": 0.25}
    assert get_method("bm25-lucene").name == "bm25-lucene"
    assert get_method("rrf-lucene").lexical == "bm25-lucene"
    assert get_method("rrf-lucene").name == "rrf-lucene"
    assert {"bm25-lucene", "rrf-lucene"} <= methods.RUN_ONLY
