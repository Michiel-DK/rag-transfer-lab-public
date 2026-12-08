"""Lane fiqa-stemmed-bm25: the Porter (1980) stemmer, the Lucene stop set, the tuned BM25, and an unchanged ``bm25``.

No dataset, no model. The committed-source comparison reads git objects of this repo.
"""
import ast
import hashlib
import inspect
from pathlib import Path

import pytest

import ragexp.embed
import ragexp.methods as methods
import ragexp.retrieve as retrieve
from ragexp.data import Corpus, Doc, Query
from ragexp.methods import Bm25, Bm25Tuned, Dense, Rrf, describe, get_method
from ragexp.retrieve import bm25, bm25_tuned, build_bm25, build_bm25_tuned, rrf, tokenizer
from ragexp.stem import STOP_WORDS, measure, step1a, step1b, step1c, step2, step4, stem, tokenize_lucene

REPO = Path(__file__).resolve().parent.parent
# The commit that produced results/fiqa/scores/bm25.json (results/fiqa/manifests/bm25.json "repo.commit").
BM25_COMMIT = "5375eb182e5ee38663961be88722130ebbb9b10c"

# Porter (1980), the examples the paper gives as the output of the whole algorithm (or of a step whose
# word no later step changes).
FULL_STEMS = {
    "caresses": "caress", "ponies": "poni", "ties": "ti", "caress": "caress", "cats": "cat",
    "feed": "feed", "agreed": "agre", "plastered": "plaster", "bled": "bled", "motoring": "motor", "sing": "sing",
    "sized": "size", "hopping": "hop", "tanned": "tan", "falling": "fall", "hissing": "hiss", "fizzed": "fizz",
    "failing": "fail", "filing": "file", "happy": "happi", "sky": "sky", "generalization": "gener",
    "probate": "probat", "rate": "rate", "cease": "ceas", "controll": "control", "roll": "roll",
}
# Pairs the paper publishes as one step's output; later steps change them, so they are tested on that step.
STEP_PAIRS = [
    (step1b, "agreed", "agree"), (step1b, "conflated", "conflate"), (step1b, "troubled", "trouble"),
    (step2, "relational", "relate"), (step2, "conditional", "condition"), (step2, "rational", "rational"),
]
# The same five words through all five steps (hand-traced: step 4 and 5a strip what steps 1b / 2 left).
FULL_OF_STEP_PAIRS = {"conflated": "conflat", "troubled": "troubl", "relational": "relat", "conditional": "condit",
                      "rational": "ration"}


@pytest.mark.parametrize("word,expected", sorted(FULL_STEMS.items()))
def test_porter_published_full_stems(word, expected):
    assert stem(word) == expected


@pytest.mark.parametrize("step,word,expected", STEP_PAIRS, ids=[f"{s.__name__}-{w}" for s, w, _ in STEP_PAIRS])
def test_porter_published_step_outputs(step, word, expected):
    assert step(word) == expected


@pytest.mark.parametrize("word,expected", sorted(FULL_OF_STEP_PAIRS.items()))
def test_step_pairs_through_the_whole_algorithm(word, expected):
    assert stem(word) == expected


def test_porter_step_examples_beyond_the_brief():
    # Step 1a / 1c and step 4 examples from the paper; the longest-suffix rule in step 2 (rational does not
    # fall back to -tional), the (*S or *T) condition on -ion in step 4.
    assert [step1a(w) for w in ("caresses", "ponies", "ties", "caress", "cats")] == ["caress", "poni", "ti", "caress", "cat"]
    assert step1c("happy") == "happi" and step1c("sky") == "sky"
    assert [step4(w) for w in ("revival", "allowance", "inference", "airliner", "adjustable", "replacement",
                               "adoption", "homologou", "activate", "effective", "bowdlerize")] == [
        "reviv", "allow", "infer", "airlin", "adjust", "replac", "adopt", "homolog", "activ", "effect", "bowdler"]
    assert step4("communion") == "communion"  # -ion needs a stem ending in s or t
    assert stem("generalizations") == "gener" and stem("oscillators") == "oscil"


def test_measure_matches_the_paper():
    assert [measure(w) for w in ("tr", "ee", "tree", "y", "by")] == [0] * 5
    assert [measure(w) for w in ("trouble", "oats", "trees", "ivy")] == [1] * 4
    assert [measure(w) for w in ("troubles", "private", "oaten", "orrery")] == [2] * 4


def test_short_words_are_left_alone():
    assert stem("as") == "as" and stem("is") == "is" and stem("a") == "a"


def test_lucene_stop_set():
    assert len(STOP_WORDS) == 33
    assert STOP_WORDS == {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it", "no", "not",
        "of", "on", "or", "such", "that", "the", "their", "then", "there", "these", "they", "this", "to", "was", "will",
        "with",
    }


def test_tokenize_lucene_splits_drops_stops_and_stems():
    assert tokenize_lucene("Is it worth investing in Index Funds?") == ["worth", "invest", "index", "fund"]
    assert tokenize_lucene("taxes, taxed & TAXING; 401k-plans") == ["tax", "tax", "tax", "401k", "plan"]
    assert tokenize_lucene("don't") == ["don", "t"]  # the stated approximation of StandardTokenizer
    assert tokenize_lucene("The, and; of!") == []


# ── the tuned BM25 ────────────────────────────────────────────────────────

DOCS = [
    Doc("d1", "", "Investing in index funds and paying taxes on dividends."),
    Doc("d2", "", "The weather in Brussels is grey, and it rains."),
    Doc("d3", "", "An investment account: taxed dividends, invested funds."),
]
QUERIES = [Query("q1", "invest taxes"), Query("q2", "grey weather")]
CORPUS = Corpus(DOCS, QUERIES, {"q1": {"d1": 1}, "q2": {"d2": 1}})


def test_tuned_at_the_committed_settings_is_the_committed_bm25():
    index, ids = build_bm25(DOCS)
    expected = {q.query_id: bm25(q.text, index, ids) for q in QUERIES}
    assert Bm25Tuned(tokenizer="split", k1=1.5, b=0.75).rank(CORPUS) == expected
    tindex, tids = build_bm25_tuned(DOCS, tokenizer("split"), k1=1.5, b=0.75)
    assert list(tindex.get_scores("invest taxes".lower().split())) == list(index.get_scores("invest taxes".lower().split()))


def test_tuned_passes_k1_b_and_the_tokenizer_to_the_index():
    index, _ = build_bm25_tuned(DOCS, tokenize_lucene, k1=0.9, b=0.4)
    assert (index.k1, index.b, index.epsilon) == (0.9, 0.4, 0.25)
    assert "invest" in index.idf and "investing" not in index.idf and "the" not in index.idf


def test_stemmed_bm25_matches_inflected_query_terms():
    # Under split, "invest" and "taxes" match no token of d3 ("investment", "taxed"); stemmed they do.
    index, ids = build_bm25_tuned(DOCS, tokenize_lucene, k1=0.9, b=0.4)
    scores = dict(zip(ids, index.get_scores(tokenize_lucene("invest taxes"))))
    assert scores["d3"] > 0 and scores["d2"] == 0
    split_index, split_ids = build_bm25_tuned(DOCS, tokenizer("split"), k1=0.9, b=0.4)
    assert dict(zip(split_ids, split_index.get_scores("invest taxes".split())))["d3"] == 0
    assert bm25_tuned("invest taxes", index, ids, tokenize_lucene)[-1] == "d2"


def test_unknown_tokenizer_refuses():
    with pytest.raises(ValueError, match="tokenizer must be one of"):
        tokenizer("snowball")


def test_registered_arms_and_their_params():
    assert describe(get_method("bm25-params")) == {
        "name": "bm25-params", "class": "Bm25Tuned", "params": {"tokenizer": "split", "k1": 0.9, "b": 0.4, "epsilon": 0.25}}
    assert describe(get_method("bm25-stem")) == {
        "name": "bm25-stem", "class": "Bm25Tuned", "params": {"tokenizer": "lucene", "k1": 0.9, "b": 0.4, "epsilon": 0.25}}
    assert describe(get_method("rrf-stem"))["params"] == {
        "k": 60, "depth": 1000, "model": "sentence-transformers/all-MiniLM-L6-v2", "parts": ["dense", "bm25-stem"]}
    # check rebuilds a run as get_method(manifest["method"], **manifest["init_params"]): the recorded fields win
    assert get_method("rrf-stem", k=60, depth=1000, model="m", lexical="bm25-stem").lexical == "bm25-stem"


class FakeEmbedder:
    def __init__(self, model_name=None):
        self.model_name = model_name

    def encode(self, texts):
        import numpy as np

        m = np.zeros((len(texts), 26))
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    m[i, ord(ch) - 97] += 1
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_rrf_lexical_default_is_the_committed_fusion(monkeypatch):
    monkeypatch.setattr(ragexp.embed, "Embedder", FakeEmbedder)
    d, b = Dense().rank(CORPUS), Bm25().rank(CORPUS)
    assert Rrf().rank(CORPUS) == {q: rrf([d[q], b[q]], k=60, depth=1000) for q in d}
    s = get_method("bm25-stem").rank(CORPUS)
    assert get_method("rrf-stem").rank(CORPUS) == {q: rrf([d[q], s[q]], k=60, depth=1000) for q in d}


# ── the committed bm25 is untouched ───────────────────────────────────────


# sha256 of each segment as committed at BM25_COMMIT. Pinned (2026-12-07, public cut) instead of read with
# `git show`, so the test also runs in a checkout without this repository's history (the public cut has none).
# Re-derive: sha256 of _segment(`git show BM25_COMMIT:<path>`, <name>) in the private repo; all three matched HEAD 4076d17.
BM25_SEGMENT_SHA256 = {
    "Bm25": "f62781d72ed5769f09caab21e48e8d9fa4f6fb3d5598e8882bd116c181f5602f",
    "build_bm25": "e2dc33816adb904c0bee9d4cef11a7ed548e0d452b4c4e80066864c8fef7d5d3",
    "bm25": "d95ec86bf898c699cb0b0a7b3241c5c9dff1404ebde8649a8461bf103130b28f",
}


def _segment(source: str, name: str) -> str:
    """The top-level class or function ``name``, decorators included, as its exact source lines."""
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return "".join(source.splitlines(keepends=True)[start - 1 : node.end_lineno])
    raise AssertionError(f"{name} not found")


@pytest.mark.parametrize("module,path,name", [
    (methods, "ragexp/methods.py", "Bm25"),
    (retrieve, "ragexp/retrieve.py", "build_bm25"),
    (retrieve, "ragexp/retrieve.py", "bm25"),
])
def test_committed_bm25_source_is_byte_identical(module, path, name):
    now = _segment(Path(inspect.getsourcefile(module)).read_text(), name)
    assert hashlib.sha256(now.encode()).hexdigest() == BM25_SEGMENT_SHA256[name], f"{path}:{name} changed since {BM25_COMMIT}"
    assert now.startswith("@dataclass\nclass Bm25:") if name == "Bm25" else now.startswith(f"def {name}(")


def test_new_keys_are_run_only():
    # `check --all` on a corpus without these runs (WixQA, MTRAG) must not demand them; FiQA reaches them by manifest.
    assert {"bm25-params", "bm25-stem", "rrf-stem"} <= methods.RUN_ONLY
