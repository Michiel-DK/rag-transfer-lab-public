"""The method interface: one object per retrieval method, looked up by name.

A method has a ``name`` (its results/scores/<name>.json), ``params()`` (what it
was run with, recorded later by the run manifest) and ``rank(corpus)`` (query_id
-> ranked doc_ids for every query). Scoring stays in ``runs.evaluate_run``, so a
method cannot change the ruler.

Copied from rag-retrieval-lab (origin/master 94863d7) unchanged: bm25, dense, rrf. Added here:
``rerank-llm``, which rebuilds the LLM-judge rerank from its committed inputs (the dense pool
and the judge's grades, both under ``results/<corpus>/rerank/``) so ``check`` can re-derive it.
The NFCorpus-only methods (uibk-first-stage, gated-rerank, dense-prf) are not copied. Lane fiqa-hyde
ports ``dense-hyde`` from 035f8f6 (``dense-q2d`` is not ported). Lane fiqa-stemmed-bm25 adds
``bm25-params``, ``bm25-stem`` (``Bm25Tuned``) and ``rrf-stem`` (``Rrf`` with ``lexical``).

The free functions in ``ragexp.retrieve`` remain the implementation; these
classes only fix the call that produced each committed file.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, List, Optional, Protocol, runtime_checkable

from .data import Corpus

Rankings = Dict[str, List[str]]


@runtime_checkable
class Method(Protocol):
    name: str

    def params(self) -> Dict[str, object]: ...

    def rank(self, corpus: Corpus) -> Rankings: ...


@dataclass
class Bm25:
    """nb 03: BM25Okapi over title + body, lowercase whitespace tokens."""

    name: str = "bm25"

    def params(self) -> Dict[str, object]:
        return {}

    def rank(self, corpus: Corpus) -> Rankings:
        from .retrieve import bm25, build_bm25

        index, ids = build_bm25(corpus.docs)
        return {q.query_id: bm25(q.text, index, ids) for q in corpus.queries}


@dataclass
class Dense:
    """nb 02: cosine over unit-normalized embeddings of title + body."""

    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    name: str = "dense"

    def params(self) -> Dict[str, object]:
        return {"model": self.model}

    def rank(self, corpus: Corpus) -> Rankings:
        from .embed import Embedder
        from .retrieve import dense

        emb = Embedder(self.model)
        doc_matrix = emb.encode([d.full for d in corpus.docs])
        return {q.query_id: dense(q.text, corpus.doc_ids, doc_matrix, emb) for q in corpus.queries}


@dataclass
class Bm25Tuned:
    """Lane fiqa-stemmed-bm25: BM25Okapi with a chosen tokenizer and k1 / b (epsilon at rank_bm25's 0.25).

    ``tokenizer="split"`` is the committed ``bm25``'s ``text.lower().split()``; ``"lucene"`` is
    ``ragexp.stem.tokenize_lucene`` (a-z0-9 runs, Lucene's 33 English stop words out, Porter 1980).
    Registered twice: ``bm25-params`` (split, 0.9, 0.4) and ``bm25-stem`` (lucene, 0.9, 0.4), Bruch's
    k1 / b. At split, 1.5, 0.75 it is the committed ``bm25``. ``Bm25`` itself is left as committed.
    """

    tokenizer: str = "split"
    k1: float = 0.9
    b: float = 0.4
    epsilon: float = 0.25
    name: str = "bm25-params"

    def params(self) -> Dict[str, object]:
        return {"tokenizer": self.tokenizer, "k1": self.k1, "b": self.b, "epsilon": self.epsilon}

    def rank(self, corpus: Corpus) -> Rankings:
        from .retrieve import bm25_tuned, build_bm25_tuned, tokenizer

        tok = tokenizer(self.tokenizer)
        index, ids = build_bm25_tuned(corpus.docs, tok, k1=self.k1, b=self.b, epsilon=self.epsilon)
        return {q.query_id: bm25_tuned(q.text, index, ids, tok) for q in corpus.queries}


@dataclass
class Rrf:
    """nb 03: Reciprocal Rank Fusion of dense and a lexical parent. The committed run is depth=1000, lexical bm25.

    ``lexical`` names the registered lexical method (lane fiqa-stemmed-bm25 added it; the default
    ``"bm25"`` rebuilds the committed ``rrf`` unchanged, and ``rrf-stem`` is ``lexical="bm25-stem"``).
    """

    k: int = 60
    depth: Optional[int] = 1000
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    lexical: str = "bm25"
    name: str = "rrf"

    def params(self) -> Dict[str, object]:
        return {"k": self.k, "depth": self.depth, "model": self.model, "parts": ["dense", self.lexical]}

    def rank(self, corpus: Corpus) -> Rankings:
        from .retrieve import rrf

        d = Dense(self.model).rank(corpus)
        b = get_method(self.lexical).rank(corpus)
        return {q.query_id: rrf([d[q.query_id], b[q.query_id]], k=self.k, depth=self.depth) for q in corpus.queries}


@dataclass
class LlmRerank:
    """The nb 04 LLM-judge rerank, rebuilt from committed inputs only (no model call).

    ``results/<corpus>/rerank/<pool>.json`` holds each graded query's dense top-50 in rank order
    (the tie-break order); ``<grades>.json`` holds the judge's 0-3 grade per pooled doc. The ranking
    is ``rerank_by_scores(pool, grades)``: a permutation of the pool, so recall@50 = the pool's.
    Only graded queries are ranked, so a subset sweep scores on its subset. Every graded query
    must have a recorded pool of exactly ``pool_size`` docs.
    """

    pool: str = "dense_pool"
    grades: str = "llm_grades"
    pool_size: int = 50
    name: str = "rerank-llm"

    def params(self) -> Dict[str, object]:
        return {"pool": self.pool, "grades": self.grades, "pool_size": self.pool_size, "judge": "ClaudeCLIJudge(opus)"}

    def rank(self, corpus: Corpus) -> Rankings:
        from .rerank import load_pool, load_sweep, rerank_by_scores

        pool, grades = load_pool(self.pool), load_sweep(self.grades)
        if not grades:
            raise ValueError(f"no committed grades at results/<corpus>/rerank/{self.grades}.json")
        known = {q.query_id for q in corpus.queries}
        out: Rankings = {}
        for qid, g in grades.items():
            if qid not in known:
                raise ValueError(f"{qid} is graded but not a query of this corpus")
            ids = pool.get(qid)
            if ids is None or len(ids) != self.pool_size or set(g) != set(ids):
                raise ValueError(f"{qid}: pool missing, not {self.pool_size} docs, or graded docs differ from the pool")
            out[qid] = rerank_by_scores(ids, g)
        return out


@dataclass
class DenseHyde:
    """Lane fiqa-hyde: HyDE Eq. 8 at N = 1 (Gao et al., arXiv 2212.10496), ported from rag-retrieval-lab 035f8f6.

    v = normalise((f(q) + f(p)) / 2), f = the ``dense`` encoder (unit vectors, same cache),
    p = the query's committed model passage, then the same exact inner-product search as
    ``dense``. Reads only ``results/<corpus>/rewrite/generations.json``, pinned by ``sha256``
    (required: ``--param sha256=<hex>``). A query whose passage is ``None`` (failed call)
    gets its plain query vector, i.e. its ``dense`` ranking. No model call.
    """

    sha256: str = ""
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    name: str = "dense-hyde"

    def params(self) -> Dict[str, object]:
        return {"sha256": self.sha256, "model": self.model, "generations": "rewrite/generations.json"}

    def _passages(self, corpus: Corpus) -> Dict[str, Optional[str]]:
        from . import rewrite

        if not self.sha256:
            raise ValueError(f"{self.name} needs --param sha256=<hex> of {rewrite.GENERATIONS_FILE.name}")
        gens = rewrite.load_generations(rewrite.GENERATIONS_FILE, sha256=self.sha256)
        missing = [q.query_id for q in corpus.queries if q.query_id not in gens]
        if missing:
            raise ValueError(f"{len(missing)} queries have no generation entry, e.g. {missing[0]}")
        return gens

    def query_vector(self, emb, query: str, passage: Optional[str]):
        import numpy as np

        qv = emb.encode([query])[0]
        if passage is None:
            return qv
        v = (qv + emb.encode([passage])[0]) / 2
        return v / np.linalg.norm(v)

    def rank(self, corpus: Corpus) -> Rankings:
        import numpy as np

        from . import embed

        gens = self._passages(corpus)
        emb = embed.Embedder(self.model)
        doc_matrix = emb.encode([d.full for d in corpus.docs])
        ids = corpus.doc_ids
        return {q.query_id: [ids[i] for i in np.argsort(-(doc_matrix @ self.query_vector(emb, q.text, gens[q.query_id])))]
                for q in corpus.queries}


@dataclass
class Turns:
    """Lane mtrag-turns: one arm's query string per conversation turn, then an unchanged retriever.

    ``queries`` is the arm (``ragexp.turns.VARIANTS``); ``retriever`` is ``dense``, ``bm25`` or ``rrf``,
    built from this registry with its defaults, so the ranking code is the one every other run used.
    Only the query texts change (``dataclasses.replace`` on the corpus). ``rewrites_sha256`` pins the
    cached Claude rewrite file for ``queries="rewrite-claude"``. No model call.
    """

    queries: str = "lastturn"
    retriever: str = "dense"
    rewrites_sha256: str = ""
    name: str = "turns"

    def __post_init__(self):
        from .turns import VARIANTS

        if self.queries not in VARIANTS:
            raise ValueError(f"queries must be one of {list(VARIANTS)}, got {self.queries!r}")
        if self.retriever not in ("dense", "bm25", "rrf"):
            raise ValueError(f"retriever must be dense, bm25 or rrf, got {self.retriever!r}")
        if (self.queries == "rewrite-claude") != bool(self.rewrites_sha256):
            raise ValueError("rewrites_sha256 is required for queries=rewrite-claude and only for it")

    def params(self) -> Dict[str, object]:
        p: Dict[str, object] = {"queries": self.queries, "retriever": self.retriever,
                                "retriever_params": get_method(self.retriever).params()}
        if self.rewrites_sha256:
            p["rewrites_sha256"] = self.rewrites_sha256
        return p

    def query_texts(self, corpus: Corpus) -> Dict[str, str]:
        from .data import TurnsCorpus
        from .turns import variant_texts

        if not isinstance(corpus, TurnsCorpus):
            raise ValueError(f"turns needs a conversation corpus (mtrag/*, mtragun/*), got {corpus.name!r}")
        return variant_texts(corpus, self.queries, self.rewrites_sha256)

    def rank(self, corpus: Corpus) -> Rankings:
        from dataclasses import replace

        from .data import Query

        texts = self.query_texts(corpus)
        swapped = replace(corpus, queries=[Query(q.query_id, texts[q.query_id]) for q in corpus.queries])
        return get_method(self.retriever).rank(swapped)


REGISTRY: Dict[str, Callable[..., Method]] = {"bm25": Bm25, "dense": Dense, "rrf": Rrf, "rerank-llm": LlmRerank,
                                              "dense-hyde": DenseHyde, "turns": Turns,
                                              # lane fiqa-stemmed-bm25: committed under these keys on FiQA
                                              "bm25-params": partial(Bm25Tuned, tokenizer="split", name="bm25-params"),
                                              "bm25-stem": partial(Bm25Tuned, tokenizer="lucene", name="bm25-stem"),
                                              "rrf-stem": partial(Rrf, lexical="bm25-stem", name="rrf-stem"),
                                              # lane wixqa-hybrid-lucene: the Lucene analyzer at rank_bm25's k1 / b
                                              "bm25-lucene": partial(Bm25Tuned, tokenizer="lucene", k1=1.5, b=0.75, name="bm25-lucene"),
                                              "rrf-lucene": partial(Rrf, lexical="bm25-lucene", name="rrf-lucene")}
# Registered methods with no committed run under the registry key itself: every run of them is a
# named `ragexp run` with a manifest (dense-hyde's FiQA run is `hyde`), and `check --all` checks those
# runs, not the key.
# bm25-params, bm25-stem and rrf-stem are FiQA runs (lane fiqa-stemmed-bm25) with manifests: `check --all` on
# FiQA reaches them through the manifest half, and on other corpora it must not demand them.
RUN_ONLY: frozenset = frozenset({"dense-hyde", "turns", "bm25-params", "bm25-stem", "rrf-stem", "bm25-lucene", "rrf-lucene"})


def get_method(name: str, **params) -> Method:
    """Build a registered method. Unknown names list what exists."""
    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; registered: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](**params)


def describe(method: Method) -> Dict[str, object]:
    return {"name": method.name, "class": type(method).__name__, "params": method.params()}


__all__ = ["Method", "Rankings", "Bm25", "Bm25Tuned", "Dense", "Rrf", "LlmRerank", "DenseHyde", "REGISTRY", "RUN_ONLY", "get_method", "describe"]
