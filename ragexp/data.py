"""Corpus loaders: one per second corpus, all behind the same ``Corpus`` / ``Doc`` / ``Query`` shape.

The shape is rag-retrieval-lab's (NFCorpus), copied so its methods and its ruler run here unchanged.
Each loader fetches its corpus into its own directory under ``RAGEXP_DATA`` (default
``~/.cache/rag-transfer-lab/<corpus>``), checks a pinned sha256 for the archive and for every file it
reads, and refuses on any mismatch. The data stays out of git.

Corpora:

- ``fiqa``: FiQA-2018, BEIR packaging (Thakur et al., arXiv 2104.08663; source data Maia et al., WWW'18).
  Test split: 648 queries, 57,638 answer posts, 1,706 qrels, all grade 1 (implicit: a question's
  answer posts, not assessor judgments). No titles (BEIR Table 1), so ``Doc.full`` is the post text.
  The BEIR paper's source URL is the UKP server below. Shas were recorded on the first download,
  2026-11-17 (`lab-rag-fiqa-baselines`); ``qrels/test.tsv`` matches the HF ``BeIR/fiqa-qrels`` file
  the scope lane counted (6adc2a64...).
- ``wixqa/expertwritten`` (primary) and ``wixqa/simulated`` (secondary, never pooled with the primary): WixQA
  (Cohen et al., arXiv 2505.08643; MIT licence for the KB and the datasets), from the ``Wix/WixQA`` HF dataset.
  One KB of 6,221 help-centre articles (``Doc.full`` = title + contents; ``contents`` already starts with the
  title, so the title appears twice, as the lane spec asks) and two 200-question test files. The files carry
  no query id, so the id is the 0-based line position: ``ew-000``..``ew-199`` and ``sim-000``..``sim-199``.
  Qrels are each question's ``article_ids`` at grade 1 (the articles the expert or the distiller used for
  the answer), implicit 0 elsewhere. Each file sits in its own directory; shas recorded 2026-11-17
  (`lab-rag-wixqa-baselines`) and equal to the ones the scope lane (rag-retrieval-lab PR #55) pinned.

- ``mtrag/<domain>`` (``fiqa``, ``govt``, ``cloud``): MTRAG (Katsis et al., arXiv 2501.03468), IBM/mt-rag-benchmark
  at a pinned commit, passage level (512-token passages, stride 100), one index per domain as the paper builds them.
  Queries: the released answerable retrieval tasks (``<d>_lastturn.jsonl`` ids, all with qrels, grade 1), text =
  the released last turn. The other released query files and each task's turn, Multi-Turn type and history ride
  along on the ``TurnsCorpus``, for ``ragexp.turns``. ``mtrag/fiqa-doc`` is the FiQA anchor: the same 180 FiQA tasks
  on the BEIR FiQA doc index (the ``fiqa`` loader), qrels collapsed to the parent doc id.
  ``mtragun/<domain>``: the released MTRAG-UN tasks that have qrels, held out (no released rewrite file).

Unjudged documents are implicitly 0: ``grades.get(doc_id, 0)``, never ``grades[doc_id]``.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full(self) -> str:
        """Title + body — the naive "just embed the whole thing" baseline."""
        return f"{self.title}\n\n{self.text}".strip()


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True)
class Corpus:
    docs: List[Doc]
    queries: List[Query]
    qrels: Dict[str, Dict[str, int]]  # query_id -> {doc_id: grade}
    name: str = "corpus"

    @property
    def doc_ids(self) -> List[str]:
        return [d.doc_id for d in self.docs]

    def relevant_ids(self, query_id: str, min_grade: int = 1) -> List[str]:
        """Doc ids graded >= min_grade for this query."""
        return [
            d for d, g in self.qrels.get(query_id, {}).items() if g >= min_grade
        ]

    def summary(self) -> str:
        n_judged = sum(len(v) for v in self.qrels.values())
        per_q = n_judged / len(self.queries) if self.queries else 0
        grades: Dict[int, int] = {}
        for v in self.qrels.values():
            for g in v.values():
                grades[g] = grades.get(g, 0) + 1
        return (
            f"{self.name}: {len(self.docs)} docs, {len(self.queries)} queries, "
            f"{n_judged} judgments ({per_q:.2f}/query), "
            f"grade distribution {dict(sorted(grades.items()))}"
        )


class ShaMismatch(ValueError):
    """A downloaded or extracted file is not the one the loader pins."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sha(path: Path, expected: str) -> None:
    got = sha256_file(path)
    if got != expected:
        raise ShaMismatch(f"{path}: sha256 {got}, expected {expected}")


def data_root(env: Optional[Dict[str, str]] = None) -> Path:
    env = os.environ if env is None else env
    override = env.get("RAGEXP_DATA", "").strip()
    return Path(override).expanduser() if override else Path.home() / ".cache" / "rag-transfer-lab"


# ── FiQA-2018 (BEIR) ──────────────────────────────────────────────────────

FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
FIQA_ZIP_SHA = "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02"
FIQA_FILE_SHAS = {
    "fiqa/corpus.jsonl": "ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517",
    "fiqa/queries.jsonl": "eede1e61d4a0188940239b53ebc2da91f577a6a34679c812d1eb9090c29877bc",
    "fiqa/qrels/test.tsv": "6adc2a640dcdd22bb8b3858f89107adef2a7c3db20a63550dfa7a0f71e379e44",
    "fiqa/qrels/dev.tsv": "03b27e547cd29dc721c3b93ce8ddd70df6b2d0ce954d8ef3659d386e8cd72c11",
    "fiqa/qrels/train.tsv": "e46a99529aa61b12e086a5c057e4e0ecaeda9502e53d5fe855efce778f1ec59a",
}


def fetch_fiqa(root: Optional[Path] = None) -> Path:
    """Download (once) and verify FiQA. Returns the extracted ``fiqa/`` parent directory.

    The archive goes into ``<root>/fiqa/``, created empty if it does not exist. Every file is
    sha-checked on every call, so a changed or corrupted cache refuses instead of scoring.
    """
    base = (root or data_root()) / "fiqa"
    zpath = base / "fiqa.zip"
    if not zpath.is_file():
        if base.exists() and any(base.iterdir()):
            raise FileExistsError(f"{base} is not empty but has no fiqa.zip; refusing to download into it")
        base.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FIQA_URL, zpath)
    check_sha(zpath, FIQA_ZIP_SHA)
    out = base / "extracted"
    if not out.is_dir():
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in Path(n).parts:
                    raise ValueError(f"unsafe path in fiqa.zip: {n}")
            z.extractall(out)
    for rel, sha in FIQA_FILE_SHAS.items():
        check_sha(out / rel, sha)
    return out


def parse_beir(root: Path, split: str = "test", name: str = "fiqa") -> Corpus:
    """Parse a BEIR folder (corpus.jsonl, queries.jsonl, qrels/<split>.tsv) into a ``Corpus``.

    Keeps only queries that have qrels in ``split`` (as the NFCorpus loader did), in
    queries.jsonl order. Docs keep corpus.jsonl order.
    """
    qrels: Dict[str, Dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    docs: List[Doc] = []
    with open(root / "corpus.jsonl") as f:
        for line in f:
            r = json.loads(line)
            docs.append(Doc(doc_id=str(r["_id"]), title=r.get("title") or "", text=r.get("text") or ""))
    queries: List[Query] = []
    with open(root / "queries.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if str(r["_id"]) in qrels:
                queries.append(Query(query_id=str(r["_id"]), text=r.get("text") or ""))
    return Corpus(docs=docs, queries=queries, qrels=qrels, name=name)


@lru_cache(maxsize=1)
def load_fiqa(split: str = "test") -> Corpus:
    return parse_beir(fetch_fiqa() / "fiqa", split=split, name="fiqa")


# ── WixQA (Wix help centre) ───────────────────────────────────────────────

WIXQA_URL = "https://huggingface.co/datasets/Wix/WixQA/resolve/main/"
# local dir -> (path in the HF dataset, sha256). Every file gets its own directory.
WIXQA_FILES = {
    "kb": ("wix_kb_corpus/wix_kb_corpus.jsonl", "46b852c60b85fb1828e7c6118bb56ba796eba99120a6b69c6b984c06e1c5e1fe"),
    "expertwritten": ("wixqa_expertwritten/test.jsonl", "a1bb6888a8394f980bc88f0d09b873fcd283ff4c9782600bc203f8103c2f1bad"),
    "simulated": ("wixqa_simulated/test.jsonl", "9a2b9f42c081467b3de5bd92511e770bca3cc7977f169526fd78dd3c985ac4a8"),
}
WIXQA_QID_PREFIX = {"expertwritten": "ew", "simulated": "sim"}


def fetch_wixqa_file(key: str, root: Optional[Path] = None) -> Path:
    """Download (once) and sha-check one WixQA file into ``<root>/wixqa/<key>/``. Refuses on a mismatch."""
    rel, sha = WIXQA_FILES[key]
    d = (root or data_root()) / "wixqa" / key
    path = d / Path(rel).name
    if not path.is_file():
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty but has no {path.name}; refusing to download into it")
        d.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WIXQA_URL + rel, path)
    check_sha(path, sha)
    return path


def parse_wixqa(kb_path: Path, qa_path: Path, prefix: str, name: str) -> Corpus:
    """KB jsonl (id, title, contents, ...) + QA jsonl (question, answer, article_ids) -> ``Corpus``.

    Query ids are ``<prefix>-<line position, 3 digits>``; queries keep file order, docs keep KB order.
    ``article_ids`` must be a list of KB ids: a missing id or a non-list refuses.
    """
    docs: List[Doc] = []
    with open(kb_path) as f:
        for line in f:
            r = json.loads(line)
            docs.append(Doc(doc_id=str(r["id"]), title=r.get("title") or "", text=r.get("contents") or ""))
    known = {d.doc_id for d in docs}
    if len(known) != len(docs):
        raise ValueError(f"{kb_path}: duplicate article ids")
    queries: List[Query] = []
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qa_path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            ids = r["article_ids"]
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"{qa_path} line {i}: article_ids is not a non-empty list: {ids!r}")
            missing = [a for a in ids if a not in known]
            if missing:
                raise ValueError(f"{qa_path} line {i}: article_ids not in the KB: {missing}")
            qid = f"{prefix}-{i:03d}"
            queries.append(Query(query_id=qid, text=r["question"]))
            qrels[qid] = {str(a): 1 for a in ids}
    return Corpus(docs=docs, queries=queries, qrels=qrels, name=name)


@lru_cache(maxsize=2)
def load_wixqa(split: str = "expertwritten") -> Corpus:
    if split not in WIXQA_QID_PREFIX:
        raise ValueError(f"unknown WixQA set {split!r}; known: {', '.join(WIXQA_QID_PREFIX)}")
    return parse_wixqa(fetch_wixqa_file("kb"), fetch_wixqa_file(split), WIXQA_QID_PREFIX[split], f"wixqa/{split}")

# ── MTRAG / MTRAG-UN (passage level) ───────────────────────────────────────

MTRAG_COMMIT = "e0970de1b1207c2a9506adf238e6e1a22037e38a"
MTRAG_URL = f"https://raw.githubusercontent.com/IBM/mt-rag-benchmark/{MTRAG_COMMIT}/"
MTRAG_DOMAINS = ("fiqa", "govt", "cloud")
MTRAG_FILE_SHAS = {
    "corpora/passage_level/fiqa.jsonl.zip": "59f7cf5b043abe007fdb6521eb281bf055524de4376466e9cb4808466e761ee9",
    "corpora/passage_level/govt.jsonl.zip": "09adcc5a1a8d11e362c66d7dbf0ef2ea338df4327d655102bf91ea8e258399f6",
    "corpora/passage_level/cloud.jsonl.zip": "a0c5427013c65556aeddfdc246dd6068f3a7fad08ce6ae7adddaa9e87aae246d",
    "mtrag-human/retrieval_tasks/fiqa/fiqa_lastturn.jsonl": "c491ac98e0ae1bc9f5db26e42fdcbb815ef7111b1fcf26794a7481d6c19ee2e6",
    "mtrag-human/retrieval_tasks/fiqa/fiqa_questions.jsonl": "d9a883e115e4412738f4ea01ce961e77cecc9b85039e6d351cd67d7e4e75fb8d",
    "mtrag-human/retrieval_tasks/fiqa/fiqa_rewrite.jsonl": "88706f60953539e3927b05e3e6c20b39e4d9211df9247cd7de4035ae50ac5f15",
    "mtrag-human/retrieval_tasks/govt/govt_lastturn.jsonl": "d24b26f4488f3416a84db8bb150b01095d0894b4274e3750f193ab4c38b09a75",
    "mtrag-human/retrieval_tasks/govt/govt_questions.jsonl": "29a956a20878d03d62d95108c6c51f7b27a2864a63acb7b066c48f6e8ad7e67f",
    "mtrag-human/retrieval_tasks/govt/govt_rewrite.jsonl": "d84cf9f1598875a5cd28616a6648155948072c27363a31c85a51050cf4078835",
    "mtrag-human/retrieval_tasks/cloud/cloud_lastturn.jsonl": "85851a3d24fd09d07b6817ad023604f42ed3313af34dc95431c039890ddda1cb",
    "mtrag-human/retrieval_tasks/cloud/cloud_questions.jsonl": "8c38d26821b2ef81de4b8fc9d1683391c063394a46bc7cd949bfa1b09ea1498e",
    "mtrag-human/retrieval_tasks/cloud/cloud_rewrite.jsonl": "f999821b4179bd900a8c06fcf849a895f2a1eb56adb6ae10b5bc95bb468c6a4c",
    "mtrag-human/retrieval_tasks/fiqa/qrels/dev.tsv": "a10ec0b5cba634d6c4ad02dd86de715a258ebd313dbcf5fa2d0a77bb0e121abc",
    "mtrag-human/retrieval_tasks/govt/qrels/dev.tsv": "46acb9b882297b6ff68978a56fd4ec57ea1c340cd604c62787a9ad69ac880d34",
    "mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv": "925635635bf0e60b20d8ea0b18160cff878897acf8e0bf54e7096cc0ade8bd3b",
    "mtrag-human/generation_tasks/reference.jsonl": "b3dde4076f9f692a99513e424a0a39f57591dbe45600a4c1017aaa7a7edcfaac",
    "mtragun-human/generation_tasks/reference.jsonl": "68053f709c928570718fd2c88455eccf974746f5bfa2206d7fd39b969acb21d4",
    "mtragun-human/retrieval_tasks/qrels/fiqa.tsv": "8a224221b72f4b93b5c068be5f7cfff668d50ecf6ec4971ef22f2f183ef54c21",
    "mtragun-human/retrieval_tasks/qrels/govt.tsv": "59903b16cbd28bd62910b1cde7dc325320a989f02f50c150c7a4ef3e96bdc691",
    "mtragun-human/retrieval_tasks/qrels/cloud.tsv": "4c9e5903b0c1a702ade78f3f3bb826712614d31095f40c91121a214de6d248bf",
}
MTRAG_EXTRACTED_SHAS = {
    "fiqa.jsonl": "6cf1843115e401b3b33233f34fa1534000095f81a5122508216f4c29df6fff04",
    "govt.jsonl": "97028065194dc147dabab114164ac4dd85af76f4363c684b0bd1fa63f94df7fb",
    "cloud.jsonl": "34e375cdcfda3efe96c603a7820eae0eb3df3e33dabddd566fca89288bd245f6",
}
MTRAG_PASSAGES = {"fiqa": 61022, "govt": 49607, "cloud": 72442}  # paper T2
MTRAG_TASKS = {"fiqa": 180, "govt": 201, "cloud": 188}  # answerable tasks with qrels
MTRAGUN_TASKS = {"fiqa": 58, "govt": 105, "cloud": 86}
# MTRAG-UN's reference.jsonl names the collection by domain (Cloud is "ibmcloud").
MTRAGUN_COLLECTION = {"fiqa": "fiqa", "govt": "govt", "cloud": "ibmcloud"}


@dataclass(frozen=True)
class Task:
    """One conversation turn: its 1-based turn number, Multi-Turn type and the messages up to and including it."""

    turn: int
    multi_turn: str  # "Follow-up" | "Clarification" | "N/A" (turn 1)
    messages: tuple  # ((speaker, text), ...), ending with the user turn being asked


@dataclass(frozen=True)
class TurnsCorpus(Corpus):
    """A ``Corpus`` whose queries are conversation turns. ``queries`` carry the last-turn text."""

    tasks: Dict[str, Task] = field(default_factory=dict)
    released: Dict[str, Dict[str, str]] = field(default_factory=dict)  # variant -> query_id -> text


def fetch_mtrag(rel: str, root: Optional[Path] = None) -> Path:
    """Download (once) and sha-check one pinned MTRAG file into ``<root>/mtrag/<rel>``. Refuses on a mismatch.

    ``<root>/mtrag/`` is created empty on first use; a file in it that the pins do not name refuses.
    """
    if rel not in MTRAG_FILE_SHAS:
        raise KeyError(f"{rel} is not a pinned MTRAG file")
    base = (root or data_root()) / "mtrag"
    if base.exists():
        known = set(MTRAG_FILE_SHAS) | {f"extracted/{n}" for n in MTRAG_EXTRACTED_SHAS}
        stray = [str(p.relative_to(base)) for p in base.rglob("*") if p.is_file() and str(p.relative_to(base)) not in known]
        if stray:
            raise FileExistsError(f"{base} holds files the MTRAG pins do not name (e.g. {stray[0]}); refusing")
    path = base / rel
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(MTRAG_URL + rel, tmp)
        try:
            check_sha(tmp, MTRAG_FILE_SHAS[rel])
        except ShaMismatch:
            tmp.unlink()
            raise
        tmp.rename(path)
    check_sha(path, MTRAG_FILE_SHAS[rel])
    return path


def fetch_mtrag_passages(domain: str, root: Optional[Path] = None) -> Path:
    """The extracted, sha-checked ``<domain>.jsonl`` passage file."""
    zpath = fetch_mtrag(f"corpora/passage_level/{domain}.jsonl.zip", root)
    name = f"{domain}.jsonl"
    out = zpath.parents[2] / "extracted" / name
    if not out.is_file():
        with zipfile.ZipFile(zpath) as z:
            if z.namelist() != [name]:
                raise ValueError(f"{zpath}: expected exactly [{name}], got {z.namelist()}")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(name + ".part")
            with z.open(name) as src, open(tmp, "wb") as dst:
                for block in iter(lambda: src.read(1 << 20), b""):
                    dst.write(block)
            tmp.rename(out)
    check_sha(out, MTRAG_EXTRACTED_SHAS[name])
    return out


def _jsonl_texts(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[str(r["_id"])] = r["text"]
    return out


def _qrels_tsv(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    return qrels


def _maybe_literal(v):
    """MTRAG-UN's reference.jsonl stores lists as Python-literal strings; MTRAG's as JSON lists."""
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def _task(row: dict) -> Task:
    msgs = tuple((str(m["speaker"]), str(m["text"])) for m in _maybe_literal(row["input"]))
    if not msgs or msgs[-1][0] != "user":
        raise ValueError(f"{row['task_id']}: input does not end with a user turn")
    mt = _maybe_literal(row["Multi-Turn"])
    return Task(turn=int(row["turn"]), multi_turn=str(mt[0]) if mt else "N/A", messages=msgs)


def _passages(domain: str) -> List[Doc]:
    docs: List[Doc] = []
    with open(fetch_mtrag_passages(domain)) as f:
        for line in f:
            r = json.loads(line)
            docs.append(Doc(doc_id=str(r["_id"]), title=r.get("title") or "", text=r.get("text") or ""))
    if len(docs) != MTRAG_PASSAGES[domain] or len({d.doc_id for d in docs}) != len(docs):
        raise ValueError(f"mtrag {domain}: {len(docs)} passages (expected {MTRAG_PASSAGES[domain]}, unique ids)")
    return docs


def _check_qrels_in_index(name: str, qrels: Dict[str, Dict[str, int]], docs: List[Doc]) -> None:
    ids = {d.doc_id for d in docs}
    missing = [t for q in qrels.values() for t in q if t not in ids]
    if missing:
        raise ValueError(f"{name}: {len(missing)} qrel targets not in the index, e.g. {missing[0]}")


def mtrag_tasks(domain: str) -> TurnsCorpus:
    """The answerable MTRAG tasks of one domain, without docs (cheap; the passages load in ``load_mtrag``)."""
    base = f"mtrag-human/retrieval_tasks/{domain}"
    released = {v: _jsonl_texts(fetch_mtrag(f"{base}/{domain}_{f}.jsonl"))
                for v, f in (("lastturn", "lastturn"), ("questions", "questions"), ("rewrite-mixtral", "rewrite"))}
    qrels = _qrels_tsv(fetch_mtrag(f"{base}/qrels/dev.tsv"))
    order = list(released["lastturn"])
    if any(set(v) != set(order) for v in released.values()) or set(qrels) != set(order):
        raise ValueError(f"mtrag {domain}: released query files and qrels disagree on task ids")
    if len(order) != MTRAG_TASKS[domain]:
        raise ValueError(f"mtrag {domain}: {len(order)} tasks, expected {MTRAG_TASKS[domain]}")
    tasks: Dict[str, Task] = {}
    with open(fetch_mtrag("mtrag-human/generation_tasks/reference.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["task_id"] in qrels:
                tasks[r["task_id"]] = _task(r)
    if set(tasks) != set(order):
        raise ValueError(f"mtrag {domain}: reference.jsonl lacks {len(set(order) - set(tasks))} tasks")
    queries = [Query(query_id=q, text=released["lastturn"][q]) for q in order]
    return TurnsCorpus(docs=[], queries=queries, qrels=qrels, name=f"mtrag/{domain}", tasks=tasks, released=released)


@lru_cache(maxsize=1)
def load_mtrag(domain: str) -> TurnsCorpus:
    t = mtrag_tasks(domain)
    docs = _passages(domain)
    _check_qrels_in_index(t.name, t.qrels, docs)
    return TurnsCorpus(docs=docs, queries=t.queries, qrels=t.qrels, name=t.name, tasks=t.tasks, released=t.released)


def parent_doc_id(passage_id: str) -> str:
    """``<docid>-<start>-<end>`` -> ``<docid>`` (FiQA doc ids are integers, so the split is unambiguous)."""
    doc, start, end = passage_id.rsplit("-", 2)
    if not (start.isdigit() and end.isdigit()):
        raise ValueError(f"not a passage id: {passage_id!r}")
    return doc


@lru_cache(maxsize=1)
def load_mtrag_fiqa_doc() -> TurnsCorpus:
    """FiQA anchor: MTRAG's 180 FiQA tasks on the BEIR FiQA doc index, qrels collapsed to the parent doc (grade 1)."""
    t = mtrag_tasks("fiqa")
    docs = load_fiqa().docs
    qrels = {q: {parent_doc_id(p): 1 for p in g} for q, g in t.qrels.items()}
    _check_qrels_in_index("mtrag/fiqa-doc", qrels, docs)
    return TurnsCorpus(docs=docs, queries=t.queries, qrels=qrels, name="mtrag/fiqa-doc", tasks=t.tasks, released=t.released)


def user_tag(text: str) -> str:
    """The released MTRAG query format: ``|user|: <text>``."""
    return f"|user|: {text}"


@lru_cache(maxsize=1)
def load_mtragun(domain: str) -> TurnsCorpus:
    """Held-out: the released MTRAG-UN tasks of one domain that have qrels. No released query files: the
    ``lastturn`` and ``questions`` texts are built in the MTRAG files' format (checked equal on MTRAG)."""
    qrels = _qrels_tsv(fetch_mtrag(f"mtragun-human/retrieval_tasks/qrels/{domain}.tsv"))
    tasks: Dict[str, Task] = {}
    order: List[str] = []
    with open(fetch_mtrag("mtragun-human/generation_tasks/reference.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["task_id"] in qrels:
                if r["Collection"] != MTRAGUN_COLLECTION[domain]:
                    raise ValueError(f"{r['task_id']}: collection {r['Collection']!r}, expected {MTRAGUN_COLLECTION[domain]!r}")
                tasks[r["task_id"]] = _task(r)
                order.append(r["task_id"])
    if set(order) != set(qrels) or len(order) != MTRAGUN_TASKS[domain]:
        raise ValueError(f"mtragun {domain}: {len(order)} tasks with qrels, expected {MTRAGUN_TASKS[domain]}")
    released = {
        "lastturn": {q: user_tag(tasks[q].messages[-1][1]) for q in order},
        "questions": {q: "\n".join(user_tag(t) for s, t in tasks[q].messages if s == "user") for q in order},
    }
    docs = _passages(domain)
    _check_qrels_in_index(f"mtragun/{domain}", qrels, docs)
    queries = [Query(query_id=q, text=released["lastturn"][q]) for q in order]
    return TurnsCorpus(docs=docs, queries=queries, qrels=qrels, name=f"mtragun/{domain}", tasks=tasks, released=released)


LOADERS: Dict[str, Callable[[], Corpus]] = {
    "fiqa": load_fiqa,
    "wixqa/expertwritten": lambda: load_wixqa("expertwritten"),
    "wixqa/simulated": lambda: load_wixqa("simulated"),
    **{f"mtrag/{d}": (lambda d=d: load_mtrag(d)) for d in MTRAG_DOMAINS},
    "mtrag/fiqa-doc": load_mtrag_fiqa_doc,
    **{f"mtragun/{d}": (lambda d=d: load_mtragun(d)) for d in MTRAG_DOMAINS},
}


def load_corpus(name: Optional[str]) -> Corpus:
    """The corpus a run or check scores against. ``name`` is ``paths.CORPUS`` (``--corpus`` / ``RAGEXP_CORPUS``)."""
    if not name:
        raise ValueError(f"no corpus selected: pass --corpus ({', '.join(sorted(LOADERS))}) or set RAGEXP_CORPUS")
    if name not in LOADERS:
        raise ValueError(f"unknown corpus {name!r}; known: {', '.join(sorted(LOADERS))}")
    return LOADERS[name]()
