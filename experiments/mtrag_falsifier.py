"""H2 falsifier (lane mtrag-turns): a rewrite file whose every rewrite is the task's own last turn must
reproduce the committed ``lastturn-dense`` scores exactly, through the same ``variant_texts`` / ``turns``
path the ``rewrite-claude`` runs use. Writes nothing under results/ (the fake file goes to a temp dir).

Usage (repo root):  RAGEXP_CORPUS=mtrag/<domain> PYTHONPATH=. python experiments/mtrag_falsifier.py
"""
import json
import tempfile
from dataclasses import replace
from pathlib import Path

from ragexp import paths, runs
from ragexp.check import compare_scores
from ragexp.data import Query, load_corpus
from ragexp.methods import Dense
from ragexp.runs import evaluate_run
from ragexp.turns import sha256_file, variant_texts

corpus = load_corpus(paths.CORPUS)
tag = "|user|: "
fake = {"rewrites": {q.query_id: {"reworded": corpus.released["lastturn"][q.query_id][len(tag):], "class": "fake"}
                     for q in corpus.queries}}
assert all(corpus.released["lastturn"][q.query_id].startswith(tag) for q in corpus.queries)
path = Path(tempfile.mkdtemp()) / "rewrite-claude.json"
path.write_text(json.dumps(fake))
texts = variant_texts(corpus, "rewrite-claude", sha256_file(path), rewrites_path=path)
assert texts == corpus.released["lastturn"]
got = evaluate_run(corpus, Dense().rank(replace(corpus, queries=[Query(q.query_id, texts[q.query_id]) for q in corpus.queries])),
                   recall_ks=(5, 10, 50), ndcg_ks=(10,))
bad = compare_scores(runs.load_scores("lastturn-dense"), got)
print(f"{paths.CORPUS}: H2 falsifier {'OK' if not bad else 'FAIL'}: {len(got)} tasks, {len(bad)} mismatches vs lastturn-dense")
