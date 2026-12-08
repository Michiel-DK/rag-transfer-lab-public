"""Produce results/<corpus>/rerank/{dense_pool,llm_grades}.json: the LLM-judge sweep over the dense top-50.

rag-retrieval-lab's experiments/run_llm_judge.py, with two changes. (1) Only the query ids in a committed subset
file are graded (FiQA: predictions/fiqa-rerank-subset.json, 200 of 648). (2) Up to ``--workers`` calls run at
once. ``ClaudeCLIJudge`` (prompt, alias ``opus``, 350 chars per doc, parser) is the copied class, unchanged.
The checkpoint keeps ``rerank.sweep``'s contract: a query's pool is written to dense_pool.json before its
grades, and a graded query is never re-graded. A reply that fails to parse is retried (up to --retries),
and every retry is logged.
``--all`` grades every query of the corpus in query-file order (WixQA: all 200 of each set).
Usage (from the repo root, corpus env set):
    RAGEXP_CORPUS=fiqa python experiments/run_llm_judge.py --subset predictions/fiqa-rerank-subset.json
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from ragexp import paths
from ragexp.data import load_corpus
from ragexp.embed import Embedder
from ragexp.rerank import _RERANK_DIR, ClaudeCLIJudge, load_pool, load_sweep, save_pool
from ragexp.retrieve import dense

POOL_SIZE = 50
SWEEP_NAME = "llm_grades"


def main(subset, workers: int, retries: int) -> None:
    corpus = load_corpus(paths.CORPUS)
    want = [q.query_id for q in corpus.queries] if subset is None else json.load(open(subset))["query_ids"]
    emb = Embedder()
    doc_matrix = emb.encode([d.full for d in corpus.docs])
    qtext = {q.query_id: q.text for q in corpus.queries}
    pool = {q: dense(qtext[q], corpus.doc_ids, doc_matrix, emb)[:POOL_SIZE] for q in want}
    doc_texts = {d.doc_id: d.full for d in corpus.docs}

    recorded, done = load_pool("dense_pool"), load_sweep(SWEEP_NAME)
    for q in pool:
        if q in recorded and recorded[q] != pool[q]:
            raise ValueError(f"pool for {q} differs from the recorded one")
        if q in done and q not in recorded:
            raise ValueError(f"{q} graded without a recorded pool")
    todo = [q for q in want if q not in done]
    for q in todo:  # pools first, all of them, before any grade exists
        recorded[q] = list(pool[q])
    save_pool(recorded, "dense_pool")

    judge = ClaudeCLIJudge(model="opus")
    lock = threading.Lock()
    path = _RERANK_DIR / f"{SWEEP_NAME}.json"

    def grade(q):
        docs = [(d, doc_texts[d]) for d in pool[q]]
        for attempt in range(retries + 1):
            try:
                return q, {k: float(v) for k, v in judge.grade(qtext[q], docs).items()}, attempt
            except (ValueError, RuntimeError, json.JSONDecodeError) as e:
                print(f"retry {q} attempt {attempt}: {str(e)[:160]}", flush=True)
                last = e
        raise last

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(grade, q) for q in todo]):
            q, g, attempt = fut.result()
            with lock:
                done[q] = g
                path.write_text(json.dumps(done, indent=0, sort_keys=True))
                print(f"[{len(done)}/{len(want)}] {q} retries={attempt}", flush=True)
    print(f"done: {len(done)} queries graded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--subset")
    g.add_argument("--all", action="store_true", help="every query of the corpus")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    main(None if a.all else a.subset, a.workers, a.retries)
