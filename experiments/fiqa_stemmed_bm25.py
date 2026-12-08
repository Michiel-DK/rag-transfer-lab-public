"""Lane fiqa-stemmed-bm25: every number in its LESSONS rows, from the committed score files plus the qrels.

Read-only. Reads results/fiqa/scores/{bm25,bm25-params,bm25-stem,dense,dense-cpu,rrf,rrf-cpu,rrf-stem}.json and
results/fiqa/query_order.json; the qrels through the sha-checked loader (for the split).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  levels     each run's means, with an independent 95% CI of the mean for the BM25 arms
  calib      bm25-stem NDCG@1000 / Recall@1000 vs Bruch T2 Lex (0.315 / 0.720), nDCG@10 vs BEIR BM25 0.236:
             inside the CI half-width or not (the baselines' test for dense)
  shares     bm25-params - bm25 (the parameters), bm25-stem - bm25-params (the tokenizer), bm25-stem - bm25
  decider    rrf-stem - dense (and - dense-cpu), rrf-stem - rrf (and - rrf-cpu), paired
  split      rrf-stem - dense nDCG@10 on queries with 1 relevant post vs 2+ (pre-registered, no direction)
  kill       bm25-stem NDCG@1000 at or below the untuned 0.2345
With --diag (rebuilds both indexes, about 2 x 2 min CPU; diagnostic, not evidence): vocabulary size and mean
tokens per document under split and lucene, the build-and-rank wall time of each tuned arm, and the harness\ncheck (the tuned method at split, k1 1.5, b 0.75 reproduces the committed bm25.json at tolerance 0).
Run from the repo root:  RAGEXP_CORPUS=fiqa PYTHONPATH=. <venv python> experiments/fiqa_stemmed_bm25.py [--diag]
"""
import json
import sys
import time

from ragexp import paths, runs
from ragexp.data import load_corpus
from ragexp.metrics import independent_ci, paired_bootstrap

assert paths.CORPUS == "fiqa", "set RAGEXP_CORPUS=fiqa"
METRICS = ("ndcg@10", "recall@50", "recall@100", "ndcg@1000", "recall@1000")
LEX = {"ndcg@1000": 0.315, "recall@1000": 0.720, "ndcg@10": 0.236}  # Bruch T2 Lex; BEIR T2 BM25 nDCG@10
order = json.loads((paths.RESULTS_DIR / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("bm25", "bm25-params", "bm25-stem", "dense", "dense-cpu", "rrf", "rrf-cpu", "rrf-stem")
     if (runs._SCORES / f"{n}.json").is_file()}
c = load_corpus("fiqa")
nrel = {q: len(c.relevant_ids(q)) for q in order}


def vec(name, metric, ids):
    return [S[name][q][metric] for q in ids]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def pb(a, b, metric, ids=order, label=""):
    if a not in S or b not in S:
        print(f"  {label}{b} - {a}  {metric}: missing run")
        return None
    d, ci, p = paired_bootstrap(vec(a, metric, ids), vec(b, metric, ids), n_resamples=10_000, seed=42)
    where = "above 0" if ci[0] > 0 else "below 0" if ci[1] < 0 else "includes 0"
    print(f"  {label}{b} - {a}  {metric:<11} n={len(ids):>3}  {mean(vec(a, metric, ids)):.4f} -> {mean(vec(b, metric, ids)):.4f}"
          f"  delta {d:+.4f}  CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  CI {where}")
    return d, ci


print(f"queries {len(order)}; 1 relevant: {sum(v == 1 for v in nrel.values())}, 2+: {sum(v >= 2 for v in nrel.values())}")

print("levels (means; independent 95% CI for the BM25 arms)")
for n in S:
    row = "  ".join(f"{m} {mean(vec(n, m, order)):.4f}" for m in METRICS)
    print(f"  {n:<12} {row}")
for n in ("bm25", "bm25-params", "bm25-stem"):
    if n in S:
        for m in ("ndcg@10", "ndcg@1000", "recall@1000"):
            mu, ci = independent_ci(vec(n, m, order), n_resamples=10_000, seed=42)
            print(f"  {n:<12} {m:<11} {mu:.4f}  CI [{ci[0]:.4f}, {ci[1]:.4f}]  half-width {(ci[1] - ci[0]) / 2:.4f}")

print("calib: bm25-stem vs Bruch T2 Lex (NDCG@1000 0.315, Recall@1000 0.720) and BEIR BM25 nDCG@10 0.236")
if "bm25-stem" in S:
    for m, ref in LEX.items():
        mu, ci = independent_ci(vec("bm25-stem", m, order), n_resamples=10_000, seed=42)
        hw = (ci[1] - ci[0]) / 2
        print(f"  bm25-stem {m:<11} {mu:.4f}  ref {ref:.3f}  gap {mu - ref:+.4f}  half-width {hw:.4f}  "
              f"{'within CI half-width' if abs(mu - ref) <= hw else 'MISS beyond CI half-width'}")

print("shares (paired, all 648)")
shares = {}
for a, b in (("bm25", "bm25-params"), ("bm25-params", "bm25-stem"), ("bm25", "bm25-stem")):
    for m in METRICS:
        r = pb(a, b, m)
        if r is not None:
            shares[(a, b, m)] = r[0]
if ("bm25", "bm25-params", "ndcg@1000") in shares and ("bm25-params", "bm25-stem", "ndcg@1000") in shares:
    p_, t_ = shares[("bm25", "bm25-params", "ndcg@1000")], shares[("bm25-params", "bm25-stem", "ndcg@1000")]
    tot = shares[("bm25", "bm25-stem", "ndcg@1000")]
    # no ratio: the parameters' share can be a null near 0, which makes tokenizer / parameters meaningless
    print(f"  NDCG@1000 parameters' share {p_:+.4f}, tokenizer's share {t_:+.4f}; "
          f"of the total {tot:+.4f}: parameters {p_ / tot:.0%}, tokenizer {t_ / tot:.0%} (read the CIs above)")

print("decider and rrf comparisons (paired, all 648)")
for a in ("dense", "dense-cpu", "rrf", "rrf-cpu"):
    for m in METRICS:
        pb(a, "rrf-stem", m)
if "rrf-stem" in S and "bm25-stem" in S:
    for m in ("ndcg@10", "ndcg@1000"):
        pb("bm25-stem", "rrf-stem", m)

print("split (pre-registered, no direction): rrf-stem - dense nDCG@10, 1 relevant post vs 2+")
for label, keep in (("1 rel", lambda q: nrel[q] == 1), ("2+ rel", lambda q: nrel[q] >= 2)):
    ids = [q for q in order if keep(q)]
    pb("dense", "rrf-stem", "ndcg@10", ids, f"[{label}] ")
if "rrf-stem" in S:
    up = sum(S["rrf-stem"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in order)
    dn = sum(S["rrf-stem"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in order)
    print(f"  per query nDCG@10 rrf-stem vs dense: up {up}, down {dn}, same {len(order) - up - dn}")

if "bm25-stem" in S:
    v = mean(vec("bm25-stem", "ndcg@1000", order))
    print(f"kill: bm25-stem NDCG@1000 {v:.4f} vs untuned {mean(vec('bm25', 'ndcg@1000', order)):.4f} -> "
          f"{'FIRES' if v <= mean(vec('bm25', 'ndcg@1000', order)) else 'does not fire'}")

if "--diag" in sys.argv:
    from ragexp.methods import get_method
    from ragexp.retrieve import tokenizer

    print("diag (not evidence)")
    for name in ("split", "lucene"):
        tok = tokenizer(name)
        t0 = time.perf_counter()
        toks = [tok(d.full) for d in c.docs]
        dt = time.perf_counter() - t0
        vocab = {t for ts in toks for t in ts}
        print(f"  {name:<6} vocabulary {len(vocab):,}  mean tokens/doc {sum(map(len, toks)) / len(toks):.1f}  "
              f"tokenise {dt:.1f}s")
    from ragexp.check import compare_scores
    from ragexp.methods import Bm25Tuned

    ks = json.loads((paths.RESULTS_DIR / "manifests" / "bm25.json").read_text())["eval"]
    got = runs.evaluate_run(c, Bm25Tuned(tokenizer="split", k1=1.5, b=0.75).rank(c),
                            recall_ks=ks["recall_ks"], ndcg_ks=ks["ndcg_ks"])
    mm = compare_scores(S["bm25"], got, ndcg_tol=0.0)
    print(f"  harness check: Bm25Tuned(split, 1.5, 0.75) vs committed bm25.json: {len(got)} queries, "
          f"{len(mm)} mismatches at tolerance 0")
    for n in ("bm25-params", "bm25-stem"):
        t0 = time.perf_counter()
        get_method(n).rank(c)
        print(f"  {n:<12} build + rank 648 queries: {time.perf_counter() - t0:.1f}s")
