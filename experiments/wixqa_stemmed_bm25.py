"""Lane wixqa-stemmed-bm25: every number in its LESSONS rows, from the committed score files plus the qrels.

Read-only. For one WixQA set (RAGEXP_CORPUS = wixqa/expertwritten, the primary, or wixqa/simulated, the secondary, never
pooled) it reads results/<corpus>/scores/{bm25,bm25-params,bm25-stem,dense,rrf,rrf-stem}.json and
results/<corpus>/query_order.json; the qrels through the sha-checked loader (for the split).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  levels     each run's means (nDCG@10, recall@10, recall@50)
  shares     bm25-params - bm25 (the parameters), bm25-stem - bm25-params (the tokenizer), bm25-stem - bm25
  reopen     bm25-stem - dense: the WixQA reopen line's "within 0.05 of dense" (read on the point, delta >= -0.05)
  decider    rrf-stem - dense (the flip line: CI wholly above 0 / includes 0 / wholly below 0), rrf-stem - rrf
  split      rrf-stem - dense nDCG@10 on queries with 1 relevant article vs 2+ (pre-registered, no direction)
  kill       bm25-stem nDCG@10 at or below bm25's
With --diag (rebuilds both tuned indexes, CPU; diagnostic, not evidence): vocabulary size and mean tokens per article
under split and lucene, how many split tokens end in ':', '?', '.' or ',' (LESSONS wixqa-baselines row 1's
"punctuation-glued tokens" hypothesis), the build-and-rank wall time of each tuned arm, and the harness check (the tuned
method at split, k1 1.5, b 0.75 reproduces the committed bm25.json at tolerance 0).
Run from the repo root:  RAGEXP_CORPUS=wixqa/expertwritten PYTHONPATH=. <venv python> experiments/wixqa_stemmed_bm25.py [--diag]
"""
import json
import sys
import time

from ragexp import paths, runs
from ragexp.data import load_corpus
from ragexp.metrics import paired_bootstrap

assert paths.CORPUS in ("wixqa/expertwritten", "wixqa/simulated"), "set RAGEXP_CORPUS=wixqa/expertwritten or wixqa/simulated"
METRICS = ("ndcg@10", "recall@10", "recall@50")
order = json.loads((paths.RESULTS_DIR / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("bm25", "bm25-params", "bm25-stem", "dense", "rrf", "rrf-stem")
     if (runs._SCORES / f"{n}.json").is_file()}
c = load_corpus(paths.CORPUS)
assert order == [q.query_id for q in c.queries], "query_order.json is not the loader's file order"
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
    where = "wholly above 0" if ci[0] > 0 else "wholly below 0" if ci[1] < 0 else "includes 0"
    print(f"  {label}{b} - {a}  {metric:<9} n={len(ids):>3}  {mean(vec(a, metric, ids)):.4f} -> {mean(vec(b, metric, ids)):.4f}"
          f"  delta {d:+.4f}  CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  CI {where}")
    return d, ci


print(f"{paths.CORPUS}: queries {len(order)}; 1 relevant: {sum(v == 1 for v in nrel.values())}, "
      f"2+: {sum(v >= 2 for v in nrel.values())}")

print("levels (means)")
for n in S:
    print(f"  {n:<12} " + "  ".join(f"{m} {mean(vec(n, m, order)):.4f}" for m in METRICS))

print("shares (paired)")
sh = {}
for a, b in (("bm25", "bm25-params"), ("bm25-params", "bm25-stem"), ("bm25", "bm25-stem")):
    for m in METRICS:
        r = pb(a, b, m)
        if r is not None:
            sh[(a, b, m)] = r[0]
if all(k in sh for k in (("bm25", "bm25-params", "ndcg@10"), ("bm25-params", "bm25-stem", "ndcg@10"))):
    p_, t_ = sh[("bm25", "bm25-params", "ndcg@10")], sh[("bm25-params", "bm25-stem", "ndcg@10")]
    # no ratio when the parameters' share is a null near 0 or negative: compare magnitudes, read the CIs above
    print(f"  nDCG@10 parameters' share {p_:+.4f}, tokenizer's share {t_:+.4f}: tokenizer >= 3x |parameters|: "
          f"{'yes' if t_ >= 3 * abs(p_) else 'no'}")

print("reopen line: bm25-stem - dense (within 0.05 of dense = point delta >= -0.05)")
for m in METRICS:
    r = pb("dense", "bm25-stem", m)
    if r is not None and m == "ndcg@10":
        print(f"  within 0.05 of dense: {'REACHED' if r[0] >= -0.05 else 'not reached'} (point {r[0]:+.4f})")

print("decider and rrf comparisons (paired)")
if "rrf-stem" not in S:
    print("  rrf-stem has no committed scores: the kill fired on ExpertWritten before the decider arm (lane"
          " wixqa-stemmed-bm25), so no rrf-stem run exists as evidence on either set; the lines below say 'missing run'")
for m in METRICS:
    r = pb("dense", "rrf-stem", m)
    if r is not None and m == "ndcg@10":
        lo, hi = r[1]
        reading = "flip reached" if lo > 0 else "hybrid costs" if hi < 0 else "not reached"
        print(f"  the decider reads {reading}")
for m in METRICS:
    pb("rrf", "rrf-stem", m)
for m in ("ndcg@10",):
    pb("bm25-stem", "rrf-stem", m)

print("split (pre-registered, no direction): rrf-stem - dense nDCG@10, 1 relevant article vs 2+")
for label, keep in (("1 article", lambda q: nrel[q] == 1), ("2+ articles", lambda q: nrel[q] >= 2)):
    pb("dense", "rrf-stem", "ndcg@10", [q for q in order if keep(q)], f"[{label}] ")
if "rrf-stem" in S:
    up = sum(S["rrf-stem"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in order)
    dn = sum(S["rrf-stem"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in order)
    print(f"  per query nDCG@10 rrf-stem vs dense: up {up}, down {dn}, same {len(order) - up - dn}")

if "bm25-stem" in S:
    v, u = mean(vec("bm25-stem", "ndcg@10", order)), mean(vec("bm25", "ndcg@10", order))
    scope = "" if paths.CORPUS == "wixqa/expertwritten" else " (pre-registered on ExpertWritten only: read, not applied)"
    print(f"kill: bm25-stem nDCG@10 {v:.4f} vs bm25 {u:.4f} -> {'FIRES' if v <= u else 'does not fire'}{scope}")

if "--diag" in sys.argv:
    from ragexp.check import compare_scores
    from ragexp.methods import Bm25Tuned, get_method
    from ragexp.retrieve import tokenizer

    print("diag (not evidence)")
    for name in ("split", "lucene"):
        tok = tokenizer(name)
        t0 = time.perf_counter()
        toks = [tok(d.full) for d in c.docs]
        dt = time.perf_counter() - t0
        vocab = {t for ts in toks for t in ts}
        line = (f"  {name:<6} vocabulary {len(vocab):,}  mean tokens/article {sum(map(len, toks)) / len(toks):.1f}  "
                f"tokenise {dt:.1f}s")
        if name == "split":
            flat = [t for ts in toks for t in ts]
            glued = {p: sum(t.endswith(p) and len(t) > 1 for t in flat) for p in (":", "?", ".", ",")}
            n_glued = sum(t[-1] in ":?.," and len(t) > 1 for t in flat)
            vglued = sum(t[-1] in ":?.," and len(t) > 1 for t in vocab)
            line += (f"\n         tokens ending in : ? . , : {n_glued:,} of {len(flat):,} ({n_glued / len(flat):.1%}; "
                     + ", ".join(f"'{p}' {v:,}" for p, v in glued.items())
                     + f"); vocabulary entries ending so: {vglued:,} ({vglued / len(vocab):.1%})")
            qflat = [t for q in c.queries for t in tok(q.text)]
            qg = sum(t[-1] in ":?.," and len(t) > 1 for t in qflat)
            line += f"\n         query tokens ending in : ? . , : {qg:,} of {len(qflat):,} ({qg / len(qflat):.1%})"
        print(line)
    ks = json.loads((paths.RESULTS_DIR / "manifests" / "bm25.json").read_text())["eval"]
    got = runs.evaluate_run(c, Bm25Tuned(tokenizer="split", k1=1.5, b=0.75).rank(c),
                            recall_ks=ks["recall_ks"], ndcg_ks=ks["ndcg_ks"])
    mm = compare_scores(S["bm25"], got, ndcg_tol=0.0)
    print(f"  harness check: Bm25Tuned(split, 1.5, 0.75) vs committed bm25.json: {len(got)} queries, "
          f"{len(mm)} mismatches at tolerance 0")
    for n in ("bm25-params", "bm25-stem"):
        t0 = time.perf_counter()
        get_method(n).rank(c)
        print(f"  {n:<12} build + rank {len(order)} queries: {time.perf_counter() - t0:.1f}s")
