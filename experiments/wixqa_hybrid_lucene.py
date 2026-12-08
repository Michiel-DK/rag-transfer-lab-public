"""Lane wixqa-hybrid-lucene: every number in its LESSONS rows, from the committed score files plus the qrels.

Read-only. For one WixQA set (RAGEXP_CORPUS = wixqa/expertwritten, the primary, or wixqa/simulated, the secondary, never
pooled) it reads results/<corpus>/scores/{bm25,bm25-params,bm25-stem,bm25-lucene,dense,rrf,rrf-lucene}.json and
results/<corpus>/query_order.json; the qrels through the sha-checked loader (for the split).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  levels     each run's means (nDCG@10, recall@10, recall@50)
  gate       bm25-lucene - bm25 (the analyzer's share at k1 1.5 / b 0.75; the kill and the LESSONS reopen clause
             "beats bm25 with a CI above 0"), bm25-lucene - bm25-stem (the parameters' share at Lucene tokens)
  within     bm25-lucene - dense: the WixQA baselines' "within 0.05 of dense" (read on the point, delta >= -0.05)
  decider    rrf-lucene - dense (the flip line: CI wholly above 0 / includes 0 / wholly below 0), rrf-lucene - rrf
  split      rrf-lucene - dense nDCG@10 on queries with 1 relevant article vs 2+ (pre-registered, no direction)
Run from the repo root:  RAGEXP_CORPUS=wixqa/expertwritten PYTHONPATH=. <venv python> experiments/wixqa_hybrid_lucene.py
"""
import json

from ragexp import paths, runs
from ragexp.data import load_corpus
from ragexp.metrics import paired_bootstrap

assert paths.CORPUS in ("wixqa/expertwritten", "wixqa/simulated"), "set RAGEXP_CORPUS=wixqa/expertwritten or wixqa/simulated"
METRICS = ("ndcg@10", "recall@10", "recall@50")
order = json.loads((paths.RESULTS_DIR / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("bm25", "bm25-params", "bm25-stem", "bm25-lucene", "dense", "rrf", "rrf-lucene")
     if (runs._SCORES / f"{n}.json").is_file()}
c = load_corpus(paths.CORPUS)
assert order == [q.query_id for q in c.queries], "query_order.json is not the loader's file order"
nrel = {q: len(c.relevant_ids(q)) for q in order}


def vec(name, metric, ids):
    return [S[name][q][metric] for q in ids]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def where(ci):
    return "wholly above 0" if ci[0] > 0 else "wholly below 0" if ci[1] < 0 else "includes 0"


def pb(a, b, metric, ids=order, label=""):
    if a not in S or b not in S:
        print(f"  {label}{b} - {a}  {metric}: missing run")
        return None
    d, ci, p = paired_bootstrap(vec(a, metric, ids), vec(b, metric, ids), n_resamples=10_000, seed=42)
    print(f"  {label}{b} - {a}  {metric:<9} n={len(ids):>3}  {mean(vec(a, metric, ids)):.4f} -> {mean(vec(b, metric, ids)):.4f}"
          f"  delta {d:+.4f}  CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  CI {where(ci)}")
    return d, ci


print(f"{paths.CORPUS}: queries {len(order)}; 1 relevant: {sum(v == 1 for v in nrel.values())}, "
      f"2+: {sum(v >= 2 for v in nrel.values())}")

print("levels (means)")
for n in S:
    print(f"  {n:<12} " + "  ".join(f"{m} {mean(vec(n, m, order)):.4f}" for m in METRICS))

primary = paths.CORPUS == "wixqa/expertwritten"
scope = "" if primary else " (pre-registered on ExpertWritten only: read, not applied)"

print("gate: bm25-lucene - bm25 (the analyzer's share at k1 1.5 / b 0.75)")
g = {m: pb("bm25", "bm25-lucene", m) for m in METRICS}
if g["ndcg@10"] is not None:
    d, ci = g["ndcg@10"]
    print(f"  kill (point delta <= 0): {'FIRES' if d <= 0 else 'does not fire'} (point {d:+.4f}){scope}")
    print(f"  LESSONS reopen clause (beats bm25 with a CI above 0): {'REACHED' if ci[0] > 0 else 'not reached'}"
          f" (CI {where(ci)})")
print("parameters' share at Lucene tokens: bm25-lucene - bm25-stem (k1 1.5 / b 0.75 vs 0.9 / 0.4)")
for m in METRICS:
    pb("bm25-stem", "bm25-lucene", m)

print("within 0.05 of dense: bm25-lucene - dense (point delta >= -0.05)")
for m in METRICS:
    r = pb("dense", "bm25-lucene", m)
    if r is not None and m == "ndcg@10":
        print(f"  within 0.05 of dense: {'REACHED' if r[0] >= -0.05 else 'not reached'} (point {r[0]:+.4f})")

print("decider: rrf-lucene - dense; and rrf-lucene - rrf (paired)")
if "rrf-lucene" not in S:
    print("  rrf-lucene has no committed scores on this set: the lines below say 'missing run'")
for m in METRICS:
    r = pb("dense", "rrf-lucene", m)
    if r is not None and m == "ndcg@10":
        lo, hi = r[1]
        reading = "flip reached" if lo > 0 else "hybrid costs" if hi < 0 else "not reached"
        print(f"  the decider reads {reading}{scope}")
for m in METRICS:
    pb("rrf", "rrf-lucene", m)
pb("bm25-lucene", "rrf-lucene", "ndcg@10")

print("split (pre-registered, no direction): rrf-lucene - dense nDCG@10, 1 relevant article vs 2+")
for label, keep in (("1 article", lambda q: nrel[q] == 1), ("2+ articles", lambda q: nrel[q] >= 2)):
    pb("dense", "rrf-lucene", "ndcg@10", [q for q in order if keep(q)], f"[{label}] ")
if "rrf-lucene" in S:
    up = sum(S["rrf-lucene"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in order)
    dn = sum(S["rrf-lucene"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in order)
    print(f"  per query nDCG@10 rrf-lucene vs dense: up {up}, down {dn}, same {len(order) - up - dn}")
