"""Lane wixqa-baselines: every number in the LESSONS rows, from the committed score files plus the qrels.

Read-only. For one WixQA set (RAGEXP_CORPUS = wixqa/expertwritten, the primary, or wixqa/simulated, the secondary,
never pooled) it reads results/<corpus>/scores/{dense,bm25,rrf,rerank-llm}.json, results/<corpus>/query_order.json,
the committed pool and grades (results/<corpus>/rerank/) and the WixQA qrels (sha-checked loader).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  5     absolute level: dense nDCG@10 with an independent CI, vs the predicted 0.25 to 0.55
  kill  dense nDCG@10 < 0.10, or median judged@10 < 0.1 on dense. judged@10 = share of the top 10 in the qrels;
        the qrels hold only grade-1 docs, so judged@10 = hits@10 / 10 = recall@10 * nrel / 10 (recomputed here,
        metrics.py untouched)
  1-3   paired Δ vs dense (bm25, rrf, rerank-llm) on nDCG@10, recall@10, recall@50
  4     recall@50 max |Δ| rerank-llm vs dense, and pool == dense top-50 exactly (rebuilt from the embedding cache)
  split (pre-registered) single-article vs multi-article queries
Run from the repo root:  RAGEXP_CORPUS=wixqa/expertwritten python experiments/wixqa_baselines.py
"""
import json
import statistics

from ragexp import paths, runs
from ragexp.data import load_corpus
from ragexp.metrics import independent_ci, paired_bootstrap
from ragexp.rerank import load_pool, load_sweep

assert paths.CORPUS in ("wixqa/expertwritten", "wixqa/simulated"), "set RAGEXP_CORPUS=wixqa/expertwritten or wixqa/simulated"
order = json.loads((paths.RESULTS_DIR / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("dense", "bm25", "rrf", "rerank-llm") if (runs._SCORES / f"{n}.json").is_file()}
c = load_corpus(paths.CORPUS)
assert order == [q.query_id for q in c.queries], "query_order.json is not the loader's file order"
nrel = {q: len(c.relevant_ids(q)) for q in order}


def vec(name, metric, ids):
    return [S[name][q][metric] for q in ids]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def judged10(name, q):
    hits = round(S[name][q]["recall@10"] * nrel[q])
    return hits / 10


def pb(a, b, metric, ids, label=""):
    d, ci, p = paired_bootstrap(vec(a, metric, ids), vec(b, metric, ids), n_resamples=10_000, seed=42)
    print(f"  {label}{b} - {a}  {metric:<9} n={len(ids):>3}  {mean(vec(a, metric, ids)):.4f} -> {mean(vec(b, metric, ids)):.4f}"
          f"  delta {d:+.4f}  CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  {'excludes 0' if ci[0] > 0 or ci[1] < 0 else 'straddles 0'}")
    return d, ci


print(f"{paths.CORPUS}: queries {len(order)}; relevant per query mean {sum(nrel.values()) / len(nrel):.2f}; "
      f"1 relevant: {sum(v == 1 for v in nrel.values())}, 2+: {sum(v >= 2 for v in nrel.values())}, max {max(nrel.values())}")

print("5 absolute level (independent 95% CI of the mean)")
for n in ("dense", "bm25", "rrf", "rerank-llm"):
    if n in S:
        for m in ("ndcg@10", "recall@10", "recall@50"):
            mu, ci = independent_ci(vec(n, m, order), n_resamples=10_000, seed=42)
            print(f"  {n:<10} {m:<9} {mu:.4f}  CI [{ci[0]:.4f}, {ci[1]:.4f}]")
        j = [judged10(n, q) for q in order]
        print(f"  {n:<10} judged@10 mean {mean(j):.4f}  median {statistics.median(j):.2f}  "
              f"queries with a hit in the top 10: {sum(x > 0 for x in j)} of {len(j)}")
if "dense" in S:
    nd = mean(vec("dense", "ndcg@10", order))
    jm = statistics.median(judged10("dense", q) for q in order)
    print(f"  item 5: dense nDCG@10 {nd:.4f} {'inside' if 0.25 <= nd <= 0.55 else 'OUTSIDE'} 0.25 to 0.55")
    print(f"  kill clause: dense nDCG@10 {nd:.4f} < 0.10? {nd < 0.10}; median judged@10 {jm:.2f} < 0.1? {jm < 0.1} -> "
          f"{'FIRES' if nd < 0.10 or jm < 0.1 else 'does not fire'}")

print("1-3 paired vs dense")
for b in ("bm25", "rrf", "rerank-llm"):
    if b in S:
        ids = [q for q in order if q in S[b]]
        for m in ("ndcg@10", "recall@10", "recall@50"):
            pb("dense", b, m, ids)

if "rerank-llm" in S:
    sub = [q for q in order if q in S["rerank-llm"]]
    mx = max(abs(S["rerank-llm"][q]["recall@50"] - S["dense"][q]["recall@50"]) for q in sub)
    pool = load_pool("dense_pool")
    print(f"4 recall@50 max |delta| over {len(sub)}: {mx!r}; recall@50 = 0 on dense for "
          f"{sum(S['dense'][q]['recall@50'] == 0 for q in sub)} of {len(sub)}")
    from ragexp.methods import Dense

    full = Dense().rank(c)
    same = sum(pool[q] == full[q][:50] for q in sub)
    print(f"  pool == dense top-50 (order and ids) on {same} of {len(sub)}")
    g = load_sweep("llm_grades")
    hist = {}
    for q in sub:
        for v in g[q].values():
            hist[int(v)] = hist.get(int(v), 0) + 1
    print(f"  grade histogram over {len(sub)} x 50: {dict(sorted(hist.items()))}")
    up = sum(S["rerank-llm"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in sub)
    dn = sum(S["rerank-llm"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in sub)
    print(f"  per query nDCG@10: up {up}, down {dn}, same {len(sub) - up - dn}")

print("split (pre-registered): single-article vs multi-article queries")
for label, keep in (("1 article", lambda q: nrel[q] == 1), ("2+ articles", lambda q: nrel[q] >= 2)):
    ids = [q for q in order if keep(q)]
    for b in ("bm25", "rrf", "rerank-llm"):
        if b in S:
            pb("dense", b, "ndcg@10", [q for q in ids if q in S[b]], f"[{label}] ")
