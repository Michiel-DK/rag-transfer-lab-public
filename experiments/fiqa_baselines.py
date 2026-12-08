"""Lane fiqa-baselines: every number in the LESSONS rows, from the committed score files plus the qrels.

Read-only. Reads results/fiqa/scores/{dense,bm25,rrf,rerank-llm}.json, results/fiqa/query_order.json,
the committed pool (results/fiqa/rerank/dense_pool.json) and the FiQA qrels (sha-checked loader).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  0  calibration: dense and bm25 NDCG@1000 / Recall@1000 (independent CI of the mean) vs Bruch T2, and
     the kill clause (|dense NDCG@1000 - 0.467| > 0.05); bm25 nDCG@10 vs BEIR 0.236
  1-3  paired Δ vs dense (bm25, rrf on 648; rerank-llm on its 200, with the subset's own dense number)
  4  recall@50 max |Δ| rerank-llm vs dense on the 200, and pool == dense top-50 exactly
  split  (pre-registered) queries with 1 relevant post vs 2+
Run from the repo root:  RAGEXP_CORPUS=fiqa python experiments/fiqa_baselines.py
"""
import json

from ragexp import paths, runs
from ragexp.data import load_corpus
from ragexp.metrics import independent_ci, paired_bootstrap
from ragexp.rerank import load_pool

assert paths.CORPUS == "fiqa", "set RAGEXP_CORPUS=fiqa"
BRUCH = {"dense": {"ndcg@1000": 0.467, "recall@1000": 0.908}, "bm25": {"ndcg@1000": 0.315, "recall@1000": 0.720}}
order = json.loads((paths.RESULTS_DIR / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("dense", "bm25", "rrf", "rerank-llm")
     if (runs._SCORES / f"{n}.json").is_file()}
c = load_corpus("fiqa")
nrel = {q: len(c.relevant_ids(q)) for q in order}


def vec(name, metric, ids):
    return [S[name][q][metric] for q in ids]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def pb(a, b, metric, ids, label=""):
    d, ci, p = paired_bootstrap(vec(a, metric, ids), vec(b, metric, ids), n_resamples=10_000, seed=42)
    print(f"  {label}{b} - {a}  {metric:<11} n={len(ids):>3}  {mean(vec(a, metric, ids)):.4f} -> {mean(vec(b, metric, ids)):.4f}"
          f"  delta {d:+.4f}  CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  {'excludes 0' if ci[0] > 0 or ci[1] < 0 else 'straddles 0'}")
    return d, ci


print(f"queries {len(order)}; relevant per query mean {sum(nrel.values()) / len(nrel):.2f}; "
      f"1 relevant: {sum(v == 1 for v in nrel.values())}, 2+: {sum(v >= 2 for v in nrel.values())}")

print("0 calibration (independent 95% CI of the mean; Bruch T2 FiQA row)")
for n in ("dense", "bm25", "rrf"):
    if n not in S:
        continue
    for m in ("ndcg@10", "recall@50", "recall@100", "ndcg@1000", "recall@1000"):
        mu, ci = independent_ci(vec(n, m, order), n_resamples=10_000, seed=42)
        ref = BRUCH.get(n, {}).get(m)
        extra = ""
        if ref is not None:
            hw = (ci[1] - ci[0]) / 2
            extra = f"  Bruch {ref:.3f}  gap {mu - ref:+.4f}  half-width {hw:.4f}  {'MISS beyond CI' if abs(mu - ref) > hw else 'within CI'}"
        print(f"  {n:<5} {m:<11} {mu:.4f}  CI [{ci[0]:.4f}, {ci[1]:.4f}]{extra}")
if "dense" in S:
    gap = mean(vec("dense", "ndcg@1000", order)) - 0.467
    print(f"  kill clause: |dense NDCG@1000 - 0.467| = {abs(gap):.4f} -> {'FIRES' if abs(gap) > 0.05 else 'does not fire'} (threshold 0.05)")
    gap_r = mean(vec("dense", "recall@1000", order)) - 0.908
    print(f"  item 0 bands (±0.02): NDCG@1000 gap {gap:+.4f} {'in' if abs(gap) <= 0.02 else 'OUT'}; "
          f"Recall@1000 gap {gap_r:+.4f} {'in' if abs(gap_r) <= 0.02 else 'OUT'}")
if "bm25" in S:
    print(f"  bm25 nDCG@10 {mean(vec('bm25', 'ndcg@10', order)):.4f} vs BEIR T2 BM25 0.236")

print("1-2 paired vs dense, all 648")
for b in ("bm25", "rrf"):
    if b in S:
        for m in ("ndcg@10", "recall@50", "recall@100", "ndcg@1000", "recall@1000"):
            pb("dense", b, m, order)

if "rerank-llm" in S:
    sub = [q for q in order if q in S["rerank-llm"]]
    print(f"3 rerank-llm vs dense on its {len(sub)} queries (subset's own dense nDCG@10 {mean(vec('dense', 'ndcg@10', sub)):.4f}; "
          f"full-648 dense {mean(vec('dense', 'ndcg@10', order)):.4f})")
    for m in ("ndcg@10", "recall@10", "recall@50"):
        pb("dense", "rerank-llm", m, sub)
    mx = max(abs(S["rerank-llm"][q]["recall@50"] - S["dense"][q]["recall@50"]) for q in sub)
    pool = load_pool("dense_pool")
    print(f"4 recall@50 max |delta| over {len(sub)}: {mx!r}; recall@50 = 0 on dense for "
          f"{sum(S['dense'][q]['recall@50'] == 0 for q in sub)} of {len(sub)}")
    # the pool must be exactly dense's committed top-50: rebuild dense's ranking from the embedding cache
    from ragexp.methods import Dense

    full = Dense().rank(c)
    same = sum(pool[q] == full[q][:50] for q in sub)
    print(f"  pool == dense top-50 (order and ids) on {same} of {len(sub)}")
    g = json.loads((paths.RESULTS_DIR / "rerank" / "llm_grades.json").read_text())
    hist = {}
    for q in sub:
        for v in g[q].values():
            hist[int(v)] = hist.get(int(v), 0) + 1
    print(f"  grade histogram over {len(sub)} x 50: {dict(sorted(hist.items()))}")
    up = sum(S["rerank-llm"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in sub)
    dn = sum(S["rerank-llm"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in sub)
    print(f"  per query nDCG@10: up {up}, down {dn}, same {len(sub) - up - dn}")

print("split (pre-registered): 1 relevant post vs 2+")
for label, keep in (("1 rel", lambda q: nrel[q] == 1), ("2+ rel", lambda q: nrel[q] >= 2)):
    ids = [q for q in order if keep(q)]
    for b in ("bm25", "rrf"):
        if b in S:
            pb("dense", b, "ndcg@10", ids, f"[{label}] ")
    if "rerank-llm" in S:
        sub = [q for q in ids if q in S["rerank-llm"]]
        pb("dense", "rerank-llm", "ndcg@10", sub, f"[{label}] ")
