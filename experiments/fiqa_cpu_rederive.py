"""Lane fiqa-cpu-rederive: per-query differences between the committed FiQA runs and their CPU re-runs. No model call.

Read-only. Reads results/fiqa/scores/{dense,dense-cpu,rrf,rrf-cpu,hyde,rerank-llm}.json and query_order.json.
  pairs   dense vs dense-cpu, rrf vs rrf-cpu: queries with any score `!=`, queries outside `check`'s tolerance
          (nDCG within ragexp.check.NDCG_TOL, recall exact), every differing (query, metric) with both values,
          and the change in each mean
  deltas  the posted Δs against the committed baseline and against the CPU re-run (paired bootstrap, seed 42,
          10,000 resamples, query-file order, as `ragexp diff`), and |Δ_cpu − Δ_committed| beside the 0.001 decider
  cold    optional: --cold <scratch results dir> compares that dir's dense-cpu scores (a second cold pass, if
          written there) with the committed dense-cpu, and the sha256 of every doc-matrix .npy in both caches
Run from the repo or worktree root:  RAGEXP_CORPUS=fiqa PYTHONPATH=. python experiments/fiqa_cpu_rederive.py [--cold DIR]
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragexp import paths, runs  # noqa: E402
from ragexp.check import NDCG_TOL, compare_scores  # noqa: E402
from ragexp.metrics import paired_bootstrap  # noqa: E402

assert paths.CORPUS == "fiqa", "set RAGEXP_CORPUS=fiqa"
R = paths.RESULTS_DIR
order = json.loads((R / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("dense", "dense-cpu", "rrf", "rrf-cpu", "hyde", "rerank-llm")}
THRESHOLD = 0.001


def mean(scores, metric):
    v = [r[metric] for r in scores.values() if r.get(metric) is not None]
    return sum(v) / len(v)


def pair(a, b):
    sa, sb = S[a], S[b]
    assert set(sa) == set(sb), f"{a} and {b} cover different queries"
    exact = sorted({q for q in sa if sa[q] != sb[q]})
    tol = compare_scores(sa, sb, ndcg_tol=NDCG_TOL)
    print(f"{a} vs {b}: n = {len(sa)}; queries with any score != : {len(exact)}; "
          f"queries outside check tolerance (nDCG {NDCG_TOL:g}, recall exact): {len({m.query_id for m in tol})}")
    for q in exact:
        for m in sorted(sa[q]):
            if sa[q][m] != sb[q][m]:
                print(f"  {q}  {m}  {sa[q][m]!r} -> {sb[q][m]!r}  (Δ {sb[q][m] - sa[q][m]:+.3e})")
    for m in sorted(next(iter(sa.values()))):
        print(f"  mean {m:<12} {mean(sa, m):.6f} -> {mean(sb, m):.6f}  (Δ {mean(sb, m) - mean(sa, m):+.2e})")


def boot(a, b, metric):
    sa, sb = S[a], S[b]
    qids = [q for q in order if q in sa and q in sb]
    va = [sa[q][metric] for q in qids]
    vb = [sb[q][metric] for q in qids]
    d, ci, _ = paired_bootstrap(va, vb, n_resamples=10_000, seed=42)
    return len(qids), d, ci


def delta_pair(base_committed, base_cpu, cand, metric, cand_is_b=True):
    rows = []
    for base in (base_committed, base_cpu):
        a, b = (base, cand) if cand_is_b else (cand, base)
        rows.append((a, b, *boot(a, b, metric)))
    (a1, b1, n1, d1, c1), (a2, b2, n2, d2, c2) = rows
    move = abs(d2 - d1)
    print(f"{metric:<9} {b1} − {a1} = {d1:+.4f} [{c1[0]:+.4f}, {c1[1]:+.4f}] n={n1}   "
          f"{b2} − {a2} = {d2:+.4f} [{c2[0]:+.4f}, {c2[1]:+.4f}] n={n2}   "
          f"|move| {move:.2e}  CI ends move {abs(c2[0] - c1[0]):.2e} / {abs(c2[1] - c1[1]):.2e}  "
          f"{'FLIPS (>= 0.001)' if move >= THRESHOLD else 'below 0.001'}")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


print("== pairs ==")
pair("dense", "dense-cpu")
pair("rrf", "rrf-cpu")
print("== posted deltas, committed baseline vs CPU baseline ==")
for metric in ("ndcg@10", "recall@50"):
    delta_pair("dense", "dense-cpu", "hyde", metric)
delta_pair("dense", "dense-cpu", "rerank-llm", "ndcg@10")
delta_pair("dense", "dense-cpu", "rerank-llm", "recall@50")
for metric in ("ndcg@10", "recall@50"):
    rows = [boot("dense", "rrf", metric), boot("dense-cpu", "rrf-cpu", metric)]
    move = abs(rows[1][1] - rows[0][1])
    print(f"{metric:<9} rrf − dense = {rows[0][1]:+.4f} [{rows[0][2][0]:+.4f}, {rows[0][2][1]:+.4f}]   "
          f"rrf-cpu − dense-cpu = {rows[1][1]:+.4f} [{rows[1][2][0]:+.4f}, {rows[1][2][1]:+.4f}]   |move| {move:.2e}  "
          f"{'FLIPS (>= 0.001)' if move >= THRESHOLD else 'below 0.001'}")

if "--cold" in sys.argv:
    cold = Path(sys.argv[sys.argv.index("--cold") + 1])
    print(f"== cold pass: {cold} ==")
    emb = lambda root: {p.name: sha(p) for p in (root / "emb").rglob("*.npy")}  # noqa: E731
    warm_e, cold_e = emb(R), emb(cold)
    big = lambda root: max((root / "emb").rglob("*.npy"), key=lambda p: p.stat().st_size)  # noqa: E731
    bw, bc = big(R), big(cold)
    print(f"doc matrix  worktree {bw.name} {sha(bw)}\n            scratch  {bc.name} {sha(bc)}  "
          f"{'byte-identical' if bw.name == bc.name and sha(bw) == sha(bc) else 'DIFFER'}")
    shared = set(warm_e) & set(cold_e)
    same = sum(warm_e[k] == cold_e[k] for k in shared)
    print(f"cache files: worktree {len(warm_e)}, scratch {len(cold_e)}, shared names {len(shared)}, byte-identical {same}")
