"""Lane fiqa-hyde: every number in the LESSONS row, from committed files plus the qrels. No model call.

Read-only. Reads results/fiqa/scores/{dense,hyde,rerank-llm}.json, results/fiqa/query_order.json,
results/fiqa/rewrite/generations.json (sha256 checked against the `hyde` manifest's pin),
predictions/fiqa-rerank-subset.json and the FiQA qrels (sha-checked loader).
Bootstraps are ragexp.metrics', seed 42, 10,000 resamples, query-file order (as `ragexp diff`).
  gen    generation counts under the rules committed in predictions/fiqa/hyde.md (null, non-passage,
         over 100 words), models, token totals, thinking-token sum, list-price cost
  main   hyde - dense on all 648 (nDCG@10, recall@50, recall@100, nDCG@1000, recall@1000); kill clause
         and decider read-out; per-query up / down / same on nDCG@10
  200    hyde - rerank-llm on the seeded 200 (nDCG@10), with the subset's own dense and hyde levels
  split  (pre-registered) 1 relevant post vs 2+
Run from the repo or worktree root:  RAGEXP_CORPUS=fiqa PYTHONPATH=. python experiments/fiqa_hyde.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragexp import paths, runs  # noqa: E402
from ragexp.data import load_corpus  # noqa: E402
from ragexp.metrics import paired_bootstrap  # noqa: E402
from ragexp.rewrite import GENERATIONS_FILE, sha256_file  # noqa: E402

assert paths.CORPUS == "fiqa", "set RAGEXP_CORPUS=fiqa"
R = paths.RESULTS_DIR
order = json.loads((R / "query_order.json").read_text())
S = {n: runs.load_scores(n) for n in ("dense", "hyde", "rerank-llm")}
c = load_corpus("fiqa")
nrel = {q: len(c.relevant_ids(q)) for q in order}

# ── generations, counted by the rules fixed in predictions/fiqa/hyde.md ──
pin = json.loads((R / "manifests" / "hyde.json").read_text())["init_params"]["sha256"]
got = sha256_file(GENERATIONS_FILE)
print(f"generations sha256 {got} ({'matches' if got == pin else 'DIFFERS FROM'} the hyde manifest pin)")
G = json.loads(GENERATIONS_FILE.read_text())
gens = G["generations"]
assert set(gens) == set(order), "generations do not cover query_order.json exactly"
REFUSAL = re.compile(r"^(i'm sorry|i am sorry|i can't|i cannot|i'm unable|i am unable|could you|can you clarify|"
                     r"please provide|please clarify)", re.I)
null = [q for q in order if gens[q] is None]
ok = [q for q in order if gens[q] is not None]
words = {q: len(gens[q]["passage"].split()) for q in ok}
nonp = [q for q in ok if words[q] < 20 or REFUSAL.match(gens[q]["passage"]) or gens[q]["passage"].rstrip().endswith("?")]
over = [q for q in ok if words[q] > 100]
tot = {k: sum(gens[q][k] for q in ok) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                                "output_tokens", "thinking_tokens")}
wl = sorted(words.values())
print(f"gen: {len(gens)} queries, {len(null)} null, {len(nonp)} non-passage {nonp[:10]}, {len(over)} over 100 words; "
      f"words min {wl[0]} median {wl[len(wl) // 2]} max {wl[-1]}")
print(f"gen: attempts {G['attempts']}, models {sorted({gens[q]['model'] for q in ok})}, tokens {tot}, "
      f"thinking {'off (sum 0)' if tot['thinking_tokens'] == 0 else 'ON (sum > 0)'}, spent ${G['spent_usd']:.4f} list")
for q in nonp:
    print(f"  non-passage {q}: {gens[q]['passage'][:160]!r}")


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


print("main: hyde vs dense, all 648")
res = {m: pb("dense", "hyde", m, order) for m in ("ndcg@10", "recall@50", "recall@100", "ndcg@1000", "recall@1000")}
d, ci = res["ndcg@10"]
print(f"  prediction nDCG@10: point +0.025, range [-0.005, +0.050] -> point {'in' if -0.005 <= d <= 0.050 else 'OUT'}; "
      f"holds (CI lower > 0): {ci[0] > 0}")
d50 = res["recall@50"][0]
print(f"  prediction recall@50: point +0.020, range [-0.010, +0.050] -> point {'in' if -0.010 <= d50 <= 0.050 else 'OUT'}")
print(f"  kill clause (CI upper < 0): {'FIRES' if ci[1] < 0 else 'does not fire'}; "
      f"decider flip (CI includes 0 or below): {'FLIPS' if ci[0] <= 0 else 'does not flip'}")
up = sum(S["hyde"][q]["ndcg@10"] > S["dense"][q]["ndcg@10"] for q in order)
dn = sum(S["hyde"][q]["ndcg@10"] < S["dense"][q]["ndcg@10"] for q in order)
print(f"  per query nDCG@10: up {up}, down {dn}, same {len(order) - up - dn}")

sub_ids = json.loads((Path(__file__).resolve().parent.parent / "predictions" / "fiqa-rerank-subset.json").read_text())["query_ids"]
sub = [q for q in order if q in S["rerank-llm"]]
assert set(sub) == set(sub_ids) and len(sub) == 200, "rerank-llm's queries are not the committed seeded 200"
print(f"200: hyde vs rerank-llm on the seeded 200 (dense {mean(vec('dense', 'ndcg@10', sub)):.4f}, "
      f"hyde {mean(vec('hyde', 'ndcg@10', sub)):.4f}, rerank-llm {mean(vec('rerank-llm', 'ndcg@10', sub)):.4f})")
d2, ci2 = pb("rerank-llm", "hyde", "ndcg@10", sub)
print(f"  prediction: hyde below rerank-llm by more than 0.06, CI below 0 -> "
      f"{'held' if d2 < -0.06 and ci2[1] < 0 else 'not held'}")
pb("dense", "hyde", "ndcg@10", sub, "[200] ")

print("split (pre-registered): 1 relevant post vs 2+")
for label, keep in (("1 rel", lambda q: nrel[q] == 1), ("2+ rel", lambda q: nrel[q] >= 2)):
    ids = [q for q in order if keep(q)]
    pb("dense", "hyde", "ndcg@10", ids, f"[{label}] ")
