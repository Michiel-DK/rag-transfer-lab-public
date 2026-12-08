"""Lane mtrag-turns: pooled Δs, pre-registered splits, the turn-1 gap and the harness checks (``predictions/mtrag-turns.md``).

Reads only committed score files under ``results/mtrag/<domain>/scores/`` (and ``results/mtragun/...``) plus the
sha-pinned task metadata; no model call, no retrieval. The pooled vector concatenates FiQA, Govt and Cloud, each
in its released lastturn order. Paired Δs use ``ragexp.metrics.paired_bootstrap`` (seed 42, 10,000). The turn-1
vs later gap X is between different queries, so it uses a two-sample bootstrap (each group resampled with
replacement, seed 42, 10,000). Writes ``results/<family>/turns-summary.json`` and prints the tables.

Usage (repo root):  PYTHONPATH=. python experiments/mtrag_turns.py [mtrag|mtragun]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ragexp import data
from ragexp.metrics import paired_bootstrap
from ragexp.turns import rewrites_file

ROOT = Path(__file__).resolve().parent.parent
FAMILY = sys.argv[1] if len(sys.argv) > 1 else "mtrag"
RES = ROOT / "results" / FAMILY
DOMAINS = data.MTRAG_DOMAINS
RETRIEVERS = ("dense", "bm25", "rrf")
ARMS = ("lastturn", "questions", "history", "rewrite-mixtral", "rewrite-claude")
METRICS = ("ndcg@10", "recall@5", "recall@10")
SEED, N = 42, 10_000


def tasks_of(domain: str) -> data.TurnsCorpus:
    return data.mtrag_tasks(domain) if FAMILY == "mtrag" else data.load_mtragun(domain)


META: Dict[str, dict] = {}
ORDER: List[str] = []
for d in DOMAINS:
    c = tasks_of(d)
    for q in c.queries:
        t = c.tasks[q.query_id]
        META[q.query_id] = {"domain": d, "turn": t.turn, "mt": t.multi_turn}
        ORDER.append(q.query_id)


def load(arm: str, ret: str, corpus: Optional[str] = None) -> Optional[Dict[str, dict]]:
    """Pooled per-query rows for one run (all three domains), or None if any domain lacks it."""
    out: Dict[str, dict] = {}
    for d in ([corpus] if corpus else DOMAINS):
        p = ROOT / "results" / (corpus if corpus and "/" in corpus else f"{FAMILY}/{d}") / "scores" / f"{arm}-{ret}.json"
        if not p.is_file():
            return None
        out.update(json.loads(p.read_text()))
    return out


def vec(rows: Dict[str, dict], metric: str, qids: Sequence[str]) -> List[Optional[float]]:
    return [rows[q][metric] for q in qids]


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def two_sample(a: Sequence[float], b: Sequence[float]) -> dict:
    """mean(a) - mean(b), each group resampled independently."""
    a, b = np.array([x for x in a if x is not None]), np.array([x for x in b if x is not None])
    rng = np.random.default_rng(SEED)
    ma = a[rng.integers(0, len(a), size=(N, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(N, len(b)))].mean(axis=1)
    diff = ma - mb
    return {"gap": float(a.mean() - b.mean()), "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "n": [len(a), len(b)], "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def pd(a_rows, b_rows, metric, qids) -> dict:
    delta, ci, p = paired_bootstrap(vec(a_rows, metric, qids), vec(b_rows, metric, qids), n_resamples=N, seed=SEED)
    return {"n": len(qids), "a": mean(vec(a_rows, metric, qids)), "b": mean(vec(b_rows, metric, qids)),
            "delta": delta, "ci": list(ci), "p": p}


SUBSETS = {
    "all": ORDER,
    "turn1": [q for q in ORDER if META[q]["turn"] == 1],
    "later": [q for q in ORDER if META[q]["turn"] > 1],
    "followup": [q for q in ORDER if META[q]["mt"] == "Follow-up"],
    "clarification": [q for q in ORDER if META[q]["mt"] == "Clarification"],
    **{d: [q for q in ORDER if META[q]["domain"] == d] for d in DOMAINS},
}


def main() -> None:
    summary: dict = {"family": FAMILY, "n": {k: len(v) for k, v in SUBSETS.items()}, "levels": {}, "vs_lastturn": {},
                     "claude_vs_mixtral": {}, "turn_gap": {}, "h1": {}, "claude_class": {}, "anchor": {}}
    runs = {(a, r): load(a, r) for a in ARMS for r in RETRIEVERS}
    print(f"# {FAMILY}: n = {len(ORDER)}  " + ", ".join(f"{k} {len(v)}" for k, v in SUBSETS.items()))

    print("\n## Levels (pooled means)")
    for (a, r), rows in runs.items():
        if rows:
            summary["levels"][f"{a}-{r}"] = {m: mean(vec(rows, m, ORDER)) for m in METRICS}
            lv = summary["levels"][f"{a}-{r}"]
            print(f"{a:>16}-{r:<5} nDCG@10 {lv['ndcg@10']:.4f}  R@5 {lv['recall@5']:.4f}  R@10 {lv['recall@10']:.4f}")

    print("\n## Δ vs lastturn (paired; b − a)")
    for (a, r), rows in runs.items():
        base = runs[("lastturn", r)]
        if a == "lastturn" or not rows or not base:
            continue
        for s, qids in SUBSETS.items():
            for m in METRICS:
                res = pd(base, rows, m, qids)
                summary["vs_lastturn"].setdefault(f"{a}-{r}", {}).setdefault(s, {})[m] = res
            res = summary["vs_lastturn"][f"{a}-{r}"][s]["ndcg@10"]
            print(f"{a:>16}-{r:<5} {s:>13} n={res['n']:>3}  Δ nDCG@10 {res['delta']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}]  p={res['p']:.4f}")

    print("\n## rewrite-claude − rewrite-mixtral (paired)")
    for r in RETRIEVERS:
        a, b = runs[("rewrite-mixtral", r)], runs[("rewrite-claude", r)]
        if not (a and b):
            continue
        for s, qids in SUBSETS.items():
            summary["claude_vs_mixtral"].setdefault(r, {})[s] = {m: pd(a, b, m, qids) for m in METRICS}
            res = summary["claude_vs_mixtral"][r][s]["ndcg@10"]
            print(f"{r:<5} {s:>13} n={res['n']:>3}  Δ nDCG@10 {res['delta']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}]  p={res['p']:.4f}")

    print("\n## rrf − dense, same arm (paired)")
    for a in ARMS:
        d, f = runs[(a, "dense")], runs[(a, "rrf")]
        if d and f:
            summary.setdefault("rrf_vs_dense", {})[a] = {m: pd(d, f, m, ORDER) for m in METRICS}
            res = summary["rrf_vs_dense"][a]["ndcg@10"]
            print(f"{a:>16} n={res['n']:>3}  Δ nDCG@10 {res['delta']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}]  p={res['p']:.4f}")

    print("\n## Turn 1 − turns > 1 (two-sample bootstrap; different queries)")
    for (a, r), rows in runs.items():
        if not rows:
            continue
        g = two_sample(vec(rows, "ndcg@10", SUBSETS["turn1"]), vec(rows, "ndcg@10", SUBSETS["later"]))
        summary["turn_gap"][f"{a}-{r}"] = g
        print(f"{a:>16}-{r:<5} turn1 {g['mean_a']:.4f} (n={g['n'][0]}) − later {g['mean_b']:.4f} (n={g['n'][1]}) = "
              f"{g['gap']:+.4f} [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]")

    print("\n## H1: turn-1 rows bit-identical across lastturn / questions / history (/ rewrite-mixtral on mtrag)")
    corpora = [f"{FAMILY}/{d}" for d in DOMAINS] + (["mtrag/fiqa-doc"] if FAMILY == "mtrag" else [])
    same_arms = ("questions", "history") + (("rewrite-mixtral",) if FAMILY == "mtrag" else ())
    for c in corpora:
        t1 = [q for q in ORDER if META[q]["turn"] == 1 and (c.endswith("fiqa-doc") and META[q]["domain"] == "fiqa"
                                                             or c == f"{FAMILY}/{META[q]['domain']}")]
        for r in RETRIEVERS:
            base = load("lastturn", r, c)
            for a in same_arms:
                other = load(a, r, c)
                if base and other:
                    ok = all(base[q] == other[q] for q in t1)
                    summary["h1"][f"{c}:{a}-{r}"] = {"n": len(t1), "identical": ok}
                    if not ok:
                        print(f"H1 FAIL {c} {a}-{r}")
    print(f"H1: {sum(v['identical'] for v in summary['h1'].values())} of {len(summary['h1'])} comparisons identical "
          f"(turn-1 tasks per corpus)")

    rw_path = rewrites_file(f"{FAMILY}/x")
    if rw_path.exists() and runs[("rewrite-claude", "dense")]:
        rw = json.loads(rw_path.read_text())["rewrites"]
        print("\n## Exploratory: Claude's own class (turns > 1), Δ(rewrite-claude − lastturn) dense nDCG@10")
        for cls in sorted({(v or {}).get("class") or "fallback" for v in rw.values()}):
            qids = [q for q in SUBSETS["later"] if ((rw[q] or {}).get("class") or "fallback") == cls]
            if len(qids) >= 5:
                res = pd(runs[("lastturn", "dense")], runs[("rewrite-claude", "dense")], "ndcg@10", qids)
                summary["claude_class"][cls] = res
                print(f"{cls:>16} n={res['n']:>3}  Δ {res['delta']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}]")
        same = sum(1 for q in ORDER if rw[q] and data.user_tag(rw[q]["reworded"]) == tasks_text(q))
        summary["claude_unchanged"] = same
        print(f"rewrite-claude identical to lastturn: {same} of {len(ORDER)}; fallbacks {sum(1 for v in rw.values() if not v)}")

    if FAMILY == "mtrag":
        print("\n## FiQA anchor (mtrag/fiqa-doc, doc level) vs mtrag/fiqa (passage level), Δ vs lastturn nDCG@10")
        fq = SUBSETS["fiqa"]
        for r in RETRIEVERS:
            for a in ARMS:
                pa, pb = load("lastturn", r, "mtrag/fiqa-doc"), load(a, r, "mtrag/fiqa-doc")
                qa, qb = load("lastturn", r, "mtrag/fiqa"), load(a, r, "mtrag/fiqa")
                if not (pa and pb and qa and qb):
                    continue
                doc = pd(pa, pb, "ndcg@10", fq) if a != "lastturn" else None
                psg = pd(qa, qb, "ndcg@10", fq) if a != "lastturn" else None
                summary["anchor"][f"{a}-{r}"] = {"level_doc": mean(vec(pb, "ndcg@10", fq)),
                                                 "level_passage": mean(vec(qb, "ndcg@10", fq)), "doc": doc, "passage": psg}
                line = f"{a:>16}-{r:<5} doc {mean(vec(pb, 'ndcg@10', fq)):.4f}  passage {mean(vec(qb, 'ndcg@10', fq)):.4f}"
                if doc:
                    line += (f"  Δdoc {doc['delta']:+.4f} [{doc['ci'][0]:+.4f}, {doc['ci'][1]:+.4f}]"
                             f"  Δpsg {psg['delta']:+.4f}  same sign: {np.sign(doc['delta']) == np.sign(psg['delta'])}")
                print(line)

    out = RES / "turns-summary.json"
    out.write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(f"\nwrote {out.relative_to(ROOT)}")


_LAST: Dict[str, str] = {}


def tasks_text(q: str) -> str:
    if not _LAST:
        for d in DOMAINS:
            c = tasks_of(d)
            _LAST.update(c.released["lastturn"])
    return _LAST[q]


if __name__ == "__main__":
    main()
