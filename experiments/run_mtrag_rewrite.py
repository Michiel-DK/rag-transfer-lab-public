"""Produce results/<family>/rewrite-claude.json: one MTRAG Fig. 5 rewrite per task, Haiku 5.5 via ``claude -p``.

Lane mtrag-turns (``predictions/mtrag-turns.md``, committed before the first call). Tasks in pooled order
(FiQA, Govt, Cloud; each in its released lastturn order). Sequential, checkpointed after every task, one $2
ceiling (list price as ``claude -p`` reports it) across the mtrag and mtragun files together. Safe to kill and
re-run; stored tasks are never re-run.

Usage (repo root):  python experiments/run_mtrag_rewrite.py mtrag     (then, optionally, mtragun)
"""
import json
import sys

from ragexp import data
from ragexp.turns import BudgetExceeded, ClaudeCLIRewriter, build_rewrites, rewrites_file, sha256_file

family = sys.argv[1] if len(sys.argv) > 1 else "mtrag"
if family not in ("mtrag", "mtragun"):
    sys.exit("family must be mtrag or mtragun")
tasks = []
for d in data.MTRAG_DOMAINS:
    c = data.mtrag_tasks(d) if family == "mtrag" else data.load_mtragun(d)
    tasks += [(q.query_id, c.tasks[q.query_id]) for q in c.queries]
path = rewrites_file(f"{family}/x")
other = rewrites_file(f"{'mtragun' if family == 'mtrag' else 'mtrag'}/x")
elsewhere = json.loads(other.read_text())["spent_usd"] if other.exists() else 0.0
print(f"{family}: {len(tasks)} tasks -> {path} (spent elsewhere ${elsewhere:.4f})", flush=True)
try:
    out = build_rewrites(tasks, ClaudeCLIRewriter(), path, ceiling_usd=2.0, spent_elsewhere_usd=elsewhere)
except BudgetExceeded as e:
    print(f"HOLD: {e}")
    sys.exit(3)
rw = out["rewrites"]
ok = [v for v in rw.values() if v]
recs = [c for v in ok for c in v["calls"] if "cost_usd" in c] + [c for v in out.get("failed", {}).values() for c in v if "cost_usd" in c]
tot = {k: sum(r[k] for r in recs) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                             "output_tokens", "thinking_tokens")}
print(f"done: {len(rw)} tasks, {len(rw) - len(ok)} fallback, {out['attempts']} attempts, models {sorted({r['model'] for r in recs})}, "
      f"tokens {tot}, spent ${out['spent_usd']:.4f}")
print(f"sha256 {sha256_file(path)}")
