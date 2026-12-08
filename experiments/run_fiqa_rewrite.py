"""Produce results/<corpus>/rewrite/generations.json: one Haiku passage per test query (lane fiqa-hyde).

Ported from rag-retrieval-lab ``experiments/run_query_rewrite.py`` (035f8f6), corpus-aware. One ``claude -p``
call per query in ``results/<corpus>/query_order.json`` order, sequential, checkpointed after every call,
a $2 ceiling on the CLI's list-price ``total_cost_usd`` (exit 3 = HOLD). Prompt and route: ``ragexp/rewrite.py``,
as committed in ``predictions/fiqa-hyde.md``. Safe to kill and re-run; stored queries are never re-run.

Usage (repo or worktree root; PYTHONPATH=. so a worktree imports its own ragexp and writes its own results/):
    RAGEXP_CORPUS=fiqa PYTHONPATH=. <venv python> experiments/run_fiqa_rewrite.py [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ragexp  # noqa: E402
from ragexp import paths  # noqa: E402
from ragexp.data import load_corpus  # noqa: E402
from ragexp.rewrite import GENERATIONS_FILE, BudgetExceeded, ClaudeCLIRewriter, build_generations, sha256_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="first N queries only (smoke; use with RAGEXP_RESULTS scratch)")
args = ap.parse_args()

assert Path(ragexp.__file__).resolve().is_relative_to(ROOT), f"ragexp imported from {ragexp.__file__}, not {ROOT}"
assert paths.CORPUS, "set RAGEXP_CORPUS (e.g. fiqa)"
print(f"ragexp {ragexp.__file__}; corpus {paths.CORPUS}; writing {GENERATIONS_FILE}", flush=True)

order = json.loads((paths.EVIDENCE_RESULTS_DIR / "query_order.json").read_text())
text = {q.query_id: q.text for q in load_corpus(paths.CORPUS).queries}
assert set(order) == set(text), "query_order.json and the loader's queries differ"
todo = order[: args.limit] if args.limit else order
try:
    data = build_generations([(q, text[q]) for q in todo], ClaudeCLIRewriter(model="haiku"), ceiling_usd=2.0)
except BudgetExceeded as e:
    print(f"HOLD: {e}")
    sys.exit(3)
g = data["generations"]
ok = [v for v in g.values() if v]
tot = {k: sum(v[k] for v in ok) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                          "output_tokens", "thinking_tokens")}
print(f"done: {len(g)} queries, {len(g) - len(ok)} null, {data['attempts']} attempts, "
      f"models {sorted({v['model'] for v in ok})}, tokens {tot}, spent ${data['spent_usd']:.4f}")
print(f"sha256 {sha256_file(GENERATIONS_FILE)}")
