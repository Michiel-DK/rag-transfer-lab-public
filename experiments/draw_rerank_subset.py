"""Draw the seeded 200-query subset the FiQA LLM rerank runs on (predictions/fiqa-baselines.md item 3).

The 648 FiQA test query ids in queries.jsonl order; numpy default_rng(42).choice(648, 200, replace=False);
the chosen positions sorted back into query-file order. Written to predictions/fiqa-rerank-subset.json and
committed with the prediction, before any run. Re-run to verify: prints the ids' sha256 and exits 1 if the
committed file differs.
    python experiments/draw_rerank_subset.py [--write]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from ragexp.data import load_fiqa

OUT = Path(__file__).resolve().parent.parent / "predictions" / "fiqa-rerank-subset.json"
qids = [q.query_id for q in load_fiqa().queries]
assert len(qids) == 648
pos = sorted(np.random.default_rng(42).choice(len(qids), size=200, replace=False).tolist())
ids = [qids[i] for i in pos]
body = json.dumps({"seed": 42, "n": 200, "of": len(qids), "order": "queries.jsonl", "query_ids": ids}, indent=1) + "\n"
print("sha256", hashlib.sha256(body.encode()).hexdigest(), "first", ids[:5])
if "--write" in sys.argv:
    OUT.write_text(body)
elif OUT.read_text() != body:
    sys.exit(f"{OUT} differs from a fresh draw")
