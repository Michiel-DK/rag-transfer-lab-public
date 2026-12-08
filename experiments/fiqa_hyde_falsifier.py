"""Lane fiqa-hyde falsifier (exploratory, not evidence): dense-hyde with each passage = its own query text must
reproduce the committed dense.json on every query and every metric, with the real MiniLM-L6 encoder.

normalise((f(q) + f(q)) / 2) = f(q), so any difference is a harness bug (or a float near-tie, which is printed).
Writes a passage = query generations file and the run's scores under a scratch RAGEXP_RESULTS; never touches
committed results. The scratch dir's emb/ should link to the checkout's results/fiqa/emb (same content-addressed
cache) so the 57,638 posts are not re-embedded.
Run (CPU only, worktree root):
    RAGEXP_CORPUS=fiqa RAGEXP_RESULTS=<scratch> PYTHONPATH=. <venv python> experiments/fiqa_hyde_falsifier.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import sentence_transformers  # noqa: E402,F401

torch.backends.mps.is_available = lambda: False
torch.set_num_threads(2)

from ragexp import paths, rewrite, runs  # noqa: E402
from ragexp.data import load_corpus  # noqa: E402
from ragexp.methods import DenseHyde  # noqa: E402

assert paths.CORPUS == "fiqa" and os.environ.get("RAGEXP_RESULTS"), "set RAGEXP_CORPUS=fiqa and a scratch RAGEXP_RESULTS"
assert paths.RESULTS_DIR != paths.EVIDENCE_RESULTS_DIR, "RAGEXP_RESULTS must not be the committed results dir"
c = load_corpus("fiqa")
rewrite.GENERATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
rewrite.GENERATIONS_FILE.write_text(json.dumps({"generations": {q.query_id: {"passage": q.text} for q in c.queries}}))
sha = rewrite.sha256_file(rewrite.GENERATIONS_FILE)
rank = DenseHyde(sha256=sha).rank(c)
got = runs.evaluate_run(c, rank, recall_ks=(10, 50, 100, 1000), ndcg_ks=(10, 1000))
ref = json.loads((paths.EVIDENCE_RESULTS_DIR / "scores" / "dense.json").read_text())
assert set(got) == set(ref)
same = [q for q in ref if got[q] == ref[q]]
print(f"falsifier: passage = query reproduces dense.json on {len(same)} of {len(ref)} queries (all six metrics, exact)")
for q in sorted(set(ref) - set(same)):
    diffs = {m: (ref[q][m], got[q][m]) for m in ref[q] if ref[q][m] != got[q][m]}
    print(f"  differs {q}: {diffs}")

# The committed dense.json may come from a different embedding pass than this cache (one FiQA query, 6612, differs
# at nDCG@1000 under `check dense` on CPU, before and without dense-hyde). So also compare against `dense` ranked
# from the same cache: that isolates dense-hyde's own arithmetic from any drift in the doc vectors.
from ragexp.methods import Dense  # noqa: E402

dense_now = Dense().rank(c)
same_rank = sum(rank[q][:1000] == dense_now[q][:1000] for q in dense_now)
cpu_scores = runs.evaluate_run(c, dense_now, recall_ks=(10, 50, 100, 1000), ndcg_ks=(10, 1000))
same_cpu = sum(got[q] == cpu_scores[q] for q in cpu_scores)
print(f"falsifier: passage = query vs dense ranked from the same embedding cache: top-1000 ids and order identical on "
      f"{same_rank} of {len(dense_now)}; all six metrics identical on {same_cpu} of {len(cpu_scores)}")
print(f"drift of the committed dense.json vs dense from this cache: {sum(cpu_scores[q] != ref[q] for q in ref)} of {len(ref)} queries")
