"""``ragexp`` on CPU only: hide MPS so sentence-transformers cannot pick the laptop GPU (lanes run on CPU; the GPU needs
a go). Puts this checkout's root first on sys.path, so a worktree imports its own ``ragexp``, never the main checkout's
editable install. The WixQA embeddings were made this way (2 threads), and `check` re-derives them this way.
    <venv python> experiments/ragexp_cpu.py --corpus wixqa/expertwritten check dense bm25 rrf rerank-llm
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402
import sentence_transformers  # noqa: E402,F401  (import first: transformers' import-time probes see the real backend)

torch.backends.mps.is_available = lambda: False
torch.set_num_threads(2)
import ragexp  # noqa: E402

print("ragexp from", ragexp.__file__, file=sys.stderr)
from ragexp.cli import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
