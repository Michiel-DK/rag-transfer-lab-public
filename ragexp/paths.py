"""Where ragexp reads and writes ``results/``. One place, resolved once at import.

One repo, several corpora: ``RAGEXP_CORPUS`` (set by ``ragexp --corpus``) names the corpus, and
every results and predictions path below gets ``/<corpus>`` appended (``results/fiqa/``,
``predictions/fiqa/``). Unset, the bare folders are used and ``run`` / ``check`` refuse.

Order:
1. ``RAGEXP_RESULTS`` if set and non-empty (taken as is: no corpus suffix).
2. The source checkout's ``results/<corpus>`` when ragexp runs from it (editable install,
   or the repo on ``sys.path``). Detected by ``pyproject.toml`` next to the package.
3. ``./results/<corpus>`` under the current directory. A non-editable install has no
   committed results, so it gets a fresh folder where you stand, never one inside
   site-packages.

The value binds at import: set ``RAGEXP_RESULTS`` before importing ragexp.

``PREDICTIONS_DIR`` (``RAGEXP_PREDICTIONS`` > checkout ``predictions/`` > ./predictions)
holds the written-first predictions that ``ragexp run`` requires before it writes
into the checkout's committed ``results/`` (``EVIDENCE_RESULTS_DIR``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

ENV_VAR = "RAGEXP_RESULTS"
PREDICTIONS_ENV_VAR = "RAGEXP_PREDICTIONS"
CORPUS_ENV_VAR = "RAGEXP_CORPUS"


def resolve_corpus(env: Mapping[str, str]) -> str | None:
    return env.get(CORPUS_ENV_VAR, "").strip() or None


def _under(base: Path, corpus: str | None) -> Path:
    return base / corpus if corpus else base


def checkout_root(pkg_file: str | Path) -> Path | None:
    """The source checkout ragexp runs from, or None for an installed copy."""
    root = Path(pkg_file).resolve().parent.parent
    return root if (root / "pyproject.toml").is_file() else None


def resolve_results_dir(env: Mapping[str, str], pkg_file: str | Path, cwd: Path) -> Path:
    override = env.get(ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    corpus = resolve_corpus(env)
    checkout = checkout_root(pkg_file)
    if checkout is not None:
        return _under(checkout / "results", corpus)
    return _under(Path(cwd).resolve() / "results", corpus)


def resolve_predictions_dir(env: Mapping[str, str], pkg_file: str | Path, cwd: Path) -> Path:
    override = env.get(PREDICTIONS_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    checkout = checkout_root(pkg_file)
    return _under((checkout if checkout is not None else Path(cwd).resolve()) / "predictions", resolve_corpus(env))


CORPUS = resolve_corpus(os.environ)
RESULTS_DIR = resolve_results_dir(os.environ, __file__, Path.cwd())
PREDICTIONS_DIR = resolve_predictions_dir(os.environ, __file__, Path.cwd())
_CHECKOUT = checkout_root(__file__)
# Where committed evidence lives. None for an installed copy: there, every run is exploratory.
EVIDENCE_RESULTS_DIR = _under(_CHECKOUT / "results", CORPUS) if _CHECKOUT is not None else None
