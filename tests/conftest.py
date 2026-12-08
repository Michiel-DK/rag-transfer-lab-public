"""Unit tests run with no corpus selected in the env; ``run`` refuses without one, so tests pin a toy name."""
import pytest

import ragexp.paths as paths


@pytest.fixture(autouse=True)
def _toy_corpus(monkeypatch):
    monkeypatch.setattr(paths, "CORPUS", "toy")
