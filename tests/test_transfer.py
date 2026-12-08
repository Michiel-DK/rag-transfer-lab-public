"""What this repo adds to the copied skeleton: corpus-scoped paths, the FiQA loader, the
prediction gate under ``results/<corpus>/``, nDCG depths, and ``rerank-llm`` rebuilt from committed inputs."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import ragexp.check as check
import ragexp.paths as paths
import ragexp.rerank as rerank
import ragexp.runner as runner
import ragexp.runs as runs
from ragexp.cli import main
from ragexp.data import (FIQA_FILE_SHAS, Corpus, Doc, Query, ShaMismatch, check_sha, load_corpus,
                         parse_beir, sha256_file)
from ragexp.manifest import load_manifest
from ragexp.methods import Dense, LlmRerank, get_method
from ragexp.metrics import recall_at_k
from ragexp.paths import resolve_predictions_dir, resolve_results_dir

REPO = Path(__file__).resolve().parent.parent
PKG = REPO / "ragexp" / "paths.py"


# ── paths ──

def test_corpus_suffixes_results_and_predictions(tmp_path):
    env = {"RAGEXP_CORPUS": "fiqa"}
    assert resolve_results_dir(env, PKG, tmp_path) == REPO / "results" / "fiqa"
    assert resolve_predictions_dir(env, PKG, tmp_path) == REPO / "predictions" / "fiqa"
    assert resolve_results_dir({}, PKG, tmp_path) == REPO / "results"


def test_results_override_takes_no_suffix(tmp_path):
    env = {"RAGEXP_CORPUS": "fiqa", "RAGEXP_RESULTS": str(tmp_path / "x")}
    assert resolve_results_dir(env, PKG, tmp_path) == (tmp_path / "x").resolve()


def test_cli_corpus_flag_binds_paths_in_a_fresh_process(tmp_path):
    code = "import sys; from ragexp.cli import main; sys.exit(main(['--corpus', 'fiqa', 'diff', 'a', 'b']))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=tmp_path, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO)})
    assert out.returncode == 2
    assert str(REPO / "results" / "fiqa" / "scores" / "a.json") in out.stderr


def test_load_corpus_refuses_unset_and_unknown():
    with pytest.raises(ValueError, match="no corpus selected"):
        load_corpus(None)
    with pytest.raises(ValueError, match="unknown corpus"):
        load_corpus("nfcorpus")


# ── loader (toy BEIR folder, no network) ──

def _beir(tmp_path):
    root = tmp_path / "beir"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"_id": "10", "title": "", "text": "an answer post"}, {"_id": "11", "title": "", "text": "another"}]) + "\n")
    (root / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"_id": "1", "text": "judged question"}, {"_id": "2", "text": "unjudged"}]) + "\n")
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n1\t11\t1\n")
    return root


def test_parse_beir_keeps_judged_queries_and_untitled_full(tmp_path):
    c = parse_beir(_beir(tmp_path), name="toy")
    assert [q.query_id for q in c.queries] == ["1"]
    assert c.qrels == {"1": {"11": 1}}
    assert c.docs[0].full == "an answer post"  # no title: full is the post text, no leading blank lines


def test_check_sha_refuses_a_changed_file(tmp_path):
    p = tmp_path / "f"
    p.write_text("x")
    check_sha(p, sha256_file(p))
    with pytest.raises(ShaMismatch):
        check_sha(p, "0" * 64)


@pytest.mark.integration
def test_fiqa_test_split_counts_and_shas():
    from ragexp.data import fetch_fiqa, load_fiqa

    root = fetch_fiqa()  # sha-checks the zip and every pinned file
    for rel, sha in FIQA_FILE_SHAS.items():
        assert sha256_file(root / rel) == sha
    c = load_fiqa()
    assert len(c.docs) == 57_638 and len(c.queries) == 648
    grades = [g for v in c.qrels.values() for g in v.values()]
    assert len(grades) == 1_706 and set(grades) == {1}
    ids = set(c.doc_ids)
    assert len(ids) == len(c.docs)
    assert all(d in ids for v in c.qrels.values() for d in v)
    assert all(d.title == "" for d in c.docs)


# ── gate + ndcg depths under the corpus layout ──

CORPUS = Corpus(
    [Doc("d1", "", "cholesterol statin drugs"), Doc("d2", "", "grey weather in brussels"), Doc("d3", "", "tax deductions")],
    [Query("q1", "statin cholesterol"), Query("q2", "grey weather")],
    {"q1": {"d1": 1}, "q2": {"d2": 1, "d3": 1}},
)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    """A fake checkout: results/toy/ is the evidence dir, predictions/toy/ the gate dir (git-tracked)."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    res, pred = tmp_path / "results" / "toy", tmp_path / "predictions" / "toy"
    (res / "scores").mkdir(parents=True)
    pred.mkdir(parents=True)
    monkeypatch.setattr(paths, "EVIDENCE_RESULTS_DIR", res)
    monkeypatch.setattr(runs, "_SCORES", res / "scores")
    monkeypatch.setattr(runner, "require_prediction", lambda name: __import__("ragexp.predictions", fromlist=["x"]).require_prediction(name, pred))
    monkeypatch.setattr(runner, "load_corpus", lambda *a: CORPUS)
    monkeypatch.setattr(check, "load_corpus", lambda *a: CORPUS)
    return tmp_path, res, pred


def _commit(repo, path, text):
    path.write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", str(path)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "p"], check=True)


def test_run_refuses_without_committed_prediction_in_corpus_layout(evidence, capsys):
    repo, res, pred = evidence
    assert runner.writes_evidence()
    assert main(["run", "bm25"]) == 2
    assert "no prediction" in capsys.readouterr().err
    assert not (res / "scores" / "bm25.json").exists()


def test_run_refuses_with_no_corpus(evidence, monkeypatch, capsys):
    monkeypatch.setattr(paths, "CORPUS", None)
    assert main(["run", "bm25"]) == 2
    assert "no corpus selected" in capsys.readouterr().err


def test_ndcg_depths_recorded_and_rebuilt_by_check(evidence, capsys):
    repo, res, pred = evidence
    _commit(repo, pred / "bm25.md", "# bm25\n\n## Prediction\nx\n\n## Mechanism\ny\n")
    assert main(["run", "bm25", "--recall-k", "1", "--recall-k", "3", "--ndcg-k", "10", "--ndcg-k", "1000"]) == 0
    row = json.loads((res / "scores" / "bm25.json").read_text())["q2"]
    assert set(row) == {"recall@1", "recall@3", "ndcg@10", "ndcg@1000"}
    m = load_manifest("bm25")
    assert m["eval"] == {"recall_ks": [1, 3], "ndcg_ks": [10, 1000]} and m["corpus"] == "toy"
    assert m["prediction"]["file"] == "bm25.md"
    assert main(["check", "bm25"]) == 0
    assert "OK  bm25" in capsys.readouterr().out


def test_bad_ndcg_k_refuses_before_compute():
    with pytest.raises(ValueError):
        runner.normalize_ndcg_ks([0])


# ── rerank-llm from committed inputs ──

@pytest.fixture
def rerank_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "_RERANK_DIR", tmp_path)
    return tmp_path


def _write(d, pool, grades):
    (d / "dense_pool.json").write_text(json.dumps(pool))
    (d / "llm_grades.json").write_text(json.dumps(grades))


def test_llm_rerank_permutes_pool_and_scores_only_graded_queries(rerank_dir):
    _write(rerank_dir, {"q2": ["d3", "d1", "d2"]}, {"q2": {"d3": 0.0, "d1": 1.0, "d2": 3.0}})
    out = LlmRerank(pool_size=3).rank(CORPUS)
    assert out == {"q2": ["d2", "d1", "d3"]}
    pool = ["d3", "d1", "d2"]
    assert recall_at_k(out["q2"], ["d2", "d3"], 3) == recall_at_k(pool, ["d2", "d3"], 3)  # frozen at pool size


def test_llm_rerank_refuses_pool_grade_mismatch(rerank_dir):
    _write(rerank_dir, {"q2": ["d3", "d1", "d2"]}, {"q2": {"d3": 0.0, "d1": 1.0}})
    with pytest.raises(ValueError, match="differ from the pool"):
        LlmRerank(pool_size=3).rank(CORPUS)
    _write(rerank_dir, {"q2": ["d3", "d1"]}, {"q2": {"d3": 0.0, "d1": 1.0}})
    with pytest.raises(ValueError, match="not 3 docs"):
        LlmRerank(pool_size=3).rank(CORPUS)


def test_llm_rerank_refuses_no_grades_and_foreign_queries(rerank_dir):
    with pytest.raises(ValueError, match="no committed grades"):
        LlmRerank().rank(CORPUS)
    _write(rerank_dir, {"qX": ["d1"]}, {"qX": {"d1": 1.0}})
    with pytest.raises(ValueError, match="not a query"):
        LlmRerank(pool_size=1).rank(CORPUS)


def test_registry_has_rerank_llm_and_unchanged_dense_defaults():
    assert get_method("rerank-llm").name == "rerank-llm"
    assert Dense().params() == {"model": "sentence-transformers/all-MiniLM-L6-v2"}


# ── WixQA loader ──

def test_parse_wixqa_ids_qrels_and_refusals(tmp_path):
    from ragexp.data import parse_wixqa

    kb = tmp_path / "kb.jsonl"
    kb.write_text("\n".join(json.dumps({"id": i, "title": f"T{i}", "contents": f"T{i}\nbody"}) for i in ("a", "b", "c")) + "\n")
    qa = tmp_path / "qa.jsonl"
    qa.write_text(json.dumps({"question": "q0", "answer": "x", "article_ids": ["a"]}) + "\n"
                  + json.dumps({"question": "q1", "answer": "y", "article_ids": ["b", "c"]}) + "\n")
    c = parse_wixqa(kb, qa, "ew", "wixqa/expertwritten")
    assert [q.query_id for q in c.queries] == ["ew-000", "ew-001"]
    assert c.qrels == {"ew-000": {"a": 1}, "ew-001": {"b": 1, "c": 1}}
    assert c.docs[0].full == "Ta\n\nTa\nbody"
    qa.write_text(json.dumps({"question": "q", "answer": "x", "article_ids": ["zz"]}) + "\n")
    with pytest.raises(ValueError, match="not in the KB"):
        parse_wixqa(kb, qa, "ew", "x")
    qa.write_text(json.dumps({"question": "q", "answer": "x", "article_ids": "['a']"}) + "\n")
    with pytest.raises(ValueError, match="not a non-empty list"):
        parse_wixqa(kb, qa, "ew", "x")


def test_wixqa_fetch_refuses_a_changed_file(tmp_path):
    from ragexp.data import fetch_wixqa_file

    d = tmp_path / "wixqa" / "simulated"
    d.mkdir(parents=True)
    (d / "test.jsonl").write_text("tampered\n")
    with pytest.raises(ShaMismatch):
        fetch_wixqa_file("simulated", root=tmp_path)


def test_wixqa_corpus_keys_nest_under_results_wixqa(tmp_path):
    for k in ("wixqa/expertwritten", "wixqa/simulated"):
        assert resolve_results_dir({"RAGEXP_CORPUS": k}, PKG, tmp_path) == REPO / "results" / k
        assert resolve_predictions_dir({"RAGEXP_CORPUS": k}, PKG, tmp_path) == REPO / "predictions" / k


@pytest.mark.integration
def test_wixqa_counts_and_shas():
    from ragexp.data import WIXQA_FILES, fetch_wixqa_file, load_wixqa

    for key, (_, sha) in WIXQA_FILES.items():
        assert sha256_file(fetch_wixqa_file(key)) == sha
    ew, sim = load_wixqa("expertwritten"), load_wixqa("simulated")
    assert len(ew.docs) == len(sim.docs) == 6221
    assert len(ew.queries) == len(sim.queries) == 200
    kb = set(ew.doc_ids)
    for c, n_judged, n_multi in ((ew, 258, 52), (sim, 230, 27)):
        assert all(set(v) <= kb for v in c.qrels.values())  # no article_id missing from the KB
        assert sum(len(v) for v in c.qrels.values()) == n_judged
        assert sum(len(v) > 1 for v in c.qrels.values()) == n_multi
        assert all(g == 1 for v in c.qrels.values() for g in v.values())
