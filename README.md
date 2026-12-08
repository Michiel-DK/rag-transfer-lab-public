# rag-transfer-lab

Do the retrieval findings of [rag-retrieval-lab](https://github.com/Michiel-DK/rag-retrieval-lab) (NFCorpus) hold on
other corpora? This lab runs the same methods and the same ruler on second corpora, and commits each prediction before
its run. Every finding is a row in [`LESSONS.md`](LESSONS.md): prediction as committed → result → verdict (held /
refused / killed / nulled). The sources each row was tested against are in [`LITERATURE.md`](LITERATURE.md).

Corpora:

- **FiQA-2018** (BEIR packaging), the calibration corpus. Our dense run reproduces Bruch et al.'s MiniLM-L6 row
  (NDCG@1000 0.4728 against their 0.467). FiQA also carries the HyDE row: a model-written passage in front of dense search.
- **WixQA** (Wix help centre support search): `wixqa/expertwritten` is the primary set and `wixqa/simulated` the
  secondary. The two are never pooled.
- **MTRAG** (`mtrag/fiqa`, `mtrag/govt`, `mtrag/cloud`, plus the `mtrag/fiqa-doc` anchor) covers follow-up turns in
  conversations: last turn, all questions, full history, and the released Mixtral rewrite against a Claude Haiku 5.5
  rewrite. **MTRAG-UN** (`mtragun/<domain>`) is a held-out set, run once with the arms frozen.

## Newest results (December 2026)

- **FiQA, keyword search tuned.** A stemmed BM25 (Lucene's 33 stop words, Porter stemmer, k1 0.9, b 0.4) lands within
  the CI of Bruch et al.'s published Lex row (NDCG@1000 0.3282 against their 0.315). With it, RRF of dense and BM25 ties
  dense alone (Δ nDCG@10 −0.0015, CI [−0.0207, +0.0173]). The earlier RRF loss on FiQA came from the untuned BM25.
- **WixQA, stemming hurt.** The same stemmed BM25 scored below the untuned one (Δ nDCG@10 −0.0357, CI [−0.0761,
  +0.0041]). The pre-registered kill fired, so its hybrid was not run.
- **WixQA, hybrid wins.** With Lucene-style tokens at the default parameters (k1 1.5, b 0.75), RRF beats dense alone:
  nDCG@10 0.5626 against 0.5114, Δ +0.0512, CI [+0.0075, +0.0957]. The gain sits in the 52 queries with two or more
  relevant articles; on the 148 single-article queries no gain is shown.

Each row, with its prediction as committed, is in [`LESSONS.md`](LESSONS.md) (`fiqa-stemmed-bm25`,
`wixqa-stemmed-bm25`, `wixqa-hybrid-lucene`).

## How far the numbers reach

- **Lower bounds.** Judgments are binary and sparse (FiQA has 2.63 relevant posts per query, WixQA 1.29 or 1.15
  articles, MTRAG has the annotators' marked passages). A relevant document nobody judged counts as a miss, so every
  absolute number is a lower bound. Transfer claims are about direction and Δ, not level.
- **MiniLM-256.** Dense search is `all-MiniLM-L6-v2`, which reads 256 word pieces. On MTRAG's 512-token passages that
  is a handicap against the paper's BGE-base / Elser. The baseline BM25 is untuned (`.lower().split()`, rank_bm25
  defaults); the tuned arms (`bm25-stem`, `bm25-lucene`) are named in the rows that use them. So no
  number here sits beside a published table as "matches" or "beats". Only directions are compared, except the FiQA
  calibration, which uses the same encoder.
- **Δs** come from a paired bootstrap (seed 42, 10,000 resamples) on the committed per-query scores. A CI is reported
  with every Δ.
- **Judge and rewriter** are `claude -p` calls (Opus alias for the listwise rerank, Haiku 5.5 for HyDE and rewrites).
  Their outputs are committed and sha256-pinned, so re-deriving makes no model call.

## Re-derive

```sh
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q tests -m "not integration"   # unit tests, no download

# paired bootstrap on committed scores (no corpus, no model)
.venv/bin/ragexp --corpus fiqa diff dense rerank-llm
.venv/bin/ragexp --corpus wixqa/expertwritten diff dense rrf
.venv/bin/ragexp --corpus mtrag/cloud diff lastturn-dense rewrite-claude-dense

# recompute committed runs from the corpus (downloads it once, sha-checks every file; exit 1 on drift)
# runs that do not embed (bm25, rerank-llm, the MTRAG *-bm25 arms):
.venv/bin/ragexp --corpus fiqa check bm25 rerank-llm
.venv/bin/ragexp --corpus wixqa/expertwritten check bm25 rerank-llm
.venv/bin/ragexp --corpus mtrag/govt check lastturn-bm25 rewrite-claude-bm25
# runs that embed (dense, rrf, hyde, the MTRAG *-dense and *-rrf arms): CPU only, as they were made
.venv/bin/python experiments/ragexp_cpu.py --corpus fiqa check --all
.venv/bin/python experiments/ragexp_cpu.py --corpus wixqa/expertwritten check dense rrf

# pooled MTRAG numbers, splits, the turn-1 gap and the harness checks; this rewrites
# results/<mtrag|mtragun>/turns-summary.json, so `git diff --exit-code results/` is the test
PYTHONPATH=. .venv/bin/python experiments/mtrag_turns.py mtrag      # and: mtragun
```

Each loader downloads its corpus into `~/.cache/rag-transfer-lab/<corpus>/` (override with `RAGEXP_DATA`) and refuses
any file whose sha256 differs from the pin. No corpus text is in this repository.

`experiments/ragexp_cpu.py` hides the Apple GPU (MPS) and uses 2 CPU threads, the way the WixQA vectors were made. The FiQA dense vectors predate the script, and their device is
not recorded.
An embedding `check` on a GPU is untested here and may drift on more queries than the one below. A known drift: on a fresh CPU embedding cache, `check dense` and
`check rrf` on FiQA each fail on one query (6612, nDCG@1000 only: 0.19935 → 0.19921 dense, 0.20468 → 0.20459 rrf).
nDCG@10 and recall@k do not change, and no reported 4-dp number moves (`LESSONS.md`, fiqa-hyde row).

`ragexp run` refuses to write a scores file without a committed prediction under `predictions/<corpus>/`, and it never
overwrites one. `ragexp/metrics.py` is bit-identical to rag-retrieval-lab's (origin/master 94863d7), so the numbers
compare across the two labs.

## Data and licences

WixQA is MIT (Wix.com AI Research). MTRAG / MTRAG-UN is Apache-2.0 (IBM, `e0970de`). FiQA is cc-by-sa-4.0 per the HF
`BeIR/fiqa` card. The repository publishes ids, per-query scores, judge grades and the sha-pinned model outputs. What
each licence allows, with file and line, and the verbatim-overlap check on the FiQA HyDE passages:
[`docs/public-cut-licences.md`](docs/public-cut-licences.md). Code: MIT ([`LICENSE`](LICENSE)).
