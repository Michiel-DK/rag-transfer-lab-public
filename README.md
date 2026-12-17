# rag-transfer-lab-public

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

## What transferred (November 2026)

Each NFCorpus finding of rag-retrieval-lab, run again here. Δ is nDCG@10 against dense alone, with its 95% CI. FiQA has
648 queries, WixQA ExpertWritten 200.

| NFCorpus finding | FiQA | WixQA ExpertWritten | verdict |
|---|---|---|---|
| Untuned BM25 loses to dense (−0.049) | −0.2096, CI [−0.2371, −0.1818] | −0.1350, CI [−0.1926, −0.0745] | transfers, larger on both |
| RRF of dense and the untuned BM25 ties dense (a null) | −0.0800, CI [−0.1034, −0.0572]: a loss | +0.0439, CI [−0.0048, +0.0934]: a null | does not transfer as it stood: the verdict depends on the BM25 (December results below) |
| An LLM rerank of the dense top-50 lifts nDCG@10 (+0.089) | +0.1454, CI [+0.1108, +0.1810], on a seeded 200 queries | +0.2372, CI [+0.1973, +0.2791] | transfers, larger on both |
| recall@50 cannot move under a rerank | largest per-query change 0.0 (200 queries) | 0.0 (200 queries) | held, by construction |
| HyDE lifts dense (+0.0442) | +0.0351, CI [+0.0218, +0.0491] | not run | transfers on FiQA |

MTRAG asks a question NFCorpus cannot: what happens on follow-up turns (569 tasks, dense, nDCG@10).

- Follow-up turns score 0.2057 below first turns (CI [+0.1170, +0.2934]; different questions, so not a paired Δ).
- A Claude Haiku 5.5 rewrite of the last turn recovers +0.0891 on those turns (CI [+0.0668, +0.1112], 495 tasks). It
  beats the released Mixtral rewrite by +0.0302 (CI [+0.0111, +0.0492]).
- Sending the full history instead lowers dense by −0.0315 (CI [−0.0597, −0.0031]).
- On the held-out MTRAG-UN set (249 tasks) the rewrite gains +0.1030 (CI [+0.0717, +0.1362]). The history arm keeps
  its sign but is not shown there (−0.0158, CI [−0.0640, +0.0325]).

Each row, with its prediction as committed, is in [`LESSONS.md`](LESSONS.md) (`fiqa-baselines`, `fiqa-hyde`,
`wixqa-baselines`, `mtrag-turns`).

## Newest results (December 2026)

- **FiQA, keyword search tuned.** A stemmed BM25 (Lucene's 33 stop words, Porter stemmer, k1 0.9, b 0.4) scores
  NDCG@1000 0.3282, CI [0.3070, 0.3498]. Bruch et al.'s published Lex row, 0.315, lies inside our CI. With it, RRF of
  dense and BM25 ties dense alone (Δ nDCG@10 −0.0015, CI [−0.0207, +0.0173]). The earlier RRF loss on FiQA came from
  the untuned BM25.
- **WixQA, the FiQA-tuned BM25 scored lower.** The same stemmed BM25 at k1 0.9, b 0.4 came out below the untuned one
  (Δ nDCG@10 −0.0357, CI [−0.0761, +0.0041], which includes 0). The loss is the parameters, not the stemmer: k1 0.9,
  b 0.4 on the untuned tokens cost −0.0593, CI [−0.0873, −0.0326], and the stemmer on top of them added +0.0236,
  CI [−0.0104, +0.0574]. The pre-registered kill fired, so its hybrid was not run.
- **WixQA, hybrid wins.** With Lucene-style tokens at the default parameters (k1 1.5, b 0.75), RRF beats dense alone:
  nDCG@10 0.5626 against 0.5114, Δ +0.0512, CI [+0.0075, +0.0957]. The gain sits in the 52 queries with two or more
  relevant articles; on the 148 single-article queries no gain is shown. It is not shown that the Lucene-style BM25
  is what made the hybrid work: the hybrid with the untuned BM25 already stood at +0.0439 over dense (CI [−0.0048,
  +0.0934]), and the difference between the two hybrids is +0.0073, CI [−0.0269, +0.0413].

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
