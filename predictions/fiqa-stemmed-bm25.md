# fiqa-stemmed-bm25

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: a second rag corpus closer to the automations industries"}

reader_question: C5

decider: the operator, whether the FiQA write-up (rag-transfer-lab `LESSONS.md` row 2 and whatever the public cut under `public/` says of it) keeps "RRF loses to dense on FiQA; hypothesis: our BM25 is far weaker than Bruch's stemmed one" or becomes one of two sentences: "with a Lucene-grade BM25 (Porter stem, stop words, k1 0.9, b 0.4) RRF ties dense, as in Bruch: hybrid is as good as the stronger parent, not better" or "RRF still loses to dense with a Lucene-grade BM25: on FiQA hybrid search costs ranking quality, whatever the BM25"; the public wording itself is his

flips: to the first sentence when Δ nDCG@10 (rrf-stem − dense) has a paired-bootstrap CI that includes 0 (the row-2 hypothesis confirmed); stands at the second when the CI lies below 0 (the hypothesis refused).

Written 3 Dec 2026 by the scope job `lab-followup-scope-2026-12-03`, before any run; committed by lane `lab-rag-fiqa-stemmed-bm25`
on 3 Dec 2026, before any run, with the committed numbers re-derived (below). Reader question **C5**. Corpus: FiQA-2018 test
(BEIR), 648 queries, 57,638 answer posts, binary implicit qrels (2.63 per query). Comparator: Bruch et al. (arXiv 2210.11934,
[F] in `docs/literature-2026-11-17.md`), Table 2 FiQA row: Lex 0.315 / 0.720, Sem 0.467 / 0.908, RRF 0.464 / 0.904
(NDCG@1000 / Recall@1000; BM25 stemmed, k1 0.9, b 0.4, η 60, cutoff 1000). Metrics as the baselines: nDCG@10 primary;
recall@10/50/100/1000 and nDCG@1000 beside it (`--recall-k 10 50 100 1000`, `--ndcg-k 10 1000`, from
`results/fiqa/manifests/{bm25,rrf}.json`). Every Δ: `ragexp --corpus fiqa diff`, paired bootstrap, seed 42, 10,000 resamples.

**Committed numbers, re-derived 3 Dec with `ragexp --corpus fiqa diff` from `results/fiqa/scores/*.json`:** `bm25` nDCG@10
0.1591, NDCG@1000 0.2345, Recall@1000 0.5908; `dense` 0.3687 / 0.4728 / 0.9067; `rrf` 0.2887 / 0.4119 / 0.8932.
Δ(bm25 − dense) nDCG@10 −0.2096 [−0.2371, −0.1818]; Δ(rrf − dense) nDCG@10 −0.0800 [−0.1034, −0.0572], NDCG@1000 −0.0609
[−0.0791, −0.0432], Recall@1000 −0.0135 [−0.0241, −0.0031]. The stub's quotes stand unchanged.

**Arms (fixed here).**
- `bm25-params`: the committed tokenizer (`text.lower().split()`), `BM25Okapi(k1=0.9, b=0.4)` (epsilon at rank_bm25's 0.25).
- `bm25-stem`: tokens = `re.findall(r"[a-z0-9]+", text.lower())`, minus Lucene's `EnglishAnalyzer` default stop set (33
  words: a, an, and, are, as, at, be, but, by, for, if, in, into, is, it, no, not, of, on, or, such, that, the, their, then,
  there, these, they, this, to, was, will, with), each token through the Porter stemmer (Porter, 1980: the original five-step
  algorithm, pure Python in `ragexp/stem.py`), then `BM25Okapi(k1=0.9, b=0.4)`. Queries tokenised by the same function. The
  regex is an **approximation** of Lucene's StandardTokenizer + EnglishPossessiveFilter: it splits on apostrophes and
  hyphens (`don't` → `don`, `t`; `company's` → `company`, `s` where Lucene drops the possessive), and it keeps no Unicode
  letters outside a-z.
- `rrf-stem`: RRF of `dense` and `bm25-stem`, k 60, depth 1000 (the committed `rrf`'s, `results/fiqa/manifests/rrf.json`).
  `Rrf` rebuilds its parents (it does not read committed rankings), so its dense parent is a fresh CPU pass through
  `experiments/ragexp_cpu.py` (2 threads), which `fiqa-cpu-rederive` showed byte-identical to `dense-cpu`, and which
  differs from the committed `dense` on query 6612 at nDCG@1000 only.

## Prediction

**Arm `bm25-params`** (tokens unchanged, k1 0.9, b 0.4). NDCG@1000 0.240 to 0.265 (point 0.25; from 0.2345): the parameters
are the smaller half of the gap to Bruch's 0.315. Recall@1000 0.59 to 0.64. Δ nDCG@10 vs `bm25` +0.00 to +0.03.

**Arm `bm25-stem`** (Porter + stop set + k1 0.9, b 0.4). NDCG@1000 0.29 to 0.33 (point 0.31; Bruch Lex 0.315), Recall@1000
0.68 to 0.74 (point 0.72; Bruch 0.720), nDCG@10 0.21 to 0.25 (point 0.23; BEIR's stemmed BM25 0.236). Calibration: inside the
baselines' CI half-widths (about 0.02 / 0.03) of Bruch's Lex row: unsure, leaning yes. The tokenizer's share
(`bm25-stem` − `bm25-params`) is at least twice the parameters' share (`bm25-params` − `bm25`) on NDCG@1000.

**Arm `rrf-stem` vs `dense`, the decider.** Δ nDCG@10 point −0.015, range −0.040 to +0.010; Δ NDCG@1000 point −0.010, range
−0.030 to +0.010 (Bruch: 0.464 vs 0.467, a tie). The scope leans to the flip being REACHED: the paired CI on nDCG@10 includes
0, the row-2 hypothesis is confirmed, and the sentence becomes "hybrid is as good as the stronger parent, not better".
Unsure; the mechanism cuts both ways (below). Third outcome, pre-registered by the lane (neither flip line covers it): a CI
wholly **above** 0 is read as "RRF beats dense on FiQA with a Lucene-grade BM25"; neither sentence then fits and the wording
is his. Beside the decider, not instead of it: `rrf-stem − dense-cpu` (same CPU dense parent; expected equal to
`rrf-stem − dense` at nDCG@10 to four decimals, since dense and dense-cpu differ only on 6612 at nDCG@1000).

**`rrf-stem` vs `rrf`.** Δ nDCG@10 +0.04 to +0.08 (point +0.06): most of the committed −0.0800 is recovered. Also
`rrf-stem − rrf-cpu` (both fuse the same CPU dense ranking, so only the lexical parent differs): expected equal to
`rrf-stem − rrf` at nDCG@10 to four decimals.

**Split** (1 relevant post, n 220, vs 2+, n 428) on `rrf-stem` − `dense`, nDCG@10: pre-registered, no direction, as the
baselines.

**Harness check (lane's addition, exploratory, scratch `RAGEXP_RESULTS`, not evidence).** The tuned method with
`tokenizer=split, k1=1.5, b=0.75` reproduces the committed `bm25.json` on 648 of 648 at every metric: the new method is the old
one when given the old settings, so `bm25-params` − `bm25` is the two parameters and nothing else.

**Diagnostic, not evidence.** Vocabulary size of the index under `.lower().split()` and under `tokenize_lucene`, mean tokens
per document under each, the BM25 build-and-rank wall time against the committed `check bm25`'s 1:42 on this machine
(3 Dec, CPU; the brief quotes 1:40).

**Kill.** `bm25-stem` NDCG@1000 at or below the untuned 0.2345: the stemmer or the stop set broke the tokens; post the three
BM25 numbers, run no RRF arm as evidence, the row says killed. `check bm25` not exit 0 before the run: HOLD, nothing written
(it exited 0 on 3 Dec, 648 identical). `check rrf` after the `lexical` parameter fails on any query other than 6612: the
change moved the committed method; fix before any run.

**By construction, not run as evidence.** recall@50 of `rrf-stem` differs from `rrf` (the pool changes with the lexical
parent; it is not frozen here, unlike a reranker's). `bm25-params` ≥ `bm25` is not guaranteed (b lower weights long posts
less; FiQA posts vary), so it is a measurement, not a check.

**What this cannot say.** One corpus (FiQA; WixQA is the named follow-up). One stemmer and one stop set. Whether a learned
sparse retriever would do better. Whether the tie, if it comes, holds under the LLM reranker (the reranker's pool is dense
top-50 and is not re-run). Nothing about the public wording: his.

## Mechanism

RRF rank-averages. When one parent is far stronger (here dense by 0.24 NDCG@1000 over the untuned BM25), the average hands back
the stronger parent with the weaker one's noise added, so RRF lands below dense. Bruch's BM25 sits 0.15 below Sem and RRF ties
Sem. If `bm25-stem` reaches Bruch's Lex row, our setup is Bruch's (same encoder, η, cutoff, queries) and the tie should
reproduce. It may not: Bruch used Lucene's full analyzer and Anserini's BM25 variant; rank_bm25's Okapi with epsilon 0.25
handles negative IDF differently (Lucene's idf is log(1 + (N − n + 0.5)/(n + 0.5)), never negative), and our tokenizer is an
approximation. So "ties" is the lean, not the claim.

Why stemming should be the larger share: FiQA questions and answer posts are written by different people, and the same word
turns up inflected differently ("invest" / "investing" / "investment", "tax" / "taxes"); under `.lower().split()` punctuation
also stays glued to tokens ("taxes?", "account."), so a query term often fails to match the post's term at all. k1 and b only
reweight matches that already happen; the tokenizer decides whether they happen. Removing the 33 stop words matters less for
BM25 (their IDF is already near zero, or floored by epsilon), but it removes the epsilon-floored negative-IDF terms that
rank_bm25 still adds.
