# wixqa-stemmed-bm25

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: a second rag corpus closer to the automations industries"}

reader_question: C5

decider: the operator, the search-step recommendation of the studio's document flows for a support knowledge base (today "dense only": the WixQA row reads hybrid as a null) and the WixQA write-up's hybrid sentence in rag-transfer-lab `LESSONS.md` (WixQA rows 1 and 2 and whatever the public cut under `public/` says of them); the public wording itself is his

flips: to "on a support knowledge base, hybrid (dense + a Lucene-grade BM25) beats dense: recommend it" when the paired-bootstrap CI on Δ nDCG@10 (`rrf-stem` − `dense`) on WixQA-ExpertWritten lies wholly above 0; stays at "dense only, hybrid is a null here too" when that CI includes 0; a CI wholly below 0 reads "hybrid costs on a support knowledge base, whatever the BM25" and the wording is his.

Written 4 Dec 2026 by the scope job `lab-followup-scope-2026-12-04`, before any run; committed by lane
`lab-rag-wixqa-stemmed-bm25` on 4 Dec 2026, before any run, with the committed numbers re-derived (below). Reader question
**C5**. Corpus: WixQA (arXiv 2505.08643, [F] in `docs/literature-wixqa-2026-11-17.md`): 6,221 help-centre articles (mean
2,270 chars [M]); primary set ExpertWritten (200 real customer questions, 1.29 binary judgments per query; 148 with one
article, 52 with 2+), secondary set Simulated (200, reported in its own row, never pooled). No published number exists for
these metrics on WixQA; the only comparator beside ours is our own FiQA rows (`fiqa-stemmed-bm25` 0 to 2; Bruch et al.,
arXiv 2210.11934, [F] in `docs/literature-2026-11-17.md`, is where FiQA's Lucene-grade setup comes from). Metrics as the
WixQA baselines: nDCG@10 primary, recall@10 and recall@50 beside it (`--ndcg-k 10 --recall-k 10 50`, from
`results/wixqa/expertwritten/manifests/rrf.json`; RRF k 60, depth 1000). Every Δ: `ragexp diff`, paired bootstrap, seed 42,
10,000 resamples.

**Committed numbers, re-derived 4 Dec with `ragexp --corpus wixqa/<set> diff` and `experiments/wixqa_baselines.py` from
`results/wixqa/*/scores/*.json`:** ExpertWritten `dense` nDCG@10 0.5114, recall@10 0.7342, recall@50 0.8975; `bm25` 0.3764 /
0.5492 / 0.7258; `rrf` 0.5553 / 0.7500 / 0.9250. Δ(bm25 − dense) nDCG@10 −0.1350 [−0.1926, −0.0745], recall@50 −0.1717
[−0.2334, −0.1092]; Δ(rrf − dense) nDCG@10 +0.0439 [−0.0048, +0.0934], p = 0.0742, recall@50 +0.0275 [−0.0050, +0.0617].
Split: bm25 −0.1779 (1 article, n 148) vs −0.0128 (2+, n 52); rrf +0.0266 [−0.0343, +0.0841] vs +0.0931 [+0.0048, +0.1725].
Simulated: dense 0.4354, Δ bm25 −0.1329 [−0.2004, −0.0659], Δ rrf +0.0315 [−0.0228, +0.0839]. The stub's quotes stand unchanged.

**Arms (fixed here; the registered methods of lane `fiqa-stemmed-bm25`, unchanged).**
- `bm25-params`: `Bm25Tuned(tokenizer="split")`: the committed `text.lower().split()` tokens, rank_bm25 `BM25Okapi(k1=0.9,
  b=0.4)`, epsilon 0.25.
- `bm25-stem`: `Bm25Tuned(tokenizer="lucene")`: `ragexp/stem.py` `tokenize_lucene` (a-z0-9 runs, Lucene's 33 English stop
  words out, Porter 1980 stemmer), k1 0.9, b 0.4. An approximation of Lucene's analyzer, as the FiQA row says.
- `rrf-stem`: `Rrf(lexical="bm25-stem")`, k 60, depth 1000. `Rrf` rebuilds its parents, so its dense parent is a fresh CPU
  pass through `experiments/ragexp_cpu.py` (2 threads), which is how the committed WixQA `dense` was made (`check dense`
  re-derives it exactly before the run, or the lane holds).
- The same three runs on `wixqa/simulated`.

## Prediction

**Arm `bm25-params`** (tokens unchanged, k1 0.9, b 0.4), ExpertWritten. Δ nDCG@10 vs `bm25` −0.01 to +0.03 (point +0.01):
on FiQA the parameters moved nothing (+0.0020); WixQA's articles are long (mean 2,270 chars) and vary, so b 0.4 may help a
little. A null is the lean.

**Arm `bm25-stem`** (Porter + stop set + k1 0.9, b 0.4), ExpertWritten. Δ nDCG@10 vs `bm25` +0.04 to +0.10 (point +0.07;
FiQA's tokenizer share was +0.0723). So `bm25-stem` − `dense` nDCG@10 −0.10 to −0.03 (point −0.065, from −0.1350): the reopen
line's "within 0.05 of dense" is NOT reached, leaning (unsure: real customer questions already reuse the articles' product
words, so stemming may add less than on FiQA; the stop set and the split of glued tokens may add more on long articles).
"Within 0.05" is read on the point estimate (Δ ≥ −0.05), with the CI stated beside it. The tokenizer's share
(`bm25-stem` − `bm25-params`) is at least three times the parameters' share (`bm25-params` − `bm25`) on nDCG@10. Recall@50 Δ
vs `bm25` +0.05 to +0.12.

**Arm `rrf-stem` vs `dense`, the decider**, ExpertWritten. Δ nDCG@10 point +0.07, range +0.02 to +0.11; recall@50 +0.02 to
+0.06. The scope leans to the flip being REACHED: the paired CI on nDCG@10 lies wholly above 0, and the sentence becomes "on a
support knowledge base, hybrid with a calibrated BM25 beats dense". Unsure: the point with the untuned BM25 was already
+0.0439 with p = 0.074.

**`rrf-stem` vs `rrf`.** Δ nDCG@10 +0.01 to +0.05 (point +0.03).

**Split** (1 article n 148 vs 2+ n 52) on `rrf-stem` − `dense` nDCG@10: pre-registered, no direction. The baselines'
uncorrected multi-article CI above 0 (+0.0931) is not a finding and is not re-read here.

**Simulated** (secondary, not pooled): the same arms; prediction, the same directions and ranges as ExpertWritten (dense
0.4354, bm25 −0.1329, rrf +0.0315 there); one row. It does not move the decider.

**Diagnostic, not evidence.** Vocabulary size and mean tokens per article under `.lower().split()` and under
`tokenize_lucene`; how many split tokens end in `:`, `?`, `.` or `,` (row 1's "punctuation-glued tokens" hypothesis); BM25
build-and-rank wall time.

**Kill.** `bm25-stem` nDCG@10 at or below `bm25`'s on ExpertWritten (Δ ≤ 0): the analyzer broke the tokens on this corpus;
post the three BM25 numbers, run no RRF arm as evidence, the row says killed. `check dense bm25 rrf` on either WixQA set not
exit 0 before the run: HOLD, nothing written. `check` on a FiQA run changed by any code edit of this lane: fix before any run
(the lane plans no code edit).

**By construction, not run as evidence.** recall@50 of `rrf-stem` differs from `rrf` (the pool changes with the lexical
parent). `bm25-params` ≥ `bm25` is not guaranteed (b lower weights long articles less).

**What this cannot say.** One support corpus (one company's help centre), one stemmer and stop set, 200 queries with 1.29
binary judgments each (absolute numbers are lower bounds, as the baselines say). Nothing about the LLM reranker (its pool is
dense top-50 and is not re-run; the reopen line's rerank clause is a separate question). Whether a learned sparse retriever
would do better. Nothing about the public wording: his.

## Mechanism

RRF rank-averages. On FiQA dense led the untuned BM25 by 0.21 nDCG@10 and fusion lost; with the calibrated BM25 it tied. On
WixQA dense leads the untuned BM25 by only 0.135 and fusion already leaned positive, so a lexical parent 0.07 closer should
push the average above dense: the parents disagree on which articles to rank first, and RRF rewards articles both rank high.
It may not: if the stemmed BM25 gains on the same queries dense already answers, the fusion gains nothing new and the null
stands.

Why the tokenizer should matter on WixQA: under `.lower().split()` punctuation stays glued to the token ("payments:",
"site?"), so a query word often fails to match the article's word at all; stemming joins "domain" / "domains", "connect" /
"connecting". k1 and b only reweight matches that already happen. Against it: support questions and help articles share a
controlled product vocabulary ("Wix Stores", "Velo"), so the inflection mismatch FiQA's two-author pairs show may be smaller
here.
