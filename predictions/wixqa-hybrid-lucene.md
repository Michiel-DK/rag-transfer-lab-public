# wixqa-hybrid-lucene

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: a second rag corpus closer to the automations industries"}

reader_question: C5

decider: the operator, the search-step recommendation of the studio's document flows for a support knowledge base (today "dense only": the WixQA row reads hybrid as a null) and the WixQA write-up's hybrid sentence in rag-transfer-lab `LESSONS.md` (WixQA rows 1 and 2, `wixqa-stemmed-bm25` row 2 "unmeasured", and whatever the public cut under `public/` says of them); the public wording itself is his

flips: to "on a support knowledge base, hybrid (dense + a Lucene-grade BM25) beats dense: recommend it" when the paired-bootstrap CI on Δ nDCG@10 (`rrf-lucene` − `dense`) on WixQA-ExpertWritten lies wholly above 0; stays at "dense only, hybrid is a null here too, whatever the BM25" when that CI includes 0 (and the lab's "unmeasured" becomes a measured null, which closes the question instead of leaving it open); a CI wholly below 0 reads "hybrid costs on a support knowledge base" and the wording is his.

Written 6 Dec 2026 by the scope job `lab-followup-scope-2026-12-05`, before any run; committed by lane
`lab-rag-wixqa-hybrid-lucene` on 6 Dec 2026, before any run, with the committed numbers re-derived (below). Reader question
**C5**. Corpus: WixQA (arXiv 2505.08643, [F] in `docs/literature-wixqa-2026-11-17.md`): 6,221 help-centre articles; primary
set ExpertWritten (200 real customer questions, 1.29 binary judgments per query; 148 with one article, 52 with 2+), secondary
set Simulated (200, reported in its own row, never pooled). No published number exists for these metrics on WixQA; the only
comparators beside ours are our own FiQA and WixQA rows (`fiqa-stemmed-bm25` 0 to 2, `wixqa-stemmed-bm25` 0 to 2; Bruch et
al., arXiv 2210.11934, [F] in `docs/literature-2026-11-17.md`, is where the Lucene-grade analyzer comes from). Metrics as the
WixQA baselines: nDCG@10 primary, recall@10 and recall@50 beside it (`--ndcg-k 10 --recall-k 10 --recall-k 50`, from
`results/wixqa/expertwritten/manifests/rrf.json`; RRF k 60, depth 1000). Every Δ: `ragexp diff`, paired bootstrap, seed 42,
10,000 resamples.

**Committed numbers, re-derived 6 Dec with `ragexp --corpus wixqa/<set> diff` from `results/wixqa/*/scores/*.json`:**
ExpertWritten Δ(rrf − dense) nDCG@10 +0.0439 [−0.0048, +0.0934], p = 0.0742, recall@50 +0.0275 [−0.0050, +0.0617];
Δ(bm25 − dense) −0.1350 [−0.1926, −0.0745]; `bm25-params` − `bm25` −0.0593 [−0.0873, −0.0326]; `bm25-stem` − `bm25` −0.0357
[−0.0761, +0.0041]; the tokenizer's share (`bm25-stem` − `bm25-params`) +0.0236 [−0.0104, +0.0574] nDCG@10, +0.0525 [+0.0050,
+0.1025] recall@50. Simulated: Δ(rrf − dense) +0.0315 [−0.0228, +0.0839]; Δ(bm25 − dense) −0.1329 [−0.2004, −0.0659];
`bm25-params` − `bm25` −0.0481 [−0.0703, −0.0255]; `bm25-stem` − `bm25` −0.0418 [−0.0814, −0.0021]; the tokenizer's share
+0.0063 [−0.0282, +0.0414]. `check dense bm25 rrf bm25-params bm25-stem` exits 0 on both sets (6 Dec, CPU). The stub's quotes
stand unchanged.

**Arms (fixed here).** Two registry lines added in this commit (`ragexp/methods.py`, both in `RUN_ONLY`, with a test):
- `bm25-lucene`: `Bm25Tuned(tokenizer="lucene", k1=1.5, b=0.75)`: `ragexp/stem.py` `tokenize_lucene` (a-z0-9 runs, Lucene's
  33 English stop words out, Porter 1980), rank_bm25 `BM25Okapi` at its own defaults k1 1.5, b 0.75, epsilon 0.25 (the
  committed `bm25`'s parameters). The gate.
- `rrf-lucene`: `Rrf(lexical="bm25-lucene")`, k 60, depth 1000. `Rrf` rebuilds its parents, so its dense parent is a fresh CPU
  pass through `experiments/ragexp_cpu.py` (2 threads), which is how the committed WixQA `dense` was made. The decider. Run
  only when the gate passes.
- The same two runs on `wixqa/simulated`.

## Prediction

(The scope's stub, kept as written; the lane re-derived the committed numbers above and found nothing that settles an
"unsure" item.)

**Arm `bm25-lucene`** (Lucene tokens, k1 1.5, b 0.75), ExpertWritten, the gate. Δ nDCG@10 vs `bm25` **+0.00 to +0.05 (point
+0.025)**: the parent measured the analyzer's share at 0.9 / 0.4 as +0.0236 [−0.0104, +0.0574] and found the parameters
additive on FiQA, so the same share at 1.5 / 0.75 is the lean; unsure whether the share is larger at the committed parameters
(a stemmed vocabulary of 19,518 against 70,169 changes the idf table more than k1 / b do). The paired CI includes 0, leaning
(so the LESSONS reopen clause "beats `bm25` with a CI above 0" is NOT reached, leaning; the gate below passes on the point).
Recall@50 vs `bm25` +0.02 to +0.08 (point +0.05; the parent's +0.0525 [+0.0050, +0.1025]), CI above 0, leaning.
`bm25-lucene` − `bm25-stem` nDCG@10 +0.04 to +0.08 (point +0.06): the parent's row 0 cost (−0.0593) recovered at Lucene
tokens, CI wholly above 0. `bm25-lucene` − `dense` nDCG@10 −0.14 to −0.08 (point −0.11): the WixQA baselines' "within 0.05 of
dense" is NOT reached.

**Arm `rrf-lucene` vs `dense`, the decider**, ExpertWritten. Δ nDCG@10 **point +0.05, range +0.00 to +0.10**; recall@50 +0.01
to +0.06. The scope leans to the flip NOT being reached: the paired CI on nDCG@10 includes 0, and the sentence stays "dense
only; hybrid is a null on this support knowledge base, with the untuned and with a Lucene-grade BM25". Unsure: the untuned
fusion already stood at +0.0439 with p = 0.074, and a lexical parent 0.02 to 0.03 better that agrees less with dense
(stemming re-ranks the single-term-match articles) could push the lower bound past 0. A CI wholly above 0 is how the lean
fails and the flip is reached.

**`rrf-lucene` vs `rrf`.** Δ nDCG@10 +0.00 to +0.04 (point +0.015), CI includes 0, leaning.

**Split** (1 article n 148 vs 2+ n 52) on `rrf-lucene` − `dense`: pre-registered, no direction. The baselines' uncorrected
multi-article CI above 0 (+0.0931) is not a finding and is not re-read here.

**Simulated** (secondary, not pooled): the same arms; prediction, the same directions and ranges as ExpertWritten (dense
0.4354, bm25 −0.1329, rrf +0.0315, the tokenizer's share +0.0063 there, so the gate's point sits nearer 0: +0.00 to +0.04);
one row.

**Kill.** `bm25-lucene` nDCG@10 at or below `bm25`'s on ExpertWritten (point Δ ≤ 0): the lexical parent loses to the untuned
BM25 even at its own parameters, so no hybrid arm with it can answer "a parent that does not lose"; post the gate numbers on
both sets, run no RRF arm as evidence, the row says killed, the decider stays unmeasured and the report says that the hybrid
question on this KB needs a different lexical method (a learned sparse retriever: a new harness, not a follow-up lane).
`check dense bm25 rrf bm25-params bm25-stem` on either WixQA set not exit 0 before the run: HOLD, nothing written. `check` on
a FiQA run changed by the registry edit: fix before any run.

**By construction, not run as evidence.** recall@50 of `rrf-lucene` differs from `rrf` (the pool changes with the lexical
parent). `bm25-lucene` ≥ `bm25-stem` is expected but not guaranteed (b 0.75 normalises length more; the parent's row 0 says
that helped here).

**What this cannot say.** One support corpus (one company's help centre), one stemmer and stop set, 200 queries with 1.29
binary judgments each (absolute numbers are lower bounds, as the baselines say). Nothing about the LLM reranker (its pool is
dense top-50 and is not re-run; the WixQA reopen line's rerank clause is a separate question). Whether a learned sparse
retriever would do better. Nothing about the public wording: his.

## Mechanism

RRF rank-averages. On FiQA a lexical parent 0.07 better than `bm25` moved the fusion by +0.0785 against dense and reached a
tie; the fusion gain tracked the parent's gain about one to one. On WixQA the parent's expected gain is a third of that
(+0.025), so the fusion moves about +0.01 to +0.03 from +0.0439: the point lands near +0.05 and the CI, about ±0.05 wide on
200 queries with 1.29 judgments each, straddles 0. It may not: dense recall@50 is 0.8975 here, so RRF's room is in the
ordering of a pool that already holds the answer, where a lexical parent that ranks exact product terms first can lift
single-article queries (148 of 200) that dense ranks second or third.

(Lane note, not part of the scope's text: on FiQA, +0.0785 is `rrf-stem` − `rrf`; `rrf-stem` − `dense` was −0.0015, the tie.
"Moved the fusion by +0.0785" reads as the move from `rrf` to `rrf-stem`.)
