# bm25-params

Per-run gate file, WixQA-Simulated (secondary, never pooled with ExpertWritten). The full prediction is `predictions/wixqa-stemmed-bm25.md`, committed in the same commit ("predictions: wixqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
`Bm25Tuned(tokenizer="split")`: the committed `.lower().split()` tokens, rank_bm25 Okapi at k1 0.9, b 0.4 (epsilon 0.25). Δ nDCG@10 vs `bm25` −0.01 to +0.03 (point +0.01); a null is the lean. Its meaning is only beside `bm25-stem`: the tokenizer's share (`bm25-stem` − `bm25-params`) is at least three times this arm's share (`bm25-params` − `bm25`) on nDCG@10. On Simulated (secondary): the same directions and ranges as ExpertWritten (dense 0.4354, bm25 −0.1329, rrf +0.0315 there); it does not move the decider.

## Mechanism
k1 and b only reweight term matches that already happen; on FiQA they moved nothing (+0.0020). WixQA's articles are long (mean 2,270 chars) and vary in length, so b 0.4 (less length normalisation) may help a little, or cost on the longest articles.
