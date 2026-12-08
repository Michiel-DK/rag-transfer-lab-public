# bm25-params

Per-run gate file. The full prediction is `predictions/fiqa-stemmed-bm25.md`, committed in the same commit ("predictions: fiqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
Committed tokenizer (`text.lower().split()`), `BM25Okapi(k1=0.9, b=0.4)`, epsilon 0.25. NDCG@1000 0.240 to 0.265 (point 0.25; committed `bm25` 0.2345): the parameters are the smaller half of the gap to Bruch's Lex 0.315. Recall@1000 0.59 to 0.64 (committed 0.5908). Δ nDCG@10 vs `bm25` +0.00 to +0.03 (`ragexp diff bm25 bm25-params`, seed 42, 10,000 resamples). `bm25-params` ≥ `bm25` is a measurement, not a check. Harness check (scratch, not evidence): the same method at `k1=1.5, b=0.75` reproduces `bm25.json` on 648 of 648.

## Mechanism
k1 and b only reweight term matches that already happen; with the tokenizer unchanged, the set of matching terms is unchanged. Lower b (0.4 vs 0.75) penalises long posts less and lower k1 (0.9 vs 1.5) saturates repeated terms sooner; on FiQA's variable-length opinion posts that moves the ranking a little, not the 0.08 to Bruch.
